# Speculative-decoding benchmark harness for llama-server.
#
# Why this exists instead of llama-bench: llama-bench has no --spec-type support,
# so speculative decoding can only be measured through the server path.
#
# Two contamination sources this harness controls for, both of which corrupted an
# earlier ad-hoc run of ours:
#
#  1. ngram-mod keeps "a hash pool which is shared across all server slots"
#     (llama.cpp docs/speculative.md). Re-sending the SAME prompt lets later runs
#     draft from n-grams the earlier runs deposited, inflating throughput --
#     we measured 66.7 t/s on run 2 of an identical prompt vs 37.7 on run 1.
#     => every sample uses a DISTINCT prompt, and the server is restarted per config.
#
#  2. First request after load pays warmup. => WarmupRuns are discarded.
#
# Reports median and IQR rather than mean, because the distribution is skewed.

param(
  [string]$Model   = "D:\models\unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q3_K_XL.gguf",
  [string]$Bin     = "D:\tools\llama.cpp\bin\llama-server.exe",
  [string]$OutFile = "results\spec-bench.json",
  [int]$Ngl        = 65,
  [int]$Ctx        = 4096,
  [int]$MaxTokens  = 250,
  [int]$WarmupRuns = 1,
  [int]$Port       = 8080
)

$Configs = @(
  @{ Name = "none";                    Args = @() },
  @{ Name = "ngram-mod";               Args = @("--spec-type","ngram-mod") },
  @{ Name = "ngram-simple";            Args = @("--spec-type","ngram-simple") },
  @{ Name = "ngram-map-k";             Args = @("--spec-type","ngram-map-k") },
  @{ Name = "draft-mtp";               Args = @("--spec-type","draft-mtp","--spec-draft-n-max","3") }
)

# Distinct prompts. Split into two families because n-gram speculation feeds on
# repetition: it should win big on rewrites and only modestly on fresh prose.
$PromptsProse = @(
  "Explain quicksort in exactly one paragraph.",
  "Describe how a B-tree index speeds up database lookups. One paragraph.",
  "Summarize the CAP theorem and its practical consequences. One paragraph.",
  "Explain what a memory barrier does on a multicore CPU. One paragraph.",
  "Describe the difference between TCP and QUIC congestion control. One paragraph.",
  "Explain why floating point addition is not associative. One paragraph.",
  "Describe how copy-on-write forking works in Unix. One paragraph.",
  "Explain the tradeoff between LSM trees and B-trees for write-heavy loads. One paragraph."
)

# Each rewrite prompt carries its own distinct source snippet, so no two samples
# share n-grams. Renaming forces the model to echo most of the input back --
# the case n-gram speculation is designed for.
$RewriteBodies = @(
  @{ fn="process";   var="result"; body="for it in items:`n        if it.get('active'):`n            result.append(it['id'])" },
  @{ fn="collect";   var="acc";    body="for row in rows:`n        if row.get('valid'):`n            acc.append(row['key'])" },
  @{ fn="gather";    var="buf";    body="for rec in records:`n        if rec.get('ready'):`n            buf.append(rec['uid'])" },
  @{ fn="scan";      var="found";  body="for ent in entries:`n        if ent.get('open'):`n            found.append(ent['ref'])" },
  @{ fn="filter_up"; var="kept";   body="for obj in objects:`n        if obj.get('live'):`n            kept.append(obj['tag'])" },
  @{ fn="reduce_in"; var="store";  body="for elem in elements:`n        if elem.get('set'):`n            store.append(elem['idx'])" },
  @{ fn="walk";      var="seen";   body="for node in nodes:`n        if node.get('dirty'):`n            seen.append(node['name'])" },
  @{ fn="sift";      var="out2";   body="for pkt in packets:`n        if pkt.get('acked'):`n            out2.append(pkt['seq'])" }
)
$PromptsRewrite = $RewriteBodies | ForEach-Object {
  @"
Here is a Python function:

def $($_.fn)(items):
    $($_.var) = []
    $($_.body)
    return $($_.var)

Rewrite it exactly as above but rename '$($_.fn)' to 'transform' and '$($_.var)' to 'output'. Output only the code.
"@
}

function Start-Server([string[]]$Extra) {
  Get-Process llama-server -EA SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 3
  $a = @('-m',$Model,'-ngl',"$Ngl",'-c',"$Ctx",'--port',"$Port",'--host','127.0.0.1') + $Extra
  Start-Process -FilePath $Bin -ArgumentList $a -RedirectStandardError "$env:TEMP\bench-srv.err" -WindowStyle Hidden
  for ($i=0; $i -lt 80; $i++) {
    try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3).status -eq 'ok') { return $true } } catch {}
    Start-Sleep -Seconds 3
  }
  return $false
}

function Measure-One([string]$Prompt) {
  # seed is pinned so sampling is identical across configs
  $body = @{ model='x'; messages=@(@{role='user';content=$Prompt});
             temperature=0.7; top_p=0.8; seed=1234; max_tokens=$MaxTokens } | ConvertTo-Json -Depth 6
  $sw = [Diagnostics.Stopwatch]::StartNew()
  try {
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 180
    $sw.Stop()
    if ($r.usage.completion_tokens -lt 20) { return $null }
    return [pscustomobject]@{ tps = $r.usage.completion_tokens / $sw.Elapsed.TotalSeconds; tokens = $r.usage.completion_tokens }
  } catch { $sw.Stop(); return $null }
}

function Stats($vals) {
  if ($vals.Count -eq 0) { return $null }
  $s = $vals | Sort-Object
  $med = if ($s.Count % 2) { $s[[int](($s.Count-1)/2)] } else { ($s[$s.Count/2-1] + $s[$s.Count/2]) / 2 }
  return [pscustomobject]@{
    n      = $s.Count
    median = [math]::Round($med,2)
    min    = [math]::Round($s[0],2)
    max    = [math]::Round($s[-1],2)
    p25    = [math]::Round($s[[int]($s.Count*0.25)],2)
    p75    = [math]::Round($s[[int]($s.Count*0.75)],2)
  }
}

$all = @()
foreach ($cfg in $Configs) {
  Write-Host "=== $($cfg.Name) ===" -ForegroundColor Cyan
  if (-not (Start-Server $cfg.Args)) { Write-Host "  FAILED to start; skipping" -ForegroundColor Red; continue }
  $vram = (nvidia-smi --query-gpu=memory.used --format=csv,noheader) -replace '\D',''

  foreach ($fam in @(@{n='prose';p=$PromptsProse}, @{n='rewrite';p=$PromptsRewrite})) {
    for ($w=0; $w -lt $WarmupRuns; $w++) { [void](Measure-One $fam.p[0]) }
    # skip the warmup prompt so its n-grams do not advantage the measured set
    $vals = @()
    foreach ($p in $fam.p[$WarmupRuns..($fam.p.Count-1)]) {
      $m = Measure-One $p
      if ($m) { $vals += $m.tps }
    }
    $st = Stats $vals
    if ($st) {
      Write-Host ("  {0,-8} median {1,6} t/s   IQR {2}-{3}   n={4}" -f $fam.n,$st.median,$st.p25,$st.p75,$st.n)
      $all += [pscustomobject]@{ config=$cfg.Name; family=$fam.n; vram_mib=[int]$vram
                                median=$st.median; p25=$st.p25; p75=$st.p75; min=$st.min; max=$st.max; n=$st.n }
    }
  }
}

Get-Process llama-server -EA SilentlyContinue | Stop-Process -Force
New-Item -ItemType Directory -Force (Split-Path $OutFile) | Out-Null
$all | ConvertTo-Json -Depth 4 | Set-Content $OutFile
Write-Host "`nwrote $OutFile" -ForegroundColor Green
$all | Format-Table -AutoSize
