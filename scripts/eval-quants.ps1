# Quality evaluation for the IQ1 candidates.
#
# Reports two numbers per candidate:
#   PPL  - perplexity on wikitext-2 test (the canonical file llama.cpp's own
#          scripts/get-wikitext-2.sh fetches, so numbers are comparable to other
#          published quant evals).
#   KLD  - KL-divergence against a Q8_0 reference. This is the stronger metric:
#          perplexity can stay flat while a quant's output distribution drifts
#          badly, and KLD measures that drift directly.
#
# Q8_0 is the reference rather than BF16 for a practical reason: BF16 is 52 GiB
# against 64 GB of system RAM and 16 GB of VRAM, so it would page. Q8_0 (~29 GB)
# is near-lossless and fits with partial offload. This is standard practice.
#
# --chunks is deliberately bounded: the KL base stores per-token logit data over
# a 248,320-entry vocabulary, so the file grows fast. 100 chunks at n_ctx 512 is
# ~51k tokens, enough to separate candidates without producing a huge artifact.

param(
  [string]$ModelDir = "D:\models\qwen38-iq1",
  [string]$BF16     = "D:\models\unsloth\Qwen3.8-27B-GGUF\BF16\Qwen3.8-27B-BF16-00001-of-00002.gguf",
  [string]$RefQ8    = "D:\models\qwen38-iq1\Qwen3.8-27B-Q8_0-ref.gguf",
  [string]$KLBase   = "D:\models\eval\q8-kl-base.dat",
  [string]$Corpus   = "D:\models\eval\wikitext-2-raw\wiki.test.raw",
  [string]$Bin      = "D:\tools\llama.cpp\bin",
  [string]$OutFile  = "results\quality.json",
  [int]$Chunks      = 100,
  [int]$Ctx         = 512,
  [int]$Ngl         = 99
)

function Get-Metric($text, $pattern) {
  $m = [regex]::Match(($text -join "`n"), $pattern)
  if ($m.Success) { return [double]$m.Groups[1].Value }
  return $null
}

# --- Step 1: Q8_0 reference, built locally from BF16 (no download needed) ---
if (-not (Test-Path $RefQ8)) {
  Write-Host "building Q8_0 reference from BF16..." -ForegroundColor Cyan
  & "$Bin\llama-quantize.exe" $BF16 $RefQ8 Q8_0 2>&1 | Select-String "quant size" | Select-Object -Last 1
}

# --- Step 2: KL base logits from the reference ---
# Q8_0 is ~29 GB so it will not fully fit 16 GB VRAM; let llama.cpp auto-fit
# rather than pinning -ngl, which spills to shared memory and is far slower.
if (-not (Test-Path $KLBase)) {
  Write-Host "generating KL base logits (this is the slow step)..." -ForegroundColor Cyan
  & "$Bin\llama-perplexity.exe" -m $RefQ8 -f $Corpus --kl-divergence-base $KLBase `
      --chunks $Chunks -c $Ctx 2>&1 | Select-Object -Last 3
}

# --- Step 3: evaluate every candidate ---
$results = @()
foreach ($f in Get-ChildItem $ModelDir -Filter "*.gguf" | Where-Object { $_.Name -notmatch "Q8_0-ref" } | Sort-Object Length) {
  $name = $f.BaseName -replace '^Qwen3\.8-27B-',''
  Write-Host "`n=== $name ($([math]::Round($f.Length/1GB,2)) GiB) ===" -ForegroundColor Cyan

  $ppl = & "$Bin\llama-perplexity.exe" -m $f.FullName -f $Corpus --chunks $Chunks -c $Ctx -ngl $Ngl 2>&1
  $pplVal = Get-Metric $ppl 'Final estimate: PPL = ([0-9.]+)'

  $kld = & "$Bin\llama-perplexity.exe" -m $f.FullName -f $Corpus --kl-divergence --kl-divergence-base $KLBase `
           --chunks $Chunks -c $Ctx -ngl $Ngl 2>&1
  $kldVal  = Get-Metric $kld 'Mean KLD:\s+([0-9.]+)'
  $top1Val = Get-Metric $kld 'Same top p:\s+([0-9.]+)'

  Write-Host ("  PPL {0}   meanKLD {1}   top1-agree {2}%" -f $pplVal, $kldVal, $top1Val)
  $results += [pscustomobject]@{
    name = $name; gib = [math]::Round($f.Length/1GB,3)
    ppl = $pplVal; mean_kld = $kldVal; top1_agree_pct = $top1Val
  }
}

New-Item -ItemType Directory -Force (Split-Path $OutFile) | Out-Null
$results | ConvertTo-Json -Depth 4 | Set-Content $OutFile
Write-Host "`nwrote $OutFile" -ForegroundColor Green
$results | Sort-Object gib | Format-Table -AutoSize
