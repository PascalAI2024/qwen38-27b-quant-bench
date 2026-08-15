#!/bin/bash
# Fix + full re-run after the blk.64 imatrix failure.
#
# ROOT CAUSE: bartowski's published imatrix for Qwen3.8-27B contains no entries
# for blk.64 -- the MTP (next-token-prediction) head. That block is not exercised
# in a normal forward pass, so imatrix generation never observes it. At IQ1_S/IQ1_M
# llama.cpp refuses to quantize any tensor lacking imatrix data:
#
#   Missing importance matrix for tensor blk.64.attn_k.weight in a very low-bit
#   quantization. The result will be garbage, so bailing out
#
# It bails at tensor 852/866 after ~7 minutes, having written all preceding tensors
# but never the GGUF header (llama.cpp writes the header LAST). Result: a
# plausibly-sized file starting with zeros, and no "quant size" line.
#
# FIX: pin the whole blk.64 block to q4_K. Costs ~110 MiB and keeps the MTP head
# usable -- which matters, because draft-mtp measured +35-52% on a 16 GB card.
#
# NOTE: uses `pkill -x` (exact binary name), never `pkill -f`, which would match
# this script's own command line and kill the invoking shell.

set -uo pipefail
W=/workspace
exec > "$W/fix.log" 2>&1
mark(){ echo "$(date -u +%FT%TZ) $1" >> "$W/stage.log"; touch "$W/stage.$1"; }
echo "=== fix run $(date -u +%FT%TZ) ==="; nproc

pkill -x llama-quantize 2>/dev/null; sleep 2
rm -f "$W"/out/*.gguf "$W"/stage.done

BF16="$W/models/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"
IM="$W/models/Qwen3.8-27B-imatrix.gguf"
CORPUS="$W/eval/wikitext-2-raw/wiki.test.raw"
BIN="$W/llama.cpp/build/bin"
PPL="$W/build120/bin/llama-perplexity"
[ -x "$PPL" ] || PPL="$BIN/llama-perplexity"

MTP='blk\.64\.[a-z_.]*weight$=q4_K'

# stock = llama.cpp's own mixture, with only blk.64 pinned so it can complete
printf '%s\n' "$MTP" > "$W/r-stock.txt"

# GDN-protected recipes: blk.64 pin FIRST (first match wins in llama.cpp)
{ printf '%s\n' "$MTP"
  cat <<'EOF'
blk\.[0-9]+\.attn_qkv\.weight$=iq2_xxs
blk\.0\.[a-z_]+\.weight$=q4_K
blk\.[0-9]+\.ffn_gate\.weight$=iq1_s
blk\.[0-9]+\.ffn_up\.weight$=iq1_s
blk\.[0-9]+\.ffn_down\.weight$=iq2_xxs
blk\.[0-9]+\.ssm_out\.weight$=iq2_xxs
blk\.[0-9]+\.attn_gate\.weight$=iq2_xxs
blk\.[0-9]+\.ssm_alpha\.weight$=iq4_xs
blk\.[0-9]+\.ssm_beta\.weight$=iq4_xs
blk\.[0-9]+\.attn_q\.weight$=iq4_xs
blk\.[0-9]+\.attn_k\.weight$=iq4_xs
blk\.[0-9]+\.attn_v\.weight$=q5_K
blk\.[0-9]+\.attn_output\.weight$=iq4_xs
EOF
} > "$W/r-gdn-s.txt"

{ printf '%s\n' "$MTP"
  cat <<'EOF'
blk\.[0-9]+\.attn_qkv\.weight$=iq4_xs
blk\.0\.[a-z_]+\.weight$=q4_K
blk\.[0-9]+\.ffn_gate\.weight$=iq1_m
blk\.[0-9]+\.ffn_up\.weight$=iq1_m
blk\.[0-9]+\.ffn_down\.weight$=iq2_xxs
blk\.[0-9]+\.ssm_out\.weight$=iq4_xs
blk\.[0-9]+\.attn_gate\.weight$=iq4_xs
blk\.[0-9]+\.ssm_alpha\.weight$=iq4_xs
blk\.[0-9]+\.ssm_beta\.weight$=iq4_xs
blk\.[0-9]+\.attn_q\.weight$=iq4_xs
blk\.[0-9]+\.attn_k\.weight$=iq4_xs
blk\.[0-9]+\.attn_v\.weight$=q5_K
blk\.[0-9]+\.attn_output\.weight$=iq4_xs
EOF
} > "$W/r-gdn-m.txt"

# Verify the fix on a dry-run BEFORE spending 7 minutes per candidate.
mark verify
echo "--- dry-run check ---"
"$BIN/llama-quantize" --dry-run --imatrix "$IM" --tensor-type-file "$W/r-stock.txt" \
  "$BF16" "$W/out/_t.gguf" IQ1_S 2>&1 | grep -E "quant size|Missing importance|bailing" | head -3
if "$BIN/llama-quantize" --dry-run --imatrix "$IM" --tensor-type-file "$W/r-stock.txt" \
     "$BF16" "$W/out/_t.gguf" IQ1_S 2>&1 | grep -q "Missing importance"; then
  echo "FAILED: blk.64 pin did not resolve the imatrix gap"; exit 1
fi
echo "dry-run OK"

mark quantize
q(){ local name=$1 type=$2; shift 2
  local out="$W/out/Qwen3.8-27B-$name.gguf"
  local t0=$SECONDS
  # full output to a per-candidate log so failures are never swallowed by a grep
  "$BIN/llama-quantize" --imatrix "$IM" "$@" "$BF16" "$out" "$type" > "$W/q-$name.log" 2>&1
  local rc=$?
  local sz; sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
  local magic; magic=$(head -c 4 "$out" 2>/dev/null | tr -d '\0')
  echo "$name rc=$rc $(( (SECONDS-t0)/60 ))m$(( (SECONDS-t0)%60 ))s size=$(echo "scale=2;$sz/1073741824"|bc)GiB magic=${magic:-ZEROED}"
  grep -E "quant size" "$W/q-$name.log" | tail -1
  [ "$magic" = "GGUF" ] || echo "  !! WARNING: $name has no GGUF header"
}
q "stock-IQ1_S" IQ1_S --tensor-type-file "$W/r-stock.txt"
q "stock-IQ1_M" IQ1_M --tensor-type-file "$W/r-stock.txt"
q "gdn-IQ1_S"   IQ1_S --tensor-type-file "$W/r-gdn-s.txt" --token-embedding-type iq4_xs --output-tensor-type q6_K
q "gdn-IQ1_M"   IQ1_M --tensor-type-file "$W/r-gdn-m.txt" --token-embedding-type q4_K   --output-tensor-type q6_K

mark q8ref
REF="$W/models/Qwen3.8-27B-Q8_0-ref.gguf"
[ -f "$REF" ] || "$BIN/llama-quantize" "$BF16" "$REF" Q8_0 > "$W/q-q8.log" 2>&1
grep -E "quant size" "$W/q-q8.log" | tail -1

mark klbase
CH=100; CTX=512; KLB="$W/eval/q8-kl-base.dat"
rm -f "$KLB"
"$PPL" -m "$REF" -f "$CORPUS" --kl-divergence-base "$KLB" --chunks $CH -c $CTX -ngl 99 > "$W/klbase.log" 2>&1
ls -la "$KLB" 2>/dev/null || { echo "KL base FAILED"; tail -5 "$W/klbase.log"; }

mark eval
mkdir -p "$W/results"
echo "name,gib,ppl,mean_kld,top1_agree" > "$W/results/quality.csv"
for f in "$W"/out/Qwen3.8-27B-*.gguf; do
  n=$(basename "$f" .gguf | sed 's/^Qwen3.8-27B-//')
  [ "$(head -c 4 "$f" | tr -d '\0')" = "GGUF" ] || { echo "$n,SKIP-invalid,NA,NA,NA" >> "$W/results/quality.csv"; continue; }
  gib=$(echo "scale=3; $(stat -c%s "$f")/1073741824" | bc)
  P=$("$PPL" -m "$f" -f "$CORPUS" --chunks $CH -c $CTX -ngl 99 2>&1 | tail -25)
  ppl=$(echo "$P" | grep -oP 'Final estimate: PPL = \K[0-9.]+' | tail -1)
  K=$("$PPL" -m "$f" -f "$CORPUS" --kl-divergence --kl-divergence-base "$KLB" --chunks $CH -c $CTX -ngl 99 2>&1 | tail -35)
  kld=$(echo "$K" | grep -oP 'Mean KLD:\s+\K[0-9.]+' | tail -1)
  t1=$(echo "$K" | grep -oP 'Same top p:\s+\K[0-9.]+' | tail -1)
  echo "$n,$gib,${ppl:-NA},${kld:-NA},${t1:-NA}" >> "$W/results/quality.csv"
  echo "  $n gib=$gib ppl=${ppl:-NA} kld=${kld:-NA} top1=${t1:-NA}"
done
mark done
echo "=== RESULTS ==="; cat "$W/results/quality.csv"
