#!/bin/bash
# Full IQ1 build + evaluation pipeline, run on a rented Vast box.
# Image: ghcr.io/ggml-org/llama.cpp:full-cuda
#
# Everything here is CPU-bound except the KL-base and eval steps. The reason this
# is worth renting: quantizing is pinned to CPU cores (48 here vs 16 locally) and
# the Q8_0 reference is 29 GB, which does not fit the 16 GB card back home.
#
# Progress markers are written to /workspace/stage.* so the run can be polled
# without an interactive shell.

set -uo pipefail
W=/workspace
mkdir -p "$W"/{models,eval,out,results}
exec > >(tee -a "$W/run.log") 2>&1
echo "=== START $(date -u +%FT%TZ) ==="
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mark(){ echo "$(date -u +%FT%TZ) $1" >> "$W/stage.log"; touch "$W/stage.$1"; }

mark deps
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential libcurl4-openssl-dev unzip bc python3-pip curl 2>&1 | tail -2
# --break-system-packages only exists on PEP-668 pip (Ubuntu 24.04+). On 22.04 it
# errors out, which previously left `hf` uninstalled and every download failing.
# Try it, fall back to plain, and hard-fail early if the CLI still is not present.
pip3 install -q --break-system-packages --no-cache-dir "huggingface_hub" hf_transfer 2>/dev/null \
  || pip3 install -q --no-cache-dir "huggingface_hub" hf_transfer 2>&1 | tail -2
command -v hf >/dev/null || { echo "FAILED: hf CLI not installed"; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1
echo "hf at $(command -v hf)"

# Build llama.cpp from source. There is no prebuilt Linux CUDA release asset
# (only CPU / Vulkan / SYCL), and the official full-cuda image has a dispatching
# entrypoint that exits immediately, which would kill a Vast --ssh instance.
#
# NEVER hardcode the CUDA architecture. Vast gives you whatever GPU the host has,
# and building for the wrong SM produces binaries that link and appear fine, then
# die at runtime with "no kernel image is available for execution on the device".
# Detect it: compute_cap "12.0" -> 120 (Blackwell), "8.9" -> 89 (Ada).
mark build
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -n "$CC" ] || { echo "FAILED: could not detect compute capability"; exit 1; }
echo "detected compute capability sm_$CC"
cd "$W"
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CC" \
      -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build llama.cpp/build --config Release -j"$(nproc)" --target \
      llama-quantize llama-perplexity llama-bench 2>&1 | tail -3
BIN="$W/llama.cpp/build/bin"
[ -x "$BIN/llama-quantize" ] || { echo "BUILD FAILED"; ls -la "$BIN" 2>/dev/null; exit 1; }
echo "using BIN=$BIN"; "$BIN/llama-quantize" --help 2>&1 | head -2

# ---------------------------------------------------------------- downloads
mark download
hf download unsloth/Qwen3.8-27B-GGUF --include "BF16/*" --local-dir "$W/models" &
hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-imatrix.gguf --local-dir "$W/models" &
( curl -sL -o "$W/eval/wk.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip \
  && cd "$W/eval" && unzip -oq wk.zip && rm -f wk.zip ) &
wait
BF16="$W/models/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"
IM="$W/models/Qwen3.8-27B-imatrix.gguf"
CORPUS="$W/eval/wikitext-2-raw/wiki.test.raw"
ls -la "$W/models/BF16" "$IM" "$CORPUS" || { echo "DOWNLOAD FAILED"; exit 1; }

# ---------------------------------------------------------------- recipes
# Inlined so no file transfer is needed. NOTE: llama.cpp's parse_tensor_type_file
# reads whitespace-separated tokens and aborts on any token without '=', so these
# files must not contain comments. Patterns are anchored because matching is
# std::regex_search (substring) and first-match-wins -- an unanchored attn_q
# would also capture attn_qkv, which here is the Gated DeltaNet input projection.
cat > "$W/iq1_s-aggressive.txt" <<'EOF'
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
blk\.[0-9]+\.nextn\.eh_proj\.weight$=iq2_xxs
EOF
cat > "$W/iq1_m-conservative.txt" <<'EOF'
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
blk\.[0-9]+\.nextn\.eh_proj\.weight$=iq4_xs
EOF

# ---------------------------------------------------------------- quantize
mark quantize
q(){ # name, then extra args before in/out
  local name=$1; shift
  local out="$W/out/Qwen3.8-27B-$name.gguf"
  [ -f "$out" ] && { echo "skip $name"; return; }
  echo "--- quantizing $name ---"; local t0=$SECONDS
  "$BIN/llama-quantize" --imatrix "$IM" "$@" "$BF16" "$out" "${name##*-}" 2>&1 | grep -E "quant size|error|ERROR" | tail -3
  echo "--- $name took $(( (SECONDS-t0)/60 )) min, $(du -h "$out" | cut -f1) ---"
}
q "stock-IQ1_S"
q "stock-IQ1_M"
q "gdn-IQ1_S" --tensor-type-file "$W/iq1_s-aggressive.txt"   --token-embedding-type iq4_xs --output-tensor-type q6_K
q "gdn-IQ1_M" --tensor-type-file "$W/iq1_m-conservative.txt" --token-embedding-type q4_K   --output-tensor-type q6_K

# Q8_0 reference for KL divergence. Near-lossless, and unlike BF16 it fits in VRAM here.
mark q8ref
REF="$W/models/Qwen3.8-27B-Q8_0-ref.gguf"
[ -f "$REF" ] || "$BIN/llama-quantize" "$BF16" "$REF" Q8_0 2>&1 | grep -E "quant size" | tail -1

# ---------------------------------------------------------------- evaluate
mark klbase
CHUNKS=100; CTX=512
KLB="$W/eval/q8-kl-base.dat"
[ -f "$KLB" ] || "$BIN/llama-perplexity" -m "$REF" -f "$CORPUS" \
    --kl-divergence-base "$KLB" --chunks $CHUNKS -c $CTX -ngl 99 2>&1 | tail -4

mark eval
echo "name,gib,ppl,ppl_err,mean_kld,top1_agree" > "$W/results/quality.csv"
for f in "$W"/out/*.gguf; do
  n=$(basename "$f" .gguf | sed 's/^Qwen3.8-27B-//')
  gib=$(echo "scale=3; $(stat -c%s "$f")/1073741824" | bc)
  echo "=== eval $n ($gib GiB) ==="
  P=$("$BIN/llama-perplexity" -m "$f" -f "$CORPUS" --chunks $CHUNKS -c $CTX -ngl 99 2>&1 | tail -30)
  ppl=$(echo "$P"  | grep -oP 'Final estimate: PPL = \K[0-9.]+' | tail -1)
  perr=$(echo "$P" | grep -oP 'Final estimate: PPL = [0-9.]+ \+/- \K[0-9.]+' | tail -1)
  K=$("$BIN/llama-perplexity" -m "$f" -f "$CORPUS" --kl-divergence --kl-divergence-base "$KLB" \
        --chunks $CHUNKS -c $CTX -ngl 99 2>&1 | tail -40)
  kld=$(echo "$K"  | grep -oP 'Mean KLD:\s+\K[0-9.]+' | tail -1)
  top1=$(echo "$K" | grep -oP 'Same top p:\s+\K[0-9.]+' | tail -1)
  echo "$n,$gib,${ppl:-NA},${perr:-NA},${kld:-NA},${top1:-NA}" >> "$W/results/quality.csv"
  echo "  PPL=${ppl:-NA} KLD=${kld:-NA} top1=${top1:-NA}"
done

mark done
echo "=== RESULTS ==="; cat "$W/results/quality.csv"
ls -la "$W/out"
echo "=== END $(date -u +%FT%TZ) ==="
