#!/bin/bash
# Speculative-decoding benchmark, run on a rented RTX 4080 SUPER (16 GB).
#
# This deliberately runs on a 16 GB card because the VRAM ceiling IS the
# independent variable: draft-model methods (draft-mtp, draft-eagle3, draft-dflash,
# draft-dspark) need a draft context that, on a card already ~85% full, forces
# llama.cpp's fitter to evict layers to CPU -- which breaks the fused Gated
# DeltaNet path. On a 48 GB card none of that triggers and the result inverts.
#
# Contamination controls (an earlier ad-hoc run got this wrong and reported an
# inflated +51%):
#   - ngram-mod keeps "a hash pool shared across all server slots", so repeating a
#     prompt lets later runs draft from n-grams earlier runs deposited. Every
#     sample therefore uses a DISTINCT prompt.
#   - The server is restarted for every config, so no pool carries over.
#   - Warmup runs are discarded AND their prompts excluded from the measured set.
#   - Fixed seed across configs. Median + IQR reported, not mean: skewed distribution.

set -uo pipefail
W=/workspace; mkdir -p "$W/results"
exec > >(tee -a "$W/bench.log") 2>&1
echo "=== START $(date -u +%FT%TZ) ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
nproc

mark(){ echo "$(date -u +%FT%TZ) $1" >> "$W/stage.log"; touch "$W/stage.$1"; }

mark deps
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl jq bc python3-pip 2>&1 | tail -2
pip3 install -q --break-system-packages huggingface_hub hf_transfer 2>/dev/null \
  || pip3 install -q huggingface_hub hf_transfer 2>&1 | tail -1
command -v hf >/dev/null || { echo "FAILED: hf missing"; exit 1; }
export HF_HUB_ENABLE_HF_TRANSFER=1

# Never hardcode the SM: build for whatever card the host actually has.
mark build
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
echo "building for sm_$CC"
cd "$W"; git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CC" \
      -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build llama.cpp/build -j"$(nproc)" --target llama-server 2>&1 | tail -2
BIN="$W/llama.cpp/build/bin"
[ -x "$BIN/llama-server" ] || { echo "FAILED: build"; exit 1; }

mark download
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q3_K_XL.gguf --local-dir "$W/models"
MODEL="$W/models/Qwen3.8-27B-UD-Q3_K_XL.gguf"
[ -f "$MODEL" ] || { echo "FAILED: model"; exit 1; }

mark bench
PORT=8080; NGL=65; CTX=4096; MAXTOK=250; WARM=1

# 8 distinct prose prompts
PROSE=(
"Explain quicksort in exactly one paragraph."
"Describe how a B-tree index speeds up database lookups. One paragraph."
"Summarize the CAP theorem and its practical consequences. One paragraph."
"Explain what a memory barrier does on a multicore CPU. One paragraph."
"Describe the difference between TCP and QUIC congestion control. One paragraph."
"Explain why floating point addition is not associative. One paragraph."
"Describe how copy-on-write forking works in Unix. One paragraph."
"Explain the tradeoff between LSM trees and B-trees for write-heavy loads. One paragraph."
)
# 8 rewrite prompts, each with its OWN snippet so no two share n-grams.
mkrw(){ printf 'Here is a Python function:\n\ndef %s(items):\n    %s = []\n    for %s in %s:\n        if %s.get(%s):\n            %s.append(%s[%s])\n    return %s\n\nRewrite it exactly as above but rename '"'"'%s'"'"' to '"'"'transform'"'"' and '"'"'%s'"'"' to '"'"'output'"'"'. Output only the code.\n' \
  "$1" "$2" "$3" "$4" "$3" "'$5'" "$2" "$3" "'$6'" "$2" "$1" "$2"; }
REWRITE=()
REWRITE+=("$(mkrw process result it items active id)")
REWRITE+=("$(mkrw collect acc row rows valid key)")
REWRITE+=("$(mkrw gather buf rec records ready uid)")
REWRITE+=("$(mkrw scan found ent entries open ref)")
REWRITE+=("$(mkrw filterup kept obj objects live tag)")
REWRITE+=("$(mkrw reducein store elem elements set idx)")
REWRITE+=("$(mkrw walk seen node nodes dirty name)")
REWRITE+=("$(mkrw sift out2 pkt packets acked seq)")

start_server(){
  pkill -f llama-server 2>/dev/null; sleep 3
  "$BIN/llama-server" -m "$MODEL" -ngl $NGL -c $CTX --port $PORT --host 127.0.0.1 "$@" \
     > "$W/srv.log" 2>&1 &
  for i in $(seq 1 80); do
    curl -sf "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok && return 0
    sleep 3
  done
  return 1
}
one(){  # prompt -> tokens/sec on stdout (empty on failure)
  local p="$1"
  local body; body=$(jq -nc --arg c "$p" '{model:"x",messages:[{role:"user",content:$c}],temperature:0.7,top_p:0.8,seed:1234,max_tokens:'"$MAXTOK"'}')
  local t0 t1 r n
  t0=$(date +%s.%N)
  r=$(curl -sf -m 180 -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$PORT/v1/chat/completions") || return
  t1=$(date +%s.%N)
  n=$(echo "$r" | jq -r '.usage.completion_tokens // 0')
  [ "$n" -lt 20 ] && return
  echo "scale=2; $n / ($t1 - $t0)" | bc
}
stats(){ # values on stdin -> "n median p25 p75 min max"
  sort -n | awk '{v[NR]=$1} END{ if(NR==0){print "0 NA NA NA NA NA"; exit}
    m=(NR%2)?v[int((NR+1)/2)]:(v[NR/2]+v[NR/2+1])/2;
    printf "%d %.2f %.2f %.2f %.2f %.2f\n", NR, m, v[int(NR*0.25)+1], v[int(NR*0.75)], v[1], v[NR] }'
}

echo "config,family,n,median,p25,p75,min,max,vram_mib" > "$W/results/spec-bench.csv"
run_cfg(){
  local name="$1"; shift
  echo "=== $name ==="
  if ! start_server "$@"; then echo "  server failed to start"; return; fi
  local vram; vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -dc '0-9')
  for fam in prose rewrite; do
    local -n arr=$( [ $fam = prose ] && echo PROSE || echo REWRITE )
    for w in $(seq 1 $WARM); do one "${arr[0]}" >/dev/null; done
    local vals=""
    for i in $(seq $WARM $((${#arr[@]}-1))); do
      v=$(one "${arr[$i]}"); [ -n "$v" ] && vals="$vals$v"$'\n'
    done
    read -r n med p25 p75 mn mx <<< "$(echo "$vals" | grep -v '^$' | stats)"
    echo "  $fam: n=$n median=$med IQR=$p25-$p75 range=$mn-$mx"
    echo "$name,$fam,$n,$med,$p25,$p75,$mn,$mx,$vram" >> "$W/results/spec-bench.csv"
  done
}

run_cfg "none"
run_cfg "ngram-mod"    --spec-type ngram-mod
run_cfg "ngram-simple" --spec-type ngram-simple
run_cfg "ngram-map-k"  --spec-type ngram-map-k
run_cfg "draft-mtp"    --spec-type draft-mtp --spec-draft-n-max 3

pkill -f llama-server 2>/dev/null
mark done
echo "=== RESULTS ==="; cat "$W/results/spec-bench.csv"
echo "=== END $(date -u +%FT%TZ) ==="
