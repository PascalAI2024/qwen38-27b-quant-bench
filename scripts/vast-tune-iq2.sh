#!/bin/bash
# Size-match a GDN-protected recipe to bartowski's IQ2_XXS (8.747 GiB / 8957 MiB)
# so the comparison isolates bit ALLOCATION rather than bit COUNT.
#
# Prior attempt came out at 10,179 MiB -- 1.2 GiB over -- which would have been
# dominated on both axes exactly like gdn-IQ1_M. Dry-runs cost seconds, so tune
# here before spending 15 minutes on a real quantize.
#
# Design: keep attn_qkv (the GDN input projection QuantTrio excluded from their
# AWQ as fragile) at iq4_xs, and pay for it out of the FFN, which is 64% of weight.
set -uo pipefail
W=/workspace
BF16="$W/models/BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"
IM="$W/models/Qwen3.8-27B-imatrix.gguf"
BIN="$W/llama.cpp/build/bin"
TARGET=8957   # MiB

common='blk\.64\.[a-z_.]*weight$=q4_K
blk\.0\.[a-z_]+\.weight$=q4_K
blk\.[0-9]+\.attn_qkv\.weight$=iq4_xs
blk\.[0-9]+\.ssm_alpha\.weight$=iq4_xs
blk\.[0-9]+\.ssm_beta\.weight$=iq4_xs
blk\.[0-9]+\.attn_k\.weight$=iq4_xs
blk\.[0-9]+\.attn_v\.weight$=q5_K'

try(){ # name gdn_type ffn_gu ffn_down attn_q attn_out emb out
  local name=$1 gdn=$2 gu=$3 fd=$4 aq=$5 ao=$6 emb=$7 out=$8
  { printf '%s\n' "$common"
    printf 'blk\\.[0-9]+\\.ssm_out\\.weight$=%s\n'     "$gdn"
    printf 'blk\\.[0-9]+\\.attn_gate\\.weight$=%s\n'   "$gdn"
    printf 'blk\\.[0-9]+\\.ffn_gate\\.weight$=%s\n'    "$gu"
    printf 'blk\\.[0-9]+\\.ffn_up\\.weight$=%s\n'      "$gu"
    printf 'blk\\.[0-9]+\\.ffn_down\\.weight$=%s\n'    "$fd"
    printf 'blk\\.[0-9]+\\.attn_q\\.weight$=%s\n'      "$aq"
    printf 'blk\\.[0-9]+\\.attn_output\\.weight$=%s\n' "$ao"
  } > "$W/rt-$name.txt"
  local sz
  sz=$("$BIN/llama-quantize" --dry-run --imatrix "$IM" --tensor-type-file "$W/rt-$name.txt" \
        --token-embedding-type "$emb" --output-tensor-type "$out" \
        "$BF16" "$W/out/_t.gguf" IQ2_XXS 2>&1 | grep -oP 'quant size\s+=\s+\K[0-9.]+')
  printf '%-6s gdn=%-7s ffn=%-7s/%-7s q=%-7s o=%-7s emb=%-7s out=%-6s -> %s MiB (target %s, delta %s)\n' \
    "$name" "$gdn" "$gu" "$fd" "$aq" "$ao" "$emb" "$out" "${sz:-FAIL}" "$TARGET" \
    "$(echo "${sz:-0} - $TARGET" | bc 2>/dev/null)"
}

try A iq4_xs iq2_xxs iq2_xxs iq3_s  iq3_s  iq4_xs q5_K
try B iq3_s  iq2_xxs iq2_xxs iq3_s  iq3_s  iq3_s  q5_K
try C iq4_xs iq1_m   iq2_xxs iq3_s  iq3_s  iq3_s  q5_K
try D iq4_xs iq2_xxs iq2_s   iq2_s  iq2_s  iq3_s  q5_K
try E iq3_s  iq1_m   iq2_xxs iq4_xs iq3_s  iq4_xs q6_K
