# Quantization recipes

Two `--tensor-type-file` recipes for pushing Qwen3.8-27B below 2 bits per weight.

## How llama.cpp matches these patterns

Read `src/llama-quant.cpp` before editing. Three behaviours matter, and two of them are traps:

1. **`std::regex_search`, not `regex_match`.** Patterns match as substrings. A bare `attn_q` also matches `attn_qkv` — which on this architecture is the Gated DeltaNet input projection, not a query projection. Every pattern here is anchored with `\.weight$`.
2. **First match wins.** The loop `break`s on the first hit, so order is significant. `attn_qkv` is listed first in both recipes for exactly this reason.
3. **A match sets `manual = true` and bypasses the standard quant mixture** for that tensor. Whatever type you name is what you get; llama.cpp's own per-tensor heuristics are skipped.

Also: `parse_tensor_type_file` is `while (file >> arg)` over whitespace-separated tokens, and any token lacking `=` aborts the parse. **The recipe files cannot contain comments.** That is why this rationale lives here instead.

## Where the weight actually is

Measured from the 866 tensors in `Qwen3.8-27B-UD-Q3_K_XL.gguf`:

| Group | Params | Share |
|---|---|---|
| `ffn_gate` + `ffn_up` + `ffn_down` ×65 | 17.4B | **64%** |
| `token_embd` + `output` | 2.54B | 9.3% |
| `attn_qkv` ×48 (GDN in-projection) | 2.52B | 9.2% |
| `ssm_out` ×48 | 1.51B | 5.5% |
| `attn_gate` ×48 | 1.51B | 5.5% |
| Full attention ×17 (q/k/v/output) | 1.78B | 6.5% |
| `ssm_conv1d`, `ssm_a`, `ssm_dt`, norms | negligible | <0.1% |

The FFN is the only target that matters. Cutting the attention stack saves almost nothing while costing accuracy, so both recipes leave it at IQ4_XS.

Qwen3.8-27B is a hybrid: 64 layers in a repeating `3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)` pattern, so only 16 layers carry real attention. Block 64 is the MTP head.

## The two recipes

| | `iq1_m-conservative` | `iq1_s-aggressive` |
|---|---|---|
| FFN gate/up | IQ1_M (1.75 bpw) | IQ1_S (1.56 bpw) |
| FFN down | IQ2_XXS | IQ2_XXS |
| GDN bulk (`attn_qkv`, `ssm_out`, `attn_gate`) | IQ4_XS | IQ2_XXS |
| Full attention | IQ4_XS (`attn_v` Q5_K) | IQ4_XS (`attn_v` Q5_K) |
| Layer 0 | Q4_K | Q4_K |
| Estimated size | ~9 GB | ~7.5 GB |

The aggressive variant exists **to be measured, not assumed better.** Dropping the GDN bulk to IQ2 is the single riskiest choice in either file: QuantTrio excluded `linear_attn.in_proj_*` from their Qwen3.6-27B AWQ as numerically fragile, and Qwen's own GPTQ-Int4 release quantized everything with `modules_to_not_convert: []`, so the two reference points disagree. Layer 0 is held at Q4_K in both because llama.cpp emits a fused-Gated-DeltaNet device warning when block 0 is treated differently from the rest.

Confirm real sizes with `--dry-run` rather than trusting the estimates above.

## Usage

```bash
llama-quantize --imatrix imatrix.gguf --tensor-type-file recipes/iq1_m-conservative.txt \
  --token-embedding-type q4_K --output-tensor-type q6_K \
  Qwen3.8-27B-BF16.gguf Qwen3.8-27B-IQ1_M.gguf IQ1_M
```
