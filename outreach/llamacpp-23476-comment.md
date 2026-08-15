Data point that this is still live: it breaks **Qwen3.8-27B** (released 2026-08-13), using bartowski's published imatrix for that model. `master` at b10437 still has no MTP handling in `tools/imatrix/imatrix.cpp`, and #23258 closed unmerged, so there is currently no path to a low-bit i-quant of this model without a workaround.

Qwen3.8-27B is 64 trunk layers plus one MTP block, so the offending tensors are `blk.64.*`:

```
llama-quantize --imatrix Qwen3.8-27B-imatrix.gguf Qwen3.8-27B-BF16.gguf out.gguf IQ1_S

[ 852/ 866] blk.64.attn_k.weight - [ 5120, 1024, 1, 1], type = bf16,
====== llama_model_quantize_impl: did not find weights for blk.64.attn_k.weight
Missing importance matrix for tensor blk.64.attn_k.weight in a very low-bit quantization
The result will be garbage, so bailing out
```

What makes this expensive to diagnose is the shape of the failure rather than the failure itself:

- It bails at tensor **852 of 866**, after ~7 minutes of real work on a 27B.
- Every preceding tensor has already been written, so the output file is **exactly the expected size** (6.7 GiB here, matching `--dry-run`).
- The GGUF header is written last, so the aborted file begins with zeros. Loading it later reports only `invalid magic characters: '????', expected 'GGUF'`, which points nowhere near the cause.
- Any wrapper script that pipes stderr through a filter for the completion line discards the only message that explains it.

Workaround, for anyone hitting this before either PR lands — pin the MTP block to a type that does not require imatrix data, as the first line of a `--tensor-type-file` (first match wins):

```
blk\.64\.[a-z_.]*weight$=q4_K
```

Cost on Qwen3.8-27B is ~145 MiB (7036 vs 6891 MiB for stock IQ1_S). Worth keeping the block rather than dropping it, since `--spec-type draft-mtp` measured +35–52% tok/s on this model on a 16 GB card versus no speculation, and that needs the head intact.

`--dry-run` reproduces the failure in seconds instead of minutes, which makes it a cheap pre-flight check for any new recipe.

*Disclosure: measurements and this write-up were produced with AI assistance (Claude). All numbers are from runs on rented hardware (RTX PRO 5000 / RTX 4080 SUPER), not estimates.*
