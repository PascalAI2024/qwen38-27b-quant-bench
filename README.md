# Sub-2-bit Qwen3.8-27B, and what actually makes it usable on a 16 GB card

Qwen3.8-27B is a 27.32B dense vision-language model with a hybrid Gated DeltaNet / attention architecture. The published GGUF ladders stop at IQ2_XXS (~9.0 GB). This repo pushes below that, and — more usefully — measures **which knobs actually matter** when the constraint is 16 GB of VRAM rather than raw model quality.

![Median decode throughput by speculative decoding config](docs/img/spec-decode.png)

Median decode throughput per `--spec-type`, n=7 distinct prompts per cell (n=6 for ngram-mod on rewrite prompts), server restarted between configs, measured through `llama-server` on a headless rented RTX 4080 SUPER. Bars are medians, whiskers p25 to p75. Raw rows: [`results/spec-bench.csv`](results/spec-bench.csv).

Two separate findings live here:

1. **Quantization**: does protecting the Gated DeltaNet path buy measurable quality at a fixed size?
2. **Speculative decoding**: on a VRAM-constrained card, n-gram methods beat draft-model methods — including the model's own MTP head — because the draft context evicts layers.

> **AI assistance disclosure.** This work was carried out with Claude (Anthropic) as a collaborator: tooling, scripts, measurement harnesses, and analysis. All numbers reported here are from runs on the hardware described below, not estimates. Where a number was later found to be unsound, it is marked as such rather than quietly removed.

## Hardware

| | Local | Rented (Vast) |
|---|---|---|
| GPU | RTX 4080 SUPER, 16,376 MiB, sm_89 | RTX 6000 Ada, 49,140 MiB |
| CPU | Ryzen 7 7700X, 8C/16T | 48 vCPU |
| RAM | 63 GB | 117 GB |

llama.cpp `b10437`, built with `GGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`.

The split matters: **quantization is CPU-bound** (`llama-quantize` never touches the GPU) and the Q8_0 KL reference is 29 GB, which does not fit 16 GB. Those went to the rented box. **The speculative-decoding benchmark deliberately did not** — the entire finding is about what happens when VRAM is scarce, so running it on a 48 GB card would measure a different machine and invert the result.

## The model

64 layers in a repeating `3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)` pattern, plus one MTP block (65 total). Hidden 5120, FFN intermediate 17,408, vocab 248,320.

Only **16 of 64 layers carry KV cache**, which makes context unusually cheap: **64 KB/token**, against ~256 KB/token for a conventional dense 27B. This is the single most useful number for anyone sizing this model.

Weight distribution, measured across the 866 tensors:

| Group | Params | Share |
|---|---|---|
| `ffn_gate` + `ffn_up` + `ffn_down` ×65 | 17.4B | **64%** |
| `token_embd` + `output` | 2.54B | 9.3% |
| `attn_qkv` ×48 (GDN in-projection) | 2.52B | 9.2% |
| `ssm_out` ×48 | 1.51B | 5.5% |
| `attn_gate` ×48 | 1.51B | 5.5% |
| Full attention ×17 | 1.78B | 6.5% |

The FFN is the only meaningful target. Cutting the attention stack saves almost nothing and costs accuracy.

## Three llama.cpp behaviours that will bite you

Found by reading `src/llama-quant.cpp` and `tools/quantize/quantize.cpp`, not by assumption:

1. **`--tensor-type` matches with `std::regex_search`** — substring, not full match. A bare `attn_q` also captures `attn_qkv`, which on this architecture is the Gated DeltaNet input projection, not a query projection. Anchor everything.
2. **First match wins.** The loop `break`s, so pattern order is significant.
3. **A match sets `manual = true` and bypasses the standard quant mixture** for that tensor — llama.cpp's own per-tensor heuristics are skipped entirely.

Plus: `parse_tensor_type_file` is `while (file >> arg)` over whitespace-separated tokens and aborts on any token lacking `=`. **Recipe files cannot contain comments.**

## The blk.64 trap: published imatrix files don't cover the MTP head

If you try to quantize Qwen3.8-27B to IQ1 or IQ2 using bartowski's published imatrix, it will fail — and it will fail in a way that looks like success.

```
====== llama_model_quantize_impl: did not find weights for blk.64.attn_k.weight
Missing importance matrix for tensor blk.64.attn_k.weight in a very low-bit quantization
The result will be garbage, so bailing out
```

`blk.64` is the **MTP (multi-token prediction) head**. It is not exercised during a normal forward pass, so `llama-imatrix` never observes those tensors and no published imatrix contains them. Regenerating the imatrix does not help. At very low bit widths llama.cpp refuses to quantize any tensor lacking imatrix data rather than emit garbage.

Why it looks like success:

- It bails at tensor **852 of 866**, after ~7 minutes of real work.
- Every preceding tensor has already been written, so the output file is **the expected size**.
- llama.cpp writes the GGUF header **last**, so the aborted file begins with zeros and has no magic.
- If you pipe stderr through a `grep` for the completion line (as our first script did), the error is discarded and you see only silence.

The symptom is therefore a plausibly-sized `.gguf` that no loader will open, reporting `invalid magic characters: '????', expected 'GGUF'`.

**Fix** — pin the block to a type that does not require imatrix data, as the first line of the recipe (first match wins):

```
blk\.64\.[a-z_.]*weight$=q4_K
```

Cost: **145 MiB** (7,036 vs 6,891 MiB for stock IQ1_S). Worth paying rather than dropping the block, because `draft-mtp` speculative decoding is worth +35–52% (see Result 1) and needs that head intact.

Two general lessons: **never filter a quantizer's stderr** — you will discard the one line that matters; and **check the GGUF magic**, not the file size, to decide whether a quantize succeeded.

## Method

- **Perplexity** on wikitext-2 test, fetched from the same URL llama.cpp's own `scripts/get-wikitext-2.sh` uses, so numbers are comparable to other published quant evaluations.
- **KL-divergence** against a Q8_0 reference, with top-1 agreement. This is the metric that matters at 1-bit: perplexity can stay flat while the output distribution drifts badly. Q8_0 rather than BF16 because BF16 is 52 GiB and would page even on the rented box's 117 GB.
- Reused bartowski's published imatrix rather than regenerating one, since it targets this exact model.

See [`recipes/README.md`](recipes/README.md) for the quantization recipes and [`scripts/`](scripts/) for the harnesses.

Both README charts are drawn from the measured CSVs, not from typed-in numbers:

```bash
python scripts/plot-results.py   # needs matplotlib; reads results/*.csv
```

It also prints the median deltas it plots, which is how the +35% / +52% figures in Result 1 are checked.

## Limitations

Read these before citing any number here.

- **One corpus.** wikitext-2 test only, 100 chunks at `-c 512`. Perplexity on wikitext is a weak proxy for instruction-following, coding, or vision performance, and this is a vision-language model evaluated purely on text. A quant that looks fine here could still be degraded on the things you actually use it for.
- **KL-divergence is against Q8_0, not BF16.** Q8_0 is near-lossless but not lossless, so all KLD figures are slightly optimistic in absolute terms. Relative ordering is unaffected since every candidate is measured against the same reference. BF16 was impractical: 52 GiB against 117 GB of system RAM.
- **Speculative decoding was measured through `llama-server`, not `llama-bench`** — `llama-bench` has no `--spec-type` support. Server numbers include chat templating, sampling and HTTP, so they are lower than `llama-bench` figures for the same model (31.9 vs 41.95 t/s here). Do not mix the two.
- **n=7 per cell** on the speculative benchmark, single seed, one prompt family each for prose and code-rewriting. Enough to separate a 35% effect; not enough to resolve a 5% one.
- **Single hardware sample per claim.** One rented RTX 4080 SUPER, one RTX PRO 5000 Blackwell. No repeat across hosts.
- **imatrix is bartowski's**, reused rather than regenerated, so it is common to every candidate including his own IQ2_XXS. That is fair for ranking but means all results inherit whatever calibration set he used.
- **The GDN recipes are mine and lightly tuned.** They lost to the stock IQ2 mixture; a better-designed protection scheme might not. The negative result bounds my recipes, not the idea.

## Corrections log

Kept deliberately, because the discarded measurements are instructive:

- **An earlier ngram-mod figure of +51% was contaminated.** ngram-mod keeps "a hash pool shared across all server slots"; re-sending an identical prompt lets later runs draft from n-grams earlier runs deposited. Measured 66.7 t/s on run 2 of a repeated prompt against 37.7 on run 1. [`scripts/bench-spec.ps1`](scripts/bench-spec.ps1) uses distinct prompts per sample and restarts the server per config.
- **A "conservative" IQ1_M recipe was abandoned before shipping.** At 9,374 MiB it came out *larger* than the existing IQ2_XXS (8,955 MiB), which would almost certainly beat it. `--dry-run` caught this before any compute was spent.
- **llama.cpp's stock IQ1_M (7,358 MiB) is smaller than a hand-tuned "aggressive" recipe (7,640 MiB).** The defaults are already more aggressive than they look; hand-tuning costs size, and has to earn it back in quality.
- **`llama-bench` and `llama-server` are not comparable.** 41.95 vs 31.9 t/s on the identical model — the former excludes chat templating, sampling, and HTTP. Do not mix them in one table.

## Result 1: MTP wins — but only on a dedicated card

`llama-server -ngl 65 -c 4096`, n=7 distinct prompts per cell (6 for ngram-mod on rewrite prompts), server restarted per config, median reported. Run on a **headless rented RTX 4080 SUPER**.

| `--spec-type` | prose t/s | rewrite t/s | VRAM |
|---|---|---|---|
| none | 30.73 | 30.85 | 13,256 MiB |
| ngram-mod | 30.86 | 30.87 | 13,348 MiB |
| ngram-simple | 29.84 | 32.42 | 13,286 MiB |
| ngram-map-k | 30.76 | 31.17 | 13,286 MiB |
| **draft-mtp** | **41.42** (+35%) | **46.87** (+52%) | 15,332 MiB |

Two things fall out:

**The n-gram family is not worth using here.** Within noise of baseline on prose; marginal on rewrites. This contradicts the intuition that a zero-VRAM speculation method should win on a constrained card.

**Desktop VRAM overhead inverts the result.** On the *same GPU model* in a desktop, `draft-mtp` measured **19.1 t/s against a 31.9 baseline — a 40% loss.** The desktop (browser, overlays, wallpaper engine) permanently holds ~1,900–2,000 MiB. MTP needs ~15.3 GiB of a 16,376 MiB card; with only ~14.4 GiB free, llama.cpp's fitter evicts layer 0 to CPU and emits:

```
resolve_fused_ops: layer 0 is assigned to device CPU but fused Gated Delta Net
(chunked) is assigned to device CUDA0 (usually due to missing support)
```

One CPU layer on the Gated DeltaNet path destroys throughput.

> **Benchmark VRAM-sensitive configurations on a headless GPU.** When a config sits within ~1 GB of the ceiling, a desktop's 2 GB is not a rounding error — it flips the sign of the conclusion. Renting a matching card costs ~$0.25/hr, which is cheaper than publishing the wrong answer.

Related, same mechanism: forcing `-ngl 99` on a model that does not fit is *worse* than partial offload. Q5_K_M (18.5 GiB) gives 7.81 t/s at `-ngl 48` but **4.94 t/s at `-ngl 99`**, because the driver silently spills to shared system RAM over PCIe.

The other draft-model methods (`draft-eagle3`, `draft-dflash`, `draft-dspark`) each require a draft checkpoint trained for the specific target. As of 2026-08-15 none exists for Qwen3.8-27B; the nearest are `satgeze/Qwen3.6-27B-DSpark` and `z-lab/Qwen3.{5,6}-27B-DFlash`.

Raw data: [`results/spec-bench.csv`](results/spec-bench.csv). Harness: [`scripts/vast-specbench.sh`](scripts/vast-specbench.sh).

## Result 2: sub-2-bit is not worth it for this model, and hand-tuning loses to the stock mixture where it counts

**Headline: use bartowski's existing IQ2_XXS.** Nothing we built beats it, and the sub-2-bit tier is a substantial quality loss for a size saving that buys nothing useful on a 16 GB card.

Perplexity on wikitext-2 test, 100 chunks at `-c 512`, against a locally-built **Q8_0 reference at PPL 6.7500 ± 0.103**.

| Candidate | Size | PPL | mean KLD | top-1 agree |
|---|---|---|---|---|
| **REF-IQ2_XXS** (bartowski, published) | 8.75 GiB | **8.5352** | **0.301** | **76.53%** |
| gdnC-IQ2 (ours, size-matched) | 8.80 GiB | 9.1220 | 0.383 | 73.25% |
| gdn-IQ1_M | 9.25 GiB | 9.0438 | 0.374 | 73.54% |
| gdn-IQ1_S | 7.58 GiB | 10.3259 | 0.527 | 68.64% |
| stock-IQ1_M | 7.33 GiB | 12.0328 | 0.659 | 65.51% |
| stock-IQ1_S | 6.88 GiB | 14.9721 | 0.896 | 60.49% |

![Wikitext-2 perplexity against file size](docs/img/quant-quality.png)

Every candidate in [`results/quality.csv`](results/quality.csv), all seven including both published reference files. Marker area shows mean KL divergence, which moves even when perplexity barely does. Lower left is better.

### The decisive test

`gdnC-IQ2` was built to match the published IQ2_XXS in size (9,006 vs 8,957 MiB (8.795 vs 8.747 GiB in results/quality.csv) — 0.5% apart) so the comparison isolates **bit allocation** rather than bit count. It lost: 7% worse perplexity, **27% worse KL divergence**, 3.3 points worse top-1.

### Why the IQ1 results pointed the wrong way

Our GDN-protected recipes beat llama.cpp's stock mixture at *every* IQ1 tier by 14–20% — consistent across five metrics — and then lost at IQ2. The resolution is the most useful thing in this table:

**The FFN is 64% of the weight.** Protecting the Gated DeltaNet path costs bits, and those bits come out of the FFN. Degrading a 64% slice to protect a 9% slice is a losing trade *whenever the baseline mixture is already sane*. IQ1 is a rarely-used, under-tuned tier where llama.cpp's defaults are weak enough that the trade pays. IQ2_XXS is well-trodden and its heuristics are better than hand-tuning.

So the correct, narrow claim is: **GDN protection helps only where the baseline allocation is bad.** The earlier draft of this section generalized from the IQ1 regime and was wrong.

### Caveats

`gdn-IQ1_M` (9.25 GiB) is **strictly dominated** — larger than IQ2_XXS *and* worse on every metric. `--dry-run` predicted the size before any compute was spent.

At 1.53× baseline perplexity, `gdn-IQ1_S` disagrees with Q8_0's top token **31% of the time**. Mean KLD near 0.5 is roughly an order of magnitude worse than a good 4-bit quant (typically under 0.05).

The size saving buys nothing in practice: IQ2_XXS at 8,957 MiB leaves ~7.4 GB free on a 16 GB card, which already accommodates the ~2.1 GB MTP draft context from Result 1.

<details>
<summary>Superseded framing (kept deliberately)</summary>

## Result 2 (earlier draft): protecting the Gated DeltaNet path is worth real quality

Perplexity on wikitext-2 test, 100 chunks at `-c 512`. Reference is a locally-built **Q8_0 at PPL 6.7500 ± 0.103**. `top-1 agree` is the share of tokens where the quant's argmax matches Q8_0's.

| Candidate | Size | PPL | vs Q8_0 | top-1 agree |
|---|---|---|---|---|
| gdn-IQ1_M | 9.25 GiB | 9.0438 | 1.34× | 73.54% |
| **gdn-IQ1_S** | **7.58 GiB** | **10.3259** | 1.53× | 68.64% |
| stock-IQ1_M | 7.33 GiB | 12.0328 | 1.78× | 65.51% |
| stock-IQ1_S | 6.88 GiB | 14.9721 | 2.22× | 60.49% |

The matched-size comparison is **`gdn-IQ1_S` (7.58 GiB) against `stock-IQ1_M` (7.33 GiB)** — 3.4% apart in bytes:

- **14% lower perplexity** (10.33 vs 12.03)
- **+3.1 points top-1 agreement**

A 3.4% size difference cannot account for a 14% perplexity gap, and the effect holds in the same direction at the IQ1_M tier. Holding `attn_qkv` (the GDN input projection), `ssm_out`, `attn_gate` and block 0 at higher precision buys more than spending those same bits uniformly.

This is consistent with what QuantTrio found empirically for AWQ on Qwen3.6-27B: they excluded `linear_attn.in_proj_*` as numerically fragile. llama.cpp's stock mixture was tuned on conventional transformers and has no rule for Gated DeltaNet tensors, so it under-protects them.

### Caveats, stated plainly

**These are heavily degraded models.** At 1.53× baseline perplexity, `gdn-IQ1_S` picks a different top token than Q8_0 **31% of the time**. Fitting a 27B into 7.6 GB has a real cost; this is not free.

**`gdn-IQ1_M` (9.25 GiB) is not worth shipping.** It is *larger* than bartowski's existing IQ2_XXS (8.74 GiB), which will almost certainly beat it. It exists in this table only as the isolated "does GDN protection help" datapoint at the IQ1_M tier. `--dry-run` predicted this before any compute was spent.

**Nothing here should be interpreted without the IQ2_XXS reference**, measured on the identical corpus and baseline — see below. A smaller-but-worse quant is only interesting if it beats what already exists at its own size point.

</details>

*The section above is retained because the reasoning error is instructive: five metrics agreeing across two tiers felt like strong evidence, but all of it came from a regime where the baseline was weak. Consistency within a regime says nothing about generalizing out of it.*
