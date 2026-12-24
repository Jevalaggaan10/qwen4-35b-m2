# Levers: what to try, in which regime, and what already failed

Contents: [order](#order-to-try-things) · [measured results](#measured-results) · [dead ends](#dead-ends) · [llama.cpp or MLX](#llamacpp-or-mlx) · [drafting](#drafting-mtp-and-n-gram) · [kernel work](#kernel-work) · [Neural Engine](#neural-engine)

Numbers marked **[M2]** were measured by this skill's authors on one base M2, 16 GB. Unless a row says otherwise: Qwen4-35B-A3B in regime C, llama.cpp 758aae5 (2026-12-10). They say what is worth testing. They do not predict your gain on another chip, model or regime.

## Order to try things

Cheap and lossless first. Stop as soon as the user's target is met.

| # | Regime A (resident) | Regime C (streaming) |
|---|---|---|
| 1 | newest llama.cpp, `-ngl 999 -fa on` | newest llama.cpp, `--moe-cache-fit -fa on` |
| 2 | highest-quality quant that fits, vs one step down | is there a quant that fits? (regime B) |
| 3 | built-in MTP at 1, 2, 3 draft tokens | direct I/O confirmed on in the log |
| 4 | llama.cpp vs MLX | cache size vs `--n-cpu-moe` sweep |
| 5 | `-ub` 1024 / 2048 if prompts are long | `-ub 1024`; then MTP with a smaller cache |
| 6 | n-gram drafting if the work is edits or repetitive output | lighter dense layers and head |
| 7 | `kernel_tune.py`, then profile | `kernel_tune.py`, then profile |

## Measured results

| Change | Decode | Other | Quality | |
|---|---|---|---|---|
| `-fa on` (auto had resolved to off) | +11%, +34% at 16K context | | identical | [M2] |
| Expert cache + direct I/O | x2.4-3.4 | prefill x4-5, cold first token 13 → 3 s | identical | [M2] |
| Fewer pinned experts, bigger cache | +7-22% | 16K decode 5 → 15 tok/s | identical | [M2] |
| `-ub 1024` | ±0 | 16K prefill +33% | identical | [M2] |
| MTP, 3 draft tokens | chat +7%, 16K +15%, tool calls and edits about +70% | prefill -7%, needs ~500 MiB | lossless by design | [M2] |
| MTP, 2 draft tokens, **resident** 9B dense Q4_K_M | chat **-8%**, 6K prompt +5%, tool calls and edits +31% | prefill -7% | lossless by design | [M2], some swap |
| MTP, 6 draft tokens | edits +20% more, chat -20% | | lossless by design | [M2] |
| Output head Q6_K → Q4_K | +2-3% | | perplexity +0.6% | [M2] |
| Dense layers Q8_0 → Q6_K, on top of the Q4_K head | +0-4% | | perplexity +0.2% for both together | [M2] |
| Fixed launch shape for short `q8_0` rows | +2-11% | that kernel 2.25x | identical | [M2] |
| Kernel shapes tuned to the chip, Q4_K_M-like 1B, 3-4 rows at once (as in drafting) | +4-6% | plain decode unchanged | same to 1e-6 | [M2], random weights |
| Kernel shapes tuned to the chip, Q5_K_M-like 1B | +9% | 2-4 rows at once +8% | same to 1e-6 | [M2], random weights |
| Bias routing toward cached experts (λ = 0.1) | +6.6% on cold prompts | | perplexity +0.85%, **lossy** | [M2] |

## Dead ends

Retry only with a reason the old result does not apply (different regime, chip or engine version).

| Idea | Result |
|---|---|
| KV cache at `q8_0` for speed | no gain [M2]; much slower in one M4 report. It saves memory, which is a different reason |
| 8 threads instead of the P-core count | slower [M2] |
| Fewer experts per token | perplexity +3.6% at best for ~5% speed [M2] |
| Requantizing 2-3 bit experts lower | perplexity +19-27% for +1-7% [M2] |
| Output head at Q3_K | slower than Q4_K: unpacking becomes the limit [M2] |
| Strong bias to cached experts (λ ≥ 0.2) | perplexity +4% and up; at λ = 1 the model breaks [M2] |
| Spin-waiting on the GPU | looked like +6-8%, vanished in reverse order [M2]; -23% in flash-moe |
| Encoding the next GPU step early | no gain [M2]; a shared-event variant was -8% elsewhere |
| Predicting and prefetching the next layer's experts | -18% or worse in two Apple projects |
| Reading a shared expert once for all draft tokens | our kernel was 28-117% slower [M2] |
| Unpacking K-quants with half-float bit tricks | 0.89-0.98x of the stock kernels [M2]; reported faster on M1 Pro |
| Kernels tuned for an M1 Max, used on an M2 | 0.77-1.02x of stock [M2] |
| Compressing experts on disk (LZ4) | -13% in flash-moe |
| Expert pruning | needs full-precision weights; one report of passing logit checks but failing real coding |

Two results flipped when conditions changed. MTP lost 25-35% before the expert cache existed and won afterwards. **Record the conditions with every rejection, and re-test rejected ideas after the bottleneck moves.**

## llama.cpp or MLX

Test both when the model is resident and both support it. Do not assume. On an M1 Max with Qwen4-35B-A3B, llama.cpp was ahead (Q4_K_M 50 tok/s, MLX 4-bit 39-43); other models and newer chips are reported the other way. MLX has no stock SSD expert streaming, so regime C means llama.cpp or a specialised engine. `ab.py` can drive `mlx_lm.server`; compare quality too, since "4-bit" is a different format in each.

## Drafting: MTP and n-gram

- Look for `nextn_predict_layers` in the planner output (`mtp_layers`). Flags: `--spec-type draft-mtp --spec-draft-n-max N`.
- Start at 1-2 when resident, 3 when streaming, and sweep. It is not a free win: two draft tokens made a resident 9B slower at chat on a base M2, at 54% acceptance. Predictable output (tool calls, edits) wants more, chat wants fewer.
- The quant decides what a drafted token costs. On our M2, checking 3 tokens at once takes 1.05x the time of one with `Q8_0`, 1.3x with `Q4_0`, but about 2x with `Q4_K` ([kernels.md](kernels.md)). If drafting loses, try the same model in another quant type before giving up. `ktune --draft 2,3,4` prints the cost on your Mac.
- On small-memory Macs a large `-ub` can push the drafting graph into swap: one M4 Pro 24 GB report went from an erratic 5-18 tok/s to 22-23 with `-ub 256` (llama.cpp issue #23752).
- Measure chat **and** predictable work separately. One averaged number hides a loss.
- MTP needs GPU memory. In regime B it can cost you the fit: a base M4 at the limit got 0.96x.
- `--spec-type ngram-mod` copies from the context: +34% on a file rewrite, nothing on new text [M2]. Adding it on top of MTP gained nothing.
- Drafting raises speed past the batch-1 ceiling, so compare against the ceiling without it.

## Kernel work

Two different jobs, both in [kernels.md](kernels.md):

- **Shapes**: `scripts/kernel_tune.py` finds better settings for the stock kernels on this chip in minutes. Lossless, works for any GGUF, needs `patches/E029-per-mac-kernel-tuning.patch` to apply. Do this once the model and drafting are settled.
- **New kernels**: only after a profile shows one kernel type at 3% or more of the token **and** well under the measured GPU bandwidth. `patches/P00-metal-op-profiler.patch` adds `GGML_METAL_PROFILE_OPS=1`: GPU time per op, weight type and shape. It runs one op per command buffer, so small ops look bigger than they are. Compute `rows x cols x bits / 8 / time`; near the probe's `gpu_read_gbs` means done.

Both patches applied cleanly, also together, to llama.cpp 30b3543 (2026-12-21). Use `git apply --check` first. Keep every change behind an environment variable so one binary can run both arms.

## Neural Engine

Not a decode path: fp16/int8 only, ~0.2 ms per call, about 2 GB per program. On an M2 it ran one large prefill matrix op 3.4-4x faster than the GPU, but that caps out near +15% prefill and needs a new llama.cpp backend [M2]. Worth it for small fixed-shape encoders (speech, vision, embeddings) through Core ML, not for large LLMs.
