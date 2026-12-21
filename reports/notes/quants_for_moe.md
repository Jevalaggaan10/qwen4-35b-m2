# Quantization options for smaller/faster MoE experts on Apple unified memory (Qwen4-35B-A3B, base M2 16 GB)

Research date: 2026-12-14. Our baseline is the Unsloth UD-Q2_K_XL main file (16.16 GB) plus the IQ4_NL engram (11.52 GB), running llama.cpp Metal at 15.5 tok/s.

## 1. Unsloth Qwen4-35B-A3B GGUF quant list: sizes and published accuracy/KLD

### Takeaway
Unsloth published a full per-quant KLD and accuracy table for Qwen4-35B-A3B on its docs page. The model card on Hugging Face says only that benchmarks are "being finalized." Going down from UD-Q2_K_XL saves about 1.1 GB per step. UD-IQ2_M saves about 1.1 GB for +17% mean KLD. UD-IQ2_S saves about 2.2 GB for +41% KLD with roughly unchanged task accuracy. UD-IQ2_XXS saves about 4.3 GB but roughly doubles KLD. All of these are fresh quants from BF16, so they should be much better than requantizing our existing 2-3 bit file.

### Cited Findings
- Qwen4-35B-A3B was released on Dec 4, 2026. The Unsloth guide was last updated Dec 8, 2026, when official MTP was added. Mainline llama.cpp supports the model from PR #33626 onward. — [Unsloth Qwen4-35B-A3B docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)
- In this table, mean KLD is measured over 11 evaluation sets. Accuracy is the average over GSM8K, MATH-500, CRUXEval-O and MMLU-Pro, where BF16 scores 95.3%. Every quant from UD-IQ1_S to UD-Q4_K_XL uses the IQ4_NL engram, the same one we have. Download size includes the engram. — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)

| Quant | Download (GB, incl. IQ4_NL engram) | Main file without engram (inferred: download − 11.52) | Mean KLD | Top-1 agreement | Accuracy (vs BF16 95.3) |
|---|---|---|---|---|---|
| UD-IQ1_S | 21.3 | ~9.8 | 0.3008 | 80.10% | 89.6 (−5.8) |
| UD-IQ1_M | 22.3 | ~10.8 | 0.2458 | 81.99% | 93.4 (−1.9) |
| UD-IQ2_XXS | 23.4 | ~11.9 | 0.1935 | 84.00% | 93.6 (−1.8) |
| UD-IQ2_XS | 24.5 | ~13.0 | 0.1616 | 85.42% | 93.8 (−1.6) |
| UD-IQ2_S | 25.5 | ~14.0 | 0.1312 | 86.80% | 94.7 (−0.7) |
| UD-IQ2_M | 26.6 | ~15.1 | 0.1084 | 88.00% | 94.3 (−1.0) |
| **UD-Q2_K_XL (ours)** | 27.7 | ~16.2 (we measured 16.16) | **0.0928** | 88.98% | 94.8 (−0.6) |
| UD-IQ3_XXS | 28.7 | ~17.2 | 0.0760 | 89.96% | 94.8 (−0.5) |
| UD-IQ3_S | 29.8 | ~18.3 | 0.0664 | 90.66% | 94.7 (−0.7) |
| UD-Q3_K_XL | 30.9 | ~19.4 | 0.0569 | 91.39% | 94.0 (−1.3) |
| UD-IQ4_XS | 32.0 | ~20.5 | 0.0532 | 91.83% | 95.2 (−0.1) |
| UD-Q4_K_XL | 36.2 | ~24.7 | 0.0375 | 93.20% | 95.0 (−0.3) |
| Q8_0 / UD-Q8_K_XL | 60 / 62.3 (Q8_0 engram) | — | — / 0.0171 | — / 95.49% | — / 94.8 |

  Sources for the table: [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B) and [HF repo file list](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). BF16 is 113 GB.
- Tool calling (BFCL v3 AST): only UD-IQ1_S drops significantly, to 0.818 against 0.870 for Q8_K_XL. Most other quants are within ±1 point. On RULER-style long context, only IQ1_S is clearly lower (0.983 pooled). — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)
- Engram options: BF16 40.96 GB, Q8_0 21.76 GB, Q5_1 15.36 GB, IQ4_NL 11.52 GB. Measured with UD-Q4_K_XL, mean KLD is 0.0352 with Q8_0 and 0.0375 with IQ4_NL, so the engram costs about 6% KLD at IQ4_NL. — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)
- Unsloth's MoE cache (`--moe-cache-mib`) on a GPU roughly doubles decode speed: 16 GB cache gives 127 vs 70 t/s, and 8 GB gives 95 vs 53. This was measured on NVIDIA, not Apple. — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)
- Unsloth suggests UD-IQ3_XXS for 18 GB of total memory and UD-IQ2_XXS for 12 GB RAM+VRAM. — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)
- The HF model card has no KLD numbers ("being finalized"). Its metadata says "56B params" and it describes "Dynamic v3.1." — [HF unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- On the Qwen3.5-35B-A3B predecessor, Unsloth found that ffn_up_exps and ffn_gate_exps are "generally ok to quantize to 3bit." ffn_down_exps is "slightly more sensitive," and 2-bit ffn_* causes more degradation. Attention and ssm_out should stay high precision because quantizing them saves little space and raises KLD a lot. — [Unsloth Qwen3.5 GGUF benchmarks (updated 2026-03-05)](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)
- Unsloth's Qwen3.5 page also says imatrix lowers KLD in low-bit quants at "roughly 5-10% slower inference." — [same](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)

### Inferences
- Our own requant to Q2_K/IQ2_XXS cost +19-27% PPL for +1-7% speed. Unsloth's fresh UD-IQ2_M costs +17% mean KLD and UD-IQ2_S +41%, but task accuracy barely moves (−0.1 / −0.4 pts vs Q2_K_XL). KLD and PPL are different measures, so this is not a like-for-like comparison. Even so, a fresh IQ2_S or IQ2_M from BF16 is the obvious candidate if we want smaller experts. Measure PPL/KLD locally against our current file before adopting either.
- Disk: we already have the engram, so only the main file needs downloading if Unsloth ships the engram as a separate file. That would be about 14-15 GB for IQ2_S/IQ2_M and fits easily in 42 GB free. If the engram is bundled, the full 25.5-26.6 GB still fits. **Unverified:** whether the repo splits the engram into a separate file. Check the file listing before downloading.
- The size savings are modest. IQ2_M is only about 7% smaller than Q2_K_XL in total. Because the dense, attention and engram parts are fixed, the expert portion shrinks by a larger fraction, roughly 10-15% for IQ2_M. That is an estimate; I found no published per-tensor breakdown.
- UD-IQ3_XXS (+1 GB, KLD −18%) is the quality-upgrade direction. It would increase cache pressure.

### Gaps
- I found no published per-tensor type breakdown for each UD quant of Qwen4, for example which tensors are IQ2_S and which are IQ3_XXS in UD-IQ2_M. Read the GGUF headers with `gguf-dump` after downloading, or inspect them via the HF file viewer.
- I found no PPL numbers for the Qwen4 quants, only KLD and accuracy, so they cannot be compared directly with our PPL measurements.

## 2. Other quantizers' GGUFs for this model (bartowski, ubergarm, mradermacher)

### Takeaway
As of 2026-12-14, ten days after release, I found no bartowski, ubergarm or mradermacher GGUF of Qwen4-35B-A3B in search results. Only Unsloth's (and its MLX 4-bit) turned up. For the predecessor Qwen3.5-35B-A3B, Unsloth's low-bit quants clearly beat bartowski's at equal size.

### Cited Findings
- Searches for ubergarm, bartowski or mradermacher Qwen4-35B-A3B repos returned only Qwen3.5/Qwen3.6 repos, for example [mradermacher/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/mradermacher/Qwen3.6-35B-A3B-GGUF) and [ubergarm/Qwen3.5-397B-A17B-GGUF](https://huggingface.co/ubergarm/Qwen3.5-397B-A17B-GGUF). — searches 2026-12-14; absence is **not verified** by browsing HF profiles.
- Qwen3.5-35B-A3B comparison (size GB / PPL / mean KLD / 99.9% KLD) — [Unsloth Qwen3.5 GGUF benchmarks](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks):
  - Unsloth IQ2_XXS: 9.09 / 7.716 / 0.1846 / 4.22. Bartowski IQ2_XXS: 8.15 / 9.343 / 0.3457 / 6.06.
  - Unsloth Q2_K_XL: 12.04 / 7.044 / 0.097 / 2.91. Bartowski Q2_K_L: 11.98 / 7.550 / 0.1559 / 3.81.
  - Unsloth IQ3_XXS: 13.12 / 6.783 / 0.0501 / 1.53. Bartowski IQ3_XXS: 12.94 / 7.094 / 0.0851 / 2.16.
  - AesSedai IQ3_S: 12.65 / 6.915 / 0.0613 / 1.87, so it is smaller than Unsloth Q2_K_XL with lower KLD. AesSedai IQ4_XS: 16.4 / 0.0235.
  - Ubergarm Q4_0: 19.79 / 0.0142.
- A MindStudio blog post claims the ggml-org Qwen4 quant beat Unsloth on quality and responsiveness. Its methodology is unverified, and I did not fetch it. — [MindStudio](https://www.mindstudio.ai/blog/qwen4-35b-a3b-quant-comparison)

### Inferences
- The AesSedai Qwen3.5 result is notable: an IQ3_S at 12.65 GB had lower KLD (0.061) than Unsloth Q2_K_XL (12.04 GB, 0.097). If AesSedai or a similar uploader publishes Qwen4, an IQ3_S-class mix might give better quality per byte than UD-Q2_K_XL. Watch for one. (The AesSedai Qwen3.5 file is a different model, so this does not transfer directly.)
- We could also requantize ourselves from the Unsloth Q8_0 file (60 GB). That does not fit in 42 GB free. It is also not a clean source, because Q8_0 is still quantized, although Q8 to IQ2/IQ3 requant loss is usually small, unlike our 2-3 bit to 2 bit requant. The BF16 source (113 GB) is also out of reach. Only a streamed or sharded per-tensor requant from Q8_0 shards would work, and that would need custom tooling.

### Gaps
- Confirm directly on HF whether Qwen4 GGUFs from bartowski, mradermacher (i1), ubergarm (ik_llama.cpp) or ggml-org exist, and get their sizes and KLD.

## 3. Trellis/QTIP-style quants (ik_llama.cpp IQ*_KT), mainline status, EXL3

### Takeaway
Trellis quants (IQ1_KT to IQ4_KT) exist only in the ik_llama.cpp fork. I found no evidence that they reached mainline llama.cpp in 2026. Their Metal kernels were slower than other types, IQ4_KT was disabled on Metal, and ik_llama.cpp itself calls Metal a non-primary backend. EXL3 upstream is CUDA-only, with unofficial Apple ports. None of these is a practical path for our M2 setup now.

### Cited Findings
- Trellis quants IQ1_KT to IQ4_KT came from ik_llama.cpp: CUDA in PR 113, CPU PR 441, NEON PR 471, Metal PR 475, plus IQ1_KT in PR 616. — [ik_llama.cpp fork README mirror](https://github.com/RodriMora/ik_llama.cpp)
- Metal PR #475 was merged June 1, 2025. On an M2 Max with LLaMA-3.1-8B, IQ2_KT GEMV ran at 52 t/s and IQ3_KT at 40 t/s. The author says IQ3_KT is slower because "Flipping signs is a costly affair." IQ4_KT was "disabled for now as there is a bug." — [ik_llama.cpp PR #475](https://github.com/ikawrakow/ik_llama.cpp/pull/475)
- An ik_llama.cpp fork README says the only fully functional and performant backends are CPU and CUDA, and asks users not to file Metal issues. — [ik_llama.cpp fork README](https://github.com/RodriMora/ik_llama.cpp) (mirror; check upstream wording)
- ik_llama.cpp appears to be moving to Codeberg ("New home ... under construction"). — [codeberg.org/ikawrakow/illama](https://codeberg.org/ikawrakow/illama)
- I found no mainline llama.cpp PR adding QTIP or IQ*_KT types. — search 2026-12-14 (absence not fully verified)
- EXL3 upstream targets "modern consumer GPUs," and its README mentions no Metal backend. — [exllamav3 README](https://raw.githubusercontent.com/turboderp-org/exllamav3/master/README.md). There are unofficial Apple ports: "PonyExl3" (Reddit, via [prismix](https://prismix.dev/news/0fc21c690992)) and MLXL3 Desktop, a Rust/Metal engine for Qwen3.6-35B-A3B EXL3 that needs macOS 26.2+ and was validated only on M5. — [MLXL3 releases](https://github.com/0xZKnw/mlxl3/releases). Both are unverified.

### Inferences
- For comparison, ikawrakow measured IQ2_XS at about 54 t/s and Q4_0 at about 63 t/s on the same M2 Max class ([discussion #5617](https://github.com/ggml-org/llama.cpp/discussions/5617)). IQ2_KT at 52 t/s is therefore not faster per token, and on dense models it gave no speed win on Metal. Its benefit would be quality per bit (smaller cache-miss bytes), but that would require switching to the fork, which has no Qwen4 support confirmed and a non-primary Metal backend, and requantizing from a high-precision source we cannot store.

### Gaps
- I found no Metal benchmark of IQ*_KT on base M2, no MoE benchmark, and no evidence of Qwen4/engram support in ik_llama.cpp.

## 4. Metal decode speed by quant type (IQ vs K-quants per byte)

### Takeaway
On M-series GPUs before M4, token generation for sub-4-bit types stops scaling with bytes. IQ and K-quant dequant (codebook lookups, sign flips) becomes compute-bound, so a 2-bit dense model decodes at roughly the same speed as a 3-bit or 4-bit one. Q4_0 was the fastest at decode on Apple. M4 (Apple GPU family 9) reportedly closed the gap between IQ and K quants. A base M2 has only 10 GPU cores, so expert dequant compute may already be a large part of our per-token time for cache-hit experts. Fewer bytes help mainly on cache misses and SSD reads.

### Cited Findings
- On an M1 Max 32-core with Llama 7B, tg128 by type was: Q4_0 61.4 t/s (3.57 GiB), IQ4_XS 51.9, Q4_K_M 49.2, IQ3_XXS 46.4 (2.41 GiB), IQ3_S 47.7, Q3_K_M 44.2, Q2_K 51.6, Q2_K_S 62.5 (2.16 GiB), IQ2_M 38.4 (2.20 GiB), IQ2_S 47.3, IQ2_XS 48.4, IQ2_XXS 50.5 (1.73 GiB), IQ1_S 53.0 (1.42 GiB). Speed is nearly flat from 1.4 to 3.6 GiB, and IQ2_M is the slowest of all. — [beebopkim benchmarks, 2024-03-09](https://beebopkim.github.io/2024/03/09/Benchmarks-for-lots-of-quantization-types-in-llama-cpp)
- ikawrakow said "Apple Silicon is not very friendly to the `IQ` series of quants" because codebook lookups require many table loads, and that Q4_0 is the fastest TG type on Apple Silicon. Higher-bit types are bandwidth-limited and lower-bit types are compute-limited. On M4 Max, a commenter reported that "The IQ quants now has comparable speed with K quants." — [llama.cpp discussion #5617 (Feb–Nov 2024)](https://github.com/ggml-org/llama.cpp/discussions/5617)
- Unsloth says imatrix low-bit quants infer "roughly 5-10% slower." — [Unsloth Qwen3.5 benchmarks](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)
- Apple Silicon discussion #4167 is the standard llama.cpp M-series benchmark thread. It covers mostly F16/Q8_0/Q4_0 for Llama 7B, not IQ types. — [#4167 mirror](https://github.imc.re/ggerganov/llama.cpp/discussions/4167) (not fetched in detail)

### Inferences
- Data from 2024 M1 Max suggests that IQ2_M (the UD-IQ2_M expert type) may dequantize *slower* per token than IQ3_XXS or Q2_K on pre-M4 GPUs. Q2_K/Q2_K_S is the fastest low-bit type per byte. Our own requant result (+1-7% speed) fits a mostly compute- or latency-bound decode with bytes as a secondary factor. Metal kernels in llama.cpp have changed a lot since 2024, so re-run `llama-bench` per type on the M2 to confirm.
- Practical test: compare tg with all experts resident (a smaller test model, or short runs with a high cache hit rate) across Q2_K, IQ2_XXS, IQ2_S, IQ3_XXS and IQ4_XS expert types. This separates dequant cost from bytes.

### Gaps
- I found no 2025-2026 per-quant Metal TG table on base M2 or for MoE (mul_mat_id) kernels. #4167 may contain newer posts, but I did not verify that.

## 5. Mixed-precision per-expert schemes (hot experts high bits, cold low bits) and GGUF tooling

### Takeaway
Several 2025-2026 papers allocate bits per expert or per layer (MxMoE, MoPEQ, MiLo, EAQuant, NatScale, Q-Strata). An October 2026 study on Qwen3.6-35B-A3B in ik_llama.cpp found that routing-statistics-guided per-layer bit allocation does **not** beat uniform allocation. GGUF stores all experts of a layer in one stacked tensor with one type, so true per-expert precision is not supported without splitting tensors. Only per-layer and per-tensor overrides exist, through `llama-quantize --tensor-type`.

### Cited Findings
- MxMoE (ICML 2025, arXiv 2505.05799) allocates mixed precision using parameter sensitivity and expert activation frequency, with mixed-precision Group-GEMM kernels (GPU). It reports 2.4 lower Wikitext-2 PPL than GPTQ at 2.25 bits. — [arXiv 2505.05799](https://arxiv.org/abs/2505.05799v1), code at github.com/cat538/MxMoE
- MoPEQ (arXiv 2509.02512, Sep 2025) assigns 2/3/4 bits per expert using Hessian-trace sensitivity and activation frequency, for VLM MoEs (DeepSeek-VL2, MolmoE). — [arXiv 2509.02512](https://arxiv.org/abs/2509.02512v1)
- MiLo (arXiv 2504.02658, Apr 2025, MLSys 2025) uses INT3 MoE weights plus adaptive-rank low-rank compensators. It is calibration-free and reports up to 3x speedup with INT3 GPU kernels. — [arXiv 2504.02658](https://arxiv.org/abs/2504.02658v1)
- EAQuant (arXiv 2506.13329, v3 Feb 2026) uses expert-aware smoothing and router-logit alignment for W4A4 and W3A4 (weight + activation). It reports +1.15-2.28% average scores. — [arXiv 2506.13329](https://arxiv.org/html/2506.13329v2)
- NatScale (arXiv 2610.20353) argues that expert rankings alone are insufficient for allocation. — [arXiv 2610.20353](https://arxiv.org/pdf/2610.20353). Q-Strata (arXiv 2608.30564) proposes hierarchical bit allocation for MoE. — [arXiv 2608.30564](https://arxiv.org/pdf/2608.30564). I read titles only.
- Liu, "Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for Quantization Sensitivity in MoE FFN Tensors" (arXiv 2610.20826, Oct 14 2026): on Qwen3.6-35B-A3B with ik_llama.cpp, routing-guided per-layer allocation of routed-expert tensors under a fixed bpw budget was neutral at ~4.0 bpw. At ~2.7 bpw it was within 1 SE of *random* reallocation, and at an aggressive budget it lost decisively (z > 4 SE). This was attributed to KLD tail injection from forced downgrades. — [arXiv 2610.20826](https://arxiv.org/abs/2610.20826)
- `llama-quantize` supports repeatable `--tensor-type <pattern>=<type>` regex overrides per tensor name. Expert tensors are grouped by category (ffn_down/gate/up), not by individual expert. — [llama-quant.cpp mirror](https://huggingface.co/datasets/echodict/llama.cpp/blob/main/src/llama-quant.cpp)
- I found no papers named "MoQE" in this search.

### Inferences
- Per-expert precision in GGUF would require splitting `ffn_*_exps` into hot and cold tensors, or a custom format plus a custom mul_mat_id path. Our streaming cache already operates per expert, so a custom side-format is feasible in our own runtime, but it is not available off the shelf. The 2610.20826 result is a warning: frequency-based allocation at ~2.7 bpw gave no measurable gain on a closely related model. Any hot/cold scheme should be validated with KLD, not assumed.
- A cheaper variant to test is per-layer overrides. For example, keep ffn_down_exps higher than gate/up, as Unsloth already does, or use lower bits only in layers that stream from SSD. These can be built with `--tensor-type`, but they need a high-precision source (Q8_0, 60 GB), which does not fit.

### Gaps
- I found no GGUF tooling that supports per-expert types, and no Metal kernels for MxMoE/MiLo-style formats.

## 6. Evidence that smaller expert quants raise decode tok/s on Apple Silicon with SSD streaming

### Takeaway
Yes, when SSD expert I/O dominates. The Anemll flash-moe fork (Qwen3.5-397B, M5 Max) shows decode rising from 9.5 tok/s (4-bit, 209 GB) to 12.9 (Q3 GGUF, 163 GB) to 14.5 (2-bit, 120 GB), roughly in line with expert I/O per token. 2-bit cost a lot of PPL (3.64 to 5.71). Expert compute was only 1-2% of token time in that runtime. Speed gains scale only with the share of time spent on expert I/O. In our setup most experts hit the 4 GiB cache, so gains will be smaller.

### Cited Findings
- Anemll flash-moe, M5 Max 128 GB, Qwen3.5-397B-A17B. Expert format / size / decode / expert I/O per token / WikiText-2 PPL: 4-bit MLX 209 GB / 9.5 tok/s / 45 ms / 3.64. Q3 GGUF + cache-io-split 163 GB / 12.9 / 27 ms / 3.81. 2-bit MLX 120 GB / 14.5 / 21 ms / 5.71. Expert I/O is 47% of token time at 4-bit and 35% at Q3. Expert compute is 1-2%. Dense attention and projections are about 54%, and Q8_0 dense weights roughly double that cost. MTP only broke even, because expert I/O scales per token. No dates given; work in progress. — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- Original flash-moe: 4.36-4.4 tok/s on a 48 GB M3 Max with 4-bit experts (209 GB). Prefetch can backfire because SSD and GPU share the memory bus. — [tayoun/flash-moe](https://github.com/tayoun/flash-moe); [insiderllm](https://insiderllm.com/guides/flash-moe-run-397b-model-laptop/) (secondary)
- Qwen3.6-35B-A3B on a 16 GB M5 MacBook Air with SSD-streamed experts, a 4-bit checkpoint and next-layer expert prediction ran at 15.0 tok/s (11.8 with other apps open), 72.6% faster than direct SSD streaming, using about 1.7 GB of MLX memory. No bit-width sweep was given. Posted Oct 1, 2026. — [HF forum post](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775)
- Unsloth's MoE cache roughly doubled decode on NVIDIA (16 GB cache: 127 vs 70 t/s). This shows that cache hit rate matters more than raw bytes when experts fit. — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/Qwen4-35B-A3B)

### Inferences
- Rough model for our setup: token time ≈ dense/attention + cached-expert dequant + (miss bytes / SSD bandwidth). Shrinking experts by about 10-15% (IQ2_M) reduces SSD bytes by that fraction and also raises the cache hit rate, because more experts fit in 4 GiB. If misses are, say, 30% of token time, the expected gain is about 5-10%. That matches our measured +1-7% from requant. Larger gains need a bigger cut in bytes (IQ2_XXS, about −27% main-file size), which doubles KLD. A 20B-value engram read from SSD per token also competes for I/O.
- Our 15.5 tok/s on a base M2 already matches the M5 Air streaming report (15.0 tok/s, 4-bit). The bigger remaining levers are probably MTP (+15-30% per Unsloth, but flash-moe saw break-even under SSD-bound decode), the cache policy and prediction, and dense-path cost. Quant shrinkage alone looks secondary.

### Gaps
- I found no published Apple Silicon sweep of expert bit-width versus tok/s for a 35B-A3B-class model with a partial GPU cache. The only sweep found is for 397B on M5 Max. Measure locally with UD-IQ2_M, UD-IQ2_S and UD-IQ2_XXS main files: each is about 12-15 GB and fits on disk one at a time alongside the current file.
