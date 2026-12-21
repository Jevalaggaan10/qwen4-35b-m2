# Speculative decoding for sparse MoE on memory/IO-bound consumer hardware (Apple Silicon), 2025-2026

Context: Qwen4-35B-A3B (256 routed experts, top-8 + 1 shared, built-in MTP), ~16 GB 2-3-bit GGUF, base M2 16 GB, llama.cpp Metal, 26 layers' experts streamed through a 4 GiB GPU expert cache from SSD. Baseline 15.5 tok/s. Measured `--spec-type draft-mtp --spec-draft-n-max 1`: 68% acceptance, 25-35% slower.

Research date: 2026-12-14. Roughly 20 tool calls. Primary sources are mostly arXiv PDFs. I read two of them in full text (2610.34440, 2610.34721); the rest come from abstracts, summaries or search snippets, and are flagged where that matters.

## Q1. Why does speculative speedup shrink for MoE, and what break-even conditions do papers report?

### Takeaway
There is broad agreement on the cause. At batch 1, verifying k+1 tokens loads the union of their experts. For fine-grained MoE (8 of 128-256 experts), that union grows almost linearly for small k. A dense model pays for its weights once per pass; an MoE does not get that "free" verification. One paper is the best match to our stack: it used an Apple M4 Max, llama.cpp Metal and Qwen3-30B-A3B with a 0.6B draft. Plain decoding was fastest on 33 of 37 prompts, and the median speedup was 0.877× at k=1 and 0.517× at k=8. llama.cpp Metal's expert kernel for short passes is "per-slot": every drafted token re-reads its experts' full bytes, even when tokens share experts. So on Metal, the verify cost at k=1 is about 2× the expert bytes no matter how much routing overlaps.

### Cited Findings
- **Lan, "Speculative Decoding for MoE Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length", arXiv 2610.34440, 25 Oct 2026.** Hardware: Apple M4 Max (546 GB/s) running llama.cpp Metal (b11617) and MLX-LM 0.32.0, plus an RTX 4070 Ti SUPER on CUDA. Models: OLMoE-1B-7B, Qwen3-30B-A3B, gpt-oss-20b, DeepSeek-V2-Lite. — [arXiv PDF](https://arxiv.org/pdf/2610.34440)
  - Real-draft result (App. D.3): Qwen3-30B-A3B Q4_K_M target with a Qwen3-0.6B Q8_0 draft, greedy, 80 MT-Bench prompts × 256 tokens, k=0..8. "Plain decoding is fastest on 33 of the 37" held-out prompts. Median speedup 0.877 at k=1 and 0.517 at k=8. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
  - Engines: "on the short passes of speculation (up to 8 tokens), llama.cpp Metal, MLX-LM and llama.cpp CUDA multiply each token's experts separately … So each draft adds the full expert bytes of one more token." llama.cpp Metal is per-slot at every tested pass size. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
  - Routing overlap exists but the kernels do not use it. Adjacent-token expert reuse ρ(2) averaged over layers is 0.363 for OLMoE, 0.480 for Qwen3-30B-A3B and 0.492 for gpt-oss. Uniform routing would give 0.0625 for Qwen3. A deduplicating kernel would request only 72-83% of per-slot bytes at n=2. However, the authors' dedup kernels run at lower effective bandwidth (r = 0.32-0.75; on Metal at n=2, 65-147 GB/s vs 131-250 GB/s for per-slot). As a result, dedup "is faster only from 5 to 8 tokens per pass, or never". — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
  - Break-even at k=1: speculation pays when acceptance a > a0 = V(1)/V(0) − 1, where V(n) is the step time for n tokens. The best draft length is a monotone "staircase" in acceptance. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- **Cascade, "Utility-Driven Speculative Decoding for Mixture-of-Experts", arXiv 2506.20675, Jun 2025.** In MoE, verification time can rise 2-3×, and speculation causes slowdowns of up to 1.5×. Cascade's utility-based on/off and K selection limits slowdown to 5% and gains 7-14% throughput over static K (vLLM, GPU). — [arXiv](https://arxiv.org/abs/2506.20675); summarized in [zolotukhin.ai](https://zolotukhin.ai/blog/2026-05-25-speculative-decoding-on-qwen3-a3b-loses-even-at-100-percent-draft-acceptance/) (I did not read the full text)
- **MoESD, arXiv 2505.19645 (2025).** Speculative decoding helps sparse MoE most at moderate batch, once the batch already activates every expert. Up to 2.29× for Qwen2-57B-A14B at medium batch. — [arXiv](https://arxiv.org/abs/2505.19645)
- **Ranjan et al. (Cohere), "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models", arXiv 2610.38981, 28 Oct 2026, NeurIPS 2026.** 10 MoE models (30B-1T, 8-512 experts). Fine-grained models show higher speedups at low batch than MoESD predicts. The reasons given are routing overlap across draft tokens (fewer unique experts than independence would imply), L2 cache absorbing co-routed expert reads, and MoE kernels using bandwidth better than attention. All of this is on H100. — [arXiv](https://arxiv.org/abs/2610.38981); related [Cohere blog](https://cohere.com/blog/mixture-of-experts-models-get-more-from-speculative-decoding)
- **Amankulov & Mamatin, "The Limits of Speculation", arXiv 2609.22156, Aug 2026.** A100, Qwen3-Coder-30B-A3B with EAGLE-3, B=1, vLLM. The verify time regression is on the count of unique experts: about 0.08 ms per expert for m ≤ 4 unique and about 0.27 ms for m ≥ 5, a 3.2× jump. An offline oracle bounds the speedup at about 2.34×. The paper has no online method. — [arXiv](https://arxiv.org/html/2609.22156)
- **zolotukhin.ai blog, 25 May 2026 (not peer-reviewed).** RTX 3090, llama-server, Qwen3.6-35B-A3B UD-Q4_K_XL. All 19 speculative configurations lost to the 135.7 tok/s baseline, even at 100% acceptance: n-gram cache 119.1 tok/s, 0.8B draft K=8 121.1 tok/s, worst prompts about 0.44-0.48× baseline. Under uniform routing the expert union for 8 of 256 is about 8 at K=1, 57 at K=8 and 102 at K=16, with saturation near K≈94 (citing MoESD). The same post reports n-gram speculation gaining 15-45% on Qwen3.5-122B-A10B. — [zolotukhin.ai](https://zolotukhin.ai/blog/2026-05-25-speculative-decoding-on-qwen3-a3b-loses-even-at-100-percent-draft-acceptance/)
- **arXiv 2610.31479, Yemets et al., "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon", submitted 22 Oct 2026.** The claim is verified: the abstract says "all evaluated speculative decoding methods reduce throughput on Apple" despite "reported 2-6 times gains on server GPUs". The setting is single-request decoding on four Apple machines, with some comparisons to an RTX 4090. The abstract gives no per-method numbers, and the HTML version returned 404, so I could not check which methods, models (MoE or dense) or runtimes were covered. — [arXiv abs](https://arxiv.org/abs/2610.31479)

### Inferences
- Our measurement fits the model. With a = 0.68 and k = 1, each step emits 1.68 tokens on average. Being 25-35% slower means a speculative step costs about 1.68 / 0.70 ≈ 2.2-2.6× a plain step, so a0 = V(1)/V(0) − 1 ≈ 1.2-1.6. A k=1 draft cannot break even at any acceptance once a0 > 1. On resident weights, the per-slot Metal kernel alone sets the expert cost of a 2-token verify at about 2×. The extra cost beyond that most likely comes from SSD misses on the second token's experts plus the MTP head forward and its syncs.
- The 0.48 adjacent-token overlap measured on Qwen3-30B-A3B suggests the distinct experts in a 2-token verify are about 1.5× those of one token, not 2×. That would help the SSD-miss part, since the cache reads each distinct expert once, but not the Metal compute/bandwidth part, since the kernel is per-slot. Overlap for the 256-expert Qwen4 is unmeasured; finer granularity likely lowers it.
- The "works better than predicted" results (Cohere, 2610.38981) rely on H100 L2 caching and server kernels. Lan measured a Metal re-read cost of 0.88-1.04, meaning no cache benefit on Metal, so those results should not carry over to Apple Metal.

### Gaps
- I could not read the speculative-decoding details of 2610.31479 (methods, MoE or not, M-chip). Treat "all methods slower on Apple" as verified at the abstract level only.
- I found no paper that measures speculation with SSD-streamed experts on Apple Silicon. The closest is offloading over PCIe (see Q2).

## Q2. Methods that keep verification within the same or cached experts

### Takeaway
A 2026 family of methods restricts the verifier to one expert set per draft block, pruned toward resident experts. Examples are AcceptMoE, the block-level selection evaluated in PSR, and cache-aware routing. These cut expert copies sharply, but they change model outputs: they are approximate, not lossless. The strongest result pairs a cheap, wide block drafter (DFlash, k=15) with block-level expert selection on Qwen3.6-35B-A3B, which is exactly our model family. Under offloading it was 2.1-2.9× faster than any autoregressive configuration with the same memory, on RTX 4090/PCIe. With a 1B autoregressive drafter, the same approach did not pay off.

### Cited Findings
- **Huang, "Prefetch-Steered Routing (PSR): Deterministic Cache-Aware Expert Selection for Offloaded MoE Decoding", arXiv 2610.34721, 26 Oct 2026.** RTX 4090, experts offloaded to host RAM over PCIe. — [arXiv PDF](https://arxiv.org/pdf/2610.34721)
  - PSR biases routing toward a deterministic logical cache. On OLMoE-1B-7B at 50% and 25% residency it is 2.2-2.3× faster than exact routing with LRU, with mean benchmark differences of +0.1 and +0.5 points. On Moonlight-16B-A3B at 37.5% residency it is 1.9× faster. On Qwen3.6-35B-A3B FP8, where copies are cheap relative to compute, it keeps its likelihood advantage over Cache-Prior but not its speed advantage. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
  - On speculative decoding under offloading: "each layer needs the union of the experts of all positions: about 40 of OLMoE's 64 experts per layer at k = 16. With exact routing, speculative decoding therefore copies more expert bytes per committed token than AR decoding." — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
  - DFlash plus block selection on Qwen3.6-35B-A3B FP8 (Table 10). Setup: k=15 drafts in one forward pass of a 6-layer block-diffusion drafter (about 10 ms per drafting pass), and a pool of 64 experts per layer plus 64 slots for the block union. Results: 7.7 committed tokens per verification on GSM8K and 13.0 on HumanEval, and 2.1-2.9× faster than any AR configuration with at most its GPU memory, on 64 prompts. The authors also note that "exact verification alone is at least as fast as cache-aware AR routing" on Qwen3.6. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
  - Caveats: with an OLMo-1B autoregressive drafter (k=16) on OLMoE, block selection was slower than PSR AR. With block selection, 36% of committed token-layers run a different expert set depending on the rejected drafts, so the output depends on the drafter and on k. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
- **AcceptMoE (Liang et al.), arXiv 2608.02989, 2026** ("Commitment-weighted self-sizing verifier expert sets"). Under offloading, it finds standard speculative decoding slower than AR on 7 of 8 model pairs. It restricts verification to one eligible expert set per block and layer, weighted by commit probability and pruned toward resident experts. — cited in [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721) (I did not read the primary paper)
- **Other approaches cited in PSR's related work** (not read): Saxena et al. 2025 measure 2-3× more data per verification and switch speculation off when it does not pay. SP-MoE ([arXiv 2510.10302](https://arxiv.org/pdf/2510.10302)) and others prefetch experts during drafting, which "gives copies more lead time but does not reduce them". SpecMoEOff ([arXiv 2508.21706](https://arxiv.org/html/2508.21706v1)) uses speculation to raise work per expert under offloading and reports up to 2.5× decode throughput over state-of-the-art offloading; it uses CPU attention and targets GPU+CPU servers. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
- **"Efficient MoE with Speculative Decoding via Expert Coactivation", arXiv 2609.22471 (2026).** Training-time changes (global load balancing, shared experts, consistency loss, autoregressive expert selection) that raise expert coactivation across draft tokens. This is not applicable without retraining. — [arXiv](https://arxiv.org/html/2609.22471v1) (search snippet only)

### Inferences
- The only published route to a large win under expert offloading is a cheap drafter that produces long, highly accepted blocks (k ≈ 15, τ ≈ 8-13). This amortizes the union, which saturates sublinearly, over many committed tokens. Short drafts (k=1-3) are the worst regime for streamed experts. Block-level expert restriction adds more, but it is lossy and needs code changes in the MoE routing path.
- PSR's offloading link is PCIe at about 25 GB/s. Our M2 SSD reads at about 2-3 GB/s with random 4K-MB reads, so expert misses cost us relatively more. That favors approaches that cut distinct expert loads per committed token. It also favors cache-biased routing, though that is lossy.

### Gaps
- None of these methods has a llama.cpp/GGUF implementation that I could find. All need code.
- No Apple or SSD-streaming numbers exist for AcceptMoE, PSR or block selection.

## Q3. Cheap drafters with no extra model weights: n-gram, prompt lookup, suffix trees

### Takeaway
llama.cpp's `ngram-mod` is the most promising zero-cost option on Apple Silicon. It drafts only when the context repeats, so on non-repeating text it is neutral, not negative. On code-edit workloads it gives large gains with long, highly accepted drafts. One community benchmark uses an MoE model on an M4 Pro: code edit went from 55.3 to 154.6 tok/s at 93% acceptance, while new code and text stayed flat. A counter-result on RTX 3090 with Qwen3.6-35B-A3B found the n-gram cache 12% slower on average, with worst prompts at 0.48×, even at 100% acceptance. The outcome depends on the workload and on draft length. llama.cpp's docs recommend long drafts for MoE.

### Cited Findings
- **llama-modchip, M4 Pro 24 GB, Homebrew llama.cpp b10809, Nemotron 3.5 Lightning 30B-A3B Q4_0 (hybrid Mamba-2 + MoE), weights resident.** Single hobbyist repo, flags not fully given. — [GitHub](https://github.com/synchopate/llama-modchip/tree/main/apple-silicon)

  | Mode | Code edit | New code | Text |
  |---|---|---|---|
  | none | 55.3 | 56.2 | 56.3 |
  | ngram-mod | 154.6 (93% accepted) | 56.1 | 56.1 |
  | ngram-simple (n=4, m=5) | 89.7 | 54.5 | 55.4 |
  | draft-mtp, 1 token | 75.2 | 61.7 | 63.7 |
  | draft-mtp, 3 tokens | 66.2 | 46.7 | 27.4 |

- llama.cpp `--spec-type` accepts `ngram-simple`, `ngram-mod`, `ngram-map-k` and `ngram-map-k4v`. `ngram-mod` was added in [PR #19164](https://github.com/ggml-org/llama.cpp/pull/19164). The docs say MoEs need long drafts and suggest `--spec-ngram-size-n 24 --draft-min 48 --draft-max 64` as a starting point. — [speculative.md mirror](https://git.petrovv.com/nikola/llama_cpp/src/commit/0d0764dfd257c0ae862525c05778207f87b99b1c/docs/speculative.md); [leanopstech](https://leanopstech.com/blog/speculative-decoding-local-llm/) (secondary)
- Secondary write-up: an M1 Ultra went from about 14 to about 24 tok/s on a refactoring prompt, and showed about 1× on open-ended chat. The model is unknown. — [leanopstech](https://leanopstech.com/blog/speculative-decoding-local-llm/) (unverified)
- Counter-result: on RTX 3090 with Qwen3.6-35B-A3B, the n-gram cache averaged 119.1 tok/s against a 135.7 baseline, with a worst prompt of 65.3, at 96/96 accepted. — [zolotukhin.ai](https://zolotukhin.ai/blog/2026-05-25-speculative-decoding-on-qwen3-a3b-loses-even-at-100-percent-draft-acceptance/)
- SuffixDecoding (NeurIPS 2025 spotlight) reports up to 5.3× on repetitive agentic workloads, partly because its longer drafts approach the expert-saturation point. — via [zolotukhin.ai](https://zolotukhin.ai/blog/2026-05-25-speculative-decoding-on-qwen3-a3b-loses-even-at-100-percent-draft-acceptance/) (primary not fetched)

### Inferences
- How ngram-mod behaves on our machine depends on how often it fires. On code edit or RAG copy-through, accepted runs are long. Each verify pass then reads the union of experts for something like 16-64 tokens, while plain decoding would load 16-64 separate expert sets, so the per-token cost falls even with streaming. The win would probably be smaller than on the M4 Pro, because prefill-like verify passes of many tokens touch many distinct experts from SSD. When no match fires, cost is near zero. Trying it takes flags only.
- Risk: partial matches with low acceptance on long drafts can be very costly, as the 0.44-0.48× worst prompts show. Use conservative `--draft-min` or tune `--spec-ngram-size-n` upward to require stronger matches.

### Gaps
- REST and retrieval drafters on Apple: none found.
- No n-gram measurement found on Apple with experts streamed from SSD.

## Q4. Self-speculative / layer-skip / EAGLE-3 / DFlash for MoE; llama.cpp support in 2026

### Takeaway
I found no MoE-specific LayerSkip, SWIFT, Draft&Verify or Kangaroo results on Apple, and nothing about them in llama.cpp (this was not deeply searched). Of the newer learned drafters, DFlash (block-diffusion, k=15 in one pass) has a llama.cpp PR (#22105) and community GGUF drafters for Qwen3.6-35B-A3B. Reported CUDA results conflict, and there are no Metal numbers. EAGLE-3 exists for Qwen3-Coder-30B-A3B in SGLang/vLLM.

### Cited Findings
- **llama.cpp PR #22105**, "[Speculative decoding] feat: add DFlash support". It claims up to 8× on Qwen3. One study lists it as merged on 2026-06-28. The flag is `--spec-type draft-dflash` (some READMEs say `dflash`). — [PR](https://github.com/ggml-org/llama.cpp/pull/22105); [thc1006 study](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
- Community DFlash GGUF drafters for Qwen3.6-35B-A3B. — [Anbeeld](https://huggingface.co/Anbeeld/Qwen3.6-35B-A3B-DFlash-GGUF), [aminya DFlash2](https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF)
- Conflicting RTX 3090 results for Qwen3.6-35B-A3B (from search summaries; not fully read): one study found DFlash net-negative (about −45% at its best setting), another about +19-26% at small draft sizes on a different commit. — [HF discussion](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/discussions/14); [thc1006](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090)
- With exact routing plus offloading on RTX 4090 (PSR paper), a DFlash drafter on Qwen3.6-35B-A3B committed 7.7-13 tokens per verify. Exact verification was at least as fast as cache-aware AR. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
- EAGLE-3 for Qwen3-Coder-30B-A3B (SpecForge) is used in 2609.22156 on A100/vLLM. — [arXiv](https://arxiv.org/html/2609.22156)

### Inferences
- DFlash fits our constraints best of the learned drafters: one cheap pass yields long blocks with high τ. It needs a drafter trained for Qwen4, though. If Qwen4 drafters do not exist, this is a training project, not a flags change. Drafter weights also cost resident memory, roughly 0.5-1 GB, which competes with the 4 GiB expert cache.

### Gaps
- LayerSkip, SWIFT, Kangaroo and Draft&Verify on MoE GGUF: nothing found in this pass.
- No DFlash Metal benchmarks found.

## Q5. Apple Silicon measurements (mlx-lm, llama.cpp Metal) for MoE speculation

### Takeaway
On Apple, the evidence leans strongly negative for draft-model and MTP speculation on A3B MoEs. The exceptions are MTP with 1 draft token on a fully resident MoE (+10-13% on non-repeating text, one source) and ngram-mod on repetitive text (2.8×).

### Cited Findings
- M4 Max, llama.cpp Metal, Qwen3-30B-A3B with a 0.6B draft: median 0.877× at k=1 and 0.517× at k=8; plain decoding was fastest on 33 of 37 prompts. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- LM Studio issue #1969 (27 May 2026), M1 Max 32 GB. Qwen3.5-9B (dense) with llama-server `draft-mtp`: 18-22 tok/s against a 25.1-25.3 baseline. Qwen3.6-35B-A3B-MTP under LM Studio: 5-14× slower (5.5 vs 25.0, 1.0 vs 13.8, 3.4 vs 37.2 tok/s), which the reporter attributes partly to upstream [llama.cpp #23752](https://github.com/ggml-org/llama.cpp/issues/23752) (Metal) and partly to LM Studio's own layer. No acceptance data. — [GitHub issue](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1969)
- M4 Pro, Nemotron 30B-A3B (resident): draft-mtp with 1 token gave 61.7 / 63.7 tok/s against 56.2 / 56.3 on new code and text (+10-13%). With 3 tokens it gave 46.7 / 27.4 (down to 0.49×). — [llama-modchip](https://github.com/synchopate/llama-modchip/tree/main/apple-silicon)
- Hacker News anecdote: a Qwen3-0.6B draft "speed[s] up 32B, but slows down 30B-A3B dramatically" (MLX). — [HN](https://news.ycombinator.com/item?id=43856489) (anecdotal)
- mlx-lm issue #846: speculative decoding with Qwen3 produced incorrect output (skipped tokens). Current status unknown. — [GitHub](https://github.com/ml-explore/mlx-lm/issues/846)
- An mlx_vlm user reports about 140 tok/s with a draft against about 88 base on Qwen3.6-35B-A3B (presumably high-end M-series, resident weights; unverified). — [omlx issue #1779](https://github.com/jundot/omlx/issues/1779) (search summary only)
- An M4 Pro report of a 50.8 tok/s median for 35B-A3B with MTP on, without a clean baseline comparison; the author warns that high acceptance on repetitive text is misleading. — via [search summary of leanzero / stridenote posts](https://leanzero.net/blog/llama-cpp-vs-mlx-mtp-apple-silicon) (unverified)
- flash-moe break-even is already cited in our plan; I did not re-verify it here.

### Inferences
- Every positive Apple data point for model-based drafting on an A3B MoE had all experts resident in unified memory. I found none for SSD-streamed experts. Ours is the hardest case.

### Gaps
- I found no clean mlx-lm `--draft-model` benchmark for Qwen3-30B-A3B on M-series with numbers.
- I found no base-M2 / 16 GB measurements of any kind.

## Q6. Could MTP with fewer drafts, or drafting only when the predicted experts are cached, turn positive?

### Takeaway
Unlikely with exact verification on the current llama.cpp Metal kernels. At k=1, the per-slot expert kernel already roughly doubles expert bandwidth for the verify pass. Our measured a0 ≈ 1.2-1.6 exceeds the maximum possible acceptance, which is 1. Gating on residency could remove the SSD-miss component, bringing us toward the "resident MoE" regime where one source shows MTP-1 at +10-13%. That is a plausible but small win, it requires code, and the gating overhead is unmeasured. Larger wins need long, high-τ drafts (ngram-mod on repetitive text, or DFlash-style block drafters), or lossy verifier-expert restriction.

### Cited Findings
- Break-even at k=1 is a > V(1)/V(0) − 1. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- llama.cpp Metal does not deduplicate experts across tokens in short verify passes, and Metal showed no on-chip re-read benefit (re-read cost 0.88-1.04). — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- MTP with 1 draft on a resident MoE (M4 Pro) gave +10-13% on non-repeating text; 3 drafts lost up to 51%. — [llama-modchip](https://github.com/synchopate/llama-modchip/tree/main/apple-silicon)
- A dense 27B MTP benchmark found defaults slower. Acceptance fell from 79.3% at depth 1 to 49.2% at depth 4, and a confidence threshold (p-min 0.8, depth 3) flipped it to 1.20×. — via [stridenote](https://stridenote.net/speculative-decoding-vs-mtp/) / [leanopstech](https://leanopstech.com/blog/speculative-decoding-local-llm/) (secondary, dense model)
- Cascade's utility gate limited worst-case slowdown to 5%. — [arXiv 2506.20675](https://arxiv.org/abs/2506.20675)

### Inferences
- **MTP, smaller draft count:** we are already at the minimum, `n-max 1`. A confidence threshold (`--spec-draft-p-min`, if the build exposes it for MTP) would draft only on high-confidence positions. That raises effective acceptance, but it cannot fix the cost ratio above 2. Expect it to cut the loss, not reverse it. The flag is worth a quick try.
- **Draft only when the experts are cached:** we only know the draft token's experts after running the router for that token at each layer. A heuristic is possible: use the MTP hidden state or previous-token experts as a predictor (ρ ≈ 0.48 adjacent overlap on Qwen3-30B-A3B) and draft only if the predicted top-8 are resident in most layers. In the best case this removes the SSD-miss excess. The remaining Metal per-slot cost (about 2× expert bytes for 2 tokens, but only the experts, not attention, shared expert or embeddings) is roughly where the resident-MoE M4 Pro MTP-1 result sits, at +10%. On an M2 with lower bandwidth and a more expert-heavy step, the margin is thin. A dedup Metal kernel would help only at 5-8+ tokens per pass, per Lan.
- **Ranking of options to try:**
  1. `--spec-type ngram-mod` with MoE-style long drafts, flags only, on code-edit or RAG workloads. It is neutral otherwise.
  2. A confidence threshold on MTP, flags only, low expected value.
  3. A DFlash drafter, if one exists for Qwen4. It is flags-plus-model for PR #22105 builds, but needs a trained drafter.
  4. Residency-gated MTP, which needs code in the llama.cpp spec loop.
  5. Verifier expert-set restriction (AcceptMoE / PSR-style). This needs a lot of code, is lossy and needs quality evaluation.

### Gaps
- Adjacent-token expert overlap for a 256-expert, top-8 model (Qwen4) is unmeasured. We should log it from our own routing traces.
- I don't know whether llama.cpp's MTP path supports `p-min` gating for `draft-mtp` in the current build.
- I found no evidence on how expert-cache eviction interacts with the speculation rollback of rejected tokens' expert loads.
