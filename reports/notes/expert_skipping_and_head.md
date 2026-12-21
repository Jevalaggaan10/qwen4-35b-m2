# Expert skipping, cache-aware routing, expert pruning, LM-head and GDN tricks for fine-grained MoE decode (Qwen4-35B-A3B on M2 16 GB, llama.cpp Metal)

Research date: 2026-12-14. arXiv IDs 26xx.xxxxx are 2026 preprints (not peer reviewed unless noted). Where I could only read abstracts/snippets this is flagged.

## Dynamic / reduced top-k at inference (8 -> 6 -> 4): quality vs k and speedup

### Takeaway
On the same architecture as ours (Qwen3.6-35B-A3B: 40 layers, 256 experts, k=8, hidden 2048), cutting to 6 or even 4 experts is nearly free **if the renormalization denominator is kept at the top-k2 mass (k2 = 8 to 16) instead of renormalizing over the survivors**. Plain top-k reduction (what `--override-kv <arch>.expert_used_count=int:N` does) costs +4.08% PPL at k=6 and -4.65 MMLU / -6.6 GSM8K at k=4. With decoupled normalization: k=6,k2=8 gives -1.61% PPL (slightly better than baseline), and k=4,k2=16 gives -0.35 MMLU / -0.60 GSM8K (not statistically significant). This is the most directly applicable, highest-value finding: it cuts distinct experts per token (and so cache misses and bytes) by 25-50% with no retraining and a one-line change in llama.cpp's MoE graph.

### Cited Findings
- "Training-Free Halving of Activated Experts in Fine-Grained MoE Models" (Chen & Yao, arXiv 2609.04575, 4 Sep 2026). Activate top-k1 experts but divide by the summed router probability of the top-k2 experts: w_i = p_i / sum_{j in top-k2} p_j. No training, no measurable overhead (router already computes all 256 probs). — [arXiv 2609.04575](https://arxiv.org/pdf/2609.04575)
  - Mechanism: in Qwen3.6-35B-A3B the top-8 of 256 probabilities sum to only 0.182 on average, so standard renormalization multiplies them by ~5.5x; lowering k while renormalizing over survivors inflates the expert-branch gain beyond what the model was trained on. — same source
  - WikiText PPL (baseline 6.643), relative: k1=6,k2=6 (= standard llama.cpp override) +4.08%; k1=6,k2=8 **-1.61%** (held-out WikiText -0.57%, code +0.68%); k1=6,k2=16 +1.81%; k1=6,k2=32 +23.25%; k1=6,k2=256 (no renorm) +356%. — same source (Table 4)
  - MMLU 5-shot, n=2000 (baseline 81.65%): k1=6,k2=6 79.05% (-2.60, p=9e-7); k1=6,k2=8 80.55% (-1.10, p=0.021); k1=6,k2=16 82.40% (+0.75, n.s.); k1=4,k2=4 77.00% (-4.65); k1=4,k2=8 78.55% (-3.10); **k1=4,k2=16 81.30% (-0.35, p=0.66)**. — same source (Table 5)
  - GSM8K n=500 (baseline 95.0%): k1=6,k2=6 92.8% (-2.2); k1=6,k2=8 95.0% (0.0); k1=4,k2=4 88.4% (-6.6, with 10.4% unterminated outputs); k1=4,k2=16 94.4% (-0.6, n.s., 1.4% truncation). — same source (Table 6)
  - Replicates on Qwen3.5-397B-A17B (512 experts, k=10): k=5 standard renorm -2.10 MMLU; k1=5,k2=10 -0.55. — same source
  - Caveat from the authors: perplexity minimum (k2=8) and MMLU maximum (k2=16) disagree; choosing settings on perplexity alone is "unvalidated"; validate on a downstream task with paired testing. — same source
  - Cost accounting: k 8->4 halves routed-expert params/token (1.006B -> 0.503B), ~17% of total ~3.0B active params, but the expert term dominates weight traffic in memory-bound decode. No wall-clock speed measured in the paper. — same source
  - Also reported: expert identity matters far more than weights (uniform weights at k=8: +49.7% PPL; sampled experts +310%; random +1667%) -> **"nearest cached expert" substitution is likely very costly on this model family**. Router is well balanced, essentially no dead experts. — same source
- "You Only Need 2/3 of the Chosen Experts" (Chen et al., CASIA, arXiv 2609.25809, 22 Sep 2026): study of 12 fine-grained MoE checkpoints / 9 families / 11 benchmarks. Uniformly keeping ~2/3 of selected experts (FIXED-K, standard renormalization) preserves 98.8% of unpruned performance on average; 1.18-1.65x decode throughput on vLLM and 1.44-1.73x on HF Transformers (batch 4, 1024-token prompts, 256 generated). Best published dynamic rules beat FIXED-K by <1 point at conservative budgets, up to ~3 points at aggressive budgets. — [arXiv 2609.25809](https://arxiv.org/pdf/2609.25809)
  - Qwen3-30B-A3B (K=8): FIXED-K aggregate scores 74.09 at k=6, 72.81 at k=5, 56.44 at k=3, 15.74 at k=2; knowledge QA retains 97.5% at k=6; at k=3 math+code retains 73.6%; at k=2 math+code 13.5%. Math/code (generative) is the least robust family at aggressive budgets. Larger and thinking models more robust; multimodal more sensitive. — same source
- vllm-mlx `--moe-top-k` guide, Qwen3-30B-A3B on Apple M4 Max 128 GB, batch 1: 4-bit k=8 126.5 tok/s; k=6 136.1 (+7.6%); k=5 140.3 (+10.9%); k=4 147.3 (+16.5%). 3-bit k=8 138.6; 3-bit k=6 147.1; 3-bit k=4 157.3 (+24%). Quality columns are "TBD". **Warning: 3-bit + top_k=4 broke output in a smoke test (answered a different question); advises 4-bit+k4 or 3-bit+k6, one aggressive knob at a time.** Uses standard renormalization. — [vllm-mlx guide](https://vllm-mlx.is-a.dev/guides/moe-top-k/)
- ASET / "Faster MoE LLM Inference for Extremely Large Models" (Yang et al., Findings ACL 2026): static skipping policies give 10-78% throughput gains (sglang, DeepSeek-V2-Lite / V3) with minimal degradation, >=10% on DeepSeek-V3 with no measurable loss; at low concurrency, speedup up to 50% at n_a=2; ASET (router confidence + entropy thresholding, training-free) gives a Pareto frontier on OLMoE. Optimal static per-layer schedules vary across models. — [ACL Anthology 2026.findings-acl.2140](https://aclanthology.org/2026.findings-acl.2140.pdf)
- Ban&Pick (arXiv 2509.06346, 2025): plug-and-play post-training routing changes incl. dynamic expert pruning; reported +1.41% avg accuracy and 1.25x inference speedup (Qwen3-30B-A3B among models; snippet-level only, not verified in full text). — [arXiv 2509.06346](https://arxiv.org/html/2509.06346v2)
- ACE (arXiv 2609.05228, 2026): calibration-free dynamic expert skipping scoring expert contribution from parameters rather than router score alone (abstract-level only; numbers not verified). — [arXiv 2609.05228](https://arxiv.org/pdf/2609.05228)
- llama.cpp: no dedicated `--moe-topk` flag; issue #19528 requesting it was auto-closed "not planned" (28 Mar 2026). Maintainer points to `--override-kv <arch>.expert_used_count=int:N`, confirmed working for `nemotron_h_moe`. Only anecdotal quality notes (Nemotron-3-Nano: 4-6 experts fine for chat, 8-10 better for long-context summarization). — [llama.cpp #19528](https://github.com/ggml-org/llama.cpp/issues/19528); [DavidAU HF guide](https://huggingface.co/DavidAU/How-To-Set-and-Manage-MOE-Mix-of-Experts-Model-Activation-of-Experts)

### Inferences
- For our model, `--override-kv qwen35moe.expert_used_count=int:6` (arch prefix must match the GGUF's `general.architecture`; unverified for Qwen4) is a zero-code test, but it uses k2=k1 renormalization and is expected to cost ~+4% PPL, exceeding the 1-3% gate. The decoupled-denominator variant (k1=6,k2=8 or k1=4..5,k2=16) should be implemented: in llama.cpp `build_moe_ffn`, the selected weights are gathered from the softmax probs and then divided by their sum (`norm_w`); replace that sum with the sum of a separate top-k2 `ggml_top_k`/argsort view of the probs. Effort: small (tens of lines), no GGUF change; can be exposed as an env var/CLI param.
- Expected effect here: distinct routed experts per token drop 8->6 (-25%) or 8->4 (-50%) in each of 40 layers, so both GPU-cache misses and SSD/CPU-side expert bytes drop roughly proportionally (misses fall a bit more than proportionally, because the dropped experts are the lowest-weight, less-repeated ones; unverified). The shared expert is unaffected.
- Combining reduced k with our 2-3-bit quant compounds error (vllm-mlx's 3-bit+k4 failure). Prefer k1=6,k2=8 first; then test k1=5/k1=4 with k2=16 on a tool-calling eval and GSM8K-style generation, not just PPL.
- Per-layer schedules (keep 8 in sensitive early/late layers, 4-6 in the middle) are supported in principle by ASET's results but need a sweep; for llama.cpp this means a per-layer k array.

### Gaps
- No published wall-clock measurement of reduced-k on llama.cpp Metal or on a memory/SSD-bound Apple device; vllm-mlx numbers are on an M4 Max with everything resident (no offload), so the gain there is compute/bandwidth only, much smaller than the gain expected when misses dominate.
- No tool-calling evaluation of reduced k in any source found.
- Not verified whether Qwen4-35B-A3B (our model) behaves the same as Qwen3.6-35B-A3B; architecture looks identical in layer count / experts / hidden size, but the 2609.04575 paper describes all 40 layers as MoE with no mention of the 30 GDN + 10 attention split.

## Cache-aware / cache-conditional routing (biasing the router toward resident experts)

### Takeaway
"Mixture of Cache-Conditional Experts" (Qualcomm, implemented on llama.cpp on phones) is training-free and halves cache miss rates (e.g. Qwen1.5-MoE 35% -> 16%, DeepSeek-V2-Lite 28% -> 7%) for +0.1-3% PPL and <0.1% MMLU/GSM8K drop, with up to ~2x token generation speed. It is the most direct attack on our cache-miss bottleneck and composes with reduced-k.

### Cited Findings
- Skliar, van Rozendaal, ... Bejnordi (Qualcomm AI Research / Contextual AI), arXiv 2412.00099 (v1 Dec 2024, v2 24 Jun 2025). "Cache-Prior" reranking: z' = z + lambda * Delta_avg * m, where m is the per-layer cache bitmask (optionally plus the top-J experts always allowed), Delta_avg a running average of the per-layer logit range, lambda in [0,1]. Boosted logits are used only to choose experts; mixture weights come from the unmodified logits. LRU eviction. — [arXiv 2412.00099v2](https://arxiv.org/html/2412.00099v2)
  - Miss rates at lambda=0.5, WikiText, half of experts cached: Qwen1.5-MoE 35% -> 16% (mean expert lifetime 26 -> 58 tokens); DeepSeek-V2-Lite 28% -> 7% (19 -> 76); Phi-3.5-MoE 22% -> 9%; Mixtral-8x7B 40% -> 21%. — same source
  - Quality: PPL +0.1% to +3% (Qwen ~+0.5% while halving misses, DeepSeek ~+0.1%, Mixtral ~+2.9%); MMLU/GSM8K drop <0.1%. — same source
  - On-device: Qwen1.5-MoE-A2.7B, llama.cpp CPU with mlock on two Snapdragon phones (12 GB: 30/60 experts cached 4-bit; 16 GB: 45/60 8-bit); up to ~2x throughput vs LRU; throughput rises ~linearly with hit rate. — same source
- Follow-ups (abstract/snippet level only): SliceMoE (arXiv 2512.12990) combines bit-sliced expert caching with cache-aware routing; CCAMoE (arXiv 2611.28550) uses a Cache-Prior-style residency bias in a drafting stage for offloaded MoE; ReMoE (arXiv 2605.27081) fine-tunes the router for expert reuse (not training-free); MoE-CORE (arXiv 2610.01950) coordinates offloading and residency. — [SliceMoE](https://arxiv.org/html/2512.12990v3); [CCAMoE](https://arxiv.org/pdf/2611.28550); [ReMoE](https://arxiv.org/pdf/2605.27081); [MoE-CORE](https://arxiv.org/pdf/2610.01950)
- Ban&Pick and the 2609.04575 paper note that expert identity matters a lot on Qwen 35B-class models (random selection +1667% PPL), so bias strength must be modest. — [arXiv 2609.04575](https://arxiv.org/pdf/2609.04575)

### Inferences
- Implementation in our llama.cpp: before the top-k argsort in each MoE layer's graph, add `lambda * Delta_avg * resident_mask[layer]` (a 256-float tensor per layer, updated by the host cache manager) to the logits used for selection; keep the original probs for weights (and for the k2 denominator above). Effort: moderate (graph change + keeping the mask tensor in sync with our 4 GiB cache; mask upload is 40x256 floats, trivial). Cache-Prior attacks misses directly; ours is closer to their regime (most experts of 26 layers off-GPU) than to a fully resident model.
- Our expert pool is 256 per layer with k=8 (finer than their 60-64-expert models); expected hit-rate gains plausibly similar or larger, but the quality sensitivity on Qwen3.6-class routers is unmeasured. Sweep lambda in {0.2, 0.35, 0.5} and check tool-calling.
- Combining Cache-Prior with k1=6,k2=8 should multiply benefits (fewer slots to fill, and more of those filled from cache), but no source measures the combination.

### Gaps
- No Apple-silicon / Metal measurement of Cache-Prior found; no measurement on 256-expert Qwen models.
- I found no specific Apple ML Research paper on cache-conditional routing (the well-known "cache-conditional experts" paper is Qualcomm). "ExpertCache" and "MoE-Lens" not verified in this pass.

## Skipping missing experts / substitute-expert fallback on cache miss

### Takeaway
Evidence is thin and mostly self-reported by system authors. Low-precision substitutes on miss (HOBBIT) look much safer than skipping or swapping in an unrelated cached expert; the 35B-A3B routing study shows expert identity matters a lot, so "nearest cached expert" substitution is risky.

### Cited Findings
- HOBBIT (arXiv 2411.01433, Nov 2024): on miss, load an INT4/INT2 copy of less important experts (importance from gate weight) instead of full precision, and skip very unimportant ones via a second threshold; claims up to 9.93x decode speedup over SOTA offloading systems with preserved accuracy (author-reported). — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- AdapMoE (arXiv 2408.10284, Aug 2024): sensitivity-based adaptive gating reduces expert activations by 25% vs top-2 gating while "maintaining high accuracy" (Mixtral-era coarse MoE); HOBBIT's authors argue aggressive skipping degrades accuracy, especially at small top-k (contested, competitor claim). — [arXiv 2408.10284](https://arxiv.org/html/2408.10284v1); [HOBBIT](https://arxiv.org/html/2411.01433v2)
- On Qwen3.6-35B-A3B, replacing argmax top-8 selection by sampled experts costs +310% PPL and random experts +1667%; uniform weights +49.7%. — [arXiv 2609.04575](https://arxiv.org/pdf/2609.04575)

### Inferences
- "Skip on miss" is effectively dynamic reduced-k where the dropped experts are chosen by cache state, not by weight. Done naively it can drop a top-1 expert. A safer form: only skip a missed expert if its rank is beyond k1 (e.g. ranks 7-8) and use the k2-anchored denominator, so the gain stays calibrated. This is a hybrid of Cache-Prior and decoupled top-k; quality unmeasured.
- HOBBIT-style: keep a 2-bit (or 1.5-bit) shadow copy of all experts on the GPU side so a miss reads a smaller copy; our model is already 2-3 bit, so headroom is limited.

### Gaps
- No quality numbers for skip-on-miss or nearest-expert substitution on 128-256-expert models were found.

## Expert pruning / merging without retraining (REAP etc.) and available pruned GGUFs

### Takeaway
REAP (Cerebras, ICLR 2026) is the leading one-shot pruning method and is near-lossless at 20-25% on code/tool-use for Qwen3-Coder; pruned GGUFs exist for Qwen3.5/3.6 bases (community). But pruning saves memory, not per-token expert count, and the 2609.04575 authors find Qwen3.6-35B's router balanced with no dead experts and domain-specific specialization (pruning has little general-purpose headroom). For us the value is indirect: a 20-25% smaller pool raises the fraction cached in the 4 GiB GPU cache.

### Cited Findings
- REAP (Lasby et al., Cerebras, arXiv 2510.13999, ICLR 2026): saliency = router gate value x expert activation norm; argues pruning beats merging for generative tasks; near-lossless on code generation and tool-calling at 50% pruning for Qwen3-Coder-480B and Kimi-K2. Repo notes a fix: top-k router logits are now renormalized to sum to 1 for saliency; older checkpoints may differ. — [arXiv 2510.13999](https://arxiv.org/html/2510.13999v2); [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap)
- Cerebras Qwen3-Coder-REAP-25B-A3B (20% of experts pruned from Qwen3-Coder-30B-A3B): HumanEval 92.1 -> 94.5, MBPP 87.6 -> 87.3; tool-calling only demonstrated via a vLLM serve command, not scored. — [HF cerebras/Qwen3-Coder-REAP-25B-A3B](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B)
- llm-compressor REAP example on Qwen3-30B-A3B: 50% variant (128 -> 64 experts) score 0.9653 vs 0.9672 baseline, ~29.9 GiB vs 56.9 GiB; 25% variant 0.9559 (benchmark not identified in the snippet; the 25% scoring below 50% is odd; treat as unverified). — [vLLM llm-compressor REAP docs](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/)
- Community pruned GGUF/models on our model family: barozp/Qwen3.6-28B-REAP20-A3B-GGUF (20% pruned Qwen3.6-35B-A3B), FunPony/Qwen3.5-REAP-20B-A3B; Unsloth Qwen3-Coder-REAP-363B-A35B-GGUF (25%). No quality cards verified. — [barozp GGUF](https://huggingface.co/barozp/Qwen3.6-28B-REAP20-A3B-GGUF); [FunPony](https://huggingface.co/FunPony/Qwen3.5-REAP-20B-A3B); [Unsloth](https://huggingface.co/unsloth/Qwen3-Coder-REAP-363B-A35B-GGUF)
- A calibration-based pruning study reports weight-only pruning loses far more quality than calibration-based pruning on Qwen3-30B-A3B at 80% retention (secondary snippet only). — [goba-ai-labs](https://goba-ai-labs.github.io/paper)
- 2609.04575 on Qwen3.6-35B-A3B: no dead experts; WikiText vs code top-64 expert-set overlap 0.164 (< 0.250 random); union of two domains' top-128 covers 198/256 experts; recommends quantization over pruning for memory. Does not contradict near-lossless single-domain pruning (REAP). — [arXiv 2609.04575](https://arxiv.org/pdf/2609.04575)

### Inferences
- A domain-calibrated REAP (calibrate on our actual tool-calling / agentic traces) at 20-25% would shrink the 16 GB file by ~3 GB and raise GPU cache coverage; a cheaper runtime analogue is "soft pruning": per-domain expert frequency stats used to pre-pin hot experts and as the Cache-Prior mask seed.
- Running REAP needs the BF16 model and a GPU box (calibration forward passes), then re-quantize to GGUF: high effort, offline.

### Gaps
- No REAP result found for Qwen4-35B-A3B specifically, no tool-calling score for any 30B-class REAP model, and no merging (MC-SMoE/HC-SMoE) numbers gathered on 256-expert Qwen models in this pass.

## LM head / vocabulary tricks (2048 x 248,320, q4_K, ~3 ms/token)

### Takeaway
Published vocab-shortlist work (FR-Spec, VocabTrim) targets the draft model in speculative decoding, keeping the target exact. Trimming the target model's head is possible but changes outputs; no llama.cpp support found. The head is ~1/5 of decode time here, so it is worth an engineered trim, keeping all special/tool tokens.

### Cited Findings
- FR-Spec (Zhao et al., ACL 2025, arXiv 2502.14856): restrict drafting to the most frequent ~25% of vocab -> 75% less LM-head compute in the drafter, full vocab for verification (output distribution preserved); avg 1.12x over EAGLE-2; training-free; code github.com/thunlp/FR-Spec. Later work notes frequency shortlists are corpus-dependent and suppress rare/domain tokens. — [arXiv 2502.14856](https://arxiv.org/html/2502.14856); [DynaSpec 2510.13847](https://arxiv.org/html/2510.13847v2)
- VocabTrim (Goel et al., arXiv 2506.22694, 2025): training-free, trims drafter LM head to calibration-frequent tokens; small acceptance-rate drop, memory-bound speedup. — [arXiv 2506.22694](https://arxiv.org/abs/2506.22694)
- LM head is about 64% of draft-model FLOPs for LLaMA-3-8B's 128K vocab (Ben Shoham 2026). — [arXiv 2603.05210](https://arxiv.org/html/2603.05210)
- Target-side vocab trimming by language (2023) helps time/memory but open-ended generation makes choosing the lexicon hard. — summarized via search; primary not fetched (flag).

### Inferences
- Bytes math: 2048 x 248,320 x ~4.5 bits ~ 286 MB/token; at M2's ~100 GB/s that is ~2.9 ms, matching the observed 3 ms. Options, cheapest first: (a) requantize only `output.weight` to q3_K/q2_K (llama-quantize `--output-tensor-type`), ~25-45% of head time saved, small PPL hit (unmeasured here); (b) vocab trim to a calibrated shortlist (e.g. 32-64K tokens incl. all special, tool-call and byte-fallback tokens) by building a reduced `output.weight` plus an id map in the sampler: saves ~75-85% of head bytes (~2.2-2.5 ms/token) but tokens outside the list become impossible (risk for code, rare names, non-English); (c) exact two-stage: shortlist logits, then full head only when the shortlist's top logit margin is small (needs a per-token sync; our per-layer sync overhead argues against).
- With MTP/speculative decoding, FR-Spec-style trimming belongs on the draft head only, keeping verification exact.

### Gaps
- No llama.cpp support for vocab-shortlist or two-stage heads found; no quality numbers for trimming the target model's head on a 248K-vocab Qwen.

## Gated DeltaNet decode in llama.cpp (brief; ~2.3% of our GPU time)

### Takeaway
A fused GGML_OP_GATED_DELTA_NET with a Metal kernel landed in March 2026 (+25% tg on a small Qwen3.5 on M4 Max), with follow-up state-layout fixes. Little left to gain for us.

### Cited Findings
- PR #19504 (merged b8233) added fused GGML_OP_GATED_DELTA_NET (CPU, CUDA); Metal kernel PR #20361 shipped in b8299: Qwen3.5-0.8B Q4_K_M on M4 Max tg128 170 -> 213 t/s (+25%). Follow-ups removed redundant state transposes for coalesced access (#20436/#20443), CUDA warp sharding (#20391), Vulkan shader (#20334), and a Metal "GDN partial rollback" for MTP (#22673). — [llama.cpp b8299 release](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8299); [llama.cpp issue #20354](https://github.com/ggml-org/llama.cpp/issues/20354)
- Pre-kernel Metal baseline: Qwen3-Next Q4_K_M ~24 t/s on M4 Pro vs ~60 t/s MLX 4-bit (old build b7935). — [llama.cpp issue #19366](https://github.com/ggml-org/llama.cpp/issues/19366)

### Inferences
- Ensure our build is >= b8299 plus the transpose fixes; fp16 recurrent state would halve state bytes but the op is already small for us. The GDN partial-rollback support matters if we try MTP/speculative decoding.

### Gaps
- No Metal benchmark for 35B-class GDN models before/after, and no published fp16-state accuracy study found.
