# Alternative engines for SSD/expert-offload MoE inference on 16-24 GB Apple Silicon (2025-2026)

Context: our tuned llama.cpp runs Qwen4-35B-A3B (2-3-bit GGUF plus engram table) on a base M2 16 GB at 15.5 tok/s decode. Research date: 2026-12-14. About 15 tool calls. Most numbers below are self-reported by project authors. I found no independent replication of any of them.

## Q1. Is there any engine with credible measured numbers above about 15 tok/s for a 30-35B / 3B-active MoE on a 16 GB Mac?

### Takeaway
No. The best published 16 GB results are about 15.0 tok/s (AiiStream, M5 16 GB, MLX), 13 tok/s (llama.cpp disk-paging PoC, M1 Pro 16 GB) and 11.5 tok/s (tayoun/flash-moe, M4 Mac mini 16 GB, top-k cut to 6). The only results above 15 come from 24 GB machines, from models with altered routing, or from projects with doubtful numbers. Our 15.5 tok/s on a base M2 already matches or beats every credible 16 GB number I found.

### Cited Findings
- **AiiStream Q3.6** (MLX-based, Apache-2.0, posted 2026-10-01). Model: Qwen3.6-35B-A3B 4-bit, exact top-8 routing. Machine: M5 16 GB, macOS 27.0. Speed: 15.0 tok/s in a "controlled benchmark", about 11.8 tok/s with everyday apps open, about 1.7 GB of MLX memory. TTFT is about 2.3 s for a short prompt, and no prefill rate is given. The 8 GB numbers (9-12 tok/s) are estimates. The lab harness that produced 15.0 is not in the repo. — [HF forum post](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775); [repo](https://github.com/apirathaiya/aiistream-q3.6)
- AiiStream's README compares projects measured on different machines, so it is not a controlled comparison:
  - Edge0: 14.9-17.7 tok/s, 24 GB, top-4 with a trained prerouter.
  - mira-core: 10.8 tok/s at 4-bit on 32 GB with 30% of experts resident.
  - expert-sniper: 4.0 tok/s for Qwen3-Coder-30B-A3B on 16 GB with the router nudged, and 1.15 tok/s for Qwen3-30B-A3B with exact routing on 16 GB.
  — [AiiStream repo](https://github.com/apirathaiya/aiistream-q3.6)
- **llama.cpp RFC+PoC "MoE offload to disk with on-demand paging"** (#23324, kisasexypantera94, 2026-05-19). Model: Qwen3-30B-A3B-Q6_K.
  - On M3 Pro 36 GB: 38.1 tok/s vanilla, 27.5 with 64 slots/layer, 22.1 with 32 slots, 15.7 with 16 slots, 12 with 8 slots.
  - On M1 Pro 16 GB: 13 tok/s, as an author update.
  — [GitHub discussion](https://github.com/ggml-org/llama.cpp/discussions/23324)
- **tayoun/flash-moe** (C/Metal, `infer.m` plus `shaders.metal`). Model: Qwen3.5-35B-A3B 4-bit.
  - M4 Mac mini 16 GB with K=6: "11.5 tok/s sustained", TTFT 2.5 s.
  - M3 Max 48 GB with K=4: 4.4 tok/s.
  - Running with K=6 or K=4 instead of top-8 changes model output.
  — [repo](https://github.com/tayoun/flash-moe)
- **Edge0** (AutoArk). Model: a Qwen3.6-35B-A3B derivative with LoRA, top-4, and a trained one-token-ahead prerouter.
  - Speed: 14.9-17.7 tok/s on an M4 Pro Mac mini 24 GB. The arXiv abstract and press cite 20.4 tok/s in 2.9 GiB, compared with 3.9 tok/s fully resident at 18.2 GiB. These vendor figures conflict with each other.
  - Quality: 5-benchmark average of 79.2 versus 83.2 for the fp16 base.
  - No 16 GB result has been published. The checkpoint is 18.4 GiB, so the 16 GB page cache cannot hold most of it.
  — [AI Weekly](https://aiweekly.co/alerts/autoarks-edge0-serves-35b-moe-from-ssd-at-20-toks-on-24gb-mac); [openclawdc 16 GB analysis, 2026-09-18](https://openclawdc.com/blog/edge0-35b-a3b-mac-mini-16gb/); [Edge0 README](https://raw.githubusercontent.com/Edge0-AI/Edge0/main/README.md)
- Edge0's current README covers 145B/120B models derived from "Qwen3.8-Flash-Next", run on edge0-strata (a Strata fork, Metal). The only Mac measured is an M2 Ultra: about 60 tok/s decode and about 800 tok/s prefill at 16K. The earlier 35B release used a "GGML-based native engine". Relevant flags: `--mmap-experts`, `--expert-cache auto|N`, `--resident-budget-gib`, `--expert-profile`. Qwen4 is not mentioned. — [Edge0 README](https://raw.githubusercontent.com/Edge0-AI/Edge0/main/README.md)
- **MoEShift** (llama.cpp-based alpha, Show HN). The author claims 10 t/s decode and 160 t/s prefill for "Qwen 3.8 Flash Next" IQ3_XXS on an M4 Pro Mac mini 24 GB with a 7.5 GB peak footprint, which the author says is 2x Strata. It also claims 400+ t/s prefill for Qwen3.6-35B-A3B Q6 on an unstated machine. Listed techniques: lookahead expert scheduling, adaptive caching, prefill batching, I/O-GPU overlap, and "GPU keepalive to keep frequency high". — [HN](https://news.ycombinator.com/item?id=50358319)
- **MLX-Flash** (szibis):
  - It claims 82.6 tok/s for Qwen3-30B-A3B 4-bit on an M3 Max 36 GB, against a baseline of "3 tok/s (Ollama, swapping)".
  - Its expert-streaming table (no hardware stated, all values prefixed "~") gives about 35 tok/s at 128/128 experts per layer and about 15 tok/s at 64 per layer with an 85%+ hit rate.
  - It claims 97%+ routing-prediction accuracy from a residual-stream predictor, and elsewhere says 85-95%.
  - The 16 GB M4 case is unverified.
  — [repo](https://github.com/szibis/MLX-Flash)

### Inferences
- The 15.0 tok/s from AiiStream on an M5 is very likely helped by the M5's higher memory bandwidth and faster SSD compared with a base M2. This is general knowledge, not sourced here. Our 15.5 tok/s on an M2 (about 64 GB/s measured) is therefore probably more efficient per GB/s than any published 16 GB streaming result.
- Above 15 tok/s, Edge0 is the only credible-looking result, and it relies on top-4 routing, a fine-tuned model, and 24 GB. That is a different model, not a portable engine trick.
- Treat MLX-Flash as unreliable: the baseline is unfair, the streaming numbers are approximate with no hardware stated, and its accuracy claims contradict each other.

### Gaps
- I found no published number for Qwen4-35B-A3B itself on any 16 GB Mac with streaming, and no engine numbers on a base M2.
- No independent reproduction of the AiiStream 15.0 or the Edge0 numbers.

## Q2. MLX / mlx-lm: expert offload, numbers, and Qwen4 support

### Takeaway
Stock mlx-lm has no SSD expert-offload feature. Third-party MLX runtimes do: AiiStream, MLX-Flash, and nvspool. Qwen4 support in mlx-lm was still an open PR (#2141) in early December 2026, according to secondary sources. mainline llama.cpp merged Qwen4 support on 2026-12-03.

### Cited Findings
- **nvspool** (works with mlx-lm). On an M4 Max 36 GB with Qwen3.6-35B-A3B, offload mode cuts peak memory from about 20 GB to about 8 GB, at roughly 24-31 tok/s compared with about 110 tok/s for stock mlx-lm. An exact mode matches stock output token for token but decodes more slowly. No 16 GB numbers. — [pypi nvspool](https://pypi.org/project/nvspool/) (search summary only, not fetched in full)
- **AiiStream** pins `mlx==0.32.2` and `mlx-lm==0.31.3`, uses only standard MLX ops, and supports one model per release (only Qwen3.6-35B-A3B so far). — [repo](https://github.com/apirathaiya/aiistream-q3.6)
- **Qwen4 in llama.cpp:** PR #33626 ("model: qwen4") shipped in b12969 on 2026-12-03. Unsloth documents a 3-bit GGUF at about 18 GB RAM with the engram kept on SSD. Sources disagree on engram size (20B vs 20.5B parameters). — [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/qwen4); [braindetox](https://braindetox.kr/en/posts/qwen4_on_device_release_2026.html)
- **Qwen4 in MLX:** tests used mlx-lm from open PR #2141. oMLX reportedly supports MTP and PLE offload to SSD for Qwen4. An `mlx-community/Qwen4-35B-A3B-4bit` checkpoint (32.18 GB) was tested on an M1 Max. — [llmhardware guide](https://llmhardware.io/guides/qwen-4-mac-mlx-setup); [lilting M1 Max test](https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test)
- **Resident Qwen4 speeds** for reference, not transferable to 16 GB: a median of 102 tok/s on an M5 Max. — [yomotherboard](https://yomotherboard.com/qwen-4-35b-a3b-benchmark-on-an-m5-max-macbook-pro/)

### Inferences
- No MLX streaming runtime supports Qwen4 (DeltaNet plus engram) yet. Switching to one means porting Qwen4 and the engram into an MLX streaming fork, which is a big effort for no proven gain over our 15.5.

### Gaps
- Whether mlx-lm PR #2141 has merged, and whether it handles the engram table, was not checked against the primary repo.

## Q3. flash-moe (danveloper original, Anemll fork): I/O design and lessons we may not have taken

### Takeaway
flash-moe's main contributions are:
- parallel `pread` through GCD dispatch groups,
- trusting the OS page cache instead of a custom cache,
- "cache-io-split" (fanning each expert read out into page-aligned chunks),
- an FMA-rearranged dequant kernel (+12%).

Its negative results are as useful as the positive ones. Prefetching, F_RDADVISE, and temporal or MLP expert prediction all failed on unified memory because SSD DMA contends with the GPU.

### Cited Findings
- **Design.**
  - Experts are read on demand via "parallel `pread()` with GCD dispatch groups".
  - There is no custom expert cache. The OS page cache (about 35 GB) is used and reaches about a 71% hit rate.
  - Custom caches were all slower: Metal LRU, malloc cache, and an LZ4-compressed cache.
  - `F_NOCACHE` gives +3%, applied only to 2-bit.
  — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **cache-io-split:** "Fan out expert preads across page-aligned chunks". Expert I/O drops from 44.7 ms/tok (4-bit) to 26.7 ms/tok (Q3 with split 4). The README credits the idea to ncdrone/rustane. — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **FMA dequant:** `(nibble*scale+bias)*x` is rewritten as `fma(nibble, scale*x, bias*x)`, giving +12% tok/s. — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **Failed techniques:**

| Technique | Result | Reason given |
|---|---|---|
| F_RDADVISE prefetch | net 0% | "SSD DMA slows GPU -73%" |
| Temporal expert prediction | -18% | 25% hit rate |
| MLP routing predictor | 31% accuracy | worse than temporal |
| mmap expert files | -5x | page-fault overhead |
| Spin-poll GPU wait | -23% | CPU thermal competes with GPU |
| LZ4 expert compression | -13% | decompress overhead |
| GPU LUT dequant | -2% | |
| MTP speculative decoding | break-even | "MoE I/O scales per token" |

  — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **Numbers.** All are for Qwen3.5-397B-A17B with K=4, so none are on small Macs.
  - M3 Max 48 GB: 4.36 tok/s with 4-bit FMA, 5.74 with 2-bit (2-bit breaks JSON/tool calling).
  - M5 Max 128 GB: 12.9 tok/s (Q3 GGUF + split 4), 14.5 (2-bit).
  — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **tayoun/flash-moe** adapts the approach to 35B-A3B on a 16 GB M4. Its additions are `tg128` matvec kernels, encoder coalescing to cut launch and sync overhead, and kernel fusion. The README does not describe its I/O. — [repo](https://github.com/tayoun/flash-moe)

### Inferences
- Candidates to port if we don't already have them:
  - cache-io-split (several page-aligned preads per expert so the NVMe queue stays deep),
  - the FMA dequant form in our 2-3-bit Metal mul_mat_id kernels,
  - encoder/command-buffer coalescing.
- The finding that prediction does not pay off contradicts AiiStream (+72.6%) and Edge0 (+59%); see Q5. One possible explanation: on a 3B-active model, compute per layer is short, which changes the trade-off. This is not verified.

### Gaps
- The tayoun repo's `docs/optimization-experiments-q4.md` and `paper/flash_moe.pdf` were not read.

## Q4. ik_llama.cpp on Metal

### Takeaway
ik_llama.cpp has MoE-specific work on Metal: "much faster MoE implementation on Metal" (PR 307, April 2025) and a later Metal PR 475. However, SER (smart expert reduction, `-ser`) and the fused-MoE (`-fmoe`) gains are documented for CPU and CUDA, and I found no Apple Silicon benchmarks. Its README lists fused delta-net for Qwen3-Next and Qwen3.5-MoE, but Metal coverage is unconfirmed. I found no evidence of Qwen4 support.

### Cited Findings
- The changelog lists 2025-04-03 "Much faster MoE implementation on Metal" (PR 307) and 2025-03-01 "Smart Expert Reduction" (PR 239). Later SER fixes were CPU/CUDA only. — [ik_llama.cpp mirror](https://github.com/RodriMora/ik_llama.cpp)
- The fork README lists fused delta-net for Qwen3-Next/Qwen3.5-MoE. The backend is unstated. — [NHClimber87 fork](https://github.com/NHClimber87/ik_llama.cpp)
- A user on a 24 GB M4 Pro runs large MoEs with ik_llama.cpp's `--cpu-moe` and says prompt processing is the bottleneck. No tok/s figures are given. — [llama.cpp #19825](https://github.com/ggml-org/llama.cpp/issues/19825)
- A Hugging Face guide says ik_llama "may be slower than mainline" in some cases and recommends `llama-sweep-bench`. — [HF blog](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
- Mainline llama.cpp already has a fused Metal gated-delta-net kernel (chunked GDN, #20340). — [b8299 release note](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8299)

### Inferences
- Switching to ik_llama.cpp would lose Qwen4 support and our direct-I/O and moe-cache patches, with no evidence of a Metal gain. SER (dynamically dropping low-weight experts) is the one idea worth porting as an opt-in, quality-trading knob. It is conceptually similar to the K=6 setting in tayoun/flash-moe.

### Gaps
- No measured ik_llama Metal vs mainline numbers for any A3B MoE.

## Q5. Other engines: PowerInfer, SmallThinker, KTransformers, LM Studio/Ollama, 2026 Metal-native engines, and techniques worth porting

### Takeaway
I found no Mac results for PowerInfer/PowerInfer-2, SmallThinker, or KTransformers. The 2026 Apple-relevant newcomers are AiiStream, Edge0/edge0-strata, MoEShift, mira-core, expert-sniper, MLX-Flash, nvspool, and flash-moe forks. Their portable ideas:
- next-layer expert prediction with early reads (exact routing),
- a trained prerouter (needs fine-tuning),
- GPU keepalive,
- I/O-compute overlap.

### Cited Findings
- **KTransformers** reports about 26 tok/s for SmallThinker-21BA3B bf16, but on a dual-socket CPU, a consumer GPU, and about 220 GB DRAM. That is not a Mac. — [KTransformers doc](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/SmallThinker_and_Glm4moe.md)
- **AiiStream:** predicts the next layer's experts from signals the model already computes and reads them early. A misprediction just falls back to an on-demand read. It reports being 72.6% faster than plain SSD streaming. On 16 GB, the macOS file cache held about 8.9 GB and served about 91% of expert bytes. Reads go "directly into GPU-usable memory with no extra copies". — [repo](https://github.com/apirathaiya/aiistream-q3.6); [HF post](https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775)
- **Edge0:** the prerouter predicts routing one token ahead so disk reads overlap with compute. A summary claims up to +59% decode. — [AI Weekly](https://aiweekly.co/alerts/autoarks-edge0-serves-35b-moe-from-ssd-at-20-toks-on-24gb-mac)
- **jerryjokesalot's CPU benchmark** in the llama.cpp discussion (M1 Air 16 GB, f16 experts):
  - Decode goes from 1.53 tok/s at a 0% cache hit rate to 4.46 tok/s at 100%.
  - Pipelining helps at a 75% hit rate (3.81 pipelined vs 2.92 sequential).
  - Calibrated pinning gives a 42% hit rate, rising to 56% with LRU.
  — [llama.cpp #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- In the same discussion, koren1712 (CUDA) measured 16 MiB overlapped reads at 2.80 GB/s, compared with 377 MB/s through mmap paging. — [llama.cpp #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)
- Ollama/LM Studio estimates for Qwen3.5-35B-A3B on 16 GB Macs are extrapolations, not streaming measurements: "~25-35 tok/s MLX / ~15-18 Ollama" estimated for an M1 Pro 16 GB, and "22 tok/s on 16 GB M4". — [insiderllm](https://insiderllm.com/guides/qwen35-mac-mlx-vs-ollama/); [techplained](https://www.techplained.com/qwen-3-5-apple-silicon)

### Inferences
- **Port first:** next-layer expert prediction with speculative reads into our `--moe-cache-mib` slots. Use the router logits of layer L+1 computed from layer L's residual, or a similar cheap proxy, and keep exact routing with fallback reads. This is the one technique two independent 2026 projects credit with large gains on 3B-active models. flash-moe's negative result was on a 17B-active model with temporal/MLP predictors, so measure before and after on the M2.
- **Cheap wins to test:**
  - cache-io-split chunked preads,
  - the FMA dequant form,
  - GPU keepalive (keep the GPU clock up during I/O waits),
  - avoiding spin-polling waits.
- **Quality-trading options:** reduce top-k from 8 to 6 (tayoun) or use SER. Only adopt with a perplexity check.

### Gaps
- No PowerInfer-2 or "LLM in a flash" open implementation with Mac numbers was found in this search budget.
- The "BaseRT", "saragossa" and "Lumen" engines named in the assignment were not found.
- MoEShift's absolute date and code details were not verified.
