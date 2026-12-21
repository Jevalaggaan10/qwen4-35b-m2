# Expert prediction/prefetch and removing per-layer host sync in GPU MoE offload (Apple Silicon / Metal focus)

Research date: 2026-12-14. 15 web tool calls. Some third-party aggregator pages (mindpattern.ai, kartalio, runaihome) surfaced in search but were NOT fetched or relied on; their PR numbers conflict with each other. Every number below comes from a fetched primary page unless flagged.

Our baseline arithmetic (inference, not sourced): 15.5 tok/s = 64.5 ms/token; 35% GPU idle ≈ 22.6 ms/token; / 26 CPU-side MoE layers ≈ 0.87 ms per sync. This matches an independent 16 GB Metal laptop measurement of ~0.8 ms per layer sync (BigMoeOnEdge #381, below).

## 1. Expert prediction ahead of the router: accuracy for fine-grained MoEs (128-256 experts, top-8)

### Takeaway
For fine-grained top-8 models (Qwen3-30B-A3B class, the closest proxy to Qwen4-35B-A3B), next-layer prediction reaches about 85-90% recall when you prefetch about 8 candidates. Recall@4 is only about 49%, and recall@10-12 about 86-95%. Same-layer "pre-attention" prediction is much better (92-95% exact match). The only measured run on Apple Silicon/unified memory found that prefetching from a next-layer router predictor made decode slower, because wasted reads competed with demand reads.

### Cited Findings
- **Speculating Experts (arXiv 2603.19289, Mar 2026).** Parameter-free next-layer prediction from a "quasi-hidden state" (layer-normalized sum of the default vector and the post-attention residual), plus a small distilled estimator for high-drift early layers. Qwen3-30B-A3B (48 layers, 128 experts): recall@k about 90% on average beyond the early layers; the estimator reaches about 90% average hit rate after 4M training tokens. GPT-OSS-120B/20B estimator hit rates are 83% and 88%. — [arXiv 2603.19289](https://arxiv.org/html/2603.19289)
  - It executes the *predicted* experts with router weights and does not re-fetch on a miss, so the sync is truly removed. The quality cost is large on Qwen3-30B-A3B: Router-PF averages 0.641 vs 0.817 baseline (GSM8k 0.576 vs 0.950). The estimator variants recover only part of it (Est-PF 0.750, Hybrid-PF 0.766). GPT-OSS models mostly keep accuracy (120B: 0.857 vs 0.849). — [same](https://arxiv.org/html/2603.19289)
  - Speedup: 9-14% lower TPOT for Qwen3-30B-A3B on an A6000 over PCIe 4.0, where copies are 84-88% of TPOT; 5-8% on A100 and GH200. — [same](https://arxiv.org/html/2603.19289)
- **SpecPrefetch (arXiv 2607.24787, v2 30 Jul 2026).** Low-rank adapter per adjacent layer pair, distilled (KL loss) from the frozen router. It is used only to start async transfers; the native router still decides, so outputs are unchanged and a misprediction just becomes an on-demand miss. — [arXiv 2607.24787](https://arxiv.org/html/2607.24787v2)
  - Qwen3-VL-30B-A3B (K=8): R@4 ≈ 48.7-49.5, R@8 ≈ 85.6-89.4, R@10 ≈ 92.3-95.5, next layer only (no L+k lookahead reported). The FATE baseline gets R@8 of 81.2-85.0; ProMoE and Draft Model are generally below SpecPrefetch. — [same](https://arxiv.org/html/2607.24787v2)
  - Hardware: Snapdragon 8 Elite with a 4-bit DeepSeek-VL2-Tiny. Cold NVMe throughput rose from 3.753 to 4.055 tok/s (+8.1%); +15.4% on slow storage; about +20% on slow UFS. Throughput peaked at a prefetch budget of M_max=8 and fell at larger budgets. — [same](https://arxiv.org/html/2607.24787v2)
  - Key limit: the overlap window (layer L+1 exec time minus prediction time) fits only about 2 expert transfers on Qwen3-VL. Top-8 demand exceeded the window in 89% of events. — [same](https://arxiv.org/html/2607.24787v2)
- **Pre-Attention Expert Prediction (arXiv 2511.10676, 10 Nov 2025).** A predictor (two linear layers) on the *same* layer's pre-attention normalized activations runs in parallel with attention, so it predicts layer L's experts one attention block early rather than a full layer early. — [arXiv 2511.10676](https://arxiv.org/html/2511.10676v1)
  - Qwen3-30B-A3B (128 experts, top-8): 94.69% exact match, 98.81% with over-provisioning, 99.55% top-1 (architecture 1). DeepSeek-V2-Lite: 93.03 / 98.65 / 98.85%. — [same](https://arxiv.org/html/2511.10676v1)
  - Prior-art numbers quoted in the paper: FATE 78.8% (97.2% when loading all experts above a confidence threshold); DuoServe-MoE 54-67% top-2 accuracy on Mixtral; SP-MoE about 70-90% per layer; HOBBIT cache hit rate about 55% on Mixtral/Phi-MoE. No end-to-end speedup is reported, only I/O savings (0.66 vs 2.01 ms/token loading on a V100, compared with FATE). — [same](https://arxiv.org/html/2511.10676v1)
- **PreScope / LLaPor (arXiv 2509.23638, Sep 2025):** search snippet only, reporting top-4 prediction accuracy over 90%. Not fetched, so unverified. — [arXiv 2509.23638](https://arxiv.org/html/2509.23638v1)
- **Prefetch-Steered Routing (arXiv 2610.34721, late 2026):** "deterministic cache-aware expert selection" for offloaded MoE decoding. The PDF could not be parsed, so its content is unverified. — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)
- **Apple Silicon, measured negative result (Air-crypto/moe-ssd-streaming, llama.cpp patch e8906e6, 2026-11-25).** M5 Max 128 GB, DeepSeek-V4.1-Flash (384 experts, top-6). Applying the next layer's router to the current layer's input matched 70.9% of the next layer's experts at top-6 and 85.8% at top-12. Prefetch made decode *slower*: 7.3-8.1 tok/s (k=6) and 6.5-7.7 (k=8), vs 8.9-9.9 without. Only 28-41% of prefetched experts were used. Routing history alone caught only 3-25% of misses. — [moe-ssd-streaming](https://github.com/Air-crypto/moe-ssd-streaming)
- **Apple Silicon, flash-moe (danveloper; M3 Max 48 GB, 17.5 GB/s SSD).** Failed attempts:
  - temporal expert prediction: -18% (25% hit rate);
  - MLP routing predictor: 31% accuracy;
  - F_RDADVISE prefetch: net 0%, because SSD DMA slowed the GPU by 73%;
  - speculative early routing: -38%.
  - README quote: "On Apple Silicon, SSD DMA and GPU compute share the same memory controller and cannot be profitably overlapped."
  — [flash-moe](https://github.com/danveloper/flash-moe)

### Inferences
- For a top-8/256 model, about 85-90% recall needs about 8-10 prefetched candidates per layer. With about 1 MB per 2-3-bit expert (2048×512×3 matrices at about 2.7 bpw; my estimate), that is about 8-10 MB per layer per token from NVMe at 3.4 GB/s, or about 2.5-3 ms per layer. This is much longer than one layer's GPU compute (about 1.6 ms at 64.5 ms/40 layers). So SSD prefetch cannot hide behind one layer on this machine. It only helps if prefetch targets *DRAM-resident (page-cache) experts being copied into GPU cache slots*, or if most misses are already page-cache hits.
- Our ~64 GB/s shared memory controller makes wasted prefetch costly: the flash-moe and Air-crypto results both point to bandwidth contention. Restrict prefetch to high-confidence candidates (for example, the top 2-4 predicted experts not already cached). SpecPrefetch's own window analysis also says only about 2 transfers fit.
- Speculative execution of predicted experts (2603.19289) is the only prediction method that fully *removes* the sync. Its quality cost on Qwen3-30B-A3B (GSM8k 0.95 to 0.58) makes it unacceptable on a model that is already 2-3-bit quantized.

### Gaps
- No primary-source accuracy numbers were fetched for ProMoE, AdapMoE, HOBBIT (beyond the 55% hit rate), MoE-Infinity, Fiddler, ExpertFlow, Klotski, MoE-Lightning, DAOP or Pre-gated MoE. These are mostly 2024 work on coarse Mixtral-style 8-expert MoEs and are less relevant to top-8/256.
- No L+2/L+k lookahead accuracy for 256-expert top-8 models was found. No published predictor results exist for Qwen4 or for Gated DeltaNet hybrids.
- No paper was found that reports prediction-driven prefetch on M-series *base* chips (64-100 GB/s).

## 2. Using prediction to pipeline slot planning / prefetch with GPU compute (overlap rather than remove)

### Takeaway
Prediction-driven prefetch gives modest gains on discrete GPUs: 5-14% (Speculating Experts) and 7-20% on mobile (SpecPrefetch). It was neutral or negative in the two Apple unified-memory experiments found. A simpler, unpredicted "read-ahead" lever gave +13% on a 16 GB unified-memory laptop in one fork. The sync is overlapped, not removed: the router of layer L still gates execution of layer L.

### Cited Findings
- SpecPrefetch overlaps transfers for layer L+1 with layer L's MoE FFN. ReadyRecall rose from 23.4% to 91.7% at a matched budget (M_max=8), for +6.97% throughput on cold NVMe and +15.43% on slow storage. — [arXiv 2607.24787](https://arxiv.org/html/2607.24787v2)
- Speculating Experts: 9-14% TPOT reduction on an A6000/PCIe4 (Qwen3-30B-A3B); 5-8% on A100/GH200. — [arXiv 2603.19289](https://arxiv.org/html/2603.19289)
- BigMoeOnEdge PR #741 (llama.cpp fork, Nov 26 2026; landed as f4dbfb8 in 0.51.0): "Prefetch (read-ahead): +13% on the unified-memory laptop, -8% on the PCIe card". The planner arms it only where the cache is filled in place. The laptop's absolute tok/s for this lever is not given. — [BigMoeOnEdge #741](https://github.com/Helldez/BigMoeOnEdge/pull/741)
- llama.cpp RFC #28248 (persistent expert slot pool, Sep 2 2026) explicitly lists "no prefetch" as future work and says the pool "cannot know the next layer's routing". — [Discussion #28248](https://github.com/ggml-org/llama.cpp/discussions/28248)
- Upstream llama.cpp's PR #21067 (`--prefetch-weights`), as characterized in RFC #28248: moved 2.06× the bytes for +47.8% TTFT, so it was not adopted as-is. — [Discussion #28248](https://github.com/ggml-org/llama.cpp/discussions/28248)
- flash-moe overlaps differently: the expert forward of layer L ("CMD3") is submitted without waiting, so the GPU runs it while the CPU prepares the next layer. Per-layer budget at 4-bit on an M3 Max:
  - attention/delta-net 1.22 ms (GPU)
  - o_proj/norm/routing/shared expert 0.55 ms (GPU)
  - CPU top-K 0.003 ms
  - pread of K=4 experts 2.41 ms (SSD)
  - expert forward 0.04 ms to encode, deferred
  Decode is 4.36 tok/s at 4-bit and 5.74 at 2-bit. — [flash-moe](https://github.com/danveloper/flash-moe)

### Inferences
- The cheapest overlap that needs no predictor and no quality change is a **deferred-commit split**, as in flash-moe. Split each MoE layer into (a) router + shared expert, committed and waited on, and (b) routed experts + combine + next layer's attention/DeltaNet, committed *without* waiting. The CPU then does slot planning and miss reads for layer L while the GPU still runs the shared expert. Today the GPU idles between "router done" and "next split begins". Moving the shared expert (and any other router-independent work) after the readback point fills part of that gap.
- With a high hit rate, most of the ~0.87 ms per sync is fixed overhead: command-buffer commit/wait latency plus CPU planning, not I/O. Batching or eliminating commits therefore matters more than prediction.

### Gaps
- No published end-to-end measurement of predicted-slot pre-planning on Metal with a mostly-resident cache (our regime, where most misses are page-cache hits).

## 3. Metal-side techniques for a GPU-driven lookup (ICB, argument buffers, residency sets, shared events, fixed slot pool)

### Takeaway
The proven building block is a **fixed slot pool plus an expert-to-slot map table consumed in-graph via get_rows** (RFC #28248). Only the table update needs the host. On a 16 GB unified-memory Mac, replacing the per-layer sync with a Metal shared-event "host call" was measured 8% *slower*. Upstream llama.cpp's in-graph miss handling remains CUDA-only. No upstream Metal-specific moe-cache sync-removal PR was found.

### Cited Findings
- **llama.cpp `docs/moe-cache.md` (master):**
  - `--moe-cache-mib` keeps the most-used host experts in device memory for small batches.
  - In-graph lookup: "with the CUDA backend and host experts in pinned memory (`-lm none|mlock|dio`), batches of up to 8 tokens check the cache and copy missing experts on the device within the graph, without a round trip to the host per layer." It is not used with a CPU share or with mmap'd experts; `LLAMA_MOE_CACHE_IN_GRAPH=0` disables it. Metal is not mentioned, and no rationale for CUDA-only is given.
  - iOS direct I/O uses F_NOCACHE with a 64 MiB staging buffer.
  - The doc notes that mmap page faults upload "one at a time, far below the speed of the disk".
  — [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- **RFC #28248 slot pool (Sep 2026):**
  - Expert IDs are remapped to slot IDs through a per-tensor map table applied with `ggml_get_rows`; "no new ggml op and no backend-specific code". The scheduler reads IDs back in each split's prologue, updates the LRU, issues async copies for misses and rewrites the table.
  - Stated limitation: "one ids readback sync per offloaded MoE layer per token", described as "cheap when hits dominate".
  - RTX 4090 decode: 11.55 to 21.21 tok/s (+84%) at N=64 slots. PPL 3.3096 vs 3.3262 (no quality loss).
  - A Metal bug caused silent all-zero routing until the pool owned its device copy of the table. Tests were on Metal with an AMD dGPU, not Apple Silicon.
  — [Discussion #28248](https://github.com/ggml-org/llama.cpp/discussions/28248)
- Parallel design: PR #27861, a GPU-resident LRU cache for host-offloaded MoE experts (csantiago78, opened Aug 28 2026, dual-chain design; `--moe-expert-cache-inserts` caps uploads per layer per step). — [PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861); [Discussion #28248](https://github.com/ggml-org/llama.cpp/discussions/28248)
- Disk streaming of routed experts: PR #25294. A Metal follow-up comment there reports a Metal OOM at a 30 GB cache (search snippet only). — [PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294)
- Feature request for a two-tier GPU+RAM expert cache: issue #20757. — [Issue #20757](https://github.com/ggml-org/llama.cpp/issues/20757)
- **BigMoeOnEdge #381 / #741 (16 GB unified-memory laptop, Metal):**
  - Without the streamer, the device-side expert cache held about 19 tok/s, roughly 33 ms per token or about 0.8 ms per layer, attributed to one device sync per layer so the host can read the expert selection. — [PR #381](https://github.com/Helldez/BigMoeOnEdge/pull/381) (search-snippet level; page not fetched)
  - The "host call" lever, which carries the lookup "through a shared event between graph segments" (MTLSharedEvent) instead of a full sync, measured "-8% on the laptop ... +2% on the card"; the planner does not arm it.
  - Headline: Qwen3.8-Flash-Next Q2_0 (62 GB file) at 13.6-13.9 tok/s, vs 3.6-6.3 streaming on the CPU cores.
  — [PR #741](https://github.com/Helldez/BigMoeOnEdge/pull/741)
- **Unified-memory slot fill (Air-crypto):** when cache banks are CPU-visible Metal shared buffers, SSD reads land directly in slots: "no staging copy and no upload call". Decode rose from 6.3-7.6 to 8.9-9.9 tok/s. Reads and GPU compute still run strictly serially. Decode time splits into about 54% SSD wait, 35% GPU wait and 5% at cache lookups. — [moe-ssd-streaming](https://github.com/Air-crypto/moe-ssd-streaming)
- Other Apple projects with slot banks: Anemll/ds4-ssd (`--moe-slot-bank N`, `--moe-prefetch-topk`, `DS4_FLASH_MOE_DECODE_PREFETCH_SHARED_DOWN`; the README does not describe sync or overlap and gives no numbers; it warns that large slot banks "can consume enough memory bandwidth and residency budget to collapse decode throughput"); Jakevin/moe-offload (per-layer LRU for MLX and llama.cpp; the README says stock Metal lacks a kernel for 9 active experts, needing a patch and `-ub 31`). — [ds4-ssd](https://github.com/Anemll/ds4-ssd); [moe-offload](https://github.com/Jakevin/moe-offload)

### Inferences (design options for llama.cpp Metal on M2 16 GB, ranked by my estimate of payoff/effort)
1. **Port the in-graph lookup to Metal in a "hits-in-graph, misses-deferred" form.** The slot table (expert to slot, or -1) is device-resident; on unified memory a shared buffer is CPU-writable with no upload. A tiny Metal kernel maps router ids to slots. For hits, the mul_mat_id kernel reads slot weights. For misses, either (a) read the expert *directly from its host location*, or (b) skip and renormalize (approximate).
   - Option (a) needs the GPU to address host experts, which is exactly the wiring problem (6.7 GiB) on 16 GB. One workaround is to wrap only a bounded *staging ring* of pread'd buffers with newBufferWithBytesNoCopy, not the whole mmap (ds4 #638 evidence below).
   - Effort: high (new Metal op or kernel changes in ggml-metal plus scheduler changes). Attacks the bottleneck directly.
2. **Batch syncs: CPU worker on MTLSharedEvent.** Encode layer L+1's command buffer up-front with `encodeWait(event, value)`. The GPU signals after the router; a CPU thread `notifyListener` callback plans slots and preads misses into shared-memory slots, then signals. This removes commit/encode latency from the critical path but not the dependency.
   - Measured -8% in one 16 GB laptop implementation (#741). Treat it as unpromising unless the CPU-side work is made very cheap. Effort: medium.
3. **Move router-independent work (shared expert, plus DeltaNet/attention input-proj prep where legal) after the readback point** so the GPU has work during CPU planning (flash-moe deferred-CMD3 pattern). Effort: low-medium, in graph split ordering. Partial attack on the bottleneck.
4. **Make more layers fully GPU-resident and cut the number of CPU-side MoE layers** (each removed layer removes one sync, about 0.87 ms). For example, at 2-bit or with smaller cached sets, shrink 26 toward fewer layers. Effort: low; likely the best quick win (not researched here).
5. **Cache-aware routing / skip-rank** (`LLAMA_MOE_SKIP_RANK` in Air-crypto; Prefetch-Steered Routing 2610.34721): substitute or drop missed low-weight experts so no miss blocks. With a 100% "hit by construction" policy, lookup can be done fully on the GPU from a device table, removing the sync entirely. This is approximate and has a quality cost; Air-crypto keeps it off by default.
- On Metal APIs (unverified background knowledge; NOT confirmed by a fetched source this session): MTLIndirectCommandBuffer can encode compute dispatches GPU-side but not blit copies, so it cannot by itself perform miss uploads. MTLResidencySet (macOS 15+) controls residency of whole allocations, not page-level demand paging. Neither provides GPU-initiated demand loading from a file.

### Gaps
- No upstream ggml-org/llama.cpp PR or issue specifically porting LLAMA_MOE_CACHE_IN_GRAPH or `--moe-cache-mib` sync removal to Metal was found. A search for ggml-metal `get_host_buffer_type` / Metal host-buffer PRs was not completed within the tool budget.
- No public measurement found of an ICB-based or argument-buffer-based MoE lookup on Apple GPUs.
- The trailing 2% of the RFC #28248 discussion was not read.
- Not fetched this session, but listed in the project's own CLAUDE.md as reference repos and worth reading next:
  - llama.cpp discussion #23324 ("expert slot pool + MTLSharedEvent PoC"): direct prior art for option 2.
  - azerozero/saragossa ("one command buffer per token, Qwen 35B-A3B MoE in Rust/Metal"): if it really encodes a whole token in one command buffer, it must resolve expert lookup GPU-side or keep all experts resident. Check how.
  - jerryjokesalot/tinygiant (calibration-pinned expert residency on 16 GB M1).

## 4. Can the Apple GPU read mmap'd CPU memory without wiring it? (bytesNoCopy, page faults, heaps)

### Takeaway
Wrapping memory with newBufferWithBytesNoCopy requires page alignment, and in practice the driver *wires the entire wrapped range at first GPU use*, not just the touched pages. An 8 GiB mmap view grew wired memory by 8-10 GiB when only 2 GiB was touched. Bounded pread-filled slot buffers grew it by ≤0.8 GiB. The GPU does not demand-page file-backed memory in a usable way, so on 16 GB the design must be "bounded slot pool + CPU pread", which is what llama.cpp already does.

### Cited Findings
- Apple reference: the bytesNoCopy pointer must be a "page-aligned pointer to the starting memory address". Apple forum guidance says to use vm_allocate or mmap, not malloc. — [Apple docs makeBuffer(bytesNoCopy:)](https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)); [Apple forum 725994](https://developer.apple.com/forums/thread/725994)
- **antirez/ds4 issue #638 (Aug 1 2026; M4 Max 128 GB, macOS 26):**
  - "Metal wires entire mmap-backed model views on first GPU use". Wired memory rose from 3.4 GiB at rest to 65.2 GiB at first decode use (20.25 GiB of views).
  - Repro: 2 MiB-aligned pread slot buffers wrapped with bytesNoCopy gave wired +0.83 / -0.01 GiB. One bytesNoCopy over an 8 GiB mmap gave +10.32 / +8.22 GiB, for the same 2 GiB of scattered reads.
  - Other runtimes cited as avoiding mapping: TurboFieldfare (Swift/Metal, bounded slot pool + parallel pread).
  — [ds4 #638](https://github.com/antirez/ds4/issues/638)
- Metal defines an `MTLCommandBufferError.pageFault` error code, which suggests a GPU page fault is surfaced as a command-buffer error rather than transparently serviced (doc page found in search, not fetched). — [Apple docs pageFault](https://developer.apple.com/tutorials/data/documentation/metal/mtlcommandbuffererror-swift.struct/pagefault.md)
- macOS's GPU "wired collector" can evict allocations not declared to current encoders, causing stalls while they fault back. Declaring a residency set avoids it; `iogpu.disable_wired_collector=1` is an undocumented diagnostic workaround (Unreal forum, anecdotal). — [Unreal forum](https://forums.unrealengine.com/t/mac-metal-gpu-memory-taken-out-of-residency-mid-game-every-pass-slows-5-10x-for-30-120-s-per-encoder-residency-metalcommandencoder-residency-caching-broken/2874692)
- flash-moe: mmap for expert files was "-5x" ("Per-page fault overhead on cold data"); F_NOCACHE helped only the 2-bit path (+3%). — [flash-moe](https://github.com/danveloper/flash-moe)

### Inferences
- An "Apple unified-memory host buffer" that lets Metal kernels read all 6.7 GiB of CPU-side experts in place is not viable on 16 GB: the whole wrapped range gets wired. A CUDA-style in-graph miss path is only possible against a *bounded* staging ring (for example 64-256 MiB of bytesNoCopy slots filled by pread), which brings back a CPU step for misses.
- Sparse heaps / placement heaps: no evidence found that they enable file-backed demand paging on Apple GPUs (gap).

### Gaps
- No authoritative Apple statement (WWDC or docs) found saying explicitly "Apple GPUs do not service page faults on non-resident memory". The evidence is indirect (ds4 #638, the pageFault error code).
- Sparse textures/heaps (MTLSparse*) are not researched for buffers. They target textures and are unverified here.

## 5. How Apple-side projects (flash-moe, MLX offload, others) schedule streaming without per-layer stalls

### Takeaway
None of them eliminates the per-layer stall. They all run router → CPU top-k → parallel pread → expert forward serially per layer, and hide only what they can: a deferred commit of the expert forward (flash-moe), direct reads into shared-memory slots (Air-crypto), and page-cache reliance. Both teams that tried prediction-based prefetch on Apple Silicon abandoned it (-18% to -38% in flash-moe; slower in Air-crypto).

### Cited Findings
- flash-moe per-layer serial chain with deferred CMD3 and parallel pread of K=4 experts (2.41 ms of the 4.28 ms layer at 4-bit). It relies on the OS page cache (about 35 GB, 71% hit) with no custom cache. 4.36 tok/s at 4-bit and 5.74 at 2-bit on an M3 Max 48 GB running Qwen3.5-397B-A17B. — [flash-moe](https://github.com/danveloper/flash-moe)
- Forks and derivatives: tayoun/flash-moe ("35B MoE at 10+ tok/s on a $600 Mac mini", C/Metal; README not fetched); moeflux (Rust, fixed RAM hot tier); Anemll/flash-moe (M5 Max). — [tayoun/flash-moe](https://github.com/tayoun/flash-moe); [moeflux](https://github.com/transybao1393/moeflux); [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- MLX: ssd-moe/deepseek-v4-flash-mlx (custom MLX offload engine, about 4.5-5 tok/s on 48 GB, from the search snippet); agastya-choudhary123/moe-stream; the omlx issue #986 requests Flash-MoE-style streaming. — [deepseek-v4-flash-mlx](https://github.com/ssd-moe/deepseek-v4-flash-mlx); [moe-stream](https://github.com/agastya-choudhary123/moe-stream); [omlx #986](https://github.com/jundot/omlx/issues/986)
- Air-crypto llama.cpp patch: 16 reader threads read all misses of a layer at once, directly into shared-buffer slots; strictly serial with compute. — [moe-ssd-streaming](https://github.com/Air-crypto/moe-ssd-streaming)

### Inferences
- The tayoun/flash-moe "35B MoE 10+ tok/s on a Mac mini" claim is the closest comparator to our 15.5 tok/s, but it is unverified (README not fetched). Our llama.cpp setup is already ahead of the reported Apple streaming engines on a comparable model class.
- Best evidence-backed direction for our bottleneck: reduce the *number* and *fixed cost* of syncs: fewer CPU-side layers, cheaper planning, deferred commits that let router-independent GPU work fill the gap. Predictive SSD prefetch is the weakest direction on base-M2 bandwidth.

### Gaps
- No MLX-core (ml-explore) built-in expert offload with a documented scheduler was found.
- No GPU-idle percentage was published by any Apple project besides Air-crypto's 35% GPU / 54% SSD wait split.
