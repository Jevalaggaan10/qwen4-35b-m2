# Sources

Every paper, repo, PR, doc and post this project took ideas or numbers from, grouped by what we used it for.
Step IDs (E0NN, T##) point to [PLAN.md](PLAN.md). Longer write-ups: [reports/](reports/).

Trust labels: **[measured here]** = we reproduced it on this M2 · **[read]** = full text read · **[abstract]** = only abstract/snippet seen · **[vendor]** = project's own claim, not independently verified.

Keep this file current: whenever a new source shapes a decision, add it under the right section with the step it fed.

---

## 1. Starting points

| Source | What we took | Step |
|---|---|---|
| X post by @redp314 — https://x.com/redp314/status/2130027338125721705 | The goal: Qwen4-35B-A3B + 20B engram on a phone NPU, engram streamed from storage | inspiration |

## 2. Model and quantization

| Source | What we took | Step |
|---|---|---|
| Unsloth Qwen4-35B-A3B GGUF — https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | The model file we run (UD-Q2_K_XL + IQ4_NL engram), SHA-256 checked | downloads |
| Unsloth docs — https://unsloth.ai/docs/models/Qwen4-35B-A3B , https://unsloth.ai/docs/models/qwen4 | Quant sizes, KLD and accuracy table (Q2_K_XL 0.093 KLD / 94.8; IQ2_M, IQ2_S, IQ2_XXS, IQ1_M …), sampling settings | §2, E019, E022 |
| Unsloth Qwen3.5 GGUF benchmarks — https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks | Unsloth vs other quantizers at low bits (predecessor model) | research |
| ikawrakow on IQ quants on Apple — https://github.com/ggml-org/llama.cpp/discussions/5617 | IQ formats unpack slowly on pre-M4 Apple GPUs | E007 / research |
| Per-quant speed benchmarks (M1 Max) — https://beebopkim.github.io/2024/03/09/Benchmarks-for-lots-of-quantization-types-in-llama-cpp | Below ~3 bits, smaller files don't decode faster on Apple | research |
| Apple Silicon llama.cpp performance thread — https://github.com/ggml-org/llama.cpp/discussions/4167 | Per-chip tok/s reference | §1 |
| ik_llama.cpp trellis quants on Metal — https://github.com/ikawrakow/ik_llama.cpp/pull/475 | IQ*_KT exist only in the fork; no Metal speed win | research (not used) |
| EXL3 README — https://raw.githubusercontent.com/turboderp-org/exllamav3/master/README.md | EXL3 is CUDA-only | research (not used) |
| MoE quant papers [abstract]: MxMoE https://arxiv.org/abs/2505.05799 · MoPEQ https://arxiv.org/abs/2509.02512v1 · MiLo https://arxiv.org/abs/2504.02658v1 · EAQuant https://arxiv.org/html/2506.13329v2 · NatScale https://arxiv.org/pdf/2610.20353 · Q-Strata https://arxiv.org/pdf/2608.30564 | Per-expert mixed precision exists in papers, not in GGUF tooling | research (not used) |
| Liu, routing-guided expert bit allocation on Qwen3.6-35B-A3B — https://arxiv.org/abs/2610.20826 | Per-layer routing-guided bits ≈ no better than random at ~2.7 bits | research (not used) |

## 3. Engine: llama.cpp

| Source | What we took | Step |
|---|---|---|
| llama.cpp — https://github.com/ggml-org/llama.cpp (master @ 758aae5, 2026-12-10) | Base engine, Metal backend, server, bench, perplexity, quantize, imatrix | all |
| Qwen4 support, PR #33626 | Model arch, `--ple` engram file, recommended `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on` | E001 |
| MoE cache doc — https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md | `--moe-cache-mib`, `--moe-cache-cpu-share`, in-graph lookup is CUDA-only | **E005 [measured here]**, E010 |
| Expert slot pool + MTLSharedEvent RFC — https://github.com/ggml-org/llama.cpp/discussions/23324 | Slot-pool design (13 tok/s on M1 Pro 16 GB) — turned out to be merged as the MoE cache | **E005** |
| In-graph slot remap RFC — https://github.com/ggml-org/llama.cpp/discussions/28248 | Still one id readback per offloaded MoE layer; Metal untested | E010 |
| Gated DeltaNet op, PR #19504; Metal kernel, PR #20361 (release b8299 — https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8299) | DeltaNet already fused on Metal → T10 skipped | E006 |
| DFlash block drafter, PR #22105 — https://github.com/ggml-org/llama.cpp/pull/22105 | Exists; no Qwen4 drafter | research (not used) |
| Other llama.cpp threads consulted: PR #19164, #25294, #27861 (https://github.com/ggml-org/llama.cpp/pull/19164 , /25294 , /27861); issues #19366, #19528 (no `--moe-topk`, closed), #19825, #20354, #20757, #23752 (MTP slowdown) | Context for flags, MoE top-k, MTP | research |
| Speculative decoding docs (mirror) — https://git.petrovv.com/nikola/llama_cpp/src/commit/0d0764dfd257c0ae862525c05778207f87b99b1c/docs/speculative.md | `ngram-mod` settings for MoE (`--spec-ngram-size-n 24 --draft-min 48 --draft-max 64`) | E015 |
| MoE offload guide — https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide | `-ot` / `--n-cpu-moe` placement practice | E001, E006 |
| Expert-count override guide — https://huggingface.co/DavidAU/How-To-Set-and-Manage-MOE-Mix-of-Experts-Model-Activation-of-Experts | `--override-kv *.expert_used_count` | E016 |

## 4. Concepts we adopted (and where they came from)

| Concept | Source | Result here |
|---|---|---|
| Flash attention on Metal | llama.cpp | **E002 kept** (+11% decode, +34% at 16K) [measured here] |
| Raise GPU wired-memory cap (`iogpu.wired_limit_mb`) | common Apple Silicon practice; llama.cpp community | E003: neutral alone, needed for E005/E006 |
| F_NOCACHE `pread` expert reads, parallel, page-aligned (T1/T2) | danveloper/flash-moe — https://github.com/danveloper/flash-moe ; llama.cpp MoE cache reader | **E005 kept** — our patch enables the iOS-only path on macOS [measured here] |
| GPU expert slot pool with frequency-aware LRU (T3/T4) | RFC #23324; jerryjokesalot/tinygiant (calibration-pinned residency on 16 GB M1) | **E005 kept** (×2.4-3.4 decode) [measured here] |
| Profile first, fix only what's ≥ 3% of time | flash-moe negative-results list; Xcode Metal System Trace | E006 method |
| Per-chip launch geometry (T14) | basecompute/BaseRT (benchmarked on base M3); philipturner/metal-benchmarks — https://github.com/philipturner/metal-benchmarks | **E006 kept** (q8_0 short-row kernel 2.25×) [measured here] |
| FMA dequant `fma(q, scale*x, bias*x)` (T5) | flash-moe (+12% there) | skipped: kernels already ~89% of bandwidth [measured here] |
| One command buffer per token (T11) | azerozero/saragossa | not applicable: splits come from MoE-cache syncs (E010) |
| Spin-poll GPU wait | flash-moe (−23% there) | **dropped** after both-order A/B (E010) [measured here] |
| imatrix expert re-mix to Q2_K | llama.cpp `llama-imatrix` / `llama-quantize` | **E007 rejected** (PPL +19-27%) [measured here] |
| Lighter LM head (q6_K → q4_K) | flash-moe (T15 discusses head precision); our profile | **E011 kept** (+2-3%, PPL +0.6%) [measured here] |
| ANE via private APIs | sbryngelson/ANEForge — https://github.com/sbryngelson/ANEForge ; christopherkarani/Espresso; thebasedcapital/ane-infer; mechramc/Orion; maderix/ANE | E009: ≤ 15% prefill upside, not integrated [measured here] |

## 5. Round 3 research (2026-12-14) — feeds E013-E022

Full synthesis: [reports/MoE decode speedups on M2.md](reports/MoE%20decode%20speedups%20on%20M2.md). Raw notes per topic: [reports/notes/](reports/notes/).

### Fewer experts / routing changes
| Source | Claim | Feeds |
|---|---|---|
| Chen & Yao, "Training-Free Halving of Activated Experts in Fine-Grained MoE Models", https://arxiv.org/pdf/2609.04575 (Sep 2026) [read] | Run top-6, divide by top-8 prob sum: PPL −1.6% on Qwen3.6-35B-A3B; plain k=6 = +4% PPL | **E016** — **refuted here [measured here]:** on our 2-3-bit UD-Q2_K_XL, k=6/top-8 PPL +3.6%, plain k=6 +10.7%, 5/16 +14%, 4/16 +23%; decode only ~+5% → dropped |
| "You Only Need 2/3 of the Chosen Experts", https://arxiv.org/pdf/2609.25809 (Sep 2026) [abstract+] | ~2/3 of experts keeps 98.8%; 1.18-1.73× decode | E016 — not reproduced at 2-3-bit (see row above) |
| vllm-mlx MoE top-k guide — https://vllm-mlx.is-a.dev/guides/moe-top-k/ [vendor] | M4 Max: k=6 +7.6%, k=4 +16.5% | E016 — here k=6 gave ~+5% decode (MoE-cache syncs dominate) [measured here] |
| Skliar et al. (Qualcomm), Cache-Prior routing, https://arxiv.org/html/2412.00099v2 (v2 Jun 2025) [read] | Bias router toward cached experts: misses 35%→16%, +0.1-3% PPL, up to ~2× | **E018**, E021 — **result here [measured here]:** bias λ·(top-1 prob)·mask on the 26 CPU-side layers: λ=0.05 PPL ±0, **λ=0.1 +0.85% and +6.6% cold decode (kept)**, λ=0.2 +3.7%, 0.35 +13%, 0.5 +26%, λ=1.0 PPL 28.7 → hard cache-only routing (E021) not viable on this model |
| ASET, Findings ACL 2026 — https://aclanthology.org/2026.findings-acl.2140.pdf [abstract] | Static expert skipping, 10-78% throughput | E016 |
| Ban&Pick https://arxiv.org/html/2509.06346v2 · ACE https://arxiv.org/pdf/2609.05228 · AdapMoE https://arxiv.org/html/2408.10284v1 · HOBBIT https://arxiv.org/html/2411.01433v2 [abstract] | Dynamic skipping / low-bit miss fallback | background |
| SliceMoE https://arxiv.org/html/2512.12990v3 · CCAMoE https://arxiv.org/pdf/2611.28550 · ReMoE https://arxiv.org/pdf/2605.27081 · MoE-CORE https://arxiv.org/pdf/2610.01950 [abstract] | Cache-aware routing follow-ups | E018 background |
| REAP expert pruning (Cerebras), https://arxiv.org/html/2510.13999v2 · https://github.com/CerebrasResearch/reap · https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B · vLLM guide https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/ | Near-lossless 20-50% pruning; needs BF16 source | not used (disk) |
| Community REAP checkpoints: https://huggingface.co/barozp/Qwen3.6-28B-REAP20-A3B-GGUF · https://huggingface.co/FunPony/Qwen3.5-REAP-20B-A3B · https://huggingface.co/unsloth/Qwen3-Coder-REAP-363B-A35B-GGUF | Exist for predecessors, quality unverified | not used |

### Expert prediction / prefetch / sync removal
| Source | Claim | Feeds |
|---|---|---|
| SpecPrefetch, https://arxiv.org/html/2607.24787v2 (Jul 2026) | Next-layer prefetch, +7-20% on a phone; transfers don't fit one layer's compute | dead end |
| Speculating Experts, https://arxiv.org/html/2603.19289 (Mar 2026) | Running predicted experts: GSM8K 0.95→0.58 | dead end |
| Pre-Attention Expert Prediction, https://arxiv.org/html/2511.10676v1 (Nov 2025) | 94.7% same-layer prediction | background |
| PreScope, https://arxiv.org/html/2509.23638v1 [abstract] | >90% top-4 prediction | background |
| Air-crypto/moe-ssd-streaming — https://github.com/Air-crypto/moe-ssd-streaming [vendor] | llama.cpp prefetch on M5 Max: decode fell 9.9→6.5-8.1 | dead end |
| Helldez/BigMoeOnEdge PRs — https://github.com/Helldez/BigMoeOnEdge/pull/381 , /pull/741 | ~0.8 ms per layer sync on 16 GB Mac (matches our 0.87 ms); MTLSharedEvent −8% | E013, E020 — **result here [measured here]:** per sync ≈ 0.2 ms wait+readback, ~1 ms per expert miss (0.2 misses/sync), 0.27 ms encode+commit (E013); pre-encoding the next split gave no gain in a both-order A/B (E020 dropped), consistent with their −8% |
| antirez/ds4 issue #638 — https://github.com/antirez/ds4/issues/638 | `newBufferWithBytesNoCopy` over mmap wires far more than touched | E010 reasoning |
| Apple Metal docs: https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator , page-fault error https://developer.apple.com/tutorials/data/documentation/metal/mtlcommandbuffererror-swift.struct/pagefault.md , forum https://developer.apple.com/forums/thread/725994 | GPU can't demand-page mmap'd memory | E010 reasoning |
| Unreal forum on Metal residency — https://forums.unrealengine.com/t/mac-metal-gpu-memory-taken-out-of-residency-mid-game-every-pass-slows-5-10x-for-30-120-s-per-encoder-residency-metalcommandencoder-residency-caching-broken/2874692 | Residency eviction pitfalls | background |

### Speculative decoding
| Source | Claim | Feeds |
|---|---|---|
| Lan, speculative decoding on Apple (llama.cpp Metal + MLX, M4 Max), https://arxiv.org/pdf/2610.34440 (Oct 2026) [read] | Plain decode fastest on 33/37 prompts; verify re-reads each token's experts | explains E002 MTP loss; reversed in Round 5 once the expert cache was in place (n=3: chat +7%, 16K +15%) |
| Yemets et al., "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon", https://arxiv.org/abs/2610.31479 [abstract] | All speculative methods slower on Apple | §5b |
| Cascade, https://arxiv.org/abs/2506.20675 · MoESD https://arxiv.org/abs/2505.19645 · "The Limits of Speculation" https://arxiv.org/html/2609.22156 · Expert coactivation https://arxiv.org/html/2609.22471v1 · Cohere https://arxiv.org/abs/2610.38981 + blog https://cohere.com/blog/mixture-of-experts-models-get-more-from-speculative-decoding · SP-MoE https://arxiv.org/pdf/2510.10302 · SpecMoEOff https://arxiv.org/html/2508.21706v1 | Why speculation hurts batch-1 MoE; when it helps | E002, E015 |
| Prefetch-Steered Routing, https://arxiv.org/pdf/2610.34721 · AcceptMoE (arXiv 2608.02989) | Block drafting + expert-set restriction: 2.1-2.9× on RTX 4090, lossy | not used |
| FR-Spec https://arxiv.org/html/2502.14856 · VocabTrim https://arxiv.org/abs/2506.22694 · https://arxiv.org/html/2510.13847v2 · Ben Shoham https://arxiv.org/html/2603.05210 | Trimmed LM head for drafters | E017 background (not tried; E017 q3_K head was already slower: 4.04 vs 3.06 ms, q3_K mat-vec compute-bound on M2 [measured here]) |
| synchopate/llama-modchip — https://github.com/synchopate/llama-modchip/tree/main/apple-silicon [vendor] | `ngram-mod` 55→155 tok/s on code edits (M4 Pro) | **E015** — **result here [measured here]:** +34% on a 700-token file-edit turn (84% draft acceptance), fresh text ±0 → opt-in `edit` preset; well below their 2.8× |
| zolotukhin.ai — https://zolotukhin.ai/blog/2026-05-25-speculative-decoding-on-qwen3-a3b-loses-even-at-100-percent-draft-acceptance/ · thc1006 RTX 3090 repo https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090 | Speculation loses on Qwen3.6-A3B even at 100% acceptance | E015 caution — here fresh text did not lose (−3% to +9%) with `--spec-ngram-mod-n-min 12` [measured here] |
| DFlash GGUFs: https://huggingface.co/Anbeeld/Qwen3.6-35B-A3B-DFlash-GGUF · https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF | Drafters exist for Qwen3.6 only | not used |
| LM Studio MTP issue — https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1969 | MTP much slower on M1 Max | E002 |
| Blogs: https://leanzero.net/blog/llama-cpp-vs-mlx-mtp-apple-silicon · https://stridenote.net/speculative-decoding-vs-mtp/ · https://leanopstech.com/blog/speculative-decoding-local-llm/ | Low-trust context | background |

### Other engines and Apple-Silicon MoE streaming projects
| Source | Claim | Feeds |
|---|---|---|
| danveloper/flash-moe — https://github.com/danveloper/flash-moe ; forks https://github.com/Anemll/flash-moe , https://github.com/tayoun/flash-moe | SSD expert streaming on Apple; negative-results list (prefetch −18%, spin −23%) | E005, E006, §5b |
| AiiStream Q3.6 — https://github.com/apirathaiya/aiistream-q3.6 ; HF forum https://discuss.huggingface.co/t/running-qwen3-6-35b-a3b-on-a-8-16-gb-mac-at-15-token-s/182775 [vendor] | 15.0 tok/s Qwen3.6-35B-A3B on M5 16 GB (best 16 GB number found) | benchmark |
| Edge0 — https://raw.githubusercontent.com/Edge0-AI/Edge0/main/README.md ; https://aiweekly.co/alerts/autoarks-edge0-serves-35b-moe-from-ssd-at-20-toks-on-24gb-mac ; https://openclawdc.com/blog/edge0-35b-a3b-mac-mini-16gb/ [vendor] | Top-4 + trained prerouter, 24 GB Mac, conflicting figures | benchmark |
| MLX-Flash https://github.com/szibis/MLX-Flash · moeflux https://github.com/transybao1393/moeflux · moe-stream https://github.com/agastya-choudhary123/moe-stream · moe-offload https://github.com/Jakevin/moe-offload · ds4-ssd https://github.com/Anemll/ds4-ssd · deepseek-v4-flash-mlx https://github.com/ssd-moe/deepseek-v4-flash-mlx · nvspool https://pypi.org/project/nvspool/ · MLXL3 https://github.com/0xZKnw/mlxl3/releases | Other streaming engines; none beat ~15 tok/s on 16 GB | benchmark |
| MLX / mlx-lm issues — https://github.com/ml-explore/mlx-lm/issues/846 ; oMLX https://github.com/jundot/omlx/issues/986 , /issues/1779 | No stock SSD expert offload; Qwen4 support pending | not used |
| ik_llama.cpp — https://codeberg.org/ikawrakow/illama ; forks https://github.com/RodriMora/ik_llama.cpp , https://github.com/NHClimber87/ik_llama.cpp | Fused MoE / `-ser` shown on CPU/CUDA only | not used |
| KTransformers SmallThinker doc — https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/SmallThinker_and_Glm4moe.md | No Mac results | not used |
| Other repos noted in PLAN §4a: basecompute/BaseRT, azerozero/saragossa, philipturner/metal-benchmarks, HeavyMetal (M5/NAX only), baryhuang/llm-in-mac | Metal engine design references | E006 |

### Community benchmarks and articles (low trust, context only)
https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test · https://yomotherboard.com/qwen-4-35b-a3b-benchmark-on-an-m5-max-macbook-pro/ · https://llmhardware.io/guides/qwen-4-mac-mlx-setup · https://www.mindstudio.ai/blog/qwen4-35b-a3b-quant-comparison · https://braindetox.kr/en/posts/qwen4_on_device_release_2026.html · https://www.techplained.com/qwen-3-5-apple-silicon · https://insiderllm.com/guides/flash-moe-run-397b-model-laptop/ · https://insiderllm.com/guides/qwen35-mac-mlx-vs-ollama/ · https://prismix.dev/news/0fc21c690992 · https://goba-ai-labs.github.io/paper · https://news.ycombinator.com/item?id=43856489 · https://news.ycombinator.com/item?id=50358319 · https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/discussions/14 · https://huggingface.co/mradermacher/Qwen3.6-35B-A3B-GGUF · https://huggingface.co/ubergarm/Qwen3.5-397B-A17B-GGUF · https://huggingface.co/datasets/echodict/llama.cpp/blob/main/src/llama-quant.cpp

## 6. Outside comparison (2026-12-21) — feeds Round 6

None of these numbers were reproduced here.

| Source | What it says | Step |
|---|---|---|
| llama.cpp PR #34226 — https://github.com/ggml-org/llama.cpp/pull/34226 [read] | Enables the F_NOCACHE expert reader on macOS; merged 2026-12-10, after our pinned commit. Same change as our E005 patch, so E005 is not needed on newer llama.cpp | E005 |
| llama.cpp PR #34663 (open) — https://github.com/ggml-org/llama.cpp/pull/34663 [read in part] | One Metal command buffer for all layers with shared-event doorbells: +23-55% decode over tuned `--moe-cache-mib`. Needs Metal 4 / M3 or newer | Round 6 |
| llama.cpp PR #35007 (open) — https://github.com/ggml-org/llama.cpp/pull/35007 [read in part] | Reads expert tensors ahead for large batches: +22-23% prefill on a 16 GB M4 | Round 6 |
| BigMoeOnEdge PR #741 (closed) — https://github.com/Helldez/BigMoeOnEdge/pull/741 [read] | In-graph cache lookup through a Metal shared event: -8%; read-ahead: +13%, both on a 16 GB unified-memory laptop | E010 |
| Unsloth Qwen4 docs — https://unsloth.ai/docs/models/qwen4 [vendor] | Accuracy vs BF16 / tool-call score change: UD-IQ1_M -1.9 / -3.0, UD-IQ2_XXS -1.8 / -1.0, UD-Q2_K_XL -0.6 / +0.2 | E027 |
| Gethin, M4 16 GB — https://blog.gethin.online/en/qwen4-35b-a3b-on-16gb-mac-mini/ [read in part] | UD-IQ2_XXS fully on the GPU: 25 tok/s; MTP 0.96x there | E027 |
| qwen4-35b-16gb-mac, M6 16 GB — https://github.com/jason-huanghao/qwen4-35b-16gb-mac [read in part] | 4-bit with the sushi engine, MTP and cache-aware routing: 39-54 tok/s | context |
| MacDuty, M6 16 GB — https://macduty.com/guides/qwen4-35b-a3b-on-mac-mini-m6-16gb [read in part] | UD-IQ2_XXS about 40 tok/s, UD-IQ2_M about 22 | E027 |
| M2 Pro 16 GB post — https://x.com/waderzhang/status/2129088462376837173 [abstract] | UD-IQ2_XXS 22.5 tok/s | E027 |
| CECAR — https://arxiv.org/abs/2611.20119 [abstract] | Cache-aware expert routing, code released | E018 |
| DraftExpert — https://arxiv.org/abs/2607.24434 [read in part] | Self-speculation for offloaded experts, 1.45x; needs trained draft experts | context |
| Unsloth/ggml-org Qwen4-35B-A3B on M1 Max 64 GB — https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test [read] | Fully resident: Q8_0 41.9 tok/s, Q4_K_M 50.0 (tg128); built-in MTP +18-27% on non-thinking tasks, best at 1-2 draft tokens; MLX 4-bit 39-43 | context: with enough memory none of the streaming work here is needed |

## 7. Ternary models considered (2026-12-19/20) — nothing downloaded or run

| Source | What it says | Verdict |
|---|---|---|
| Loyal 6GB (LoyalAI, dense ternary) [read: card, patch, GGUF header] | TQ1_0 kernels in its patch are CUDA-only; Metal has TQ2_0, so it would need a TQ1_0 → TQ2_0 conversion (6.16 → ~7.3 GB) | Not pursued: dense, so ~6.8 GB read per token against ~2.4 GB here (ceiling ~13 tok/s, estimate) |
| Pack of Pups, a ternary Qwen4-35B-A3B — https://huggingface.co/LoyalAI/Pack-of-Pups [vendor] | 11.6 GB weights + 4.4 GB lookup table; keeps 92% of the original's scores on average, 77% on IFBench | Candidate for the "whole model on the GPU" idea (E027) |
| Pack of Pups Mac GGUF (PTQ1_S, Metal + NEON kernels) — https://huggingface.co/mehmetmilly/Pack-of-Pups-Mac-GGUF [vendor] | 17.1 GB in total (~12.6 GB outside the table); 13-15 tok/s on an M5 Air 16 GB while swapping | Untested here; still too big for a 12 GB GPU limit without offloading a few layers |
| Pack of Pups Q2_K GGUF — https://huggingface.co/Hugme06/Pack-of-Pups-GGUF [vendor] | 18.6 GB requant | No benefit over the PTQ1_S file |

## 8. Metal kernels per chip (2026-12-24)

| Source | What it says | Step |
|---|---|---|
| llama.cpp issue #33870 — https://github.com/ggml-org/llama.cpp/issues/33870 [read] | Few-row thresholds were measured on an M3 Ultra; M1, M1 Pro and M1 Max each want different values, M5 a different cap. No M2 data there | E029: M2 values [measured here] |
| llama.cpp PR #29869 — https://github.com/ggml-org/llama.cpp/pull/29869 [read in part] | The few-row MMA kernels used for drafting and parallel requests | E029 |
| llama.cpp PR #20399 — https://github.com/ggml-org/llama.cpp/pull/20399 [read in part] | q5_K went from 2 rows to 1 to fix a register spill; 4 rows was not tried for the dense kernel | E029: 4 rows is 1.11-1.17x [measured here] |
| llama.cpp issue #23752 — https://github.com/ggml-org/llama.cpp/issues/23752 [read in part] | MTP slower than plain decode on an M1 Max 9B; memory pressure from the drafting graph on an M4 Pro | E029 / drafting |
| MLX PRs #4890, #4629 — https://github.com/ml-explore/mlx/pull/4890 , https://github.com/ml-explore/mlx/pull/4629 [read] | The same problem in MLX: few-row dispatch fixed chip by chip, 35-67% faster decode steps from 4 rows on an M1 Ultra | E029 |
| ignoxx/llama.cpp-m1-max — https://github.com/ignoxx/llama.cpp-m1-max [read in part] | Kernels tuned for an M1 Max | On our M2 0.77-1.02x of stock [measured here] |
| sady4850/metal-cost-probe — https://github.com/sady4850/metal-cost-probe [read in part] | Half-float bit unpacking is cheaper per weight on an M1 Pro | Slower in our K-quant kernels on the M2 [measured here] |
| CadenGithubB/llama-qwen-metal-moe — https://github.com/CadenGithubB/llama-qwen-metal-moe [read in part] | Same fix for narrow q8_0 rows as our T14, found independently on an M1 Max | T14 |
| MacPaw — https://arxiv.org/abs/2610.31479 [read in part] | Kernel wins change sign between M2 and M4 Pro; drafting often loses on M2 Pro with MLX | E029 |
