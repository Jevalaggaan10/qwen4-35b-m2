# Qwen4-35B-A3B on MacBook Pro M2 16 GB — escalation plan (v2, 2026-12-10)

## 1. Hardware audit (measured 2026-12-09, `bench/hwbench`)

| Ceiling | This Mac (M2, Mac14,7, macOS 26.5) |
|---|--- |
| Memory | 16 GB unified (CPU+GPU share) |
| CPU read BW | 64 GB/s (4 thr); GPU spec ~100 GB/s |
| GPU | 10-core M2, Metal 4 API, **no** tensor/NAX units → simdgroup_matrix path |
| ANE | 16-core, ~15.8 TOPS, fp16/int8 only |
| SSD seq read (F_NOCACHE) | **3.36 GB/s** (8 thr) |
| SSD random 16 KiB | 1.98 GB/s @QD32, 85 us @QD1 |
| Free disk | 76 GiB |
| Current state | swap 5.5/6 GB used, ~2.8 GB wired, `iogpu.wired_limit_mb=0` (default ≈ 2/3 RAM ≈ 10.7 GB GPU cap) |

Two tiers only: **unified RAM** and **SSD**.

## 2. Model + quant (verified on HF)

Everyone uses **quantized** weights. Full BF16 = ~70 GB main + 41 GB engram — impossible on 16 GB.

| Who | Main weights | Engram table |
|---|---|---|
| X post (Paolo, phone) | not stated; fits 6 GB → ~1-2 bit and/or streamed | 11.5 GB = IQ4_NL table, on UFS |
| **Us (primary)** | **UD-Q2_K_XL** — K-quants faster on Metal than IQ codebook quants | IQ4_NL, on SSD |
| Us (fallback) | UD-IQ2_XXS (11.88 GB) if Q2_K_XL thrashes too hard | same |

Files (`unsloth/Qwen4-35B-A3B-GGUF`):
- `UD-Q2_K_XL/...-00001-of-00002.gguf` ≈ 16.2 GB, `...-00002-of-00002.gguf` ≈ 11.52 GB (engram) → **27.7 GB total**
- Unsloth accuracy vs BF16: Q2_K_XL 94.8% (-0.6), IQ2_XXS 93.6% (-1.8)

Arch: 40 layers (30 Gated DeltaNet + 10 QSA attention), hidden 2048, 256 routed experts (8 + 1 shared active, intermediate 512), engram 128 × 160M rows, MTP head built in. KV 20.6 KiB/token bf16.

## 3. Ceiling math (decode)

Active bytes/token ≈ 3B params × ~2.7-3 bpw ≈ 1.0-1.1 GB. GPU BW ~100 GB/s → theoretical ~90 tok/s; realistic 50-60% → **~45-55 tok/s ceiling if all hot weights resident**. Q2_K_XL main (16.2 GB) > RAM → experts must page from SSD at first.

Reference: M1 Pro 16 GB (200 GB/s) stock llama.cpp IQ2_XXS = 17-19 tok/s with swap. Base M2 = half BW → **expect ~4-10 tok/s stock**.

## 4. Direct hardware access — research result (2026-12-10)

Rule: only adopt what has proof on M2-class hardware; smoke-test locally before relying on it.

### 4a. GPU, raw Metal (no CoreML / MLX)

| Project | Lang | M2 proof | Qwen MoE | Use for us |
|---|---|---|---|---|
| **llama.cpp Metal** (ggml-org) | C/ObjC/MSL | yes (M1 Pro 16 GB Qwen4 run; base-M2 common) | **Qwen4 35B-A3B (PR #33626)** | **Base engine** |
| danveloper/flash-moe (★4.6k) | C/ObjC/MSL | M3 Max only | Qwen3.5-397B, SSD streaming | Copy: pread+GCD expert I/O, FMA dequant (+12%), fused SwiGLU/combine, deferred cmd buffer, "trust OS cache" |
| llama.cpp RFC #23324 | C | M1 Pro 16 GB 13 tok/s | Qwen3-30B-A3B | Copy: expert slot pool + MTLSharedEvent sidecar |
| BaseRT (basecompute) | C++ | **M3 base** (closest), "M1-M5 tuned" | Qwen3-30B-A3B | Copy: zero-alloc decode, inline dequant GEMV per quant, per-chip launch geometry |
| azerozero/saragossa | Rust metal-rs | M5 Max only | Qwen3.6-35B-A3B (MLX quants) | Copy: one command buffer per token, no readback |
| philipturner/metal-benchmarks | — | **measured M1/M2 GPU microarch** | — | Kernel tuning reference (cache, ALU latency) |
| HeavyMetal | C++ Metal 4.1 | M5 Max, needs NAX + 96 GB | Qwen4 | ✗ not usable on M2 |
| baryhuang/llm-in-mac | C/MSL | M3 Pro / M5 | dense only | Reference: compile-time model graph |

### 4b. ANE, private APIs (no CoreML)

| Project | M2 proof | Largest LLM | Verdict |
|---|---|---|---|
| sbryngelson/ANEForge (Python, updated 2026-12-09) | M2 Pro + M2 Max roofline rows, macOS 26.5.2; no base M2 | Qwen3.5-27B int8 (coherent), MoE from GGUF ~2 tok/s | Best ANE candidate; fp16/int8 only |
| christopherkarani/Espresso (Swift) | **lists base M2 tested**, no numbers | Qwen2.5-1.5B | Proven-ish, too small |
| thebasedcapital/ane-infer (Rust) | claims M1-M5, bench M5 only | Qwen3.5-2B; decode is on GPU | Hybrid design reference |
| mechramc/Orion, maderix/ANE | M4 only | GPT-2 / 0.6B training | Research only |

Why ANE is **not** the main path: no 2-bit/4-bit block quant (int8/fp16 only → 35B won't fit), ~2 GB per-program ceiling, ~5-9% real utilization, ANE decode slower than CPU on M4 Max (Orion: 170 vs 283 tok/s), APIs break on macOS updates. **Possible use**: prefill offload (DeltaNet/attention projections at fp16) — experimental, Tier B only.

## 5. Escalation ladder

| Step | What | Expected |
|---|---|---|
| E000 | Smoke-test direct-access tools on this M2: Metal toolchain install, `hwbench`, ANEForge `op_smoketest.py`, Espresso `doctor` → record what actually runs | proof on this laptop |
| E001 | Stock llama.cpp Metal (≥ PR #33626), UD-Q2_K_XL, `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`, -c 16K | baseline ~4-10 tok/s |
| E002 ✅ (with E003, 2026-12-13) | Flag tuning: `-fa on`, KV `q8_0`, `-ub`, threads 4 P-cores, MTP `--spec-type draft-mtp --spec-draft-n-max 1` (Apple: spec often hurts — measure) | +10-30% |
| E003 ✅ (with E002, 2026-12-13) | GPU wired cap `sudo sysctl iogpu.wired_limit_mb=12288` (user runs; resets on reboot) + RSS guard | fewer faults |
| E004 ⏭ skipped 2026-12-13 (measured: engram = 16 rows × 72 B per token ≈ 256 KB/token of SSD faults ≈ 0.5% of the ~54 MB/token decode traffic; see §8) | **Engram streamer** — F_NOCACHE `pread` row reader, QD 8-32 via GCD, 64 MB hot-row cache | frees RAM for experts |
| E005 ✅ 2026-12-13 (stock `--moe-cache-mib` + macOS direct-I/O patch, §7) | **Expert slot pool** — RFC #23324 style, Metal shared buffer, LRU, pread misses via sidecar + MTLSharedEvent, calibration-pinned hot experts | RSS capped ~6.5 GB |
| E006 ✅ 2026-12-13 (T14a + split rebalance, §7) | **Custom Metal kernels + dispatch** (MSL, simdgroup_matrix 8x8, fp32 acc) — see checklist §5a | +15-30% |
| E007 ❌ rejected 2026-12-13 (PPL +19% / +27%, speed +1-7%, §7) | **Model co-design** — imatrix re-mix of UD-Q2_K_XL, keep attn/DeltaNet/shared/router/PLE, interior `down` experts → Q2_K, prune cold experts → ~11-12 GB | more resident |
| E008 ✅ 2026-12-13 (all gates pass, `launch/qwen4.sh`) | Verification gates (coding, 20-tool assistant, 60K 3-needle) + launcher presets fast/turbo/quality/ultra-ctx | — |
| E009 ✅ feasibility 2026-12-13 (ANE 3.4-4× on a dense prefill matmul, ≤ 15% prefill upside, not integrated) | ANE prefill offload experiment via ANEForge | unknown, likely small |
| E010 ⏸ flat 2026-12-13 (splits = 26 MoE-cache slot-map syncs, in-graph path CUDA-only; sync-spin no gain) | **Single-graph decode / fewer scheduler splits** — ~24 splits per decode graph leave the GPU ~35% idle: find what forces each split (CPU-side MoE layers, engram gather, router), keep cache-served expert layers inside the Metal graph, move the engram gather before the graph; patch behind env var | GPU idle ↓, decode ↑ |
| E011 ✅ 2026-12-13 (q4_K head: PPL +0.6%, decode +2-3%) | **LM head** — q6_K output.weight reads 417 MB/token (~5 ms): requantize only output.weight to q5_K / q4_K from the local GGUF (keep if PPL ≤ +1% and faster); top-k candidate head only if cheap | −1-2 ms/token |
| E012 ✅ 2026-12-13 (flat, keep 26/4096; presets + gates updated) | Re-tune placement (`--n-cpu-moe` / `--moe-cache-mib`) on the final stack, update `launch/qwen4.sh`, re-run gates | — |
| | **Round 3 (from research 2026-12-14, `reports/MoE decode speedups on M2.md`; none run yet; all gains are estimates)** | |
| E013 | Time the parts of each ~0.87 ms per-layer sync (readback / slot plan / pread / encode+commit) — decides E020 | diagnostic |
| E014 | Prefill batch sweep `-ub/-b` 1024 / 2048 (only ≤ 512 tested; curve was still rising); measure with the 16K server test | prefill +15-50% |
| E015 | `--spec-type ngram-mod` (`--spec-ngram-size-n 24 --draft-min 48 --draft-max 64`) as an opt-in preset; flags only | 0 on new text, +50-180% on edits / copy-heavy turns |
| E016 | Fewer experts with decoupled normalization (run top-6, divide by top-8 prob sum; then 5/4 over top-16) — patch at `norm_w` in `src/llama-graph.cpp`; plain `expert_used_count=6` = +4% PPL (arXiv 2609.04575) | decode +3-8% |
| E017 | LM head q4_K → q3_K (local requant) | +1-2% |
| E018 | Cache-Prior: bias router selection toward experts resident in the MoE cache (λ sweep 0.2-0.5), weights from unmodified logits (arXiv 2412.00099) | +3-10% cold |
| E019 | Fresh Unsloth UD-IQ2_M main file (~15 GB download, needs user OK) | −2% to +6% |
| E020 | Pre-encode next GPU work while CPU plans slots — only if E013 shows encode+commit ≥ 0.25 ms/sync | 0-15% |
| E021 | Cached-experts-only routing (syncs 26 → ~1) — only if E018 at full strength stays in the PPL budget | up to +30-45%, high quality risk |

Round-3 rules: both-order A/B (`bench/ab_server.sh`), PPL budget ≤ 3.515 total (q4_K head already uses +0.6%), tools ≥ 18/20, coding 5/5, 64K needle 3/3. Dead ends found by the research (don't retry): expert prediction/prefetch (measured negative on Apple twice), running predicted experts directly, MTP with p-min, DFlash (no Qwen4 drafter), REAP (needs BF16), trellis/EXL3 quants (no Metal), other engines (best 16 GB number elsewhere 15.0 tok/s on M5), MTLSharedEvent signalling (−8%), shared-expert overlap (0.05 ms vs 0.87 ms gap).

### 5a. Metal trick checklist (each measured on/off, kept only if faster here)

| # | Trick | Step | Source | Reported gain |
|---|---|---|---|---|
| T1 | Expert reads: parallel `pread` via GCD dispatch groups, page-aligned fan-out (`--cache-io-split 4`) | E004/E005 | flash-moe | core of SSD streaming |
| T2 | `F_NOCACHE` on raw engram/expert reads | E004 | flash-moe | +3% |
| T3 | Expert slot pool in Metal shared buffer, LRU, sidecar thread loads misses, `MTLSharedEvent` sync, `ub*n_expert_used <= n_slots` | E005 | llama.cpp RFC #23324 | 13 tok/s on M1 Pro 16 GB |
| T4 | Calibration-pinned hot experts (short text pass picks residents) | E005 | tinygiant | 42% hit vs 6% random |
| T5 | FMA dequant: `fma(q, scale*x, bias*x)` | E006 | flash-moe | +12% |
| T6 | Inline dequant inside GEMV, one specialized kernel per quant (Q2_K, Q3_K, Q4_K, Q6_K, Q8_0, IQ4_NL) | E006 | BaseRT | up to 1.04x on 30B-A3B vs llama.cpp |
| T7 | Fused gate/up + SwiGLU | E006 | flash-moe | fewer launches |
| T8 | Fused MoE combine + residual + sigmoid gate | E006 | flash-moe | fewer launches |
| T9 | Fused RMSNorm (two-pass) into neighbor kernels | E006 | flash-moe, BaseRT | fewer launches |
| T10 | Gated DeltaNet recurrence: try both custom MSL kernel and Accelerate BLAS (`cblas_sgemv`/`cblas_sger`) on CPU | E006 | flash-moe | BLAS path 64% faster than scalar |
| T11 | One command buffer per token, no per-layer `waitUntilCompleted`, no readback | E006 | saragossa, ane-infer | less overhead |
| T12 | Deferred expert command buffer (CMD3) → GPU overlaps CPU routing/I/O of next layer | E006 | flash-moe | kept by flash-moe |
| T13 | Zero-alloc decode loop — all scratch/KV buffers at load | E006 | BaseRT | steadier tok/s |
| T14 | Launch geometry (threadgroup size, tiles) tuned to M2 using measured microarch | E006 | BaseRT, philipturner/metal-benchmarks | per-chip |
| T15 | Higher-precision LM head (Q6_K) + embedding (Q8_0), cheap quality win | E007 | flash-moe | ~2% decode cost |
| T16 | KV-cache pruning for long context | E008+ | arXiv 2610.31479 | up to 1.75x on Apple |

### 5b. Not doing (measured losers on Apple)

| Trick | Why |
|---|---|
| Metal 4 tensor ops / NAX | M5+ hardware only; `has tensor = false` on M2 |
| Custom Metal LRU over expert buffers | flash-moe: removing it +38% |
| mmap for cold experts | -5x (page-fault overhead) |
| LZ4 expert compression | -13% |
| Spin-poll GPU wait | -23% |
| `F_RDADVISE` prefetch / expert prediction | 0% / -18% (SSD DMA shares memory controller with GPU) |
| Speculative decoding (incl. MTP) as default | break-even (flash-moe), all methods slower on Apple (arXiv 2610.31479) — only E002 one-shot measurement |
| ANE as decode engine | int8/fp16 only, 2 GB program cap, slower than CPU on M4 Max |

Projected: stock ~4-10 → E002-E005 ~12-18 → E006-E007 ~20-30 tok/s. Ceiling ~45-55.

## 6. Downloads (all done 2026-12-10, SHA-256 verified)

| Item | Source | Size |
|---|---|---|
| llama.cpp source | github.com/ggml-org/llama.cpp | ~300 MB |
| Metal toolchain | Apple via `xcodebuild -downloadComponent MetalToolchain` | ~700 MB |
| UD-Q2_K_XL model (2 files) | huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | 27.7 GB |
| ANEForge (E000 only) | github.com/sbryngelson/ANEForge + pip | small |
| ~~Espresso~~ | removed 2026-12-10: demo bootstrap failed, ANEForge covers ANE path | — |

## 7. Measured results

Decode = tok/s, prefill = tok/s, TTFT = seconds. PPL = `llama-perplexity` on `results/ppl_fixed_text.txt` (llama.cpp docs at 758aae5, SHA-256 `a341726d…`), `-c 512 --chunks 24`. Compare every later step against the same file and settings.

| Step | Config | Cold prefill | Short decode | Long-ctx decode (16K) | Warm TTFT | PPL | Peak RSS | Notes |
|---|---|---|---|---|---|---|---|---|
| **E001** (2026-12-12) | stock llama.cpp 758aae5, UD-Q2_K_XL, `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -ngl 999 --n-cpu-moe 22`, `-c 16384`, default wired limit | **39.9** (pp512 bench) · 5.2 (server, first 67-tok request, cold pages) | **8.95 ± 0.52** (tg128 bench) · **5.0-5.3** (server, 196 tok) | **5.66** (tg128 @ d16384) · pp512 @ d16384 39.4 | **1.09** (63/67 tok cached) · cold TTFT 12.9 | **3.4125 ± 0.095** | 11.0 GB bench, 10.3 GB server | tool call OK (`get_weather`, correct args); SSD 270-300 MB/s during decode at ~19 KB/IO, ~14K IOPS = page-fault paging, ~8% of 3.36 GB/s seq |
| **E002+E003** (2026-12-13) | E001 + `-fa on`, `iogpu.wired_limit_mb=12288` (set by user 10:02); kept: `-ub 512`, `-t 4`, KV f16, `--n-cpu-moe 22`, no MTP | 39.0 (pp512 bench) · 5.5 (server, first 67-tok request) | 6.74 ± 0.64 (tg128 bench) · **3.6-4.3** (server, 196 tok) | 3.14 (tg128 @ d16384) · pp512 @ d16384 33.1 | 1.21 · cold TTFT 12.1 | **3.4125 ± 0.095** (identical) | 10.6 GB bench, 9.2 GB server | tool call OK; SSD ~310 MB/s during decode. **Swap 4.6-6.7 GB used throughout (vs 1.1-1.7 GB in E001) → absolute numbers are noisy and lower than E001; only same-run comparisons below are reliable** |

E001 findings:
- **Exact spec (`-ngl 999`, no `--n-cpu-moe`) does not run**: Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` at both 16K and 8K context. Context is not the problem: main GGUF = 15.04 GiB (12.78 GiB routed experts, 2.26 GiB rest), above the ~10.7 GB default GPU working-set cap. Stock `--fit` refuses because `-ot` is set. Logs: `results/e001_load_16k*.log`, `e001_load_8k.log`, `e001_load_fit16k.log`.
- Fix with stock flags only: `--n-cpu-moe N` (routed experts of the first N layers stay CPU-mapped). Sweep tg32 (r=1): N=40 4.34, 30 5.23, 22 5.33, 18 4.86, 14 5.35 → flat ~5 tok/s, picked 22 (GPU ~7.8 GiB, leaves headroom). `results/e001_ncmoe_sweep.log`.
- Engram file auto-loads as split 2/2 in `llama-bench` (no `--ple` flag there); 10,986 MiB `per_layer_token_embd` CPU-mapped, lazy read.
- Bench tg128 (8.95) vs server decode (5.0-5.3): bench runs right after warm-up with hot page cache and no chat template; server number is the realistic one. Both inside the 4-10 tok/s estimate.
- Decode is bound by mmap page faults on CPU-side experts/engram (16 KiB faults, ~270 MB/s), not by SSD bandwidth or GPU compute → E004/E005 (explicit `pread` streaming, slot pool) target exactly this.
- Swap during runs: 1.1-1.7 GB used of 2 GB before/after bench + server; grew to 6.4 GB by end of perplexity. Snapshots (`vm.swapusage`, `vm_stat`, `memory_pressure`) before/after each run are in each `results/e001_*.log`.

E002+E003 findings (wired limit 12288 MB for all rows below; same-process A/B, r=3 unless noted; logs `results/e002_*.log`):

| Change vs base | pp512 | tg128 | Verdict |
|---|---|---|---|
| base (`-fa` auto → resolves to off) vs **`-fa on`** | 33.2 → **37.5** | 3.94 → **5.07** | **keep** (+13% / +29%). In E001 `-fa auto` disabled FA ("FA over K/V rows not supported") |
| KV `-ctk/-ctv q8_0` vs f16 (fa on, r=2, f16 run before and after) | 37.3 vs 38.5/37.8 | 4.73 vs 5.13/4.17; d4096 4.65 vs 4.61/4.15 | drop: within drift; KV is only ~330 MB at 16K so it frees nothing |
| `-ub` 128 / 256 / **512** | 15.1 / 24.2 / **40.5** | 4.95 / 5.66 / 5.54 | keep default 512 (prefill collapses below it) |
| `-t` **4** (= P-cores, default) / 8 | **39.2** / 37.0 | **5.76** / 4.94 | keep 4 |
| `--n-cpu-moe` re-sweep at 12288 MB (tg64, r=2) | — | **22: 4.50**, 18: 3.07, 14: 3.99, 10: 1.67, 6: GPU OOM | keep 22: more experts on GPU = more wired memory = less page cache for CPU experts/engram → slower |
| MTP `--spec-type draft-mtp --spec-draft-n-max 1` (server, one shot) | 3.96 vs 5.54 (67-tok prompt) | 2.72-2.80 vs 3.55-4.25 | drop: acceptance 67.6% (mean len 1.68) but -25-35% decode, as predicted for Apple |
| `--n-cpu-moe 22` under default limit (pre-10:02, `e002_fa_default_wired_limit.log`) | -fa off 36.9 / on 39.5 | 5.14 / 5.36 | superseded |

- Raising the wired limit to 12288 MB gives **no measurable gain** here: the bottleneck is CPU-side page faults, and putting more on the GPU (lower `--n-cpu-moe`) makes it worse. `--n-cpu-moe 6` still OOMs.
- PPL unchanged (3.4125) → `-fa on` is quality-neutral.
- Net: E002+E003 = `-fa on` only. The server decode (3.6-4.3) being *below* E001 (5.0-5.3) is the swap state, not the flags: the in-run base without FA was 3.94 tg128. To get a clean E001-vs-E002 number, reboot (resets wired limit, user re-runs sysctl) and rerun both back-to-back.

### Clean reboot comparison A/B/C (2026-12-13) — supersedes the swap-affected E001/E002 absolute numbers above

Reboot → swap 0 MB at start, load < 4 before each config, Chrome still open (~2 GB). All three: UD-Q2_K_XL, `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -ngl 999 --n-cpu-moe 22 -c 16384`, stock llama.cpp 758aae5. Bench = `llama-bench` pp512/tg128 r3, @d16384 r1. Server = `bench/run_server_test.sh` (same prompt and length as E001). Logs `results/clean_{A,B,C}_*.log`.

| Config | Wired limit | Cold prefill (pp512) | Short decode (tg128 bench) | Server decode cold / warm / tool | Long-ctx decode (tg128 @ 16K) | pp512 @ 16K | Warm TTFT (cold) | PPL | Server peak RSS | SSD during decode | Swap start → end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A** = E001 (no `-fa`, auto → off) | default (~10.7 GB) | 40.6 ± 1.6 | 5.37 ± 1.05 | 4.19 / 3.61 / 3.90 | 4.51 | 40.0 | 1.52 s (12.2 s) | (3.4125, E001) | 9.8 GB | 307-339 MB/s | 0 → 2.3 GB |
| **B** = A + `-fa on` (E002) | default | 37.2 ± 1.0 | **5.94 ± 0.37** | **4.68 / 3.80 / 4.13** | **6.04** | 39.4 | 1.29 s (12.6 s) | **3.4125** | 10.6 GB | 306-332 MB/s | 2.2 → 3.4 GB |
| **C** = B + 12288 MB (E002+E003) | 12288 MB | 37.9 ± 2.9 | 6.01 ± 0.45 | 3.86 / 4.55 / 3.50 | 6.16 | 40.2 | 1.29 s (13.4 s) | **3.4125** | 10.0 GB | 286-330 MB/s | 0.9 → 3.0 GB |

- `-fa on` (B vs A): decode +11% bench, +5-12% server, **+34% at 16K**; prefill -8% at 512, equal at 16K; PPL identical. Keep.
- 12288 MB wired limit (C vs B): within noise on every metric (server decode mixed: cold -18%, warm +20%). The limit is harmless but buys nothing while 22 layers of experts stay CPU-mapped; it only matters if a later step puts more on the GPU (e.g. the E005 MoE cache).
- Tool call passes in A, B, C. Swap still grows 2-3 GB per config from the model alone (16 GB RAM vs 15 GiB weights + 11 GiB mmap'd engram).
- **Current best = C** (or B; same speed). Server decode ≈ 4-4.5 tok/s, bench ≈ 6 tok/s.

### E005 expert slot pool = stock MoE cache + macOS direct-I/O patch (2026-12-13)

Base = clean C (`-fa on`, wired limit 12288 MB, `--n-cpu-moe 22`). Server test only (`llama-bench` has no `--moe-cache-mib`); prefill from `llama-perplexity` (2048 tok/pass). Logs `results/e005*_*.log`. "Warm" repeats the same prompt (experts hot) → cold is the fair number.

| Config | Server decode cold / warm / tool | Prompt tok/s cold (67 tok) / tool (208 tok) | Cold TTFT | PPL prefill tok/s | PPL | SSD MB/s, KB/IO (cold chat) | Peak RSS | Swap start → end |
|---|---|---|---|---|---|---|---|---|
| clean C (reference) | 3.86 / 4.55 / 3.50 | 5.0 / 11.5 | 13.4 s | 34 | 3.4125 | 307, ~19 | 10.0 GB | 0.9 → 3.0 GB |
| `--moe-cache-mib 1024` | 4.58 / 4.84 / 4.11 | 5.3 / 12.7 | 12.6 s | — | — | 256, 29.6 | 10.3 GB | 2.8 → 3.0 GB |
| `--moe-cache-mib 2048` | 6.37 / 8.43 / 4.94 | 5.9 / 13.3 | 11.4 s | — | — | 287, 30.2 | 11.4 GB | 3.0 → 3.7 GB |
| `--moe-cache-mib 3072` | 7.17 / 10.69 / 5.10 | 5.2 / 10.8 | 13.1 s | — | — | 322, 30.8 | 12.6 GB | 3.7 → 4.4 GB |
| `--moe-cache-mib 4096` | GPU OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) | — | — | — | — | — | — | — |
| 3072 + `--moe-cache-cpu-share 0` (stock) | 7.96 / 12.65 / 6.17 | 4.8 / 15.2 | 13.9 s | — | — | 263, 31.2 | 11.5 GB | 4.3 → 4.6 GB |
| same, E005 patch, env off (= stock control) | 8.59 / 11.79 / 5.12 | 5.1 / 12.3 | 13.2 s | — | — | 241, 30.2 | 11.1 GB | 2.9 → 3.7 GB |
| **same + `LLAMA_MOE_CACHE_DIRECT_IO=1`** (run 1) | **11.51 / 14.30 / 12.59** | **26.6 / 63.1** | **2.6 s** | — | — | 374, 74.6 | 12.0 GB | 3.6 → 4.0 GB |
| **same, run 2** | **9.18 / 15.10 / 8.73** | **21.5 / 57.6** | **3.3 s** | **112** | **3.4125** (identical) | 520, 51.1 | 11.0 GB | 3.0 → 3.7 GB |

- **The stock MoE cache works on macOS** but uploads misses through mmap page faults. The patch (`patches/E005-expert-slot-pool.patch`, 18 lines in `src/llama-moe-cache.cpp`) compiles the existing iOS path for macOS: F_NOCACHE `pread` reader (8 threads, 32 pinned 2 MiB slots, per-slot backend events), CPU staging buffer on unified memory, `host_statistics64` free-RAM probe. On macOS the automatic choice is forced off, so without `LLAMA_MOE_CACHE_DIRECT_IO=1` it behaves like stock.
- Verified active (`results/e005b_directio_verbose_load.log`): "6.73 GiB of mmap'd host experts, 0.84 GiB of memory available, direct I/O on"; first request: hit rate 24.9%, 529 MiB read with direct I/O.
- Gain vs clean C: **decode ×2.4-3.4** (cold 9.2-11.5 vs 3.9), **prompt ×4-5**, **cold TTFT 13 s → 3 s**, perplexity prefill 34 → 112 tok/s; PPL bit-identical; tool call passes in every run. IOs grow from ~19-30 KB (page faults) to 50-125 KB (expert-sized reads).
- `--moe-cache-cpu-share 0` (upload every miss, never compute it on the CPU) beats the default. 4 GiB cache does not fit next to 22 layers of GPU experts at 12288 MB.
- Not measured: long-context decode @16K (llama-bench lacks the flag; needs a 16K-prompt server run). Swap still 3-4.6 GB: RAM stays the limit.
- **Keep.** New best = clean C + `--moe-cache-mib 3072 --moe-cache-cpu-share 0` + patch + `LLAMA_MOE_CACHE_DIRECT_IO=1`.

### E006 custom Metal kernels + dispatch (2026-12-13)

Base = E005 best (stock MoE cache 3072 MiB, cpu-share 0, macOS direct I/O, `--n-cpu-moe 22`, `-fa on`, 12288 MB). Every trick A/B'd in the same run with `bench/ab_server.sh` (server test off → on) + perplexity on; kernel shapes from the model's exported graph (`results/e006_graph_ops.txt`, `bench/mv_model.sh`). Profile and trick choice: §8 "E006 profile".

| Trick | Change | Kernel A/B | Server decode cold / warm / tool, off → on | PPL | Verdict |
|---|---|---|---|---|---|
| E006 baseline (E005 config) | — | — | 16K prompt: prefill 93.9 tok/s, **decode 5.06** | 3.4125 | — |
| **T14a** q8_0 mat-vec geometry (`patches/T14-mv-geometry-q8_0-short-rows.patch`, `GGML_METAL_T14=1`) | q8_0 `nsg` capped at ceil(blocks/8): k=256 rows (hc_gate, 8192 rows) no longer leave 3 of 4 simdgroups idle | hc_gate 65.8 → **29.3 µs** (32 → 72 GB/s); other q8_0 shapes ±1% | 13.87 / 15.78 / 11.52 → **14.23 / 16.16 / 12.77** (+2.6% / +2.4% / +11%) | **3.4125** (identical) | **keep** |
| T14b `nsg` sweep q5_K / q6_K (env `GGML_METAL_MV_NSG_Q5_K/Q6_K` = 1/2/4/8) | runtime function constant | qkvz q5_K 223-224 µs, LM head q6_K 4354-4371 µs, small q5_K ±1-6%: flat | — | — | drop (default kept) |
| T5 FMA dequant | — | not built: big q8_0/q6_K mat-vec already 88-89 GB/s (≈ peak), q5_K insensitive to geometry | — | — | skipped |
| **Dispatch / split rebalance** (flags) | trade static GPU expert layers for MoE-cache slots at the same GPU budget: `--n-cpu-moe 26 --moe-cache-mib 4096` | — | (22, 3072): 14.36 / 16.04 / 12.06 → **(26, 4096): 15.39 / 17.40 / 14.73**; (30, 5120): 14.65 / 17.26 / 14.57; (40, 8192): 12.89 / 15.46 / 13.14 | (same math) | **keep (26, 4096)** |
| T7/T8/T9 small-op fusion | — | each small op ≤ 1.5% of (overstated) GPU time, no clean ≥ 3% case | — | — | skipped |
| T10, T13, T15, T16 | — | DeltaNet 2.3%, no allocs in profile, quality item, FA 1.2% | — | — | skipped |

**E006 stacked** (T14a + `--n-cpu-moe 26 --moe-cache-mib 4096`, `results/e006_final_*`): server decode **14.07 cold / 16.46 warm / 12.94 tool**, prompt 24-60 tok/s, cold TTFT 2.8 s; **16K prompt (15,659 tok): prefill 102.5 tok/s, decode 14.9 tok/s** (baseline 5.06); PPL **3.4125** identical; peak RSS 11.8 GB; SSD 500-620 MB/s at 95-120 KB/IO.
- Single-kernel tuning had little headroom on M2: the big mat-vecs already run at ~89% of bandwidth. The wins came from one pathological shape (k=256) and from how the experts are split between static GPU placement and the MoE cache.

### E007 model co-design — imatrix re-mix (2026-12-13): rejected

- Calibration: `results/e007_calib_text.txt` = 111 local Markdown docs (llama.cpp docs/tools + ANEForge docs, **excluding** the 4 files of the PPL text), SHA-256 `30a04c7d…`, 64 × 512 tokens → `models/e007/imatrix-calib-docs.gguf` (`results/e007_imatrix.log`). **Eval** text = `results/ppl_fixed_text.txt` (unchanged, disjoint from calibration).
- Needed a fix: `llama-imatrix` aborted with "inconsistent size for MTL0" because the scheduler now names weight copies `s4#MTL0#blk.0.ffn_down_exps.weight` and imatrix took the 2nd `#` segment → `patches/E007-imatrix-sched-copy-name.patch` (take the segment containing a '.').
- Re-mix from UD-Q2_K_XL with `llama-quantize --allow-requantize --keep-split --tensor-type-file` (every tensor pinned to its current type → copied verbatim; only interior layers 2-37 experts changed; engram shard verified byte-identical and the copy deleted). Type files `models/e007/types_{A,B}.txt`.
- Same config for all (E006 stack: T14 + `--n-cpu-moe 26 --moe-cache-mib 4096`), same session:

| Model | Main GGUF | PPL (eval text) | Server decode cold / warm / tool | Prompt tok/s (67 / 208 tok) | SSD cold chat |
|---|---|---|---|---|---|
| UD-Q2_K_XL (reference) | 16.16 GB | 3.4125 | 15.43 / 16.91 / 14.32 | 26.9 / 59.7 | 443 MB/s |
| A: interior down+gate+up experts → Q2_K | 13.74 GB | 4.0726 (**+19.3%**) | 15.64 / 17.35 / 15.30 | 29.5 / 68.5 | 307 MB/s |
| B: interior down → Q2_K, gate/up → IQ2_XXS | 12.38 GB | 4.3486 (**+27.4%**) | 15.65 / 17.04 / 15.92 | 30.4 / 69.8 | 281 MB/s |

- Both fail the gate (PPL ≤ +3%), and the speed gain is small (+1-7% decode, +10-17% prompt): with the MoE cache + direct I/O the decode is no longer bound by expert bytes (warm-chat SSD traffic 12-76 MB/s). Requantizing already-3-bit IQ experts to 2-bit loses far more than a re-mix from a higher-precision source would. **Keep UD-Q2_K_XL.** The variant GGUFs were deleted 2026-12-13 (user-approved); `models/e007/imatrix-calib-docs.gguf` + `models/e007/types_{A,B}.txt` remain to rebuild them.

### E008 verification gates + launcher presets (2026-12-13)

- `launch/qwen4.sh PRESET [extra args]` (PORT/HOST env). Engine for all presets: UD-Q2_K_XL + original engram, `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -ngl 999 -fa on --moe-cache-cpu-share 0`, env `LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1`. Checks `iogpu.wired_limit_mb`; with the default cap it falls back to `--n-cpu-moe 30 --moe-cache-mib 3072` (2048 for ultra-ctx) and warns.

| Preset | Placement (12288 MB) | Context | Mode |
|---|---|---|---|
| fast | `--n-cpu-moe 26 --moe-cache-mib 4096` | 16K | non-thinking (temp 0.7, top_p 0.8, top_k 20, presence 1.5) |
| turbo | `--n-cpu-moe 30 --moe-cache-mib 5120` | 8K | non-thinking |
| quality | `--n-cpu-moe 26 --moe-cache-mib 4096` | 16K | thinking (temp 1.0, top_p 0.95, top_k 20) |
| ultra-ctx | `--n-cpu-moe 26 --moe-cache-mib 3072`, 1 slot | 64K | non-thinking |

- Gates `bench/gates.py` via `bench/run_gates.sh PRESET "GATES"` (logs `results/e008_*_gates.log`):
  - coding: 5 Python tasks, model code run against asserts in an isolated `python3 -I` subprocess (temp dir, 10 s timeout); pass ≥ 4/5.
  - tools: 20 requests over 6 tool schemas, right tool + key args; pass ≥ 18/20.
  - needle: 3 facts at 10/50/90% of a ~60K-token context built from local text; all 3 required.

| Preset | coding | tools | needle |
|---|---|---|---|
| fast | **5/5** (45 s) | **20/20** (78 s) | — |
| turbo | — | **20/20** (78 s) | — |
| quality (thinking, ×6 token budget) | **5/5** (93 s) | **20/20** (87 s) | — |
| ultra-ctx | — | — | **3/3** at **64,552 tokens**: prefill **106 tok/s**, decode **12.3 tok/s** (613 s) |

### E009 ANE prefill offload — feasibility only (2026-12-13)

- `bench/e009_ane_linear.py`: Gated DeltaNet in-projection `linear_attn_qkvz` (x[512×2048] @ W[12288×2048]ᵀ, one prefill ubatch) compiled with ANEForge: **fp16 3.57 ms (7.2 TFLOPS, relerr 5e-4), int8 3.02 ms (8.5 TFLOPS, relerr 1e-2)** vs Metal q5_K mul_mm in llama.cpp **12.24 ms** (exported-graph op, `results/e009_metal_qkvz.log`) → ANE 3.4-4× faster on this op.
- Prefill profile (`results/e009_p00_profile_prefill.log`, 2K prompt, 94.7 tok/s): expert MUL_MAT_ID ~35%, **dense projections ~37%** (q5_K 19.4, q8_0 16.4), FA 11%, DeltaNet 6% of GPU op time; GPU op time ≈ 70% of wall → dense ≈ 17-25% of prefill wall.
- Upper bound if all dense projections moved to the ANE at 3.5×: **≤ ~15% faster prefill**, minus CPU↔ANE copies and int8 requant quality (Q5_K/Q8_0 → int8 or fp16 ×2-3 the bytes, 2 GB per-program cap → several programs). Decode unaffected (mat-vec at batch 1 is bandwidth-bound, ANE dispatch ~0.2 ms/call). Needs a ggml ANE backend → **not integrated**; recorded as a possible later step.

## 9. Final summary (2026-12-13)

**Best config** (`launch/qwen4.sh fast`; needs `sudo sysctl iogpu.wired_limit_mb=12288` after each reboot): stock llama.cpp 758aae5 + `patches/E005-expert-slot-pool.patch` + `patches/T14-mv-geometry-q8_0-short-rows.patch`, model Unsloth **UD-Q2_K_XL** with only `output.weight` requantized to q4_K (E011, `models/e011/`; `quality` preset uses the unmodified file), IQ4_NL engram on SSD.

*Updated after round 2 (E010-E012): decode 15.5 cold / 17.1 warm / 14.6 tool, 16K decode 15.4, PPL 3.4331 (+0.6% from the q4_K head; 3.4125 with the `quality` preset).*

| Metric | E001 stock (clean A) | **Best (E006 stack)** |
|---|---|--- |
| Decode, short chat (server) | 3.6-4.2 tok/s | **14-15.4 cold, 16.5-17.4 warm, 13-14.7 tool call** |
| Decode @ 16K context | 4.5 (bench) | **14.9** |
| Decode @ 64K context | — | **12.3** |
| Prefill | 5-11 tok/s (server, short) · 40 (pp512 bench) | 24-70 short prompts · **102.5 @ 16K · 106 @ 64K** |
| Cold TTFT (67-token prompt) | 12-13 s | **2.3-2.8 s** |
| PPL (fixed text, 24×512) | 3.4125 | **3.4125** (bit-identical) |
| Gates | tool call OK | coding 5/5, tools 20/20, 64K 3-needle 3/3 |

≈ **3.5-4× faster decode, ~10× faster prefill than stock**, quality unchanged.

What worked (in order of gain):
1. **E005 MoE cache + macOS direct I/O**: stock `--moe-cache-mib` (GPU slots for CPU-side experts, recency×frequency LRU) plus an 18-line patch enabling its F_NOCACHE `pread` reader on macOS (it was iOS-only). Decode ×2.4-3.4, prefill ×4-5, TTFT 13 s → 3 s.
2. **E006 split rebalance**: `--n-cpu-moe 26 --moe-cache-mib 4096` (fewer static GPU experts, more cache) +7-22%; long-context decode no longer collapses (16K: 5.1 → 14.9).
3. **`-fa on`** (E002): +11% decode, +34% at 16K.
4. **T14a** q8_0 short-row mat-vec geometry: hyper-connection gate kernel 2.25× faster, +2.5-11% decode.

What did not: KV q8_0, `-ub`, 8 threads, MTP speculative decoding (-25-35%), lower `--n-cpu-moe` without the cache (wired GPU memory starves the page cache), the 12288 MB limit on its own, engram streamer (engram is 0.5% of I/O, skipped), generic mat-vec `nsg` tuning and FMA dequant (kernels already ~89% of bandwidth), the imatrix re-mix (PPL +19-27% for +1-7% speed; requantizing 3-bit IQ experts loses too much), ANE prefill (≤ 15% upside, needs a new backend).

Where the remaining gap is (after round 2): ~35% GPU idle per decode token from 26 MoE-cache slot-map syncs — inherent on Metal + 16 GB because the CUDA in-graph lookup needs the GPU to read host experts in place (E010); expert misses on cold prompts; the LM head is now 3 ms (q4_K). Next candidates would need new data or hardware: re-mixing from a higher-precision source (download) so more experts fit in RAM, or a machine with more unified memory (all experts resident → no per-layer syncs).

### Round 2: E010-E012 (2026-12-13)

**E010 scheduler splits — flat, nothing kept.**
- `GGML_SCHED_DEBUG=2` on a decode graph (fast config): 28 splits, all Metal→Metal; split 1 takes the inputs, **every other split boundary is a `moe_cache.slot_map-L` input, one per CPU-side MoE layer (26)**. The slot map depends on the router's top-k computed earlier in the same graph → per layer: GPU router → sync → CPU reads the ids, plans slots, uploads misses with direct I/O → next split. The engram gather is not a split cause (its result enters with the first split).
- Stock has an in-graph lookup (`LLAMA_MOE_CACHE_IN_GRAPH`, device-side LRU ops assign/book/fill) that removes these syncs, but only for CUDA: `ggml/src/ggml-cuda/internal-ops.cu` (698 lines) + a host buffer type the device reads at host addresses. Metal has neither (`get_host_buffer_type = NULL`). A Metal port would need the GPU to read the CPU-side experts in place, i.e. wrap 6.7 GiB of mmap'd experts in resident (wired) buffers — impossible next to 7+ GiB of GPU weights on 16 GB. **Not pursued.**
- Cheaper syncs: `GGML_METAL_SYNC_SPIN=1` (poll command-buffer status with `sched_yield` instead of `waitUntilCompleted`). First A/B (off→on) +6-8%, **reverse order (on→off) 15.11/15.22/14.62 vs 15.38/17.02/14.59 → order bias, no gain. Dropped** (`patches/T11b-metal-sync-spin.DROPPED.patch`). The same reverse check confirmed T14a (on first: 14.99/16.71/14.25 vs 14.66/16.12/13.99, +2-4%).
- Lesson recorded: server A/B runs need both orders (the second run benefits from a warmer page cache, ~5%).

**E011 LM head — kept (q4_K).** Head kernel [2048×248320] alone (`results/e011_head_kernel.log`): q6_K 4.58 ms, q5_K 4.41 ms (−4%, not tried further), **q4_K 2.99 ms (−1.6 ms/token)**. Only `output.weight` requantized q6_K→q4_K from the local GGUF (`models/e007/types_head_q4_k.txt`, base type Q5_K_M + calibration imatrix only to satisfy the IQ-type check; every other tensor copied verbatim; engram copy byte-identical, deleted) → `models/e011/Qwen4-35B-A3B-head-q4_k-00001-of-00002.gguf` (16.03 GB).
- PPL **3.4331 vs 3.4125 (+0.60%, inside ±0.095)** — within the ≤ +1% rule.
- Server on / off / on (same run): 15.50 / 17.41 / 14.59, **15.24 / 16.99 / 14.35**, 15.68 / 17.46 / 14.75 → **+2.3% / +2.6% / +2.2%**.
- Top-k candidate head: skipped (needs a graph/arch change, not a cheap test).

**E012 placement re-tune on the final stack** (q4_K head): (24, 3584) 15.91/17.63/14.64, (26, 4096) 15.74/17.52/14.83 and 15.57/17.33/14.55, (28, 4608) 15.27/17.69/14.71 → flat within noise; **keep `--n-cpu-moe 26 --moe-cache-mib 4096`**. `launch/qwen4.sh`: fast/turbo/ultra-ctx use the q4_K-head model when present, quality keeps the original q6_K head.
- Final (`results/e012_*`): server decode **15.52 cold / 17.13 warm / 14.58 tool**, 16K prompt prefill 101.9 tok/s, **16K decode 15.38**; gates: fast coding 5/5, tools **19/20** (one case answered in text instead of calling send_email; was 20/20 with the q6_K head — a small q4_K-head effect or sampling), quality tools 20/20, ultra-ctx 64K needle 3/3 (prefill 107, decode 12.7).

## 8. Design notes

### E004 engram streamer — skipped (2026-12-13)

- Code path: `src/models/qwen4exp.cpp` `llm_graph_input_qwen4exp_ple::set_input` hashes the last 1-3 tokens into **16 row indices per token** (3-gram, 8 heads per n-gram, 16 heads), calls `llama_prefetch_rows` (merged `madvise(MADV_WILLNEED)`), then `ggml_get_rows` on the CPU-mapped `per_layer_token_embd` (`--lazy-mode on` = mmap + `POSIX_MADV_RANDOM` over the tensor, no read-ahead).
- Row = 128 × IQ4_NL = 72 B. Per decode token: 16 rows → ≤ 16 × 16 KiB page faults = **≤ 256 KB/token**, already prefetched in parallel by stock code.
- Measured decode traffic (E001/clean A-B): 270-340 MB/s at ~5 tok/s ≈ **54 MB/token**, ~19 KB per IO, ~14K IOPS. So the engram is ≈ 0.5% of SSD traffic; the rest is routed experts paged through mmap. Expected E004 gain < 1% → skipped (user decision "Skip to E005").

### E005 expert slot pool — design (2026-12-13)

**Finding: stock llama.cpp @ 758aae5 already contains the RFC #23324 design** as `src/llama-moe-cache.{h,cpp}` (2.1K lines), flags `--moe-cache-mib N` (default 0 = off) and `--moe-cache-cpu-share F`:
- A device (Metal) buffer of slots for the experts of **CPU-resident** MoE layers (those moved by `--n-cpu-moe`). Per layer a host slot map; the scheduler copy callback uploads missing experts; small ubatches do lookup + copy inside the graph.
- Eviction = **ClassLRU**: one LRU list per frequency class, class = floor(log2(CRF)), CRF = uses decayed with a half-life of N tokens and **kept across evictions** → hot experts stick (covers T4 without a calibration pass).
- Misses: `cpu_share` of them computed on CPU from the mmap'd experts, the rest uploaded.
- Uploads: `moe_cache_reader` reads expert byte ranges with direct I/O (`pread`, page-aligned, worker threads, ring of pinned slots, `ggml_backend_event` per slot ≈ MTLSharedEvent sync) — T1/T2/T3.
- **macOS gap**: the direct-I/O reader, the `F_NOCACHE` open, the unified-memory staging buffer and the free-RAM probe are compiled only for Linux, Windows and **iOS** (`__APPLE__ && TARGET_OS_IOS`). On macOS it logs "direct I/O is not supported on this platform" and uploads through mmap (= the page-fault path we measured).
- `llama-bench` has no `--moe-cache-mib`, so measure with `run_server_test.sh` + `llama-perplexity` (both use common args).

Plan:
1. **E005a (flags only)**: clean C + `--moe-cache-mib` sweep 1024 / 2048 / 3072 (GPU budget at 12288 MB wired limit: ~7.8 GiB GPU experts + KV/compute ≈ 8.5 GiB → ≤ ~3 GiB cache), `--moe-cache-cpu-share` 0 vs default. Measure decode, SSD MB/s and IO size, swap, RSS.
2. **E005b (patch)**: widen the iOS-only gates in `llama-moe-cache.cpp` to macOS (F_NOCACHE reader, CPU-buffer staging on unified memory, `host_statistics64` free-RAM probe), **runtime opt-in `LLAMA_MOE_DIRECT_IO=1`** so the stock build stays reproducible. Save as `patches/E005-expert-slot-pool.patch`.
3. Interaction with `--n-cpu-moe`: the cache only serves CPU-resident layers, so a larger cache may favour a *higher* `--n-cpu-moe` (fewer wired GPU experts, more RAM for the OS) — short re-sweep 22 vs 30 with the best cache size.
4. Keep only if server decode beats clean C and PPL stays 3.4125.

### E006 profile (2026-12-13) — E005 best config, short-context decode

Tools: `xctrace` Metal System Trace + Time Profiler (`results/traces/e006_decode_short.trace`, 12.9 tok/s under trace) and a profiling-only switch `GGML_METAL_PROFILE_OPS=1` (`patches/P00-metal-op-profiler.patch`: each fused op group in its own command buffer, GPU start/end summed per op × weight type × shape; `results/e006_p00_profile_short.log`, 45 dumps ≈ 136 decode tokens).

Wall time per token ≈ 77 ms (12.9 tok/s):
- **GPU busy 60-68%** (~50 ms), MoE-cache blit uploads < 1%.
- **GPU idle ~35%** (~27 ms): ~33 Metal graphs per token = the scheduler splits the graph between Metal and CPU about once per CPU-resident MoE layer (22 with `--n-cpu-moe 22`) plus engram/router pieces; each split = CPU sync + submit. CPU samples: command-buffer submit ~14%, direct-I/O `pread` 11%, MoE-cache copy/upload ~3%.

GPU op time by kind (share of profiled GPU time; small ops are overstated by the one-buffer-per-op method):

| Share | Op | Notes |
|---|---|---|
| 30.9% | MUL_MAT q8_0 (dense: [4096×2048], [256×8192], [8192×260], [2048×8192] …) | non-expert projections + hyper-connection mixers; big ones ~63 GB/s, small [256×8192] ~27 GB/s (launch-bound) |
| 18.9% | MUL_MAT q5_K ([2048×12288] DeltaNet in-proj, [2048×512], [512×2048]) | [2048×12288] ≈ 61 GB/s |
| 8.9% | MUL_MAT q6_K LM head [2048×248320] | 417 MB read per token, ~79 GB/s |
| 18.5% | MUL_MAT_ID experts (iq3_xxs 10.7, iq3_s 4.1, iq4_xs 3.7) | the routed experts, incl. cache-slot reads |
| 2.5% / 1.6% | MUL_MAT f32 / bf16 (router, small) | |
| 2.3% | GATED_DELTA_NET | < 3% → T10 skipped |
| 1.2% | FLASH_ATTN_EXT | short ctx; re-check at 16K |
| ~15% | elementwise/norm/HC/cpy/concat/sigmoid/scale/softmax … (≈ 30 kinds, each ≤ 1.5%) | overstated; fusion candidates T7-T9 |

Trick order chosen by measured share (skip < 3%):
1. **T14 mat-vec launch geometry** for q8_0 / q5_K / q6_K (≈ 59% of GPU op time; M2 runs these at 61-79% of ~100 GB/s): sweep `nsg` (runtime function constant) and `nr0` (template constant) per type.
2. **T5 FMA dequant** inside the same q8_0 / q5_K / q6_K mat-vec kernels (same 59%; may change float order → PPL check).
3. **Graph splits / GPU idle (~35% of wall)**: closest list items T11/T12, but the cause is the scheduler splitting at CPU-resident MoE layers, not Metal encoding (stock already commits every 256 nodes without waiting). Investigate split count per token first; may need a scheduler change → report before coding.
4. T7/T8/T9 small-op fusion only if a clean measurement shows ≥ 3% of wall.
Skipped: T10 (DeltaNet 2.3%), T13 (zero-alloc, no alloc seen in profile), T15 (quality item, E007), T16 (KV pruning — check 16K profile first; FA 1.2% at short ctx). Long-context baseline: 16K prompt (15,659 tok) prefill 93.9 tok/s, **decode 5.06 tok/s** (short: 9-11.5) → `results/e006_base_long16k_*`.
