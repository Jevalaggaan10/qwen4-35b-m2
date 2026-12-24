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
| E013 ✅ 2026-12-16 (diagnostic: 0.2 ms wait+readback, ~1 ms/miss × 0.2, 0.27 ms encode+commit) | Time the parts of each ~0.87 ms per-layer sync (readback / slot plan / pread / encode+commit) — decides E020 | diagnostic |
| E014 ✅ kept `-ub 1024` (+33% 16K prefill) | Prefill batch sweep `-ub/-b` 1024 / 2048 (only ≤ 512 tested; curve was still rising); measure with the 16K server test | prefill +15-50% |
| E015 ✅ kept as opt-in `edit` preset (+34% edit turns) | `--spec-type ngram-mod` (`--spec-ngram-size-n 24 --draft-min 48 --draft-max 64`) as an opt-in preset; flags only | 0 on new text, +50-180% on edits / copy-heavy turns |
| E016 ❌ dropped (6/8 PPL +3.6%) | Fewer experts with decoupled normalization (run top-6, divide by top-8 prob sum; then 5/4 over top-16) — patch at `norm_w` in `src/llama-graph.cpp`; plain `expert_used_count=6` = +4% PPL (arXiv 2609.04575) | decode +3-8% |
| E017 ❌ dropped (q3_K head kernel slower) | LM head q4_K → q3_K (local requant) | +1-2% |
| E018 ✅ kept λ=0.1 (+6.6% cold, PPL +0.85%) | Cache-Prior: bias router selection toward experts resident in the MoE cache (λ sweep 0.2-0.5), weights from unmodified logits (arXiv 2412.00099) | +3-10% cold |
| E019 ⏭ not run (download not approved) | Fresh Unsloth UD-IQ2_M main file (~15 GB download, needs user OK) | −2% to +6% |
| E020 ❌ dropped (built: no gain) | Pre-encode next GPU work while CPU plans slots — only if E013 shows encode+commit ≥ 0.25 ms/sync | 0-15% |
| E021 ❌ not built (λ=1 PPL 28.7) | Cached-experts-only routing (syncs 26 → ~1) — only if E018 at full strength stays in the PPL budget | up to +30-45%, high quality risk |

Round-3 rules: both-order A/B (`bench/ab_server.sh`), PPL budget ≤ 3.515 total (q4_K head already uses +0.6%), tools ≥ 18/20, coding 5/5, 64K needle 3/3. Dead ends found by the research (don't retry): expert prediction/prefetch (measured negative on Apple twice), running predicted experts directly, MTP with p-min, DFlash (no Qwen4 drafter), REAP (needs BF16), trellis/EXL3 quants (no Metal), other engines (best 16 GB number elsewhere 15.0 tok/s on M5), MTLSharedEvent signalling (−8%), shared-expert overlap (0.05 ms vs 0.87 ms gap).

**Round 4 — reach the device limit** (revised 2026-12-16; 8-bit track done 2026-12-20, see §7 Round 4)

Ceiling accounting (E022, done on paper — `ggufbytes` over the fast GGUF): bytes read per decode token = dense 1.60 GB (Q8_0 0.92, Q5_K 0.52) + LM head 0.29 + shared expert 0.09 + routed experts 8/256 × 13.72 = 0.43 → **2.41 GB/token**. At the measured ~89 GB/s GPU stream rate the lossless batch-1 roofline is **~37 tok/s** (42 at 100 GB/s). We decode ~15.5 → **~42% of roofline**: per token ~65 ms = ~27 ms ideal bandwidth + ~15 ms kernel inefficiency (small/launch-bound mat-vecs) + ~23 ms GPU idle at the 26 slot-map syncs (E010/E013). Below the 60% rule, with a known partial barrier (syncs) → not done.

Lessons carried into this round:
- On the unmodified UD-Q2_K_XL our llama.cpp stack (15.5 tok/s) is already level with a well-tuned custom engine, so the remaining gap is not "llama.cpp vs custom engine".
- The proven next lever for this model is **multi-token verification**: MTP drafting (up to 3 tokens) plus suffix/ngram drafting, made cheap by verify kernels that read each weight block once for all draft tokens.
- A requant of interior experts from this same file (gate/up IQ2_XXS, down Q2_K) only looks fine on functional gates; we measured it at PPL +27% and +1-7% speed (E007 B), so it stays rejected.
- Unified memory can't add bandwidth by letting CPU and GPU work on experts at the same time; split-memory tricks (VRAM cushions, PCIe tuning, per-core ISA fixes) don't apply.

Run order: **E025 first** (cheap, local; its own same-run A/B against the current `fast` stack, so earlier comparisons stay valid; if kept it becomes the base for everything after), then E023 → E024 → E026 → E028. E027 needs a download OK.

| Step | What | Why / evidence | Expected |
|---|---|---|---|
| E022 | ✅ Ceiling accounting (above) + adopt the stop rule: independent auditor subagent with a fixed brief after each round; stop only at ≥ 60% of roofline or a written structural barrier, or two rounds < 5% gain | prevents stopping early and self-certifying | process |
| **E023** ✅ 2026-12-17 (opt-in `agent` preset: tool +40%, edit +66%, chat flat) | **Re-test MTP on the current stack**: `--spec-type draft-mtp --spec-draft-n-max 1 / 2 / 3`, alone and stacked with `ngram-mod` (the `edit` preset flags); both-order A/B on chat, tool suite and edit workloads | our only MTP test (E002) ran before the expert cache, under 5-7 GB swap, n-max 1, once. Verify now shares the 2 GB of dense + head reads across draft tokens (Metal `mul_mv_ext` handles 2-8 tokens in one pass) and shares the 26 syncs per step | 0 to +60% if acceptance ≥ 70% |
| E024 ❌ dropped 2026-12-20 (built: shared-read kernel 28-117% slower) | Multi-token verify for routed experts (only if E023 shows expert re-reads dominate verify): MUL_MAT_ID path that reads an expert block once for all draft tokens routed to it | the research found llama.cpp Metal re-reads each token's experts in small batches | makes E023 pay at n-max 2-3 |
| E025 | Dense Q8_0 → Q6_K requant (local, from the near-lossless Q8_0; experts untouched). First time the kernel on the exported shapes (`bench/mv_model.sh`) — E017 showed some K-quant kernels are compute-bound on M2 | dense Q8_0 is 0.92 of the 2.41 GB/token | +5-9% decode, PPL ≈ +0.1-0.3% |
| E026 ✅ 2026-12-20 (`fast` agrees with the unmodified model on 96.9% of top-1 tokens) | Gate addition: top-1 / top-5 logit agreement vs the unmodified model as an early cheap check — never replacing coding/tool gates (logits can pass while coding fails) | catches regressions earlier | process |
| E027 | Whole model GPU-resident: Unsloth UD-IQ1_M main (~10.8 GB, needs download OK) → no CPU-side experts, no syncs; retune wired limit ~13 GB | removes the 23 ms idle outright; quality cost KLD 0.25 vs 0.09 (Unsloth) → separate lossy preset | +40-100% (est.) |
| E028 ⏭ skipped 2026-12-20 (no small-op type above ~2% of GPU op time) | Small-op fusion (T7-T9) only if a fresh profile after E023-E025 shows ≥ 3% of wall in elementwise/norm ops | ~15 ms/token kernel inefficiency is partly launch overhead | +0-5% |
| — | Dropped from the earlier draft: requant from a higher-precision source (Q8_0 = 60 GB, BF16 = 113 GB, disk 39 GB free); custom engine (no evidence it beats our stack on unmodified weights) | | |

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
- Single-kernel tuning had little headroom on M2: the big mat-vecs run at 61-79 GB/s (89 GB/s is the stream rate), so some kernel headroom remains (~15 ms/token in the E022 accounting). The wins came from one pathological shape (k=256) and from how the experts are split between static GPU placement and the MoE cache.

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

*Updated after round 3 (E013-E021, 2026-12-16): fast preset adds `-ub 1024` and Cache-Prior λ=0.1 → long-prompt prefill +32% (16K: ~130 tok/s, 64K: 125 tok/s), decode about neutral vs round 2 (warm +18%, tool +6%, cold −4%, 16K −9%, all within noisy same-session A/Bs), PPL 3.4624; new opt-in `edit` preset (+34% on copy-heavy edit turns). Dropped: fewer experts (PPL), q3_K head (slower kernel), pre-encoding (no gain); cache-only routing not viable (PPL 28.7 at full bias).*

| Metric | E001 stock (clean A) | **Best (E006 stack)** |
|---|---|--- |
| Decode, short chat (server) | 3.6-4.2 tok/s | **14-15.4 cold, 16.5-17.4 warm, 13-14.7 tool call** |
| Decode @ 16K context | 4.5 (bench) | **14.9** |
| Decode @ 64K context | — | **12.3** |
| Prefill | 5-11 tok/s (server, short) · 40 (pp512 bench) | 24-70 short prompts · **102.5 @ 16K · 106 @ 64K** |
| Cold TTFT (67-token prompt) | 12-13 s | **2.3-2.8 s** |
| PPL (fixed text, 24×512) | 3.4125 | **3.4125** (bit-identical) |
| Gates | tool call OK | coding 5/5, tools 20/20, 64K 3-needle 3/3 |

Round-2 estimate (superseded by the same-session Round 4 comparison, §7: decode ~1.7-4.4x short chat / 3.9x at 16K / 3.5x at 64K, prefill 3.7-4.2x, `fast` PPL +1.5%).

What worked (in order of gain):
1. **E005 MoE cache + macOS direct I/O**: stock `--moe-cache-mib` (GPU slots for CPU-side experts, recency×frequency LRU) plus an 18-line patch enabling its F_NOCACHE `pread` reader on macOS (it was iOS-only). Decode ×2.4-3.4, prefill ×4-5, TTFT 13 s → 3 s.
2. **E006 split rebalance**: `--n-cpu-moe 26 --moe-cache-mib 4096` (fewer static GPU experts, more cache) +7-22%; long-context decode no longer collapses (16K: 5.1 → 14.9).
3. **`-fa on`** (E002): +11% decode, +34% at 16K.
4. **T14a** q8_0 short-row mat-vec geometry: hyper-connection gate kernel 2.25× faster, +2.5-11% decode.

What did not: KV q8_0, `-ub`, 8 threads, MTP speculative decoding (-25-35%), lower `--n-cpu-moe` without the cache (wired GPU memory starves the page cache), the 12288 MB limit on its own, engram streamer (engram is 0.5% of I/O, skipped), generic mat-vec `nsg` tuning and FMA dequant (no gain measured; big mat-vecs at 61-79 GB/s), the imatrix re-mix (PPL +19-27% for +1-7% speed; requantizing 3-bit IQ experts loses too much), ANE prefill (≤ 15% upside, needs a new backend).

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

### Round 3: E013-E021 (2026-12-16)

Rules: both-order A/B, PPL budget ≤ 3.515 for the fast preset, gates on the final stack, every code change env-gated in `patches/`. Sources and per-source results: [SOURCES.md](SOURCES.md) §5. Measurement conditions were noisier than round 2: swap 5-8 GB until Chrome was closed mid-round, load average 4-11 from other processes → absolute tok/s are lower than round 2's clean runs; only same-run A/B deltas are used for decisions. Column "GPU-resident model" = whether the result would still matter for a planned fully GPU-resident smaller model (E022, UD-IQ1_M ~10.8 GB, no CPU-side experts → no MoE-cache syncs).

| Step | What was done | Result | Decision | GPU-resident model (E022) |
|---|---|---|---|---|
| **E013** sync anatomy (`patches/E013-sync-profiler.patch`, `LLAMA_SYNC_PROF=1`) | timers in the MoE-cache copy callback and the scheduler split loop, 400-token decode | per CPU-side layer sync: wait for GPU + id readback 200-230 µs, slot plan 1-4 µs, expert uploads 150-230 µs (only 0.16-0.23 misses/sync → ~1 ms per miss incl. direct-I/O pread), slot-map write ~20 µs; scheduler encode+commit of the next split 240-315 µs (≈ 0.27 ms) | encode+commit ≥ 0.25 ms → E020 built | n/a (no syncs) |
| **E014** prefill ubatch (flags) | `-ub` 512 / 1024 / 2048 (`-b` ≥ ub), 16K-prompt server test, order 512→2048→512 | 16K prefill 95.9/107.7 → **136.6/134.0 (+33%)** → 141.8/154.4 (+45%); short decode 12.4/13.6 → 15.7/14.8 → 14.0/**5.8** (2048 collapsed once under swap pressure); 64K needle still passes at 1024 (prefill 107 → **125 tok/s**) | **keep `-ub 1024 -b 2048`** | likely still helps (amortizes weight reads per ubatch), smaller gain |
| **E015** `ngram-mod` (flags) | `--spec-type ngram-mod --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 64`; new `edit` workload in `bench/chat_client.py` (paste a 4 KB file, rename a function, return the whole file) | edit turn 12.13/13.16 → **16.96/17.57 tok/s (+34%)**, 84% draft acceptance, turn time 67 → 53 s; fresh chat cold −3%/+9%, warm +6/+8% | **keep as opt-in `edit` preset** (fresh text not slower) | yes, probably larger (verify is cheaper when resident) |
| **E016** fewer experts (`--override-kv qwen4exp.expert_used_count=int:k1` + decoupled denominator `LLAMA_MOE_K2`) | k=6 speed A/B both orders; PPL for plain 6, 6/8, 5/16, 4/16 | decode k=6 vs 8 ≈ +5% (cold +1.5%, tool +6%); PPL plain-6 3.8019 (+10.7%), **6/8 3.5574 (+3.6%)**, 5/16 3.9131, 4/16 4.2122 | **drop** (over budget; paper's −1.6% does not transfer to 2-3-bit experts) — `patches/E016-decoupled-topk-norm.DROPPED.patch` | maybe re-test (different bits), expect worse at IQ1 |
| **E017** q3_K LM head | head kernel on the exported shape | q4_K 3.06 ms (87 GB/s) vs **q3_K 4.04 ms (51 GB/s)** — q3_K mat-vec is compute-bound on M2 | **drop** (no model built) | same kernel result |
| **E018** Cache-Prior (`patches/E018-cache-prior.patch`, `LLAMA_MOE_CACHE_PRIOR=λ`) | per CPU-side layer, add λ·(top-1 prob)·resident-mask to the selection scores; mask = cache state when the graph starts (graph input, no new sync); weights from unbiased probs | PPL λ=0.05 3.4310, **λ=0.1 3.4624 (+0.85%)**, 0.2 3.5613, 0.35 3.8946, 0.5 4.3382, 1.0 **28.72**; speed at λ=0.1 (both orders): cold 13.32/14.31 → **14.82/14.63 (+6.6%)**, warm +5%, tool ±0, short prompt +11% | **keep λ=0.1** in fast/turbo/ultra-ctx/edit (not in quality) | n/a (no cache) |
| E019 fresh UD-IQ2_M | — | — | not run (download not approved) | — |
| **E020** pre-encode next split (built, then removed) | Metal deferred commit + scheduler encodes split L+1 before the copy callback, commits after it | greedy output byte-identical over 200 tokens, but A/B (both orders) cold −3%/−1%, warm +19%/−6%, tool −3%/−32% → no gain; also needed the last split excluded (encode-before-readback corrupted the selected expert ids there) | **drop** — `patches/E020-preencode-next-split.DROPPED.patch` | n/a |
| **E021** cache-only routing | not built | λ=1.0 already gives PPL 28.7: the model does not tolerate cache-steered routing | **not built** | n/a |

**Round-3 stack vs round-2 stack** (same session, both orders, load average 9-11; `results/r3ab_*`):

| | Round 2 fast | Round 3 fast (`-ub 1024` + Cache-Prior 0.1) | Change |
|---|---|---|---|
| 16K prompt prefill | 95.3 / 100.9 | **132.9 / 126.0** | **+32%** |
| Short prompt (67 / 208 tok) | 20.7 / 19.0 · 52.2 / 47.2 | 22.5 / 23.9 · 53.3 / 64.3 | +16% / +18% |
| Decode cold / warm / tool | 12.78 / 14.11 / 11.37 · 13.99 / 12.47 / 12.05 | 12.95 / 15.67 / 12.20 · 12.63 / 15.67 / 12.65 | −4% / +18% / +6% |
| Decode @ 16K | 13.01 / 13.71 | 11.40 / 12.80 | −9% (mixed) |

Final gates on the round-3 stack (`results/r3_*`): fast coding **5/5**, tools **18/20** (exactly the threshold; two calendar/search requests answered in text), edit tools 19/20, ultra-ctx 64K needle **3/3** (prefill 125, decode 12.4 tok/s). PPL of the fast stack **3.4624** (budget 3.515). Net: a clear prefill gain, decode about neutral overall (warm/tool up, cold and long-context decode slightly down within noise), large wins on copy-heavy edit turns via the opt-in preset.

### Round 4: 8-bit dense track (2026-12-17 to 2026-12-20)

The Mac was rebooted between the E023 runs (2026-12-17) and the E024/E026 runs (2026-12-20). Only same-session A/B deltas are used for decisions.

| Step | What was done | Result | Decision |
|---|---|---|---|
| **E023** MTP re-test | `--spec-type draft-mtp --spec-draft-n-max 2 / 3`, order base-2-3-3-2-base, then 16K both orders. n-max 1 only appeared in a first screen that ran out of GPU memory: MTP does not fit next to a 4096 MiB expert cache, so these runs use 3584 MiB | Decode, mean of two runs, base vs n=2 vs n=3: cold chat 13.9 / 13.7 / 13.6 (flat), tool call 13.3 / 17.8 / **18.6 (+40%)**, edit turn 14.2 / 19.5 / **23.6 (+66%)**. 16K: decode 14.1 / 14.2 / 13.8 (flat, n=3 ranged 11.5-16.1), prefill 139.7 / 127.0 / 121.7 (-9% / -13%). Draft acceptance (n=3): chat 44-48%, 16K 57%, edit 99%, tool 100% (30 tokens only) | opt-in `agent` preset, n=3. Not in `fast`: no gain on chat, slower long prefill |
| **E024** one expert read for all draft tokens | Expert overlap traced in 4-token verify steps, then a MUL_MAT_ID kernel for IQ3_XXS / IQ3_S that unpacks a shared expert once (correct in 48/48 backend tests) | Distinct / selected experts 0.70 (edit) and 0.59 (tool), so at most 30-41% of expert reads could be saved; experts are ~34% of GPU op time with MTP. The kernel itself ran **28-117% slower** than stock in all 13 IQ3_XXS shapes timed, even when all tokens share every expert (run on battery, same-run off/on/on/off; IQ3_S was cut off by the time cap, so not timed) | drop, `patches/E024-shared-expert-read.DROPPED.patch`. One implementation was tried; a better kernel is possible, but the ceiling is low |
| **E026** logit agreement | Greedy next-token agreement with the unmodified model over 8 prompts x 64 positions (`gates.py logits`, reference `bench/e026_logits_ref.json`). The reference model scores 512/512 against itself | `fast`: top-1 **96.9%** (496/512), top-5 overlap 93.4% | keep as an early check (pass at 90% / 80%). Never replaces the coding and tool gates |
| **E028** small-op fusion | Per-op GPU profile | Small ops total ~17% of GPU op time, overstated by the one-buffer-per-op profiler; no single type above ~2% | skip |

**Stock vs best, 2026-12-20, same session** (`bench/stock_vs_best.sh r4q8`, order S1 B1 B2 S2, then B64 S64, then PPL). Stock = original UD-Q2_K_XL, `-ngl 999 --n-cpu-moe 22`, no patch env vars, no `-fa`, default batches. Best = `fast`. Swap was 4.5-7 GB throughout, so single runs are noisy; numbers are the two runs (mean).

| tok/s | Stock S1 / S2 (mean) | Best B1 / B2 (mean) | Ratio |
|---|---|---|---|
| Decode, cold chat | 3.45 / 9.16 (6.3) | 15.34 / 15.73 (15.5) | 2.5x (1.7-4.6x) |
| Decode, warm chat | 3.78 / 8.22 (6.0) | 15.06 / 17.17 (16.1) | 2.7x |
| Decode, tool call | 4.22 / 7.12 (5.7) | 8.45 / 15.74 (12.1) | 2.1x |
| Cold TTFT (s) | 18.1 / 9.4 | 2.74 / 2.86 | 3-6x faster |
| 16K decode | 3.46 / 4.31 (3.9) | 14.88 / 15.27 (15.1) | **3.9x** |
| 16K prefill | 29.1 / 28.9 (29.0) | 86.2 / 131.0 (108.6) | 3.7x (B1 heavy swap) |
| 64K decode (1 run) | 3.66 | 12.99 | **3.5x** |
| 64K prefill (1 run) | 26.7 (38 min) | 111.8 (9 min) | **4.2x** |
| PPL (fixed text) | 3.4125 | 3.4624 | +1.5% |

**Speculation variants** (`r4spec_*`, order N1 M1 X1 X2 M2 N2, decode tok/s cold chat / tool / edit). N = ngram-mod (`edit` preset), M = MTP n=3 cache 3584 (`agent`), X = both:

| | Run 1 | Run 2 | Mean |
|---|---|---|---|
| N | 16.3 / 15.8 / 22.4 | 14.7 / 13.4 / 19.3 | 15.5 / 14.6 / 20.8 |
| M | 16.1 / 23.2 / 26.3 | 7.1 / 6.4 / 18.4 (outlier: memory pressure) | M1 only: 16.1 / 23.2 / 26.3 |
| X | 15.7 / 23.0 / 23.8 | 12.9 / 21.8 / 24.1 | 14.3 / 22.4 / 23.9 |

MTP wins tool (+46% over N) and edit turns (+26%); combining with ngram adds nothing. Keep `agent` = MTP n=3 opt-in; `edit` unchanged; `fast` unchanged (no chat gain, slower long prefill).

**`agent` preset gates** (`results/r4_agent_gates.log`): coding 5/5, tools 20/20, logits 498/512 (97.3%). Pass. 64K needle not re-run: `ultra-ctx` stack unchanged since round 3 (3/3).

**Independent audit (2026-12-20, fresh read-only agent): STOP the 8-bit track.** Default decode was flat in round 3 and round 4 (two rounds < 5%), E024 and E028 measured negative or < 3%. Ratios to publish: 16K decode 3.9x, 64K decode 3.5x and prefill 4.2x (single runs), 16K prefill 3.7x (3.0-4.5x), short chat a range (1.7-4.4x, stock runs disagree), PPL +1.5%. Barrier as written: the 26 slot-map syncs (~0.87 ms each: ~0.2 GPU wait, ~0.2 miss load, 0.27 CPU encode, so not all idle GPU time) plus ~15 ms kernel inefficiency; the sync barrier only holds while experts live on the CPU side, so it is structural for this track, not for the project (E027 whole-model-on-GPU stays open, needs approval of a download). Overlapping encode with the wait was already tried as pre-encode (E020, no gain). Open: M3/M4 runs to choose MTP alone vs MTP + ngram; stock vs best compares stack against stack (different head, flags).

### Round 4: 6-bit dense track (E025, 2026-12-20)

Model `models/e025/Qwen4-35B-A3B-dense-q6_k` (dense layers Q6_K, experts unchanged, 15.9 GB; built 2026-12-16). Stock = stock flags on the same file, best = `fast` stack with `MODEL=` override (`bench/round4_q6_chain.sh`, same order S1 B1 B2 S2, B64 S64, PPL, gates). Separate session from the 8-bit runs, so 8-bit vs 6-bit is not a same-session A/B.

| tok/s | Stock S1 / S2 | Best B1 / B2 (mean) | Ratio |
|---|---|---|---|
| Decode, cold chat | 6.61 / 9.54 | 16.55 / 16.67 (16.6) | 1.7-2.5x |
| Decode, warm chat | 4.20 / 8.73 | 18.05 / 18.03 (18.0) | 2.1-4.3x |
| Decode, tool call | 3.62 / 8.19 | 16.31 / 16.86 (16.6) | 2.0-4.6x |
| Cold TTFT (s) | 11.9 / 10.0 | 2.35 / 2.24 | 4-5x faster |
| 16K decode | 5.15 / 4.07 (4.6) | 15.79 / 15.54 (15.7) | **3.4x** |
| 16K prefill | 27.5 / 27.4 | 133.3 / 132.1 (132.7) | **4.8x** |
| 64K decode (1 run) | 3.64 | 13.84 | **3.8x** |
| 64K prefill (1 run) | 27.2 | 128.5 | **4.7x** |
| PPL | 3.4204 | 3.4589 | +1.1% |

Gates (`fast` + 6-bit, `results/r4q6_fast_gates.log`): coding 5/5, tools 20/20, logits 492/512 (96.1%). Pass. Best runs agree closely (swap lower than in the 8-bit session). Against the 8-bit `fast` numbers from the earlier session the 6-bit build is ~3-7% faster decode, ~20% faster prefill and slightly lower PPL (3.4589 vs 3.4624), but that is cross-session; a both-order same-session A/B would be needed before switching the default.

### Round 5: 6-bit as default, tuning (2026-12-21)

**8-bit vs 6-bit, same session** (`bench/round5_chain.sh`, order q8 q6 q6 q8, `fast` stack, decode tok/s cold / warm / tool / edit / 16K, 16K prefill). q8_1 was the first run after hours idle and is an outlier on the short tests.

| | cold | warm | tool | edit | 16K | 16K prefill |
|---|---|---|---|---|---|---|
| 8-bit run 1 / 2 | 9.8 / 16.0 | 12.1 / 17.6 | 10.6 / 15.9 | 15.4 / 16.9 | 12.9 / 15.2 | 131 / 135 |
| 6-bit run 1 / 2 | 16.2 / 16.2 | 18.1 / 17.6 | 16.7 / 16.6 | 17.1 / 16.9 | 15.5 / 15.5 | 134 / 134 |

Against the good 8-bit run, 6-bit is +0-4% decode with equal prefill (the ~20% prefill gap across the two Round 4 sessions was swap noise). PPL 3.4589 vs 3.4624. Decision: 6-bit becomes the default file.

**Placement sweep on 6-bit** (`r5pl_*`, n-cpu-moe / cache MiB, mirrored order, mean of two; cold / tool / 16K): 26/4096 16.6 / 16.4 / 15.5; 24/3584 16.7 / 16.7 / 15.1; 28/4608 15.8 / 15.5 / 15.1; 30/5120 15.3 / 15.5 / 14.8; 26/4608 14.2 / 13.1 / 14.3. Keep 26/4096.

**MTP vs MTP + ngram on 6-bit** (`r5sp_*`, M X X M, n=3, cache 3584; cold / tool / edit): MTP 17.7 / 29.0 / 30.1 and 17.8 / 29.4 / 30.0; both 17.9 / 28.7 / 26.0 and 17.9 / 29.0 / 26.3. MTP alone is as good or better, so `agent` stays MTP only. Against plain 6-bit (16.2-16.7 / 16.1-16.7 / 16.8-17.1): about +7% chat, +75% tool, +75% edit.

**MTP draft length on 6-bit** (`bench/round5b_chain.sh`, order 0 3 4 6 6 4 3 0, decode tok/s run 1 / run 2; n=0 uses a 4096 MiB cache, the rest 3584):

| draft tokens | cold | warm | tool | edit | 16K | 16K prefill |
|---|---|---|---|---|---|---|
| 0 | 16.5 / 16.2 | 18.0 / 17.6 | 16.5 / 16.1 | 17.2 / 16.2 | 15.8 / 15.6 | 133 / 134 |
| 3 | 17.6 / 17.5 | 20.1 / 20.5 | 27.9 / 29.1 | 29.0 / 28.5 | 18.1 / 18.0 | 125 / 124 |
| 4 | 14.9 / 13.5 | 17.0 / 16.8 | 32.0 / 31.2 | 33.0 / 26.4 | 17.8 / 15.0 | 126 / 114 |
| 6 | 13.7 / 13.8 | 15.8 / 15.7 | 34.5 / 34.5 | 35.9 / 35.6 | 14.1 / 12.1 | 125 / 111 |

n=3: cold +7%, warm +14%, tool +75%, edit +72%, 16K +15%, 16K prefill -7%. Draft acceptance at n=3: chat 42-47%, 16K 53%, edit 99%, tool 100% (30 tokens). The tool and edit prompts are close to fully predictable, so those gains are upper-end.

**Defaults changed:** `fast` = 6-bit + MTP n=3 (replaces the `agent` preset), `edit` = 6-bit + MTP n=6 (replaces ngram-mod), `plain` = 6-bit without drafting. `turbo` and `ultra-ctx` use the 6-bit file without drafting.

**Gates on the new defaults:** `fast` coding 5/5, tools 18/20, logits 491/512; `edit` 5/5, 19/20, 495/512; `ultra-ctx` 64K needle 3/3. All pass; 18/20 is exactly the tool threshold (plain 6-bit scored 20/20, sampling is on, so 1-2 calls of variation is expected but not separated from a real effect).

Ceiling: 6-bit reads slightly less per token than the 2.41 GB in E022, so ~17.5 tok/s chat is under half of the batch-1 roofline. Drafting raises the effective number, not the per-step bandwidth. Largest untested idea: E027 (whole model on the GPU, needs a ~11 GB download).

### Round 6: proposed (2026-12-21, nothing run yet)

Outside comparison (SOURCES.md section 6) changed the priorities:

- **Baseline caveat.** "Stock" in Rounds 4-5 is llama.cpp 758aae5 with `--n-cpu-moe 22` and **without** `--moe-cache-mib`, which stock already offers. The stock ratios therefore include the gain from turning that cache on. A fair baseline is the latest llama.cpp with its own cache tuned.
- **E005 is upstream.** The same macOS change was merged as #34226 on 2026-12-10, after our pinned commit.
- **E027 target changed** from UD-IQ1_M to UD-IQ2_XXS (11.88 GB): similar size, smaller tool-call loss in the vendor's tests.

| Step | What |
|---|---|
| 1 | UD-IQ2_XXS (needs a download OK) and the current 6-bit build on the latest llama.cpp, against its tuned stock cache; same gates |
| 2 | Study a port of the single-command-buffer streaming idea (#34663) to M1/M2, which it does not support |
| 3 | Offer whatever holds up upstream |

In a 4-token verify step, loading missing experts costs 1.2-3.5 ms per CPU-side layer (0.4-2.1 loads), more than the GPU wait (0.5-1.2 ms). Expert loading, not repeated expert reads, is what limits MTP here.

### E029 per-Mac kernel tuning (2026-12-24): kept as a tool, tok/s on Qwen4 not measured

Question: are llama.cpp's Metal mat-vec shapes right for this M2, and does what we fixed for q8_0 (T14) exist for other types? Tool: `skills/apple-silicon-inference/scripts/ktune.m` times the real shader source with other shapes and checks the output; `kernel_tune.py` runs it on the matrix sizes of a given GGUF. Engine side: `patches/E029-per-mac-kernel-tuning.patch` (llama.cpp 30b3543), environment variables only, stock without them. It contains T14 as `GGML_METAL_MV_SHORT_Q8_0=1`.

| Kernel (M2) | Stock → best | Kernel gain |
|---|---|---|
| q5_K, 1 row | 1 → 4 rows per SIMD group | 1.11-1.17x, bit-exact |
| q8_0, 512 inputs | 4 → 2 SIMD groups | 1.39x |
| few-row (drafting) q4_K / q5_K / q6_K / q4_0, up to 6144 rows | 16 → 8 SIMD groups | 1.20 / 1.15 / 1.12 / 1.08x |
| q4_0, q4_K, q6_K, q2_K, 1 row | stock | within ~5% |

- Tokens per second, same binary, order alternated, random-weight 1B-size models: Q4_K_M-like +5.8% / +6.5% at 3 / 4 rows, second session +4.5% / +3.8%; at most ±0.4% at 1-2 rows (control). Q5_K_M-like (8 rounds) +9.0% plain decode, +7.6 / +8.0 / +7.7% at 2 / 3 / 4 rows, ranges apart at 2-4 rows. Runs with another program on the GPU were discarded and repeated.
- `test-backend-ops`: MUL_MAT 3155/3155 with the settings off, on and at extreme values; MUL_MAT_ID 1741/1741.
- For our 6-bit Qwen4 file the tool picks q5_K rows 4 (1.14x), q8_0 short rows (1.60x), few-row q5_K / q6_K with 8 SIMD groups (1.06 / 1.07x). On the model (llama.cpp 30b3543 + E029, MTP 3): 462/462 greedy tokens unchanged, coding 5/5, tools 19/20, needle 3/3. No tok/s A/B on it yet; the patch also applies to our pinned, patched 758aae5 tree.
- Own K-quant kernels with half-float bit unpacking: 0.89-0.98x for q2_K / q4_K / q6_K, dropped.
- Drafting cost on this M2 (3 rows vs 1): q8_0 ~1.05x, q4_0 1.3x, q6_K 1.5x, q5_K 1.7-1.9x, q4_K 1.8-2.2x. A likely reason why MTP lost at chat on a resident q4_K_M 9B.
- Trap: another job at 100% GPU cut tok/s 6x mid-session; the scripts now check GPU use before they start.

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
