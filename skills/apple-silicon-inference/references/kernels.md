# Kernels: tuning llama.cpp's Metal code to one Mac

Contents: [why](#why-one-setting-does-not-fit-all) · [which models gain](#which-models-gain) · [run it](#run-it) · [reading ktune](#reading-ktune-directly) · [our M2 results](#our-m2-results) · [writing a new kernel](#writing-a-new-kernel) · [traps](#traps)

## Why one setting does not fit all

Decode is mostly matrix x vector, one GPU kernel per quant type. Each kernel has shape numbers: how many rows a SIMD group handles, how many SIMD groups share a threadgroup, and from how many input rows (drafting, parallel requests) a different "few-row" kernel takes over. llama.cpp uses one set of these numbers for all Apple GPUs, and the few-row thresholds were measured on an M3 Ultra.

The best numbers differ per chip, even within one generation. From llama.cpp issue #33870 (three different owners, not measured by us):

| Setting | M1 | M1 Pro | M1 Max |
|---|---|---|---|
| Q8_0 few-row threshold 3 instead of 2, 2 sequences | **+10%** | -4.5% | -2.6% |
| Q8_0 few-row kernel with one tile (`nt=1`) | **+3-5%** | up to 39% slower kernel | 7-50% slower kernel |
| Q4_K few-row kernel with 8 SIMD groups | not reported | **+4%** (4 or 8 sequences) | kernel only, +1.5% |

So do not copy someone's "M1 settings". Measure.

## Which models gain

The tuning is per quant type and matrix size, not per model. Any GGUF with the affected tensors gets it: dense, MoE (its dense parts), any architecture. A model without them gains nothing.

- `Q5_K` tensors: `Q5_K_M`/`Q5_K_S` files, and the attention or shared-expert tensors of many mixed quants
- `Q8_0` matrices with fewer than 1024 inputs: rare; low-rank or bottleneck layers, very small models
- drafting (MTP, DFlash, a draft model) and parallel requests: any type, through the few-row kernels
- MoE **experts** use other kernels (`MUL_MAT_ID`) that this tool does not tune

## Run it

```bash
python3 SKILL/scripts/kernel_tune.py /path/to/llama.cpp MODEL.gguf --draft 3
```

It needs a llama.cpp source folder but no build. It reads the matrix sizes from the model's header, times them on this GPU, and writes `tune.env` only for settings that win in every run without slowing any size. "keep stock" is a common and valid result: say so and move on.

If it finds something:

1. Work on a copy or branch of the llama.cpp checkout: `git apply --check SKILL/patches/E029-per-mac-kernel-tuning.patch`, then `git apply`, then build. Without the environment variables the patched engine behaves like stock.
2. `test-backend-ops test -b MTL0 -o MUL_MAT` with the variables set. All must pass, and its log must show `ggml_metal_mv_tune_log` lines, or the variables never arrived.
3. `ab.py` with the **same** patched server on both sides and the variables in B's `env`. Kernel gains shrink a lot end to end: a 2x kernel that is 3% of the token is worth 1.5%.
4. Keep it only if `ab.py` agrees. Put the variables into `run.sh`.

## Reading ktune directly

`scripts/ktune.m` does the timing. Its header lists all options. Useful on its own:

- default: every row/SIMD-group shape against stock, weights read from DRAM
- `--hot 1`: rereads one small matrix from the GPU caches. That removes DRAM and shows the compute limit of each kernel. If it is below the chip's bandwidth, the kernel is the limit, not memory, and that is where Pro, Max and Ultra chips have headroom
- `--draft 2,3,4`: what N input rows cost compared with one. This is the price of drafting on this Mac: at 2.0x, checking a second token takes as long as making it
- `--alt DIR`: the same kernels from a fork's checkout, without building it
- `--extra FILE`: your own kernels against stock

Stock is timed twice in every round. The gap between the two is the noise, and nothing below it counts as a win.

## Our M2 results

Base M2, 10-core GPU, llama.cpp 30b3543 (2026-12-21), measured 2026-12-24 on battery with other apps open; each kernel result held in at least two runs.

**Kernels alone**

| Kernel | Stock | Best on this M2 | Gain | Output |
|---|---|---|---|---|
| `Q5_K`, one row | 1 row per SIMD group | 4 | 1.11-1.17x | bit-exact |
| `Q8_0`, 512 inputs | 4 SIMD groups | 2 (rule: inputs / 256) | 1.39x | same to 1e-7 |
| few-row `Q4_K`, 3-4 rows, matrices up to 6144 rows | 16 SIMD groups | 8 | 1.20x | same to 1e-6 |
| few-row `Q5_K` | 16 | 8 | 1.15x | same to 1e-6 |
| few-row `Q6_K` | 16 | 8 | 1.12x | same to 1e-6 |
| few-row `Q4_0`, 3-4 rows | 16 | 8 | 1.08x | same to 1e-6 |
| one row: `Q4_0`, `Q4_K`, `Q6_K`, `Q2_K` | | stock is within about 5% | none | |

**Tokens per second**, one patched build, variables off or on, order alternated, random-weight test models with 1B-class layer sizes, `llama-batched-bench`:

| Model type | 1 row (plain decode) | 2 rows | 3 rows | 4 rows |
|---|---:|---:|---:|---:|
| Q4_K_M-like, two sessions of 4 and 5 rounds | -0.1%, +0.3% | +0.1%, +0.4% | **+5.8%, +4.5%** | **+6.5%, +3.8%** |
| Q5_K_M-like, 8 rounds | **+9.0%** | **+7.6%** | **+8.0%** | **+7.7%** |

For Q4_K, the 1 and 2 row columns are the control: the settings do not touch those kernels. For Q5_K at 2-4 rows every run with the settings beat every run without; at 1 row it won 6 of 8 pairs. Runs in which another program used the GPU were thrown out and repeated. A single short server test on a 0.6B model was too noisy to show the plain-decode gain.

**Output.** On a real model (Qwen4-35B-A3B, 6-bit dense layers, MTP drafting 3 tokens) the settings changed none of 462 greedy tokens, and the gates passed: coding 5/5, tool calls 19/20, needle 3/3. `test-backend-ops`: 3155/3155.

Not yet measured: tok/s on a real model with real drafting, and any other chip.

**What drafting costs on this M2.** Time for 3 input rows (2 drafted tokens) relative to 1, stock kernels, 2048 inputs:

| Q8_0 | Q4_0 | Q6_K | Q5_K | Q4_K |
|---:|---:|---:|---:|---:|
| 0.9-1.1x | 1.3x | 1.4-1.5x | 1.7-1.9x | 1.8-2.2x |

Drafting is nearly free for `Q8_0` and expensive for `Q4_K`, the most common quant. That fits our result that two MTP tokens at 54% acceptance made a resident Q4_K_M 9B 8% slower at chat. Before giving up on drafting on a base chip, test the same model as `Q4_0` or `Q8_0`. We have not run that comparison.

## Writing a new kernel

Try shapes first: they are free and need no new code. Write a kernel only when `--hot 1` shows the compute limit below the bandwidth the chip can deliver.

1. Copy the stock kernel from `ggml/src/ggml-metal/kernels/` into a file, name it `kernel_mul_mv_<type>_f32_<tag>_r<rows>`, and time it with `ktune --extra`. `ktune` rejects it if the output differs from stock by more than 1e-5.
2. Read the current source and Apple's Metal Shading Language spec, not memory.
3. One idea at a time. Keep the losers in the log.

What we tried: unpacking K-quants by building the bits of a half float directly instead of converting integers. It is reported to be over twice as fast per weight on an M1 Pro for plain 4-bit. On our M2 it was 0.89-0.98x for `Q2_K`, `Q4_K` and `Q6_K`, from DRAM and from cache alike, and no better than the shape change for `Q5_K`. Dropped. Kernels from an M1 Max fork (ignoxx) were also slower on the M2: 0.77-0.92x for `Q5_K`.

## Traps

- **Other GPU users.** With another job holding the GPU at 100%, our tok/s dropped 6x while no warning appeared anywhere. The scripts check for this before they start; `ioreg -r -d 1 -c IOAccelerator` shows "Device Utilization %".
- **Thread limit.** If SIMD groups x 32 exceeds the pipeline's `maxTotalThreadsPerThreadgroup`, Metal silently runs nothing and the timing looks great. Always compare outputs.
- **Environment variables that never arrive.** `zsh` does not split `$VARS` into words as `bash` does, so `env $VARS cmd` can fail quietly. Check the log for `ggml_metal_mv_tune_log`.
- **Copying numbers between chips**, even M1 to M1 Pro. See the table at the top.
- `test-backend-ops` proves correctness, not speed.
- llama.cpp has its own tuner for flash-attention kernels (`tools/tuning`, a sweep of a few hours). It does not cover these kernels.
