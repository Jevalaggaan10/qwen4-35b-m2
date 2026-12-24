# Chips: what changes from one Mac to the next

Contents: [the two numbers](#the-two-numbers-that-matter) · [bandwidth table](#bandwidth-and-what-llamacpp-reaches) · [what it means for a Max](#what-this-means-for-a-pro-max-or-ultra) · [feature differences](#feature-differences)

Run `mac_probe.py` first. Everything here is for sanity-checking its output and for planning when you are not on the machine.

## The two numbers that matter

- **Memory bandwidth** limits decode: each token reads the active weights once.
- **GPU cores and matrix hardware** limit prefill.

RAM size decides which regime you are in, and that matters more than either.

## Bandwidth and what llama.cpp reaches

Spec bandwidth and LLaMA-7B speeds are from the llama.cpp Apple Silicon thread (discussion #4167; M1-M4 rows share one old commit). "Reached" is worked out here as Q4_0 or Q8_0 tok/s x file size (3.56 / 6.67 GiB).

| Chip (GPU cores) | Spec GB/s | Q4_0 tok/s | Reached, Q4_0 | Q8_0 tok/s | Reached, Q8_0 | Q4_0 prefill |
|---|---:|---:|---:|---:|---:|---:|
| M1 (8) | 68 | 14.2 | 54 (80%) | 7.9 | 57 (83%) | 118 |
| M1 Pro (16) | 200 | 36.4 | 139 (70%) | 22.3 | 160 (80%) | 266 |
| M1 Max (32) | 400 | 61.2 | 234 (58%) | 40.2 | 288 (72%) | 530 |
| M1 Ultra (64) | 800 | 83.7 | 320 (40%) | 59.9 | 429 (54%) | 1030 |
| M2 (10) | 100 | 21.9 | 84 (84%) | 12.2 | 87 (87%) | 180 |
| M2 Pro (19) | 200 | 38.9 | 149 (74%) | 23.0 | 165 (82%) | 341 |
| M2 Max (38) | 400 | 66.0 | 252 (63%) | 41.8 | 300 (75%) | 671 |
| M2 Ultra (76) | 800 | 94.3 | 360 (45%) | 66.6 | 477 (60%) | 1238 |
| M4 (10) | 120 | 24.1 | 92 (77%) | 13.5 | 97 (81%) | 221 |
| M4 Max (40) | 546 | 83.1 | 318 (58%) | 54.1 | 387 (71%) | 886 |

M5 and later have GPU matrix units and roughly 4x the prefill of the same tier before them (same thread). Kernel advice written for them does not carry over to M1/M2.

## What this means for a Pro, Max or Ultra

**The wider the memory, the less of it a low-bit model uses.** Small weights stop being bandwidth-bound and start being limited by unpacking and by launch overhead.

- Going down in bits buys less speed than the file size suggests. Qwen4-35B-A3B on an M1 Max 64 GB: Q8_0 41.9 tok/s, Q4_K_M 50.0, so 40% less file for 19% more speed (lilting.ch test, not measured by us). On a Max, take the highest-quality quant that fits, then check whether the lower one is worth it.
- There is more kernel headroom than on a base chip, where the big matrix kernels already reach 80-90%. One owner measured the few-row `Q4_0`, `Q4_K` and `Q6_K` kernels on an M1 Pro at 69-113 of its 200 GB/s. Run `ktune --hot 1` and `kernel_tune.py` early here.
- Drafting pays: the same M1 Max test got +18-27% from built-in MTP at 1-2 draft tokens with thinking off.
- The CPU cannot use the full bandwidth of a Max (an M1 Max CPU tops out around 240 GB/s by secondhand reports), so keep work on the GPU.
- We have **no first-hand M1 Max or M2 Max measurement**. Treat this section as a prior and let `ab.py` decide.

## Feature differences

| | M1 family | M2 family | M3 / M4 | M5+ |
|---|---|---|---|---|
| Metal GPU family | Apple7 | Apple8 | Apple9 | Apple10 |
| `simdgroup_matrix` | yes | yes | yes | yes |
| Metal 4 tensor / GPU matrix units | no | no | no | yes |
| CPU `i8mm`, `bf16` | no | yes | yes | yes |
| CPU SME | no | no | M4 | yes |

- The probe reports `gpu_metal4: true` on an M2. That is the API version, not matrix hardware. llama.cpp checks for Apple10 before using tensor ops.
- On M1, CPU-side work (experts left on the CPU, `--moe-cache-cpu-share` above 0) lacks `i8mm` and is slower relative to the GPU than on M2.
- Codebook quants (`IQ1`-`IQ4`) unpack slowly on GPUs before M4 per llama.cpp's own quant author. At the same size, test the plain K-quant too.
- Newer engine features are often gated to M3+ (family Apple9) or M5+. llama.cpp PR #34663's single-command-buffer streaming is one: its prompt path uses Metal 4 tensors tuned on an M4 Pro. Such a gate can mean "untested on M1/M2", not "impossible", but do not plan around it.
- Kernel settings do not carry over even within a generation. M1, M1 Pro and M1 Max, all family Apple7, each want different few-row kernel settings ([kernels.md](kernels.md)). Tune on the machine itself.
