# qwen4-35b-m2

Qwen4-35B-A3B — a 35B mixture-of-experts model — running at **15+ tokens/s on a base 16 GB M2 MacBook Pro**, with llama.cpp and a few small Metal/I-O patches.

The model is bigger than the machine's memory (27.7 GB of weights on a 16 GB Mac), so most of the work is about moving the right experts at the right time.

| | Stock llama.cpp | This repo (`fast`) |
|---|---:|---:|
| Decode, short chat | 3.5-9 tok/s | **15.5 tok/s** (16 warm) |
| Decode at 16K / 64K context | 3.9 / 3.7 | **15.1 / 13.0** |
| Prefill, 16K / 64K prompt | 29 / 27 tok/s | **~110 / 112 tok/s** |
| Time to first token | 9-18 s | **~2.8 s** |
| Perplexity | 3.4125 | 3.4624 (`fast`) · 3.4125 (`quality`) |

Same machine, same session, same prompts (`bench/stock_vs_best.sh`).
Measured on a MacBook Pro 13" M2 (Mac14,7), 16 GB, macOS 26.5.

## Quick start

```bash
# 1. model (~27.7 GB) from huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
#    Qwen4-35B-A3B-UD-Q2_K_XL-0000{1,2}-of-00002.gguf  ->  models/UD-Q2_K_XL/

# 2. llama.cpp at 758aae5 + patches
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout 758aae5
git -C vendor/llama.cpp apply ../../patches/{E005-expert-slot-pool,T14-mv-geometry-q8_0-short-rows,E018-cache-prior}.patch
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF
cmake --build vendor/llama.cpp/build -j 8 --target llama-server

# 3. let the GPU use 12 GB (resets on reboot)
sudo sysctl iogpu.wired_limit_mb=12288

# 4. run — OpenAI-compatible server on 127.0.0.1:8080
launch/qwen4.sh fast        # or: quality | turbo | ultra-ctx | edit | agent
```

## What made it fast

- **GPU expert cache with direct SSD reads.** llama.cpp's `--moe-cache-mib` keeps hot experts on the GPU; [one patch](patches/E005-expert-slot-pool.patch) enables its `F_NOCACHE` reader on macOS (it was iOS-only). ~3× decode.
- **Placement.** Experts of 26 layers live on the CPU side, served through a 4 GB cache, instead of pinning more on the GPU and starving the page cache.
- **Flash attention.** +34% decode at 16K.
- **A mis-shaped Metal kernel** for short q8_0 rows, [re-tiled](patches/T14-mv-geometry-q8_0-short-rows.patch) for the M2: 2.25× on that kernel.
- **Lighter output layer** (q6_K → q4_K) for the `fast` preset.
- **Cache-aware routing.** A small nudge toward experts already in the GPU cache ([patch](patches/E018-cache-prior.patch)): +6.6% cold decode for +0.85% perplexity.
- **Bigger prompt batches** (`-ub 1024`): +33% prefill at 16K.
- **`edit` preset** with n-gram drafting: +34% on turns that rewrite existing text or code.
- **`agent` preset** with the model's built-in multi-token prediction: +46% on tool calls, +26% on edit turns; no gain on plain chat.

Things that didn't help are written down too — speculative decoding for plain chat, spin-waits, re-quantizing experts, fewer experts per token, the Neural Engine — with numbers.

## Repo

```
PLAN.md        lab notebook: every experiment, config and result
SOURCES.md     papers, repos and PRs behind each idea
reports/       research write-ups (e.g. remaining speed-ups)
patches/       llama.cpp changes, one per idea (*.DROPPED = measured, rejected)
launch/        presets
bench/         benchmarks, A/B harness, quality gates
```

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) quants · ideas from [flash-moe](https://github.com/danveloper/flash-moe) and many others in [SOURCES.md](SOURCES.md).
