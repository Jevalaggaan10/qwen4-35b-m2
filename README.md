# qwen4-35b-m2

Qwen4-35B-A3B — a 35B mixture-of-experts model — running at **17+ tokens/s on a base 16 GB M2 MacBook Pro**, with llama.cpp and a few small Metal/I-O patches.

The model is bigger than the machine's memory (27.7 GB of weights on a 16 GB Mac), so most of the work is about moving the right experts at the right time.

Two builds of the model: **8-bit** (dense layers Q8_0, the original Unsloth UD-Q2_K_XL) and **6-bit** (dense layers requantized to Q6_K, 15.9 GB). The experts are 2-3 bit in both.

| tok/s | 8-bit stock | 8-bit ours | 6-bit stock | 6-bit ours (`fast`) |
|---|---:|---:|---:|---:|
| Short chat | 3.5-9 | 15.5 | 6.6-9.5 | **17.5** |
| Tool call | 4-7 | 8-16 | 4-8 | **28.5** |
| Editing given text | 3.4-4.3 | 11-16 | 4.1-4.3 | **28.7** |
| Decode at 16K / 64K context | 3.9 / 3.7 | 15.1 / 13.0 | 4.6 / 3.6 | **18.0 / 13.8** |
| Prefill, 16K / 64K prompt | 29 / 27 | 109 / 112 | 27 / 27 | **124 / 128** |
| Time to first token | 9-18 s | 2.8 s | 10-12 s | **2.4 s** |
| Perplexity (lower is better) | 3.4125 | 3.4624 | 3.4204 | 3.4589 |

Stock and ours use the same model file and prompts. Stock is llama.cpp 758aae5 with experts offloaded to the CPU and its optional expert cache off, so part of the gain is that cache; newer llama.cpp also includes the main patch here ([#34226](https://github.com/ggml-org/llama.cpp/pull/34226)). `6-bit ours` drafts tokens with the model's own prediction head; `8-bit ours` was measured without it, and so were the 64K numbers (`ultra-ctx`). Side by side without drafting, 6-bit is only 0-4% faster than 8-bit. The tool and edit prompts are short and predictable, so real gains vary. Runs are from different sessions with some swapping; [PLAN.md](PLAN.md) has every run.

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

# 3. optional: the 6-bit build (without it, the launcher uses the original file)
cmake --build vendor/llama.cpp/build -j 8 --target llama-quantize
ln -s ../UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf models/e025/Qwen4-35B-A3B-dense-q6_k-00002-of-00002.gguf
vendor/llama.cpp/build/bin/llama-quantize --allow-requantize --keep-split \
  --tensor-type-file models/e025/types_dense_q6_k.txt \
  models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf models/e025/Qwen4-35B-A3B-dense-q6_k Q5_K_M

# 4. let the GPU use 12 GB (resets on reboot)
sudo sysctl iogpu.wired_limit_mb=12288

# 5. run — OpenAI-compatible server on 127.0.0.1:8080
launch/qwen4.sh fast        # or: edit | plain | turbo | quality | ultra-ctx
```

## What made it fast

- **GPU expert cache with direct SSD reads.** llama.cpp's `--moe-cache-mib` keeps hot experts on the GPU; [one patch](patches/E005-expert-slot-pool.patch) enables its `F_NOCACHE` reader on macOS (it was iOS-only). ~3× decode.
- **Placement.** Experts of 26 layers live on the CPU side, served through a 4 GB cache, instead of pinning more on the GPU and starving the page cache.
- **Flash attention.** +34% decode at 16K.
- **A mis-shaped Metal kernel** for short q8_0 rows, [re-tiled](patches/T14-mv-geometry-q8_0-short-rows.patch) for the M2: 2.25× on that kernel.
- **Lighter output layer** (q6_K → q4_K) for the `fast` preset.
- **Cache-aware routing.** A small nudge toward experts already in the GPU cache ([patch](patches/E018-cache-prior.patch)): +6.6% cold decode for +0.85% perplexity.
- **Bigger prompt batches** (`-ub 1024`): +33% prefill at 16K.
- **Multi-token prediction.** The model's built-in draft head guesses 3 tokens ahead: +7% on chat, +15% after a 16K prompt, about +70% on tool calls and edits, for 7% slower prefill. The `edit` preset guesses 6: another +20% on tool calls and edits, slower on chat.

The measured 6-bit file was built in two steps with a local importance matrix that isn't in this repo; the one-step recipe above should come out nearly the same but hasn't been measured.

Things that didn't help are written down too — n-gram drafting on top of the draft head, spin-waits, re-quantizing experts, fewer experts per token, the Neural Engine — with numbers.

## Use it on your Mac and your model

The method, scripts and kernel tuner are packed as a skill for coding agents: [skills/apple-silicon-inference](skills/apple-silicon-inference/). It works with any GGUF model, not just this one. Its kernel tuner looks for better Metal kernel shapes on your chip; on this M2 it found +4-6% on a Q4_K_M-like test model when 3-4 tokens are processed at once (as in drafting) and +8-9% on a Q5_K_M-like one.

## Repo

```
PLAN.md        lab notebook: every experiment, config and result
SOURCES.md     papers, repos and PRs behind each idea
reports/       research write-ups (e.g. remaining speed-ups)
patches/       llama.cpp changes, one per idea (*.DROPPED = measured, rejected)
launch/        presets
bench/         benchmarks, A/B harness, quality gates
skills/        the reusable skill
```

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) quants · ideas from [flash-moe](https://github.com/danveloper/flash-moe) and many others in [SOURCES.md](SOURCES.md).
