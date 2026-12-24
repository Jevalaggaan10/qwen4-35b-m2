# Memory: limits, placement and streaming

Contents: [GPU limit](#the-gpu-limit) · [regimes](#the-four-regimes) · [near miss](#b-near-miss-make-it-fit) · [streaming](#c-streaming-moe) · [traps](#traps)

## The GPU limit

macOS caps how much memory the GPU may wire down. Read the real value from the probe (`gpu_working_set_mib`); it follows the sysctl below. On a 16 GB M2 the default was about 10.7 GB. Larger Macs get a larger share, commonly reported as about 75%.

To raise it until the next reboot, the **user** runs:

```bash
sudo sysctl iogpu.wired_limit_mb=12288
```

- Leave macOS at least 3.5 GB, or 1/8 of RAM if that is more. `gguf_plan.py` uses that rule. On 16 GB, 12288 worked for us through a week of heavy runs. 13312 is reported to work on an M4 but also to have frozen that machine once.
- `sudo sysctl iogpu.wired_limit_mb=0` restores the default.
- Raising the limit does nothing by itself. It only helps if you then place more on the GPU.

## The four regimes

`gguf_plan.py` picks one. Bytes on disk are not bytes on the GPU: per-layer lookup tables (`per_layer_token_embd`) and the token embedding are read a few rows per token and stay off the GPU, and the draft head only counts with MTP on.

| Regime | Condition | Do | Don't |
|---|---|---|---|
| **A** resident | weights + KV + ~600 MiB fit the limit (raised if needed) | everything on the GPU, then tune drafting, batch size, quant | `--n-cpu-moe`, expert cache: both add a CPU round trip per layer |
| **B** near miss | MoE, up to ~25% over | find a slightly smaller quant that fits | start with streaming |
| **C** streaming MoE | MoE, far over | expert cache + direct I/O | mmap paging |
| **D** dense, too big | every weight is needed for every token | smaller quant or model | stream: SSD bandwidth / model size is under 1 tok/s |

## B, near miss: make it fit

Our biggest strategic mistake was streaming a 16 GB file on a 16 GB M2 for five rounds (stock 4-9 → 17.5 tok/s) before looking at the next quant down. Others report the same model's 11.9 GB `UD-IQ2_XXS` fully on the GPU at 25 tok/s on a base M4 and 22.5 on an M2 Pro. We have not reproduced those, and that file is lower quality.

In order:
1. Published smaller quants of the same model. Compare vendor accuracy tables, then run your own gates.
2. Shorter context, or one slot (`-np 1`): every slot costs KV and compute memory.
3. The raised GPU limit.
4. Requantizing from a **high-precision source**. Never requantize weights that are already 2-3 bit: doing so cost us +19% and +27% perplexity for +1-7% speed.
5. Shrinking only the dense layers and the output head from Q8/Q6 to Q6/Q4. These are read for every token, and it cost us little quality (perplexity +0.2% with both applied).

If the smaller file fails the gates, treat the model as regime C.

## C, streaming MoE

Only a few experts run per token, so keep the hot ones on the GPU and read the rest from SSD with `F_NOCACHE`.

**Start with stock llama.cpp, current master:**

```bash
llama-server -m MODEL.gguf -c 16384 -np 1 -fa on --moe-cache-fit
```

`--moe-cache-fit` picks the CPU/GPU split, cache size and batch sizes from free memory, and logs a command line that reproduces its choice. Then tune from that command:

| Knob | What we saw (16 GB M2, Qwen4-35B-A3B) |
|---|---|
| `--moe-cache-mib` | the largest lever. Too big gives a GPU out-of-memory error during generation, not at load |
| `--n-cpu-moe` vs cache size | fewer pinned layers + bigger cache beat the reverse: (26 layers, 4 GB) +7-22% over (22, 3 GB); (40, 8 GB) was worse again |
| `--moe-cache-cpu-share 0` | best here; computing misses on the CPU lost |
| `LLAMA_MOE_CACHE_DIRECT_IO=1` | decode x2.4-3.4, cold first token 13 s → 3 s. Automatic on macOS since PR #34226 when experts exceed 1.2x free memory; force it if the log says "direct I/O off" |
| `--no-repack` | needed if the log shows experts in `CPU_REPACK`: those are not cached |
| `-ub 1024 -b 2048` | +33% prefill at 16K. 2048 was faster still but once collapsed under swap |

**The wall in this regime** is one GPU → CPU → GPU round trip per streamed layer, because the CPU must read which experts the router chose. For us: 26 layers x ~0.9 ms = about a third of each token. Spin-waiting, encoding ahead and shared events did not remove it. Fewer streamed layers do, which is why fitting wins.

## Traps

- **Swap ruins numbers silently.** Same config, same day: 3.5 and 9.2 tok/s. Check swap before and after each run; reboot if it is above ~1 GB.
- **More on the GPU can be slower.** Wired memory is taken from the file cache. If experts are still paged through mmap, pinning more layers starves them.
- **mmap paging** reads ~19 KB at a time and reached about 8% of SSD speed.
- **Out of memory mid-run** (`kIOGPUCommandBufferCallbackErrorOutOfMemory`): lower the cache by 512 MiB steps. MTP needs ~500 MiB more, so shrink the cache when turning it on.
- **Do not wrap a whole mmap'd file in a Metal buffer** to let the GPU read it in place: the GPU cannot fault pages in, so Metal wires the range.
