# Case study: a 35B MoE on a base M2 with 16 GB

What a full run of this method looks like, mistakes included. Use it for the reasoning, not the numbers.

**Setup.** MacBook Pro M2 (10-core GPU, 16 GB, macOS 26.5). Qwen4-35B-A3B `UD-Q2_K_XL`: 16.2 GB of weights plus an 11.5 GB lookup table. GPU limit raised to 12288 MB. Regime C treatment. December 2026, llama.cpp 758aae5.

## Result

| tok/s | Stock, experts on CPU | Final |
|---|---:|---:|
| Short chat | 6.6-9.5 | 17.5 |
| Decode at 16K context | 4.6 | 18.0 |
| Prefill, 16K prompt | 27 | 124 |
| Perplexity | 3.4204 | 3.4589 (+1.1%) |

Same model file and prompts, different sessions, some swap. The baseline had llama.cpp's optional expert cache **off**, so much of the gain is that cache rather than our patches.

## What moved the number

1. **Expert cache with direct SSD reads**: about x3. This removed paging, the real bottleneck. Everything later was small in comparison.
2. **Fewer pinned layers, bigger cache**: 16K decode from about 5 to 15 tok/s together with the step above.
3. **MTP drafting**: +7% chat, +15% at 16K, about +70% on predictable output.
4. `-ub 1024`: +33% long prefill.
5. Everything else: 2-7% each.

## What we would do differently

1. **Try the quant that fits first.** We spent five rounds on streaming. Then we found reports of the next quant down running fully on the GPU of the same class of Mac at 22-25 tok/s, faster than our final result. It is lower quality and we have not tested it, but it was a one-hour experiment that belonged on day one.
2. **Use the best stock configuration as the baseline.** With the cache off, our headline ratio flattered us.
3. **Check upstream before patching.** Our biggest patch, uncached reads on macOS, was merged into llama.cpp independently within days.
4. **Get swap under control before measuring.** One full round of early numbers had to be thrown away and rerun after a reboot.
5. **Trust reversed runs.** Two "wins" of 6-8% disappeared when the order was swapped.

## Where it stopped

About half of the bandwidth ceiling. The rest is a CPU round trip for each of 26 streamed layers, and three attempts to hide it failed. Two rounds in a row had brought under 5%, so the stop rule applied: the next real gain needs a model that fits, not more engine work.
