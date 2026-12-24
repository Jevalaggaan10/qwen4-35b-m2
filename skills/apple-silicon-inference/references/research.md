# Research: where to look and what to believe

Contents: [when](#when) · [order](#search-order) · [queries](#queries-that-work) · [trust labels](#trust-labels) · [reading a benchmark](#reading-someone-elses-benchmark) · [output](#output)

## When

- After planning, before the first experiment.
- Again when you are stuck, with the named bottleneck as the query.
- Before writing any engine code: someone may have merged it last week. It happened to us: a patch we wrote for uncached expert reads on macOS was in stock llama.cpp days later.

Keep the first pass short: about 10 searches, then test. Results from this Mac beat more reading.

## Search order

1. **The engine itself.** Compare the installed commit with master. Read `llama-server --help` on the new build, then merged and open PRs and discussions mentioning Metal, Apple, the model's architecture, or the bottleneck. For MLX: `ml-explore/mlx`, `ml-explore/mlx-lm`.
2. **This model on this chip.** The model card, quant repos and their accuracy tables, then posts with real numbers for the same chip and RAM.
3. **This chip on any model.** llama.cpp discussion #4167 has comparable bandwidth and speed numbers for most Apple chips. Issue #33870 collects kernel tuning data per chip (M1, M1 Pro, M1 Max, M5 so far). For MLX, search its merged PRs for the chip's architecture name (`g13s` = M1 Max, `g14d` = M2 Ultra): dispatch thresholds are being fixed chip by chip, for example #4890 and #4629.
4. **Projects for the same problem.** For streaming: flash-moe and similar Metal or SSD expert-streaming engines. Look for their lists of negative results first.
5. **Papers**, for ideas nobody has built yet. Most assume CUDA, a server or batch size over 1. Ask whether the gain survives unified memory and batch 1.
6. **Apple's documents** before any kernel work: Metal Shading Language spec, Metal feature set tables, WWDC sessions on Metal compute.

## Queries that work

Fill in the model, chip and RAM. Use the current year.

```
<model> <chip> <RAM>GB tok/s llama.cpp
<model> GGUF quant comparison KLD perplexity
<model> MLX vs llama.cpp <chip>
llama.cpp metal <feature> pull request <year>
llama.cpp <architecture name> metal slow
<model> MTP speculative decoding apple silicon
MoE expert cache SSD streaming apple silicon
iogpu.wired_limit_mb <RAM>GB <model>
```

With the GitHub CLI:

```bash
gh search prs --repo ggml-org/llama.cpp "metal moe" --sort updated --limit 20
```

## Trust labels

Give each entry in `SOURCES.md` one label:

| Label | Meaning |
|---|---|
| **measured here** | you ran it on this Mac |
| **reported, full** | someone else's measurement with chip, RAM, commit, quant and command |
| **reported, partial** | a number with some of that missing |
| **vendor** | from whoever ships the model, quant or engine |
| **claim** | no measurement, or you only read an abstract or snippet |

Only "measured here" goes into the user's results. Others can rank experiments. Say when you read just an abstract or a search snippet.

## Reading someone else's benchmark

Before you compare, check:

- Chip tier and GPU cores, not just "M2"
- Whole model on the GPU, or streamed?
- Decode or prefill? Some posts report the sum, or a prefix-cache hit as prefill
- Drafting on? Which prompt? Repetitive output can double the figure
- Thinking on or off, context length, quant, engine commit
- Was swap in use? Few posts say

If two sources disagree, that is a cheap experiment, not a debate.

## Output

One line per source in `SOURCES.md`:

```
| what | link | date | label | what it suggests here | result here |
```

Fill the last column after testing. Then rank the ideas by expected gain x chance it applies here / effort. Lossless flags beat lossy changes, and both beat patches.
