# apple-silicon-inference

A skill that lets a coding agent make a local LLM faster on **your** Mac. It measures the machine, works out what limits the model, searches for current work on it, tests one change at a time and keeps what holds up. It can also tune llama.cpp's Metal kernels to your exact chip.

Covers M1 to M5, with a focus on M1 and M2. Needs Python 3.9+ and the Xcode Command Line Tools. No Python packages.

## Install

| Agent | Put this folder in |
|---|---|
| Claude Code | `~/.claude/skills/` |
| Codex | `~/.agents/skills/` (some versions: `~/.codex/skills/`) |
| Any other agent that can run shell commands | anywhere, then say "read `SKILL.md` in this folder and follow it" |

## Use

> Make Qwen4-35B-A3B as fast as possible on this Mac for coding, 32K context.

> Which quant of this model should I run on my M1 Max with 64 GB?

You will be asked before downloads, and you run any `sudo` command yourself.

## Tune the kernels of your Mac

llama.cpp uses the same kernel shapes on every Mac, and some were chosen on an M3 Ultra. This finds better ones for your chip and your model, in one to three minutes and without building anything:

```bash
python3 scripts/kernel_tune.py /path/to/llama.cpp MODEL.gguf --draft 3
```

On our M2 it found settings worth +4-6% tok/s when 3-4 tokens are processed at once (drafting) on a Q4_K_M-like model, and +8-9% in all cases on a Q5_K_M-like one, both with random-weight 1B-size test models. It works for any GGUF model; many will get "keep stock". Applying the result needs a small llama.cpp patch, included. Details: [references/kernels.md](references/kernels.md).

**M1 Pro/Max, M2 Pro/Max and Ultra owners:** we have no such machine. Your `ktune` output would be very useful.

## What it is based on

About 20 experiments on one machine, a base M2 with 16 GB, mostly with one model, plus published results for other chips. Those are labelled as such. **Nothing here has been measured by us on an M1 Max or M2 Max.** The method and scripts do not depend on the chip; the expected gains do.
