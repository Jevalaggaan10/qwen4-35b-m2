# Quality: proving the model still works

Contents: [what needs which check](#what-needs-which-check) · [perplexity](#perplexity) · [gates](#gates) · [known blind spots](#known-blind-spots)

## What needs which check

| Change | Check |
|---|---|
| Flags that should not change output (cache size, placement, `-ub`, direct I/O) | perplexity must match the baseline to 4 decimals |
| Kernel patches | perplexity to 4 decimals, plus `test-backend-ops` for the changed op |
| Drafting (MTP, n-gram) | gates; perplexity does not exercise it |
| Another quant, requantized layers, changed routing | perplexity **and** all gates |
| Another engine | gates; perplexity figures are not comparable between engines |

## Perplexity

Use one fixed text of at least 60 KB that the user cares about and that was **not** used to calibrate the quant. Save its checksum. Use the same command each time:

```bash
llama-perplexity -m MODEL.gguf -f fixed_text.txt -c 512 --chunks 24 [the config's flags]
```

Agree on a budget for lossy changes before testing. We used 1.5% in total against the unmodified model. Small losses add up, so always compare with the original, not the last step.

## Gates

Start the server with the final config, then:

```bash
python3 SKILL/scripts/gates.py http://127.0.0.1:8091 all --needle-words 8000
```

| Gate | Pass |
|---|---|
| `coding`: 5 functions, executed against asserts | 4/5 |
| `tools`: 20 tool calls over 6 schemas | 18/20 |
| `needle`: 3 facts in a long text | 3/3 |
| `logits`: next-token agreement with the unmodified model (`llama-server` only) | top-1 90%, top-5 80% |

- Run the gates on the **unmodified** model first. If it fails one too, the change is not to blame: judge by the difference.
- `logits` needs a reference made with the unmodified config: `gates.py URL logits-ref --ref ref.json`.
- Turn thinking off in the server, or pass `--thinking-budget 6`. Otherwise the answer is cut off and counts as a failure.
- For the context length you promise the user, make `--needle-words` fill most of it (roughly 1.4 tokens per word).
- Generated code runs under `sandbox-exec` without network and can write only to its temp folder.

These gates are small and catch breakage, not a 1% loss. If the user has a real task, use 5-10 examples of it as an extra gate. That is worth more than any of the above.

## Known blind spots

- **A good logit score does not prove the model works.** Heavily pruned or requantized models have passed agreement checks and then failed at code. Always run `coding` and `tools` too.
- With sampling on, 1-2 tool calls of variation is normal. The script uses temperature 0.
- Perplexity on English prose says little about code, other languages or long context.
