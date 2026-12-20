#!/bin/bash
# usage: [ENV=..] bench/ppl.sh TAG MAIN_GGUF ["extra flags"] — perplexity on results/ppl_fixed_text.txt (-c 512 --chunks 24)
# with the fast-stack flags ($FAST_FLAGS) and env (DIRECT_IO + T14 + cache-prior ${LLAMA_MOE_CACHE_PRIOR:-0.1}). Log: results/TAG_perplexity.log
cd "$(dirname "$0")/.."
TAG=$1; MAIN=$2; X=${3:-}
M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL
F="${FAST_FLAGS:--ngl 999 --n-cpu-moe 26 --moe-cache-mib 4096 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048 -c 16384}"
export LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=${LLAMA_MOE_CACHE_PRIOR:-0.1}
PL=results/${TAG}_perplexity.log; : > "$PL"
echo "model $MAIN; prior $LLAMA_MOE_CACHE_PRIOR; flags $F $X" >> "$PL"; bench/memsnap.sh before "$PL"
# shellcheck disable=SC2086
/usr/bin/time -l bench/tmo.sh 2400 vendor/llama.cpp/build/bin/llama-perplexity -m "$MAIN" --ple $M-00002-of-00002.gguf \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on $F $X -f results/ppl_fixed_text.txt -c 512 --chunks 24 >> "$PL" 2>&1
echo "exit $?" >> "$PL"; bench/memsnap.sh after "$PL"
grep -E "Final estimate|seconds per pass" "$PL"
