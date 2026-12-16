#!/bin/bash
# usage: bench/ab_server.sh TAG "ENVVAR=1 [ENV2=..]" [ppl]
# Same-conditions A/B on the current best config (E005): server test with the env off (TAG_off) then on (TAG_on),
# optional perplexity with the env on. Base env LLAMA_MOE_CACHE_DIRECT_IO=1 always set.
cd "$(dirname "$0")/.."
TAG=$1; ENVON=$2; PPL=${3:-}
F="${BEST_FLAGS:--ngl 999 --n-cpu-moe 22 -c 16384 -fa on --moe-cache-mib 3072 --moe-cache-cpu-share 0}"
M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL
export LLAMA_MOE_CACHE_DIRECT_IO=1
bench/run_server_test.sh ${TAG}_off "$F"
env $ENVON bench/run_server_test.sh ${TAG}_on "$F"
if [ -n "$PPL" ]; then
  PL=results/${TAG}_on_perplexity.log; : > "$PL"; echo "env: $ENVON; flags: $F" >> "$PL"; bench/memsnap.sh before "$PL"
  # shellcheck disable=SC2086
  env $ENVON /usr/bin/time -l bench/tmo.sh 2400 vendor/llama.cpp/build/bin/llama-perplexity -m ${PPL_MODEL:-$M-00001-of-00002.gguf} --ple $M-00002-of-00002.gguf \
    -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on $F -f ${PPL_TEXT:-results/ppl_fixed_text.txt} -c 512 --chunks 24 >> "$PL" 2>&1
  echo "exit $?" >> "$PL"; bench/memsnap.sh after "$PL"
fi
bench/server_summary.sh ${TAG}_off ${TAG}_on
[ -n "$PPL" ] && grep -E "Final estimate|seconds per pass" results/${TAG}_on_perplexity.log
