#!/bin/bash
# one-off driver for the rest of Round 4 (8-bit): stock vs best, then speculation variants, then agent-preset gates
cd "$(dirname "$0")/.."
bench/stock_vs_best.sh r4q8 models/e011/Qwen4-35B-A3B-head-q4_k-00001-of-00002.gguf models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf || exit 1
B="-ngl 999 --n-cpu-moe 26 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048 -c 16384"
NG="--spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 64"
export LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=0.1 MAIN_GGUF=models/e011/Qwen4-35B-A3B-head-q4_k-00001-of-00002.gguf
export MODES="chat_cold:chat tool_call:tool edit:edit"
t() { for _ in $(seq 240); do pmset -g batt | grep -q "AC Power" && break; sleep 60; done; bench/run_server_test.sh "$1" "$2"; }
for v in N1 M1 X1 X2 M2 N2; do case $v in
  N*) t r4spec_$v "$B --moe-cache-mib 4096 --spec-type ngram-mod $NG" ;;
  M*) t r4spec_$v "$B --moe-cache-mib 3584 --spec-type draft-mtp --spec-draft-n-max 3" ;;
  X*) t r4spec_$v "$B --moe-cache-mib 3584 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 3 $NG" ;;
esac; done
bench/server_summary.sh r4spec_N1 r4spec_M1 r4spec_X1 r4spec_X2 r4spec_M2 r4spec_N2
unset LLAMA_MOE_CACHE_DIRECT_IO GGML_METAL_T14 LLAMA_MOE_CACHE_PRIOR MAIN_GGUF MODES
bench/run_gates.sh agent "coding tools logits" r4_agent
