#!/bin/bash
# usage: bench/stock_vs_best.sh TAG BEST_MAIN_GGUF STOCK_MAIN_GGUF [parts]
# Same-session comparison of stock llama.cpp flags vs our best stack. Parts (default all): short 64k ppl
#   short: S B B S with cold/warm chat, tool call, edit turn, 16K prompt    64k: one run each    ppl: one run each
# Stock = no patch env vars, no -fa flag, default batch sizes. Waits for AC power before every run.
cd "$(dirname "$0")/.."
TAG=$1; BEST=$2; STOCK=$3; PARTS=${4:-short 64k ppl}
SF="-ngl 999 --n-cpu-moe 22"
BF="-ngl 999 --n-cpu-moe 26 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048"
unset LLAMA_MOE_CACHE_DIRECT_IO GGML_METAL_T14 LLAMA_MOE_CACHE_PRIOR
BE="LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=0.1"
ready() {
  [ "$(sysctl -n iogpu.wired_limit_mb)" = 12288 ] || { echo "wired limit not 12288, stopping"; exit 1; }
  pgrep -f "bin/llama-" > /dev/null && { echo "another llama process is running, stopping"; exit 1; }
  for _ in $(seq 240); do pmset -g batt | grep -q "AC Power" && return; echo "$(date +%H:%M) waiting for AC power"; sleep 60; done
  echo "no AC power for 4 h, stopping"; exit 1
}
export MODES="chat_cold:chat chat_warm:chat tool_call:tool edit:edit long16k:long" REQ_TMO=1200 SERVER_TMO=3600
for p in $PARTS; do case $p in
  short)
    ready; MAIN_GGUF=$STOCK bench/run_server_test.sh ${TAG}_S1 "$SF -c 16384"
    ready; env $BE MAIN_GGUF=$BEST bench/run_server_test.sh ${TAG}_B1 "$BF --moe-cache-mib 4096 -c 16384"
    ready; env $BE MAIN_GGUF=$BEST bench/run_server_test.sh ${TAG}_B2 "$BF --moe-cache-mib 4096 -c 16384"
    ready; MAIN_GGUF=$STOCK bench/run_server_test.sh ${TAG}_S2 "$SF -c 16384"
    bench/server_summary.sh ${TAG}_S1 ${TAG}_B1 ${TAG}_B2 ${TAG}_S2 ;;
  64k)
    ready; env $BE MAIN_GGUF=$BEST MODES="long64k:long64" REQ_TMO=3000 bench/run_server_test.sh ${TAG}_B64 "$BF --moe-cache-mib 3072 -c 65536 -np 1"
    ready; MAIN_GGUF=$STOCK MODES="long64k:long64" REQ_TMO=3000 bench/run_server_test.sh ${TAG}_S64 "$SF -c 65536 -np 1"
    bench/server_summary.sh ${TAG}_B64 ${TAG}_S64 ;;
  ppl)
    ready; bench/ppl.sh ${TAG}_B "$BEST"
    ready; M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL; L=results/${TAG}_S_perplexity.log
    bench/tmo.sh 2400 vendor/llama.cpp/build/bin/llama-perplexity -m "$STOCK" --ple $M-00002-of-00002.gguf -ot per_layer_token_embd=CPU \
      --load-mode mmap --lazy-mode on $SF -c 512 --chunks 24 -f results/ppl_fixed_text.txt > $L 2>&1
    grep "Final estimate" $L ;;
esac; done
