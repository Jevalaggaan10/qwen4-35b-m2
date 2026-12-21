#!/bin/bash
# one-off driver: 8-bit vs 6-bit both-order A/B on the fast stack, then 6-bit placement sweep, then MTP vs MTP+ngram
cd "$(dirname "$0")/.."
Q8=models/e011/Qwen4-35B-A3B-head-q4_k-00001-of-00002.gguf
Q6=models/e025/Qwen4-35B-A3B-dense-q6_k-00001-of-00002.gguf
export LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=0.1 REQ_TMO=1200
ALL="chat_cold:chat chat_warm:chat tool_call:tool edit:edit long16k:long"
B="-ngl 999 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048 -c 16384"
t() { # tag model flags
  [ "$(sysctl -n iogpu.wired_limit_mb)" = 12288 ] || { echo "wired limit not 12288, stopping"; exit 1; }
  pgrep -f "bin/llama-" > /dev/null && { echo "another llama process is running, stopping"; exit 1; }
  until pmset -g batt | grep -q "AC Power"; do sleep 30; done
  echo "$(date +%H:%M) $1"; MAIN_GGUF=$2 bench/run_server_test.sh "$1" "$3"; }
export MODES=$ALL
for r in q8_1 q6_1 q6_2 q8_2; do case $r in q8*) m=$Q8;; *) m=$Q6;; esac
  t r5ab_$r $m "$B --n-cpu-moe 26 --moe-cache-mib 4096"; done
for r in 26_4096_1 26_4608_1 24_3584_1 28_4608_1 30_5120_1 30_5120_2 28_4608_2 24_3584_2 26_4608_2 26_4096_2; do
  IFS=_ read -r n c _ <<< "$r"; t r5pl_$r $Q6 "$B --n-cpu-moe $n --moe-cache-mib $c"; done
export MODES="chat_cold:chat tool_call:tool edit:edit"
NG="--spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 64"
for r in M1 X1 X2 M2; do case $r in M*) s="--spec-type draft-mtp";; *) s="--spec-type ngram-mod,draft-mtp $NG";; esac
  t r5sp_$r $Q6 "$B --n-cpu-moe 26 --moe-cache-mib 3584 $s --spec-draft-n-max 3"; done
echo "$(date +%H:%M) all done"
