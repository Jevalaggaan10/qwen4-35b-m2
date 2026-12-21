#!/bin/bash
# one-off driver: MTP draft length on the 6-bit build incl. 16K, then gates on the new defaults
cd "$(dirname "$0")/.."
Q6=models/e025/Qwen4-35B-A3B-dense-q6_k-00001-of-00002.gguf
B="-ngl 999 --n-cpu-moe 26 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048 -c 16384"
ac() { until pmset -g batt | grep -q "AC Power"; do sleep 30; done; pgrep -f "bin/llama-" > /dev/null && { echo "another llama process, stopping"; exit 1; }; echo "$(date +%H:%M) $1"; }
export REQ_TMO=1200
for r in N0_1 N3_1 N4_1 N6_1 N6_2 N4_2 N3_2 N0_2; do ac $r; n=${r:1:1}
  if [ $n = 0 ]; then s="--moe-cache-mib 4096"; else s="--moe-cache-mib 3584 --spec-type draft-mtp --spec-draft-n-max $n"; fi
  LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=0.1 MAIN_GGUF=$Q6 \
  MODES="chat_cold:chat chat_warm:chat tool_call:tool edit:edit long16k:long" bench/run_server_test.sh r5mtp_$r "$B $s"; done
ac gates_agent; MODEL=$Q6 bench/run_gates.sh agent "coding tools logits" r5_q6_agent
ac gates_needle; MODEL=$Q6 bench/run_gates.sh ultra-ctx "needle" r5_q6_uctx
echo "$(date +%H:%M) all done"
