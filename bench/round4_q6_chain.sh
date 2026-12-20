#!/bin/bash
# one-off driver: Round 4 6-bit track (dense layers Q6_K, models/e025) — stock vs best on the same file, then gates
cd "$(dirname "$0")/.."
Q6=models/e025/Qwen4-35B-A3B-dense-q6_k-00001-of-00002.gguf
bench/stock_vs_best.sh r4q6 $Q6 $Q6 || exit 1
for _ in $(seq 240); do pmset -g batt | grep -q "AC Power" && break; sleep 60; done
MODEL=$Q6 bench/run_gates.sh fast "coding tools logits" r4q6_fast
