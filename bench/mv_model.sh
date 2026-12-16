#!/bin/bash
# usage: ENV=... bench/mv_model.sh LABEL — time the model's decode mat-vec ops (exported graph, results/e006_graph_ops.txt)
cd "$(dirname "$0")/.."
echo "## $1"
bench/tmo.sh 600 vendor/llama.cpp/build-tests/bin/test-backend-ops perf -b MTL0 --test-file results/e006_graph_ops.txt -o MUL_MAT \
  -p 'name=(hc_gate|linear_attn_qkvz|ffn_gate|ffn_shexp|linear_attn_out|Qcur_full|Vcur|result_output)-?[0-9]*,type=f32,ne=\[[0-9]+,1,1,1\]' 2>&1 \
  | sed -E 's/\x1b\[[0-9;]*m//g' | grep "us/run" \
  | sed -E 's/.*name=([^,]+),.*sources=([A-Za-z0-9_]+\[[0-9]+,[0-9]+).*- +([0-9.]+) us\/run.* ([0-9.]+) GB\/s/\1 \2] \3 \4/' \
  | awk '{printf "%-20s %-22s %9.2f us %7.1f GB/s\n",$1,$2,$3,$4}'
