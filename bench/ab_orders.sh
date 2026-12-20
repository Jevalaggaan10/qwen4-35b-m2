#!/bin/bash
# usage: bench/ab_orders.sh TAG "A_ENV" "B_ENV" [EXTRA_B_FLAGS]
# Both-order server A/B on the fast stack: A, B, B, A (runs TAG_A1 TAG_B1 TAG_B2 TAG_A2 with bench/run_server_test.sh).
# A_ENV / B_ENV: space-separated VAR=value (e.g. "MAIN_GGUF=models/e025/...gguf"); "-" = nothing.
# EXTRA_B_FLAGS: llama-server flags added for B only (e.g. "--spec-type draft-mtp --spec-draft-n-max 2").
# Base flags: $FAST_FLAGS (default = launch/qwen4.sh fast placement); base env DIRECT_IO + T14 + cache-prior 0.1.
# MODES / REQ_TMO are passed through to run_server_test.sh.
cd "$(dirname "$0")/.."
TAG=$1; AENV=$2; BENV=$3; BX=${4:-}
F="${FAST_FLAGS:--ngl 999 --n-cpu-moe 26 --moe-cache-mib 4096 --moe-cache-cpu-share 0 -fa on -ub 1024 -b 2048 -c 16384}"
export LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1 LLAMA_MOE_CACHE_PRIOR=${LLAMA_MOE_CACHE_PRIOR:-0.1}
[ "$AENV" = - ] && AENV=""; [ "$BENV" = - ] && BENV=""
# shellcheck disable=SC2086
env $AENV bench/run_server_test.sh ${TAG}_A1 "$F"
# shellcheck disable=SC2086
env $BENV bench/run_server_test.sh ${TAG}_B1 "$F $BX"
# shellcheck disable=SC2086
env $BENV bench/run_server_test.sh ${TAG}_B2 "$F $BX"
# shellcheck disable=SC2086
env $AENV bench/run_server_test.sh ${TAG}_A2 "$F"
bench/server_summary.sh ${TAG}_A1 ${TAG}_B1 ${TAG}_B2 ${TAG}_A2
