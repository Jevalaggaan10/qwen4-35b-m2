#!/bin/bash
# usage: bench/run_server_test.sh TAG "<extra llama-server args>"
# Starts llama-server, runs cold chat, warm chat (same prompt), and one tool call,
# with iostat disk0 MB/s sampled per second during each request. Logs to results/TAG_server*.log
# MAIN_GGUF=path overrides the main model file (engram file stays the original -00002 shard).
# Every step is time-capped so nothing can block forever:
#   server process 1800 s (SIGALRM), load 600 s, each request 600 s, shutdown 30 s then SIGKILL.
set -u
cd "$(dirname "$0")/.."
TAG=$1; EXTRA=$2
M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL
B=vendor/llama.cpp/build/bin
PORT=8089
LOG=results/${TAG}_server.log; SLOG=results/${TAG}_server_stderr.log; IOLOG=results/${TAG}_server_iostat.log
: > "$LOG"; : > "$IOLOG"
nap() { perl -e "select(undef,undef,undef,$1)"; }
bench/memsnap.sh before "$LOG"
echo "=== llama-server $EXTRA ===" >> "$LOG"
T0=$(date +%s)
# /usr/bin/time ignores SIGINT, so signals must go to its child (the real llama-server), never to $SPID.
# shellcheck disable=SC2086
/usr/bin/time -l bench/tmo.sh ${SERVER_TMO:-1800} $B/llama-server -m ${MAIN_GGUF:-$M-00001-of-00002.gguf} --ple $M-00002-of-00002.gguf \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on $EXTRA \
  --reasoning off --host 127.0.0.1 --port $PORT -lv 3 > "$SLOG" 2>&1 &
SPID=$!

stop_server() {
  pkill -INT -P $SPID 2>/dev/null
  for _ in $(seq 30); do kill -0 $SPID 2>/dev/null || break; nap 1; done
  if kill -0 $SPID 2>/dev/null; then
    echo "server did not exit in 30 s after SIGINT -> SIGKILL" >> "$LOG"
    pkill -KILL -P $SPID 2>/dev/null; nap 1; kill -KILL $SPID 2>/dev/null
  fi
  wait $SPID 2>/dev/null
}

READY=0
for _ in $(seq 600); do
  if curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; then READY=1; break; fi
  kill -0 $SPID 2>/dev/null || break
  nap 1
done
if [ $READY = 0 ]; then echo "server not ready (died or >600 s load)" >> "$LOG"; stop_server; exit 1; fi
echo "server ready after $(( $(date +%s)-T0 ))s (load wall time)" >> "$LOG"

REQ_TMO=${REQ_TMO:-600}
run() {  # run LABEL MODE
  echo "--- $1 ---" >> "$IOLOG"
  bench/tmo.sh $((REQ_TMO+60)) iostat -d -w 1 disk0 >> "$IOLOG" & IOP=$!
  bench/tmo.sh $REQ_TMO .venv-ane/bin/python bench/chat_client.py $PORT "$2" "$1" >> "$LOG" 2>&1 \
    || echo "{\"label\": \"$1\", \"error\": \"client failed or timed out ($REQ_TMO s)\"}" >> "$LOG"
  kill $IOP 2>/dev/null; wait $IOP 2>/dev/null
}
# MODES: space-separated LABEL:MODE pairs (default = E001 set); e.g. MODES="long16k:long" REQ_TMO=1500
for lm in ${MODES:-chat_cold:chat chat_warm:chat tool_call:tool}; do run "${lm%%:*}" "${lm##*:}"; done
bench/memsnap.sh after "$LOG"
stop_server
echo "server peak RSS: $(grep 'maximum resident' "$SLOG")" >> "$LOG"
