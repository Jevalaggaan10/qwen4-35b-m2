#!/bin/bash
# usage: bench/run_gates.sh PRESET "GATES" [TAG] — start launch/qwen4.sh PRESET, run bench/gates.py GATES, stop the server.
# GATES: coding | tools | needle | all | "coding tools". Logs: results/TAG_gates.log (+ _server_stderr.log). Time-capped.
set -u
cd "$(dirname "$0")/.."
PRESET=$1; GATES=$2; TAG=${3:-e008_$1}
PORT=${PORT:-8093}
LOG=results/${TAG}_gates.log; SLOG=results/${TAG}_server_stderr.log
: > "$LOG"
nap() { perl -e "select(undef,undef,undef,$1)"; }
bench/memsnap.sh before "$LOG"
PORT=$PORT bench/tmo.sh 7200 launch/qwen4.sh "$PRESET" -lv 3 > "$SLOG" 2>&1 &
SPID=$!   # tmo.sh execs perl which execs the launcher which execs llama-server: one pid
READY=0
for _ in $(seq 600); do
  if curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null; then READY=1; break; fi
  kill -0 $SPID 2>/dev/null || break
  nap 1
done
if [ $READY = 0 ]; then echo "server not ready" >> "$LOG"; kill -KILL $SPID 2>/dev/null; exit 1; fi
RC=0
for g in $GATES; do
  bench/tmo.sh 5400 .venv-ane/bin/python bench/gates.py "$PORT" "$g" >> "$LOG" 2>&1 || RC=1
done
bench/memsnap.sh after "$LOG"
kill -INT $SPID 2>/dev/null
for _ in $(seq 30); do kill -0 $SPID 2>/dev/null || break; nap 1; done
kill -KILL $SPID 2>/dev/null; wait $SPID 2>/dev/null
grep '^{' "$LOG" | python3 -c '
import sys, json
for l in sys.stdin:
    d = json.loads(l)
    print(d["gate"], "%d/%d" % (d["passed"], d["total"]), "PASS" if d["ok"] else "FAIL", "%ss" % d["seconds"])
'
exit $RC
