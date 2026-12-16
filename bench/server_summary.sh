#!/bin/bash
# usage: bench/server_summary.sh TAG... — summary of run_server_test.sh results
cd "$(dirname "$0")/.."
for t in "$@"; do echo "## $t"; grep -E "ready|peak|error|did not|died|swapusage" results/${t}_server.log
grep "^{" results/${t}_server.log | python3 -c '
import sys,json
for l in sys.stdin:
  d=json.loads(l); st=d.get("server_timings") or {}
  print(d["label"], "ttft",d.get("ttft_s"),"pp",st.get("prompt_n"),round(st.get("prompt_per_second",0),2),"dec",round(st.get("predicted_per_second",0),2),"tool_ok",d.get("tool_call_ok"), d.get("error",""))'
awk '/^---/{sec=$2; next} $1~/^[0-9.]+$/ && NF==3 {s[sec]+=$3; n[sec]++; k[sec]+=$1*$2; c[sec]+=$2} END{for(x in s) printf "  io %s avg %.0f MB/s, %.1f KB/IO\n",x,s[x]/n[x],(c[x]?k[x]/c[x]:0)}' results/${t}_server_iostat.log
grep -E "Insufficient|direct I/O|moe_cache" results/${t}_server_stderr.log | cut -c1-200 | head -4; done
