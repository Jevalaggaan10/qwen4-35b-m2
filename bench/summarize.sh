#!/bin/bash
# usage: bench/summarize.sh TAG...  — one-screen summary of run_config.sh outputs
cd "$(dirname "$0")/.."
for t in "$@"; do echo "## $t"; head -1 results/${t}_bench.log
grep -E "pp512|tg128|^exit|server exit|maximum resident|Insufficient|swapusage" results/${t}_bench.log | sed -E 's/\| qwen4exp[^|]*\|[^|]*\|[^|]*\|[^|]*\|//; s/per_layer_token_embd=CPU \|[^|]*\|[^|]*\|//'
grep -E "ready|peak|error|did not|swapusage" results/${t}_server.log
grep "^{" results/${t}_server.log | python3 -c '
import sys,json
for l in sys.stdin:
  d=json.loads(l); st=d.get("server_timings") or {}
  print(d["label"], "ttft",d.get("ttft_s"),"pp",st.get("prompt_n"),round(st.get("prompt_per_second",0),2),"dec",round(st.get("predicted_per_second",0),2),"n",st.get("predicted_n"),"tool_ok",d.get("tool_call_ok"), d.get("error",""))'
awk '/^---/{sec=$2; next} $1~/^[0-9.]+$/ && NF==3 {s[sec]+=$3; n[sec]++} END{for(x in s) printf "  io %s avg %.0f MB/s\n",x,s[x]/n[x]}' results/${t}_server_iostat.log
[ -f results/${t}_perplexity.log ] && grep -E "Final estimate|maximum resident|^exit|swapusage" results/${t}_perplexity.log
done
