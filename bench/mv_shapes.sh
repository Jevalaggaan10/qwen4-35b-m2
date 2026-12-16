#!/bin/bash
# usage: bench/mv_shapes.sh [label] — time the model's dense mat-vec shapes (n=1) on Metal with test-backend-ops perf
# shapes from results/e006_p00_profile_short.log: type k m  (src0 = [k x m])
cd "$(dirname "$0")/.."
T=vendor/llama.cpp/build-tests/bin/test-backend-ops
S="q8_0 4096 2048
q8_0 256 8192
q8_0 8192 260
q8_0 2048 8192
q8_0 2048 512
q5_K 2048 12288
q5_K 2048 512
q5_K 512 2048
q6_K 2048 248320"
echo "## ${1:-run} $(date '+%T')"
echo "$S" | while read ty k m; do
  case_="MUL_MAT(type_a=$ty,type_b=f32,m=$m,n=1,k=$k,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0)"
  us=$(bench/tmo.sh 120 $T perf -b MTL0 -o "$case_" 2>&1 | grep -oE '[0-9.]+ us/run' | head -1 | cut -d' ' -f1)
  printf "%-5s k=%-5s m=%-6s %9s us\n" $ty $k $m "${us:-ERR}"
done
