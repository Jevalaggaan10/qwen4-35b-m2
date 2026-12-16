#!/bin/bash
# usage: bench/run_config.sh TAG "<extra flags>" [ppl]
# One config, same tests as E001: llama-bench pp512/tg128 r3, pp512/tg128 @ d16384 r1,
# server test (bench/run_server_test.sh), optional perplexity (24 chunks, fixed text).
# Waits (max 20 min) for 1-min load average < 4 before starting. All steps time-capped.
set -u
cd "$(dirname "$0")/.."
TAG=$1; EXTRA=$2; PPL=${3:-}
M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL
B=vendor/llama.cpp/build/bin
LOG=results/${TAG}_bench.log; : > "$LOG"
for _ in $(seq 120); do
  L=$(sysctl -n vm.loadavg | awk '{print $2}')
  awk -v l="$L" 'BEGIN{exit !(l<4)}' && break
  perl -e 'select(undef,undef,undef,10)'
done
echo "wired_limit_mb=$(sysctl -n iogpu.wired_limit_mb) loadavg=$(sysctl -n vm.loadavg) flags: $EXTRA" >> "$LOG"
BB=(-m $M-00001-of-00002.gguf -ot per_layer_token_embd=CPU -lm mmap -lzm on -ngl 999 -ncmoe 22)
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && BB+=($EXTRA)   # bash 3.2: no "${X[@]}" on empty arrays under set -u
for D in 0 16384; do
  R=3; [ $D = 0 ] || R=1
  bench/memsnap.sh before_d$D "$LOG"
  echo "=== cmd: llama-bench ${BB[*]} -p 512 -n 128 -d $D -r $R ===" >> "$LOG"
  /usr/bin/time -l bench/tmo.sh 1500 $B/llama-bench "${BB[@]}" -p 512 -n 128 -d $D -r $R >> "$LOG" 2>&1
  echo "exit $?" >> "$LOG"
done
bench/memsnap.sh after "$LOG"
bench/run_server_test.sh "$TAG" "-ngl 999 --n-cpu-moe 22 -c 16384 $EXTRA"
echo "server exit $?" >> "$LOG"
if [ -n "$PPL" ]; then
  PL=results/${TAG}_perplexity.log; : > "$PL"
  echo "wired_limit_mb=$(sysctl -n iogpu.wired_limit_mb)" >> "$PL"; bench/memsnap.sh before "$PL"
  echo "=== cmd: llama-perplexity -c 512 --chunks 24 -ngl 999 --n-cpu-moe 22 $EXTRA, results/ppl_fixed_text.txt ===" >> "$PL"
  # shellcheck disable=SC2086
  /usr/bin/time -l bench/tmo.sh 2400 $B/llama-perplexity -m $M-00001-of-00002.gguf --ple $M-00002-of-00002.gguf \
    -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -ngl 999 --n-cpu-moe 22 $EXTRA \
    -f results/ppl_fixed_text.txt -c 512 --chunks 24 >> "$PL" 2>&1
  echo "exit $?" >> "$PL"; bench/memsnap.sh after "$PL"
fi
