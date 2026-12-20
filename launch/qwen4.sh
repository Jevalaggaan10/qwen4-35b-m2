#!/bin/bash
# Qwen4-35B-A3B (UD-Q2_K_XL + IQ4_NL engram) on a base M2 16 GB — launcher presets (E008).
#
# usage: launch/qwen4.sh PRESET [extra llama-server args...]
#   fast       best measured decode, 16K context, non-thinking         (default)
#   turbo      fast with a bigger MoE cache, 8K context, non-thinking
#   quality    unmodified math: original q6_K head, no cache-prior routing bias, thinking on
#   ultra-ctx  64K context (needle gate), non-thinking, smaller MoE cache to leave room for KV
#   edit       fast + n-gram speculation (ngram-mod): +34% on copy-heavy edit turns, neutral on fresh text (E015)
#   agent      fast + MTP speculation (3 draft tokens), smaller MoE cache so the draft context fits (E023)
#
# env: PORT (default 8080), HOST (default 127.0.0.1), MODEL=path to another main GGUF (e.g. the 6-bit-dense
#      models/e025/Qwen4-35B-A3B-dense-q6_k-00001-of-00002.gguf), used by every preset
# Needs the patched build in vendor/llama.cpp (patches E005 + T14 applied; both are inert unless their env var is set).
# GPU wired limit: these presets are tuned for `sudo sysctl iogpu.wired_limit_mb=12288` (resets on reboot). If it is 0
# (default ~10.7 GB cap) a smaller GPU placement is used instead and a warning is printed.
set -euo pipefail
cd "$(dirname "$0")/.."

PRESET=${1:-fast}
shift || true

M=models/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL
# E011: same model with only output.weight requantized q6_K -> q4_K (PPL +0.6%, decode +2-3%); used by fast/turbo/ultra-ctx
# when present, quality keeps the original q6_K head. Rebuild: llama-quantize --allow-requantize --keep-split
#   --imatrix models/e007/imatrix-calib-docs.gguf --tensor-type-file models/e007/types_head_q4_k.txt <orig -00001> models/e011/Qwen4-35B-A3B-head-q4_k Q5_K_M
MAIN_FAST=models/e011/Qwen4-35B-A3B-head-q4_k-00001-of-00002.gguf
[ -f "$MAIN_FAST" ] || MAIN_FAST="$M-00001-of-00002.gguf"
BIN=vendor/llama.cpp/build/bin/llama-server
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}

WIRED=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
if [ "$WIRED" -ge 12288 ]; then
    NCMOE=26; CACHE=4096; TURBO_NCMOE=30; TURBO_CACHE=5120; UCTX_CACHE=3072; AGENT_CACHE=3584
else
    echo "warning: iogpu.wired_limit_mb=$WIRED (default cap). Run: sudo sysctl iogpu.wired_limit_mb=12288 for the tuned placement." >&2
    NCMOE=30; CACHE=3072; TURBO_NCMOE=30; TURBO_CACHE=3072; UCTX_CACHE=2048; AGENT_CACHE=2560
fi

# engine: engram on CPU (mmap, lazy rows), MoE cache with macOS direct I/O (E005), q8_0 short-row mat-vec geometry (T14), FA on,
# prefill ubatch 1024 (E014: +33% long-prompt prefill), cache-prior routing bias 0.1 (E018: +6.6% cold decode, PPL +0.85%)
export LLAMA_MOE_CACHE_DIRECT_IO=1 GGML_METAL_T14=1
[ "$PRESET" = quality ] || export LLAMA_MOE_CACHE_PRIOR=0.1
MAIN="$MAIN_FAST"
[ "$PRESET" = quality ] && MAIN="$M-00001-of-00002.gguf"
MAIN=${MODEL:-$MAIN}
BASE=(-m "$MAIN" --ple "$M-00002-of-00002.gguf"
      -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -ngl 999 -fa on --moe-cache-cpu-share 0
      -ub 1024 -b 2048 --host "$HOST" --port "$PORT")
NOTHINK=(--reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5)
THINK=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)

case "$PRESET" in
    fast)      ARGS=(--n-cpu-moe "$NCMOE" --moe-cache-mib "$CACHE" -c 16384 "${NOTHINK[@]}") ;;
    turbo)     ARGS=(--n-cpu-moe "$TURBO_NCMOE" --moe-cache-mib "$TURBO_CACHE" -c 8192 "${NOTHINK[@]}") ;;
    quality)   ARGS=(--n-cpu-moe "$NCMOE" --moe-cache-mib "$CACHE" -c 16384 "${THINK[@]}") ;;
    ultra-ctx) ARGS=(--n-cpu-moe "$NCMOE" --moe-cache-mib "$UCTX_CACHE" -c 65536 -np 1 "${NOTHINK[@]}") ;;
    edit)      ARGS=(--n-cpu-moe "$NCMOE" --moe-cache-mib "$CACHE" -c 16384 "${NOTHINK[@]}"
                     --spec-type ngram-mod --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 64) ;;
    agent)     ARGS=(--n-cpu-moe "$NCMOE" --moe-cache-mib "$AGENT_CACHE" -c 16384 "${NOTHINK[@]}"
                     --spec-type draft-mtp --spec-draft-n-max 3) ;;
    *) echo "unknown preset '$PRESET' (fast|turbo|quality|ultra-ctx|edit|agent)" >&2; exit 2 ;;
esac

echo "preset=$PRESET model=$MAIN wired_limit_mb=$WIRED port=$PORT" >&2
exec "$BIN" "${BASE[@]}" "${ARGS[@]}" "$@"
