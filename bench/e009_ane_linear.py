#!/usr/bin/env python3
"""E009 feasibility: one prefill projection on the ANE (ANEForge) vs what Metal does for it in llama.cpp.

Shape = linear_attn_qkvz (Gated DeltaNet in-projection, 30 of 40 layers): x [N, 2048] @ W[12288, 2048]^T, N = 512
(one prefill ubatch). Random weights (timing only; the real weight is Q5_K, the ANE needs fp16 or int8).
Prints fp16 and int8 latency / TFLOPS. Run: .venv-ane/bin/python bench/e009_ane_linear.py [N]
"""
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/ANEForge"))
import aneforge as af  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
K, M = 2048, 12288
rng = np.random.default_rng(0)
W = (rng.standard_normal((M, K)) * 0.02).astype(np.float16)
x = rng.standard_normal((N, K)).astype(np.float16)
ref = x.astype(np.float32) @ W.astype(np.float32).T


def bench(int8):
    t0 = time.time()
    net = af.compile(af.input((N, K)).linear(W), int8=int8)
    t_compile = time.time() - t0
    out = net(x)  # warmup
    lat = []
    for _ in range(20):
        t = time.perf_counter()
        out = net(x)
        lat.append(time.perf_counter() - t)
    best = min(lat)
    rel = float(np.abs(out.astype(np.float32) - ref).max() / (np.abs(ref).max() + 1e-6))
    return {"variant": "int8" if int8 else "fp16", "N": N, "K": K, "M": M, "compile_s": round(t_compile, 1),
            "best_ms": round(best * 1e3, 3), "median_ms": round(sorted(lat)[len(lat) // 2] * 1e3, 3),
            "TFLOPS": round(2 * N * K * M / best / 1e12, 3), "relerr": round(rel, 5)}


for i8 in (False, True):
    print(json.dumps(bench(i8)), flush=True)
