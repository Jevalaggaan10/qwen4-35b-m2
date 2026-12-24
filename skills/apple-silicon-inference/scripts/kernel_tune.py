#!/usr/bin/env python3
"""Tune llama.cpp's Metal matrix kernels for one model on this Mac.

usage: kernel_tune.py LLAMA_CPP_DIR MODEL.gguf [--draft 3] [--out tune.env] [--runs 2]

llama.cpp uses one set of kernel shape numbers for all Macs; some were measured on an M3 Ultra. This script
  1. reads which quant types and matrix sizes MODEL has,
  2. times those sizes on this GPU with other kernel shapes (ktune.m, using the shader source in LLAMA_CPP_DIR),
  3. writes the settings that win as environment variables, and prints what each could save per token.
A setting is kept only if it wins in every run and slows down none of the model's matrix sizes.

--draft N  also tune the few-row kernels for drafting N tokens (the big model then checks N + 1 rows at once)

The variables work only in a llama.cpp built with patches/E029-per-mac-kernel-tuning.patch. The savings are kernel time,
not tok/s: confirm with ab.py, same server for A and B, the variables in B's "env". Takes 1-3 minutes; heavy GPU use by other programs is detected.
Experts of MoE models use other kernels and are not covered. Output "keep stock" is a normal result.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

from gguf_plan import TYPES, classify, read_header, shards
from mac_probe import not_ready

HERE = pathlib.Path(__file__).resolve().parent
TUNABLE = {t.lower(): t for t in ("Q4_0", "Q4_1", "Q5_0", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS")}
HARM, GAIN = 0.98, 1.015  # reject a setting if any size drops below HARM; keep it if the model total is above GAIN


def model_shapes(path):
    """{type: {(cols, rows): matrices read per token}} for the tensors that go through the plain mat-vec kernels."""
    meta, tensors = {}, []
    for s in shards(path):
        m, t = read_header(s)
        meta = {**m, **meta}
        tensors += t
    arch = meta.get("general.architecture", "?")
    n_layer = (meta.get(f"{arch}.block_count") or 0) - (meta.get(f"{arch}.nextn_predict_layers") or 0)
    tied = not any(t[0].startswith("output.") for t in tensors)
    out = {}
    for name, t, size, dims in tensors:
        kind, ty = classify(name, n_layer), TYPES.get(t, "?").lower()
        if len(dims) != 2 or dims[1] < 2 or ty not in TUNABLE or not (kind in ("dense", "output_head") or kind == "embedding" and tied):
            continue
        shape, n = (dims[0], dims[1]), 1.0
        while shape[1] > 4096 and size / dims[1] * shape[1] > 60e6:  # a huge matrix behaves like several smaller ones
            shape, n = (shape[0], shape[1] // 2), n * 2
        out.setdefault(ty, {}).setdefault(shape, 0)
        out[ty][shape] += n
    return out


def run(exe, llama, ty, shapes, rounds, draft=None):
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        cmd = [exe, llama, "--types", ty, "--shapes", ",".join(f"{c}x{r}" for c, r in shapes), "--rounds", str(rounds), "--json", f.name]
        p = subprocess.run(cmd + (["--draft", draft] if draft else []), capture_output=True, text=True)
        if p.returncode:
            sys.exit(p.stderr.strip() or "ktune failed")
        print(p.stdout, end="", file=sys.stderr, flush=True)
        res = json.load(open(f.name))["results"]
    if any(r["noisy"] for r in res):
        print(f"  {ty}: noisy timings (another program on the GPU, heat or low power mode); not used", file=sys.stderr)
    return res


def judge(cells):
    """cells: [(weight, stock microseconds, speedup)] over all sizes. Returns the total speedup, or 0 if a size got slower."""
    if not cells or min(c[2] for c in cells) < HARM:
        return 0
    return sum(w * us for w, us, _ in cells) / sum(w * us / s for w, us, s in cells)


def best(options, runs):
    """options: {settings: [cells per run]}. The option with the best worst run, if that is a real gain."""
    scored = {k: min(judge(c) for c in v) for k, v in options.items() if len(v) == runs}
    top = max(scored.values(), default=0)
    if top < GAIN:
        return None, 1
    k = min((k for k in scored if scored[k] >= max(GAIN, top - 0.01)), key=lambda k: (len(k), -scored[k]))  # fewest settings within 1%
    return k, scored[k]


def dense_options(ty, shapes, results):
    """Settings the patch can apply to the one-row kernel."""
    out = {}
    for res in results:
        by = {}
        for r in res:
            by.setdefault((r["cols"], r["rows"]), []).append(r)
        stock = {s: next(r for r in rs if r["kind"] == "stock") for s, rs in by.items()}

        def add(key, pick):
            cells = []
            for s, rs in by.items():
                nr, sg = pick(s, stock[s])
                hit = stock[s] if (nr, sg) == (stock[s]["nr0"], stock[s]["nsg"]) else \
                    next((r for r in rs if r["kind"] == "shape" and (r["nr0"], r["nsg"]) == (nr, sg) and r["rel_err"] < 1e-5), None)
                if hit is None:
                    return
                us = s[0] * s[1] / stock[s]["gbs"]  # relative time is enough here: same type, so bytes scale with weights
                cells.append((shapes[s], us, hit["speedup"]))
            out.setdefault(key, []).append(cells)

        for g in (1, 2, 4, 8):
            add((("MV_NSG", g),), lambda s, k: (k["nr0"], g))
            if ty == "q5_k":
                for n in (2, 4, 8):
                    add((("MV_ROWS", n), ("MV_NSG", g)), lambda s, k: (n, g))
        if ty == "q8_0":
            add((("MV_SHORT", 1),), lambda s, k: (k["nr0"], min(k["nsg"], next(p for p in (1, 2, 4, 8, 1 << 30) if p >= -(-s[0] // 256)))))
    return out


def draft_options(shapes, results, rows):
    """Settings for the few-row kernels: smallest row count that uses them, SIMD groups, tiles."""
    out = {}
    for res in results:
        cells = {}
        for r in res:
            cells.setdefault((r["cols"], r["rows"], r["n"]), []).append(r)
        for least in (None, *range(2, max(rows) + 2)):
            for sg in (None, 8, 16):
                for nt in (None, 1, 2):
                    if (least, sg, nt) == (None, None, None):
                        continue
                    pick = []
                    for (c, rw, n), rs in cells.items():
                        stock = next(r for r in rs if r["stock"])
                        mma = [r for r in rs if r["mma"]]
                        if not (stock["mma"] if least is None else n >= least):
                            hit = next(r for r in rs if not r["mma"])
                        else:
                            g = sg or (32 if rw <= 64 else 16 if rw <= 6144 else 8)
                            k = min(nt or 4, 4)
                            while k > 1 and k > rw / 1024:
                                k //= 2
                            hit = next((r for r in mma if (r["nsg"], r["nt"]) == (g, k)), None)
                        if hit is None or hit["rel_err"] >= 1e-5:
                            break
                        pick.append((shapes[c, rw], stock["us"], hit["speedup"]))
                    else:
                        key = tuple((a, b) for a, b in (("MMA_MIN", least), ("MMA_NSG", sg), ("MMA_NT", nt)) if b)
                        out.setdefault(key, []).append(pick)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llama", type=pathlib.Path)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--draft", type=int, default=0, metavar="N")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("tune.env"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=40)
    a = ap.parse_args()
    if not 0 <= a.draft <= 7:
        ap.error("--draft takes 1 to 7")

    if problem := not_ready():
        sys.exit(problem)
    model = model_shapes(a.model)
    if not model:
        sys.exit("no tensors in this model use the kernels this script can tune: keep stock")
    with tempfile.TemporaryDirectory() as d:
        exe = f"{d}/ktune"
        subprocess.run(["clang", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", str(HERE / "ktune.m"), "-o", exe], check=True)
        env, notes = {}, []
        rows = list(range(2, a.draft + 2))
        for ty, shapes in sorted(model.items()):
            top = dict(sorted(shapes.items(), key=lambda s: -s[0][0] * s[0][1] * s[1])[:6])  # the sizes that take the most time
            jobs = [("one row", None, lambda res: dense_options(ty, top, res))]
            if rows:
                jobs.append((f"{rows[0]}-{rows[-1]} rows (drafting)", ",".join(map(str, rows)), lambda res: draft_options(top, res, rows)))
            for label, draft, options in jobs:
                res = []
                for _ in range(a.runs + 3):  # up to three repeats for noisy runs
                    x = run(exe, a.llama, ty, top, a.rounds, draft)
                    if not any(r["noisy"] for r in x):
                        res.append(x)
                    if len(res) == a.runs:
                        break
                else:
                    notes.append(f"{ty:7} {label:22} noisy: nothing decided, run again when the Mac is idle")
                    continue
                pick, gain = best(options(res), a.runs)
                if not pick:
                    notes.append(f"{ty:7} {label:22} keep stock")
                    continue
                notes.append(f"{ty:7} {label:22} {gain:.2f}x in the slower run  " + " ".join(f"{k}={v}" for k, v in pick))
                for k, v in pick:
                    env[f"GGML_METAL_{k}_{ty.upper()}"] = str(v)
    print("\n".join(notes))
    if env:
        a.out.write_text("".join(f"export {k}={v}\n" for k, v in env.items()))
        print(f"\nwrote {a.out}. For ab.py, put this in B:\n  \"env\": {json.dumps(env)}")
    else:
        print("\nkeep stock: no setting won reliably, nothing written")


if __name__ == "__main__":
    main()
