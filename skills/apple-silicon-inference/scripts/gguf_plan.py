#!/usr/bin/env python3
"""Place a GGUF model on this Mac: what is read per token, does it fit on the GPU, what is the speed limit.

usage: gguf_plan.py MODEL.gguf [--hw hardware.json] [--ctx 16384] [--kv-type f16|q8_0] [--headroom-mib 600]

Reads headers only (all shards of a split file are found by name). --hw is the output of mac_probe.py; without it the
limits are unknown and only the byte accounting is printed. Results are upper bounds and starting points, not promises.
"""
import argparse
import json
import pathlib
import re
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0"}
MIB = 1 << 20


def read_header(path):
    """(metadata, [(name, type, bytes, dims)]). Sizes come from the offsets, so unknown quant types still count correctly."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(rd("Q")).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = rd("I"), rd("Q")
                if et in SCALAR and n > 4096:
                    f.seek(n * struct.calcsize("<" + SCALAR[et]), 1)
                    return None
                vals = [value(et) for _ in range(n)]
                return vals if n <= 4096 else None
            return rd(SCALAR[t])

        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        version = rd("I")
        if version < 2:
            sys.exit(f"{path}: GGUF v{version} is not supported")
        n_tensors, n_kv = rd("Q"), rd("Q")
        meta = {}
        for _ in range(n_kv):
            k = string()
            meta[k] = value(rd("I"))
        infos = []
        for _ in range(n_tensors):
            name = string()
            dims = [rd("Q") for _ in range(rd("I"))]
            t = rd("I")
            infos.append((rd("Q"), name, t, dims))
        align = meta.get("general.alignment", 32)
        data = (f.tell() + align - 1) // align * align
    infos.sort()
    if infos and path.stat().st_size <= data + infos[-1][0]:
        sys.exit(f"{path.name}: file is shorter than its header says, the download is incomplete")
    ends = [i[0] for i in infos[1:]] + [path.stat().st_size - data]
    return meta, [(name, t, end - off, dims) for (off, name, t, dims), end in zip(infos, ends)]


def shards(path):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    out = [path.with_name(f"{m[1]}-{i:05d}-of-{m[3]}.gguf") for i in range(1, int(m[3]) + 1)]
    missing = [p.name for p in out if not p.exists()]
    if missing:
        print(f"note: shards not found next to the model, not counted: {', '.join(missing)}", file=sys.stderr)
    return [p for p in out if p.exists()]


def classify(name, n_layer):
    layer = re.match(r"blk\.(\d+)\.", name)
    if "per_layer_token_embd" in name:
        return "lookup"          # rows picked by token id: a few hundred KB per token, can stay on the SSD
    if name.startswith("token_embd."):
        return "embedding"       # one row per token
    if layer and n_layer and int(layer[1]) >= n_layer:
        return "draft_head"      # MTP layers, only read when drafting
    if re.search(r"_exps\b", name):
        return "experts"
    if name.startswith("output."):
        return "output_head"
    return "dense"


def kv_bytes_per_token(meta, arch, n_layer, elem):
    heads, kv = meta.get(f"{arch}.attention.head_count"), meta.get(f"{arch}.attention.head_count_kv")
    embd = meta.get(f"{arch}.embedding_length")
    if heads is None or embd is None:
        return None
    heads = heads if isinstance(heads, list) else [heads] * n_layer
    kv = heads if kv is None else kv if isinstance(kv, list) else [kv] * n_layer
    first = next((h for h in heads if h), 1)
    k = meta.get(f"{arch}.attention.key_length") or embd // first
    v = meta.get(f"{arch}.attention.value_length") or embd // first
    recurrent = meta.get(f"{arch}.attention.recurrent_layers") or []  # hybrid models: these keep a fixed-size state instead
    return sum(n * (k + v) * elem for i, n in enumerate(kv[:n_layer]) if n and not (i < len(recurrent) and recurrent[i]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("--hw", type=pathlib.Path)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--kv-type", choices=("f16", "q8_0"), default="f16")
    ap.add_argument("--headroom-mib", type=int, default=600, help="compute buffers and slack kept free on the GPU (more for -ub 1024+)")
    a = ap.parse_args()

    meta, tensors = {}, []
    for s in shards(a.model):
        m, t = read_header(s)
        meta = {**m, **meta}
        tensors += t
    arch = meta.get("general.architecture", "?")
    n_block = meta.get(f"{arch}.block_count") or 0
    n_mtp = meta.get(f"{arch}.nextn_predict_layers") or 0
    n_layer = n_block - n_mtp
    n_exp, n_used = meta.get(f"{arch}.expert_count") or 0, meta.get(f"{arch}.expert_used_count") or 0

    size, by_type = {}, {}
    for name, t, b, _ in tensors:
        c = classify(name, n_layer)
        size[c] = size.get(c, 0) + b
        by_type.setdefault(c, {}).setdefault(TYPES.get(t, f"type{t}"), 0)
        by_type[c][TYPES.get(t, f"type{t}")] += b
    g = size.get
    tied = "output_head" not in size
    head = g("embedding", 0) if tied else size["output_head"]
    experts_read = g("experts", 0) * n_used / n_exp if n_exp else g("experts", 0)
    per_token = g("dense", 0) + head + experts_read
    # llama.cpp keeps the token embedding on the CPU side; the draft head only loads with MTP on
    main_bytes = per_token - experts_read + g("experts", 0)
    kv = kv_bytes_per_token(meta, arch, n_layer, 2 if a.kv_type == "f16" else 34 / 32)
    need = main_bytes + (kv or 0) * a.ctx + a.headroom_mib * MIB

    out = {
        "arch": arch, "layers": n_layer, "mtp_layers": n_mtp, "experts": f"{n_used}/{n_exp}" if n_exp else None,
        "size_mib": {k: round(v / MIB) for k, v in sorted(size.items(), key=lambda x: -x[1])},
        "types_mib": {c: {t: round(b / MIB) for t, b in sorted(d.items(), key=lambda x: -x[1]) if b > MIB} for c, d in by_type.items()},
        "read_per_token_mib": round(per_token / MIB),
        "kv_mib_at_ctx": round(kv * a.ctx / MIB) if kv else None,
        "gpu_need_mib": round(need / MIB),
    }
    notes = []
    if g("draft_head"):
        notes.append(f"built-in draft head: MTP adds {round(g('draft_head') / MIB)} MiB plus its own context to the GPU need")
    if kv is None:
        notes.append("KV size unknown (metadata missing): read it from the server's load log")

    if a.hw:
        hw = json.loads(a.hw.read_text())
        meas = hw.get("measured", {})
        ram, limit, bw = hw["ram_mib"], meas.get("gpu_working_set_mib"), meas.get("gpu_read_gbs")
        # what the limit could be raised to while leaving macOS room (see references/memory.md)
        raised = max(limit or 0, ram - max(3584, ram // 8))
        out.update(gpu_limit_mib=limit, gpu_limit_raisable_to_mib=raised)
        need_mib = out["gpu_need_mib"]
        if limit and need_mib <= limit:
            regime = "A resident"
        elif need_mib <= raised:
            regime = "A resident after raising the GPU limit"
        elif n_exp:
            regime = "B near miss" if need_mib <= raised * 1.25 else "C streaming MoE"
        else:
            regime = "D dense and too big"
        out["regime"] = regime
        if bw:
            out["decode_ceiling_tok_s"] = round(bw * 1e9 / per_token, 1)
            notes.append("decode ceiling = measured GPU read bandwidth / bytes per token, one token at a time, everything "
                         "on the GPU; 45-75% of it is a good real result, drafting can go past it")
        ssd = meas.get("ssd_256k_qd8_gbs")
        if regime[0] in "BC" and ssd:
            off = max(0, need_mib - (limit or raised)) * MIB
            frac = min(1, off / max(1, g("experts", 1)))
            out["experts_that_do_not_fit"] = f"{frac:.0%}"
            out["ssd_only_ceiling_tok_s"] = round(ssd * 1e9 / max(1, experts_read * frac), 1)
            notes.append("ssd ceiling assumes every non-resident expert misses; an expert cache does better")
        notes.append({
            "A": "keep everything on the GPU: no --n-cpu-moe, no expert cache",
            "B": "first look for a slightly smaller quant that fits: it usually beats streaming",
            "C": "stream experts through the expert cache with direct I/O, after ruling out a quant that fits",
            "D": "every weight is read for every token: use a smaller quant or model, streaming will be ~1 tok/s or less",
        }[regime[0]])
    else:
        notes.append("run mac_probe.py and pass --hw for the regime and speed limits")
    out["notes"] = notes
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
