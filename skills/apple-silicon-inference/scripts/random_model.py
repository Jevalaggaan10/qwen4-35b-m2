#!/usr/bin/env python3
"""Write a GGUF with random weights and the layer sizes of a small real model, to time llama.cpp without a download.

usage: random_model.py OUT.gguf [--type Q5_K] [--shape 0.6b|1b|3b] [--head Q6_K] [--vocab LLAMA_CPP/models/ggml-vocab-llama-spm.gguf]

Speed depends on tensor sizes and quant types, not on the values, so this is enough to compare two builds or settings with
llama-bench and llama-batched-bench. The text it writes is noise: never use it for quality checks. --vocab copies a tokenizer
with 32000 tokens, which llama-server needs. Files are 0.3-2 GB; delete them afterwards.
"""
import argparse
import os
import struct

SHAPES = {  # hidden, feed-forward, layers, heads, kv heads
    "0.6b": (1024, 3072, 28, 16, 8), "1b": (2048, 8192, 16, 32, 8), "3b": (3072, 8192, 28, 24, 8)}
TYPES = {  # ggml type id, weights per block, bytes per block, offsets of the float16 scales, file type id
    "Q4_0": (2, 32, 18, (0,), 2), "Q8_0": (8, 32, 34, (0,), 7), "Q2_K": (10, 256, 84, (80, 82), 10), "Q3_K": (11, 256, 110, (108,), 12),
    "Q4_K": (12, 256, 144, (0, 2), 15), "Q5_K": (13, 256, 176, (0, 2), 17), "Q6_K": (14, 256, 210, (208,), 18)}
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
VOCAB = 32000


def string(x):
    return struct.pack("<Q", len(x)) + x.encode()


def tokenizer_entries(path):
    """The raw tokenizer.* metadata entries of another GGUF."""
    data = open(path, "rb").read()
    at = 24

    def u(fmt):
        nonlocal at
        v = struct.unpack_from("<" + fmt, data, at)[0]
        at += struct.calcsize(fmt)
        return v

    def skip(t):
        nonlocal at
        if t == 8:
            n = u("Q")
            at += n
        elif t == 9:
            et, n = u("I"), u("Q")
            for _ in range(n):
                skip(et)
        else:
            at += FIXED[t]

    out = []
    for _ in range(struct.unpack_from("<Q", data, 16)[0]):
        start = at
        n = u("Q")
        key = data[at:at + n]
        at += n
        skip(u("I"))
        if key.startswith(b"tokenizer."):
            out.append(data[start:at])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--type", default="Q5_K", choices=TYPES)
    ap.add_argument("--head", default="Q6_K", choices=TYPES)
    ap.add_argument("--shape", default="1b", choices=SHAPES)
    ap.add_argument("--vocab")
    a = ap.parse_args()
    hidden, ff, layers, heads, kv_heads = SHAPES[a.shape]
    head_dim = hidden // heads
    meta = [("general.architecture", 8, "llama"), ("general.name", 8, f"random-{a.shape}-{a.type}"), ("general.file_type", 4, TYPES[a.type][4]),
            ("llama.block_count", 4, layers), ("llama.context_length", 4, 16384), ("llama.embedding_length", 4, hidden),
            ("llama.feed_forward_length", 4, ff), ("llama.attention.head_count", 4, heads), ("llama.attention.head_count_kv", 4, kv_heads),
            ("llama.rope.dimension_count", 4, head_dim), ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5), ("llama.vocab_size", 4, VOCAB)]
    entries = [string(k) + struct.pack("<I", t) + (string(v) if t == 8 else struct.pack("<f" if t == 6 else "<I", v)) for k, t, v in meta]
    entries += tokenizer_entries(a.vocab) if a.vocab else [string("tokenizer.ggml.model") + struct.pack("<I", 8) + string("no_vocab")]

    tensors = [("token_embd.weight", (hidden, VOCAB), a.type), ("output_norm.weight", (hidden,), "F32"), ("output.weight", (hidden, VOCAB), a.head)]
    for i in range(layers):
        for name, dims, t in (("attn_norm", (hidden,), "F32"), ("ffn_norm", (hidden,), "F32"), ("attn_q", (hidden, hidden), a.type),
                              ("attn_k", (hidden, kv_heads * head_dim), a.type), ("attn_v", (hidden, kv_heads * head_dim), a.type),
                              ("attn_output", (hidden, hidden), a.type), ("ffn_gate", (hidden, ff), a.type), ("ffn_up", (hidden, ff), a.type),
                              ("ffn_down", (ff, hidden), a.type)):
            tensors.append((f"blk.{i}.{name}.weight", dims, t))

    def blocks(dims, t):
        return dims[0] * (dims[1] if len(dims) > 1 else 1) // TYPES[t][1]

    def padding(n):
        return b"\0" * (-n % 32)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(entries)) + b"".join(entries)
    offset = 0
    for name, dims, t in tensors:
        head += string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, 0 if t == "F32" else TYPES[t][0], offset)
        size = 4 * dims[0] if t == "F32" else blocks(dims, t) * TYPES[t][2]
        offset += size + len(padding(size))
    with open(a.out, "wb") as f:
        f.write(head + padding(len(head)))
        for name, dims, t in tensors:
            if t == "F32":
                x = struct.pack("<f", 1) * dims[0]
            else:
                n, step = blocks(dims, t), TYPES[t][2]
                x = bytearray(os.urandom(n * step))
                scale = struct.pack("<e", 2e-4)
                for o in TYPES[t][3]:
                    x[o::step], x[o + 1::step] = scale[:1] * n, scale[1:] * n
            f.write(x + padding(len(x)))
    print(f"{a.out}: {offset / 1e9:.2f} GB, {len(tensors)} tensors")


if __name__ == "__main__":
    main()
