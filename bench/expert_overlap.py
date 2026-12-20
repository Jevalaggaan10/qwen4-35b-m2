#!/usr/bin/env python3
"""usage: expert_overlap.py TRACE [max_layer] — how many experts the tokens of a small ubatch share (E024).

Reads a LLAMA_MOE_CACHE_TRACE file (selected experts per CPU-side layer and ubatch) and prints, per ubatch size
2-8, distinct experts / selected experts: 1.00 = nothing shared, 1/n_tokens = every token picks the same experts.
Also prints the overlap of two consecutive tokens over all small ubatches.
"""
import struct, sys
from collections import defaultdict

d = open(sys.argv[1], "rb").read()
maxl = int(sys.argv[2]) if len(sys.argv) > 2 else 39
assert d[:4] == b"MCT1"
n_layers, n_used, n_groups = struct.unpack_from("<3I", d, 4)
o = 16
for _ in range(n_groups):
    _, _, nl = struct.unpack_from("<3I", d, o); o += 12 + 4 * nl
    o += 8 * 5
    nt, = struct.unpack_from("<I", d, o); o += 4 + 8 * nt
uniq, sel, cnt = defaultdict(int), defaultdict(int), defaultdict(int)
adj = [0, 0]
while o + 12 <= len(d):
    il, nu, n = struct.unpack_from("<3i", d, o); o += 12
    if o + 4 * n > len(d):
        break
    ids = struct.unpack_from(f"<{n}i", d, o); o += 4 * n
    nt = n // nu
    if il > maxl or nt > 8:
        continue
    toks = [set(ids[i * nu:(i + 1) * nu]) for i in range(nt)]
    uniq[nt] += len(set(ids)); sel[nt] += n; cnt[nt] += 1
    for a, b in zip(toks, toks[1:]):
        adj[0] += len(a & b); adj[1] += nu
print(f"layers {n_layers}, experts per token {n_used}")
for nt in sorted(cnt):
    print(f"ntok={nt}: {cnt[nt]} layer calls, distinct/selected = {uniq[nt]/sel[nt]:.3f} (floor {1/nt:.3f})")
if adj[1]:
    print(f"consecutive tokens share {adj[0]/adj[1]:.3f} of their experts")
