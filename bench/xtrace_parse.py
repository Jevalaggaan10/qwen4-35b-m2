#!/usr/bin/env python3
"""Parse xctrace XML exports (id/ref-compressed rows) into lists of dicts.
usage: xtrace_parse.py gpu FILE   -> GPU interval summary
       xtrace_parse.py cpu FILE   -> CPU time-profile summary (top leaf + top frames)
"""
import sys
import collections
import xml.etree.ElementTree as ET


def rows(path):
    ids = {}
    tree = ET.parse(path)
    root = tree.getroot()
    node = root.find("node")
    cols = [c.find("mnemonic").text for c in node.find("schema").findall("col")]

    def val(el):
        if "ref" in el.attrib:
            return ids[el.attrib["ref"]]
        if "id" in el.attrib:
            ids[el.attrib["id"]] = el
        return el

    for row in node.findall("row"):
        for el in row.iter():
            if "id" in el.attrib:
                ids[el.attrib["id"]] = el
        d = {}
        for c, el in zip(cols, row):
            d[c] = val(el)
        yield d


def text(el):
    if el is None:
        return ""
    return el.attrib.get("fmt", el.text or "")


def num(el):
    try:
        return int(el.text)
    except Exception:
        return 0


def gpu(path):
    by_label = collections.Counter()
    n_label = collections.Counter()
    by_chan = collections.Counter()
    ivs = []
    for d in rows(path):
        st, du = num(d.get("start")), num(d.get("duration"))
        ch, lab, dep = text(d.get("channel-name")), text(d.get("event-label")), text(d.get("event-depth"))
        by_chan[(ch, dep)] += du
        by_label[(ch, dep, lab[:60])] += du
        n_label[(ch, dep, lab[:60])] += 1
        ivs.append((st, du, ch, dep, lab))
    print("== GPU time by channel/depth (ms)")
    for k, v in by_chan.most_common(12):
        print(f"{v/1e6:10.1f}  {k}")
    print("== top labels (ms, count)")
    for k, v in by_label.most_common(25):
        print(f"{v/1e6:10.1f} {n_label[k]:7d}  {k}")
    return ivs


def cpu(path):
    leaf = collections.Counter()
    frames = collections.Counter()
    threads = collections.Counter()
    n = 0
    for d in rows(path):
        bt = d.get("stack")
        th = text(d.get("thread"))
        w = num(d.get("weight")) or 1
        n += w
        threads[th.split(" ")[0] if th else "?"] += w
        if bt is None:
            continue
        fr = [text(f) or f.attrib.get("name", "") for f in bt.findall("frame")]
        names = [f.attrib.get("name", "?") for f in bt.iter("frame")]
        if names:
            leaf[names[0]] += w
        for nm in set(names):
            frames[nm] += w
    tot = sum(leaf.values()) or 1
    print(f"== CPU samples weight total {n}")
    print("== threads"); [print(f"{v/tot*100:6.1f}%  {k}") for k, v in threads.most_common(10)]
    print("== top leaf functions"); [print(f"{v/tot*100:6.1f}%  {k[:110]}") for k, v in leaf.most_common(30)]
    print("== top inclusive frames"); [print(f"{v/tot*100:6.1f}%  {k[:110]}") for k, v in frames.most_common(40)]


if __name__ == "__main__" and sys.argv[1] in ("gpu", "cpu"):
    {"gpu": gpu, "cpu": cpu}[sys.argv[1]](sys.argv[2])


def gpu_timeline(path, proc="llama-cli"):
    """GPU busy fraction per 1 s bucket for one process, plus per-encoder stats in the last decode window."""
    ivs = [(num(d.get("start")), num(d.get("duration")), text(d.get("event-label")))
           for d in rows(path) if proc in text(d.get("event-label")) and text(d.get("event-depth")) == "0"]
    ivs.sort()
    t0 = ivs[0][0]
    buckets = collections.defaultdict(lambda: [0, 0, 0])  # busy ns compute, busy ns blit, n compute encoders
    for st, du, lab in ivs:
        b = (st - t0) // 1_000_000_000
        k = 1 if "Blit" in lab else 0
        buckets[b][k] += du
        if k == 0:
            buckets[b][2] += 1
    print("sec  compute%  blit%  n_compute_enc")
    for b in sorted(buckets):
        c, bl, n = buckets[b]
        print(f"{b:3d}  {c/1e7:7.1f}  {bl/1e7:5.1f}  {n:6d}")
    return ivs


if len(sys.argv) > 1 and sys.argv[1] == "timeline":
    gpu_timeline(sys.argv[2])
