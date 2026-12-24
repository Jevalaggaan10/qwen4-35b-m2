#!/usr/bin/env python3
"""A/B two server configurations on this Mac, in both orders, and say whether the difference is real.

usage: ab.py CONFIG.json [--workloads chat,tool,edit,long] [--min-gain 3] [--ledger experiments.jsonl]

Runs A B B A. Each run starts the server, sends the workloads, records speed and memory, and stops it again.
A second run gets a warmer file cache, so a single A-then-B comparison can invent a ~5% win; this order cancels it.

CONFIG.json:
{
  "name": "mtp3",
  "port": 8091,
  "common": ["-m", "/path/model.gguf", "-ngl", "999", "-fa", "on", "-c", "16384"],
  "A": {"label": "base", "server": "/path/llama-server", "args": [], "env": {}},
  "B": {"label": "mtp",  "server": "/path/llama-server", "args": ["--spec-type", "draft-mtp"], "env": {}}
}
Other engines work too if they speak the OpenAI chat API: give "server" as a list, e.g. ["python3", "-m", "mlx_lm.server"],
and leave "common" out. "{port}" in args is replaced; llama-server gets --host/--port automatically.
"""
import argparse
import json
import os
import pathlib
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

from mac_probe import memory_state, not_ready, power_state

CHAT = "Write a short explanation (about 150 words) of how a bicycle stays upright, for a curious teenager."
CODE = '''import re
from collections import Counter

STOP = {"the", "a", "an", "and", "or", "of", "to", "in"}


def words(text):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP]


def top(text, n=10):
    return Counter(words(text)).most_common(n)


def overlap(a, b):
    x, y = set(words(a)), set(words(b))
    return len(x & y) / max(1, len(x | y))


def report(texts):
    lines = []
    for name, text in texts.items():
        best = ", ".join(f"{w} ({c})" for w, c in top(text, 5))
        lines.append(f"{name}: {len(words(text))} words, top: {best}")
    return "\\n".join(lines)
'''
TOOL = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}]


def filler(n_words):
    """Varied but reproducible prose, so runs are comparable and draft-by-copying gets no free wins."""
    r = random.Random(7)
    subj = "The harbor master|A visiting engineer|The night clerk|Our neighbour|The youngest pilot|An old surveyor|The librarian|A tired courier".split("|")
    verb = "recorded|questioned|repaired|misplaced|described|measured|borrowed|painted|ignored|photographed".split("|")
    obj = "the copper valve|a list of tides|three broken lanterns|the northern bridge|an unsigned letter|the spare compass|a crate of oranges|the old timetable".split("|")
    tail = "before the storm arrived|without telling anyone|for the second time that week|near the railway station|while the kettle boiled|at the request of the council".split("|")
    out, n = [], 0
    while n < n_words:
        s = f"{r.choice(subj)} {r.choice(verb)} {r.choice(obj)} {r.choice(tail)}, and note {r.randrange(10**5)} says {r.choice(obj)} cost {r.randrange(5, 900)} crowns."
        out.append(s)
        n += len(s.split())
    return " ".join(out)


def workload(name, long_text):
    base = {"temperature": 0, "seed": 42, "stream": True, "stream_options": {"include_usage": True}}
    if name == "chat":
        return {**base, "max_tokens": 256, "messages": [{"role": "user", "content": CHAT}]}
    if name == "tool":
        return {**base, "max_tokens": 200, "tools": TOOL, "messages": [{"role": "user", "content": "What's the weather in Munich, Oslo and Lisbon right now? Use celsius."}]}
    if name == "edit":
        return {**base, "max_tokens": 500, "messages": [{"role": "user", "content": f"```python\n{CODE}```\n\nRename `words` to `tokenize` everywhere. Reply with the complete file in one code block and nothing else."}]}
    if name == "long":
        return {**base, "max_tokens": 128, "messages": [{"role": "user", "content": long_text + "\n\nIn 100 words: what is this text about?"}]}
    sys.exit(f"unknown workload {name}")


def request(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0, first, timings, usage = time.perf_counter(), None, {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            timings, usage = ev.get("timings") or timings, ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                    first = time.perf_counter()
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("the server returned no tokens")
    n = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    res = {"ttft_s": round(first - t0, 2), "tokens": n,
           "decode": timings.get("predicted_per_second") or (n - 1) / max(1e-6, end - first),
           "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens")}
    res["prefill"] = timings.get("prompt_per_second") or (res["prompt_tokens"] or 0) / max(1e-6, first - t0)
    if timings.get("draft_n"):
        res["draft_accept"] = round(timings.get("draft_n_accepted", 0) / timings["draft_n"], 3)
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}


def run_arm(cfg, arm, tag, names, long_text, log_dir, load_timeout, req_timeout):
    port = cfg.get("port", 8091)
    server = arm["server"] if isinstance(arm["server"], list) else [arm["server"]]
    cmd = server + cfg.get("common", []) + arm.get("args", [])
    cmd = [str(c).replace("{port}", str(port)) for c in cmd]
    if "llama-server" in server[0]:
        cmd += ["--host", "127.0.0.1", "--port", str(port)]
    base = f"http://127.0.0.1:{port}"
    log = log_dir / f"{tag}.log"
    rec = {"tag": tag, "label": arm.get("label"), "before": memory_state(), "results": {}}
    t0 = time.time()
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, **{k: str(v) for k, v in arm.get("env", {}).items()}})
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}, see {log}")
                if time.time() - t0 > load_timeout:
                    raise RuntimeError(f"server not ready after {load_timeout} s, see {log}")
                try:
                    probe = "/health" if "llama-server" in server[0] else "/v1/models"
                    if urllib.request.urlopen(base + probe, timeout=2).status == 200:
                        break
                except (urllib.error.URLError, OSError):
                    time.sleep(1)
            rec["load_s"] = round(time.time() - t0, 1)
            for n in names:
                rec["results"][n] = request(base + "/v1/chat/completions", workload(n, long_text), req_timeout)
                print(f"  {tag} {n}: {rec['results'][n]}", flush=True)
            rec["after"] = memory_state()
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return rec


def judge(a, b, min_gain):
    """a, b: two values each, from the order A1 B1 B2 A2. Real = both pairs agree and the mean clears the bar and the spread."""
    pairs = [100 * (b[i] / a[i] - 1) for i in range(2)]
    mean = 100 * (statistics.mean(b) / statistics.mean(a) - 1)
    spread = max(100 * abs(x[0] - x[1]) / statistics.mean(x) for x in (a, b))
    if pairs[0] * pairs[1] > 0 and abs(mean) >= min_gain:
        verdict = ("B faster" if mean > 0 else "B slower") if abs(mean) > spread / 2 else "unclear: runs differ too much"
    else:
        verdict = "no real difference"
    return {"A": a, "B": b, "gain_pct": round(mean, 1), "pairs_pct": [round(p, 1) for p in pairs], "spread_pct": round(spread, 1), "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=pathlib.Path)
    ap.add_argument("--workloads", default="chat,tool,edit,long")
    ap.add_argument("--min-gain", type=float, default=3)
    ap.add_argument("--long-words", type=int, default=4000, help="size of the long prompt; must fit the context")
    ap.add_argument("--long-file", type=pathlib.Path, help="use this text for the long prompt instead of generated prose")
    ap.add_argument("--ledger", type=pathlib.Path, default=pathlib.Path("experiments.jsonl"))
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("--request-timeout", type=int, default=1800)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that being killed still stops the server
    if problem := not_ready():
        sys.exit(problem)
    cfg = json.loads(a.config.read_text())
    names = a.workloads.split(",")
    long_text = a.long_file.read_text(errors="replace") if a.long_file else filler(a.long_words)
    log_dir = a.ledger.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlopen(f"http://127.0.0.1:{cfg.get('port', 8091)}/", timeout=2)
        sys.exit("something already answers on that port: pick another one")
    except urllib.error.HTTPError:
        sys.exit("something already answers on that port: pick another one")
    except (urllib.error.URLError, OSError):
        pass

    stamp = time.strftime("%Y%m%d-%H%M%S")
    runs = []
    for arm, i in (("A", 1), ("B", 1), ("B", 2), ("A", 2)):
        tag = f"{cfg.get('name', 'ab')}-{stamp}-{arm}{i}"
        print(f"{tag} ({cfg[arm].get('label', arm)})", flush=True)
        runs.append(run_arm(cfg, cfg[arm], tag, names, long_text, log_dir, a.load_timeout, a.request_timeout))
    a1, b1, b2, a2 = runs

    table = {}
    for n in names:
        for metric in ("decode", "prefill"):
            if metric == "prefill" and n != "long":
                continue  # short prompts are too few tokens to time
            table[f"{n} {metric}"] = judge([a1["results"][n][metric], a2["results"][n][metric]],
                                           [b1["results"][n][metric], b2["results"][n][metric]], a.min_gain)
    warn = []
    swaps = [r["after"]["swapouts"] - r["before"]["swapouts"] for r in runs if r["after"].get("swapouts") and r["before"].get("swapouts")]
    if any(s * 16384 >> 20 > 512 for s in swaps):
        warn.append(f"heavy swapping during runs (MiB written per run: {[s * 16384 >> 20 for s in swaps]}): treat results as provisional")
    if power_state()["on_ac"] is False:
        warn.append("ran on battery")
    rec = {"time": stamp, "name": cfg.get("name"), "config": cfg, "table": table, "warnings": warn, "runs": runs}
    with open(a.ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"\nA = {cfg['A'].get('label', 'A')}, B = {cfg['B'].get('label', 'B')}   (tok/s, runs 1 / 2)")
    for k, v in table.items():
        print(f"{k:14} A {v['A'][0]:7.1f} /{v['A'][1]:7.1f}   B {v['B'][0]:7.1f} /{v['B'][1]:7.1f}   {v['gain_pct']:+6.1f}%   {v['verdict']}")
    for w in warn:
        print("warning:", w)


if __name__ == "__main__":
    main()
