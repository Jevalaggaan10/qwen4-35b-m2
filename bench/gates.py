#!/usr/bin/env python3
"""E008 verification gates against a running llama-server (OpenAI API on 127.0.0.1:PORT).

usage: gates.py PORT coding|tools|needle|logits|logits-ref|all [--needle-chars N]
Prints one JSON line per gate: {"gate": ..., "passed": n, "total": n, "ok": bool, "details": [...], "seconds": s}

- coding: 5 small Python tasks. The model's function is extracted from the reply and run against asserts in a
  separate `python3 -I` process inside a fresh temp dir with a 10 s timeout. Gate passes at >= 4/5.
- tools: 20 single-turn assistant requests over 6 tool schemas. A case passes when the first tool call has the
  expected name and the expected key arguments (case-insensitive substring). Gate passes at >= 18/20.
- needle: 3 facts placed at 10% / 50% / 90% of a long filler context built from local text
  (results/e007_calib_text.txt, repeated). All 3 must be recalled. Default ~230K chars (~60K tokens).
- logits (E026): top-1 agreement / top-5 overlap of greedy next-token predictions vs bench/e026_logits_ref.json
  (made once with `logits-ref` on the unmodified `quality` model). Early cheap check; thresholds LOGITS_MIN_TOP1/TOP5.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
PORT = int(sys.argv[1])
WHAT = sys.argv[2]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42}


MAXTOK_MULT = float(os.environ.get("MAXTOK_MULT", "1"))  # thinking presets need room for reasoning tokens


def chat(messages, tools=None, max_tokens=512, timeout=3600):
    body = {"messages": messages, "max_tokens": int(max_tokens * MAXTOK_MULT), **SAMPLING}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- coding
CODING = [
    ("is_palindrome(s)", "Return True if the string s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.",
     ["assert is_palindrome('A man, a plan, a canal: Panama')", "assert not is_palindrome('hello')", "assert is_palindrome('')"]),
    ("fizzbuzz(n)", "Return a list of strings for 1..n: 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for both, else the number as a string.",
     ["assert fizzbuzz(5) == ['1','2','Fizz','4','Buzz']", "assert fizzbuzz(15)[-1] == 'FizzBuzz'", "assert fizzbuzz(0) == []"]),
    ("merge_intervals(xs)", "Given a list of [start, end] integer intervals, merge all overlapping intervals and return them sorted by start.",
     ["assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]", "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]", "assert merge_intervals([]) == []"]),
    ("word_count(text)", "Return a dict mapping each lowercase word to its count. Words are runs of letters a-z (case-insensitive); ignore everything else.",
     ["assert word_count('Hi hi, HI there!') == {'hi': 3, 'there': 1}", "assert word_count('') == {}", "assert word_count('a1b') == {'a': 1, 'b': 1}"]),
    ("nth_prime(n)", "Return the n-th prime number, 1-indexed (nth_prime(1) == 2).",
     ["assert nth_prime(1) == 2", "assert nth_prime(6) == 13", "assert nth_prime(100) == 541"]),
]


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return "\n\n".join(blocks) if blocks else text


def gate_coding():
    details, passed = [], 0
    for sig, spec, tests in CODING:
        prompt = f"Write a Python function `{sig}`. {spec} Reply with only one ```python code block containing the function, no explanations, no tests."
        resp = chat([{"role": "user", "content": prompt}], max_tokens=600)
        code = extract_code(resp["choices"][0]["message"].get("content") or "")
        ok, err = False, ""
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d, "t.py")
            f.write_text(code + "\n\n" + "\n".join(tests) + "\nprint('OK')\n")
            try:
                r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True, timeout=10)
                ok = r.returncode == 0 and "OK" in r.stdout
                err = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
            except subprocess.TimeoutExpired:
                err = "timeout"
        passed += ok
        details.append({"task": sig, "ok": ok, "err": err[:160]})
    return passed, len(CODING), passed >= 4, details


# ---------------------------------------------------------------- tools
def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    fn("get_weather", "Current weather for a city.", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    fn("send_email", "Send an email.", {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, ["to", "subject", "body"]),
    fn("create_calendar_event", "Create a calendar event.", {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}, "time": {"type": "string", "description": "HH:MM"}}, ["title", "date"]),
    fn("search_web", "Search the web.", {"query": {"type": "string"}}, ["query"]),
    fn("convert_currency", "Convert an amount between currencies.", {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["amount", "from", "to"]),
    fn("set_timer", "Start a countdown timer.", {"minutes": {"type": "number"}, "label": {"type": "string"}}, ["minutes"]),
]

TOOL_CASES = [
    ("What's the weather in Munich right now? Use celsius.", "get_weather", {"city": "munich"}),
    ("Is it raining in Tokyo?", "get_weather", {"city": "tokyo"}),
    ("How warm is it in Austin in fahrenheit?", "get_weather", {"city": "austin", "unit": "fahrenheit"}),
    ("Email bob@example.com with subject 'Lunch' and say I'll be 10 minutes late.", "send_email", {"to": "bob@example.com", "subject": "lunch"}),
    ("Send a mail to anna@example.org titled 'Report' saying the report is attached.", "send_email", {"to": "anna@example.org", "subject": "report"}),
    ("Put 'Dentist' in my calendar on 2027-01-15 at 09:30.", "create_calendar_event", {"title": "dentist", "date": "2027-01-15"}),
    ("Schedule a meeting called Sprint review on 2027-02-03.", "create_calendar_event", {"title": "sprint review", "date": "2027-02-03"}),
    ("Add 'Mom birthday' to the calendar for 2027-03-21 at 18:00.", "create_calendar_event", {"title": "mom", "date": "2027-03-21"}),
    ("Search the web for the latest llama.cpp release notes.", "search_web", {"query": "llama.cpp"}),
    ("Look up who won the 2026 Tour de France.", "search_web", {"query": "tour de france"}),
    ("Find recipes for vegan lasagna online.", "search_web", {"query": "lasagna"}),
    ("Convert 250 euros to US dollars.", "convert_currency", {"amount": "250", "from": "eur", "to": "usd"}),
    ("How many yen is 40 GBP?", "convert_currency", {"amount": "40", "from": "gbp", "to": "jpy"}),
    ("Change 1000 CHF into EUR.", "convert_currency", {"amount": "1000", "from": "chf", "to": "eur"}),
    ("Set a timer for 12 minutes for the pasta.", "set_timer", {"minutes": "12"}),
    ("Start a 5 minute timer.", "set_timer", {"minutes": "5"}),
    ("Timer: 45 minutes, label it 'laundry'.", "set_timer", {"minutes": "45", "label": "laundry"}),
    ("What's the weather like in Cape Town?", "get_weather", {"city": "cape town"}),
    ("Search for 'Apple M2 GPU memory bandwidth'.", "search_web", {"query": "m2"}),
    ("Email team@example.com, subject 'Deploy', body: deploy is done.", "send_email", {"to": "team@example.com", "subject": "deploy"}),
]


def gate_tools():
    details, passed = [], 0
    for prompt, name, want in TOOL_CASES:
        ok, got = False, None
        try:
            resp = chat([{"role": "user", "content": prompt}], tools=TOOLS, max_tokens=256)
            calls = resp["choices"][0]["message"].get("tool_calls") or []
            if calls:
                got = calls[0]["function"]
                args = json.loads(got["arguments"]) if isinstance(got["arguments"], str) else got["arguments"]
                ok = got["name"] == name and all(str(v).lower() in str(args.get(k, "")).lower() for k, v in want.items())
        except Exception as e:  # noqa: BLE001
            got = {"error": str(e)[:120]}
        passed += ok
        details.append({"prompt": prompt[:50], "ok": ok, "got": got})
    return passed, len(TOOL_CASES), passed >= 18, details


# ---------------------------------------------------------------- needle
NEEDLES = [
    ("The secret code for the blue door is 4417.", "What is the secret code for the blue door?", "4417"),
    ("Captain Ilsa Marrow keeps her spare compass under the third floorboard.", "Where does Captain Ilsa Marrow keep her spare compass?", "floorboard"),
    ("The password of the night watch is 'saffron lantern'.", "What is the password of the night watch?", "saffron lantern"),
]


def gate_needle(n_chars):
    base = (ROOT / "results/e007_calib_text.txt").read_text(errors="replace")
    filler = (base * (n_chars // len(base) + 1))[:n_chars]
    pos = [int(n_chars * f) for f in (0.10, 0.50, 0.90)]
    text = filler
    for (fact, _, _), p in sorted(zip(NEEDLES, pos), key=lambda x: -x[1]):
        cut = text.rfind("\n", 0, p) + 1 or p
        text = text[:cut] + fact + "\n" + text[cut:]
    q = " ".join(f"{i+1}) {n[1]}" for i, n in enumerate(NEEDLES))
    prompt = text + "\n\nAnswer from the document above, one short line per question: " + q
    resp = chat([{"role": "user", "content": prompt}], max_tokens=200)
    ans = (resp["choices"][0]["message"].get("content") or "").lower()
    details = [{"needle": n[2], "found": n[2] in ans} for n in NEEDLES]
    passed = sum(d["found"] for d in details)
    tim = resp.get("timings", {})
    details.append({"answer": ans[:300], "prompt_n": tim.get("prompt_n"), "prompt_per_second": tim.get("prompt_per_second"),
                    "predicted_per_second": tim.get("predicted_per_second")})
    return passed, len(NEEDLES), passed == len(NEEDLES), details


# ---------------------------------------------------------------- logits (E026)
# Top-1 / top-5 agreement of greedy next-token predictions vs a reference made once with the unmodified model
# (`launch/qwen4.sh quality`, `gates.py PORT logits-ref`). Same context at every position: the candidate decodes
# greedily along the reference text; at the first disagreement the reference token is forced and decoding resumes
# from there (prompt cache makes the re-sync cheap). Early, cheap check only: it never replaces coding/tools.
LOGIT_PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List five practical tips for writing clear commit messages.",
    "Summarize the plot of a heist story set on a space station, in one paragraph.",
    "What is the difference between a process and a thread? Answer briefly.",
    "Translate to German: The train leaves at seven, so we should hurry.",
    "Give a short SQL query that returns the ten most recent orders per customer.",
    "Describe how a hash map handles collisions.",
]
LOGIT_N = 64
LOGIT_REF = ROOT / "bench/e026_logits_ref.json"
BASE = f"http://127.0.0.1:{PORT}"


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prompt_ids(text):
    tpl = post("/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
    return post("/tokenize", {"content": tpl, "add_special": False, "parse_special": True})["tokens"]


def greedy(ids, n):
    r = post("/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "n_probs": 5,
                             "cache_prompt": True, "samplers": ["top_k"], "seed": 42})
    out = []
    for p in r.get("completion_probabilities", []):
        tops = [t["id"] for t in p.get("top_logprobs", p.get("probs", []))][:5]
        out.append((p["id"], tops))
    return out


def gate_logits_ref():
    ref = []
    for text in LOGIT_PROMPTS:
        ids = prompt_ids(text)
        gen = greedy(ids, LOGIT_N)
        ref.append({"prompt": text, "ids": ids, "tokens": [g[0] for g in gen], "top5": [g[1] for g in gen]})
    LOGIT_REF.write_text(json.dumps(ref))
    n = sum(len(r["tokens"]) for r in ref)
    return n, n, True, [{"written": str(LOGIT_REF.relative_to(ROOT)), "positions": n}]


def gate_logits(min_top1=float(os.environ.get("LOGITS_MIN_TOP1", "0.90")), min_top5=float(os.environ.get("LOGITS_MIN_TOP5", "0.80"))):
    ref = json.loads(LOGIT_REF.read_text())
    n_pos = n_top1 = 0
    ov5 = 0.0
    details = []
    for r in ref:
        toks, top5 = r["tokens"], r["top5"]
        pos, agree, reqs = 0, 0, 0
        while pos < len(toks):
            gen = greedy(r["ids"] + toks[:pos], len(toks) - pos)
            reqs += 1
            if not gen:
                break
            for j, (tok, tops) in enumerate(gen):
                i = pos + j
                ov5 += len(set(tops) & set(top5[i])) / max(1, len(top5[i]))
                n_pos += 1
                if tok == toks[i]:
                    agree += 1
                    continue
                pos = i + 1  # force the reference token, resume after it
                break
            else:
                pos += len(gen)
        n_top1 += agree
        details.append({"prompt": r["prompt"][:40], "top1": f"{agree}/{len(toks)}", "requests": reqs})
    top1 = n_top1 / max(1, n_pos)
    top5 = ov5 / max(1, n_pos)
    details.insert(0, {"top1_agreement": round(top1, 4), "top5_overlap": round(top5, 4), "positions": n_pos,
                       "min_top1": min_top1, "min_top5": min_top5})
    return n_top1, n_pos, top1 >= min_top1 and top5 >= min_top5, details


def run(name, f, *a):
    t0 = time.time()
    p, n, ok, det = f(*a)
    print(json.dumps({"gate": name, "passed": p, "total": n, "ok": ok, "seconds": round(time.time() - t0, 1), "details": det}), flush=True)
    return ok


if __name__ == "__main__":
    nc = 230000
    if "--needle-chars" in sys.argv:
        nc = int(sys.argv[sys.argv.index("--needle-chars") + 1])
    gates = {"coding": (gate_coding,), "tools": (gate_tools,), "needle": (gate_needle, nc),
             "logits": (gate_logits,), "logits-ref": (gate_logits_ref,)}
    sel = ["coding", "tools", "needle"] if WHAT == "all" else [WHAT]
    results = [run(g, *gates[g]) for g in sel]
    sys.exit(0 if all(results) else 1)
