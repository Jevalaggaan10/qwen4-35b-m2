#!/usr/bin/env python3
"""Quality gates against a running OpenAI-compatible server.

usage: gates.py URL coding|tools|needle|logits|logits-ref|all [--needle-words 8000] [--ref logits_ref.json] [--thinking-budget 1]

coding  5 small Python tasks; the reply is executed against asserts                     pass: 4/5 or better
tools   20 requests over 6 tool schemas; right tool and key arguments                    pass: 18/20 or better
needle  3 facts hidden at 10/50/90% of a long text                                       pass: 3/3
logits  next-token agreement with a reference run of the UNMODIFIED model (llama-server only)   pass: top-1 >= 90%, top-5 >= 80%
        make the reference first, with the unmodified config:  gates.py URL logits-ref --ref ref.json
"all" = coding + tools + needle. Agreement on logits is an early warning only: a damaged model can pass it and still
fail at code or tool calls. Generated code runs under sandbox-exec (no network, writes only in its temp folder).
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

from ab import filler

CODING = [
    ("is_palindrome(s)", "Return True if s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.",
     ["assert is_palindrome('A man, a plan, a canal: Panama')", "assert not is_palindrome('hello')", "assert is_palindrome('')"]),
    ("merge_intervals(xs)", "Given a list of [start, end] integer intervals, merge all overlapping or touching intervals and return them sorted by start.",
     ["assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]", "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]", "assert merge_intervals([]) == []"]),
    ("word_count(text)", "Return a dict mapping each lowercase word to its count. Words are runs of letters a-z (case-insensitive); everything else separates words.",
     ["assert word_count('Hi hi, HI there!') == {'hi': 3, 'there': 1}", "assert word_count('') == {}", "assert word_count('a1b') == {'a': 1, 'b': 1}"]),
    ("nth_prime(n)", "Return the n-th prime number, 1-indexed (nth_prime(1) == 2).",
     ["assert nth_prime(1) == 2", "assert nth_prime(6) == 13", "assert nth_prime(100) == 541"]),
    ("roman(n)", "Convert an integer from 1 to 3999 to a Roman numeral string.",
     ["assert roman(4) == 'IV'", "assert roman(1994) == 'MCMXCIV'", "assert roman(3999) == 'MMMCMXCIX'"]),
]


def fn(name, desc, required, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}}}


S, N = {"type": "string"}, {"type": "number"}
TOOLS = [
    fn("get_weather", "Current weather for a city.", ["city"], city=S, unit={"type": "string", "enum": ["celsius", "fahrenheit"]}),
    fn("send_email", "Send an email.", ["to", "subject", "body"], to=S, subject=S, body=S),
    fn("create_calendar_event", "Create a calendar event.", ["title", "date"], title=S, date={"type": "string", "description": "YYYY-MM-DD"}, time={"type": "string", "description": "HH:MM"}),
    fn("search_web", "Search the web.", ["query"], query=S),
    fn("convert_currency", "Convert an amount between currencies (ISO codes).", ["amount", "from", "to"], **{"amount": N, "from": S, "to": S}),
    fn("set_timer", "Start a countdown timer.", ["minutes"], minutes=N, label=S),
]
CASES = [
    ("What's the weather in Munich right now? Use celsius.", "get_weather", {"city": "munich"}),
    ("Is it raining in Tokyo?", "get_weather", {"city": "tokyo"}),
    ("How warm is it in Austin in fahrenheit?", "get_weather", {"city": "austin", "unit": "fahrenheit"}),
    ("What's the weather like in Cape Town?", "get_weather", {"city": "cape town"}),
    ("Email bob@example.com with subject 'Lunch' and say I'll be 10 minutes late.", "send_email", {"to": "bob@example.com", "subject": "lunch"}),
    ("Send a mail to anna@example.org titled 'Report' saying the report is ready.", "send_email", {"to": "anna@example.org", "subject": "report"}),
    ("Email team@example.com, subject 'Deploy', body: deploy is done.", "send_email", {"to": "team@example.com", "subject": "deploy"}),
    ("Put 'Dentist' in my calendar on 2027-01-15 at 09:30.", "create_calendar_event", {"title": "dentist", "date": "2027-01-15", "time": "09:30"}),
    ("Schedule a meeting called Sprint review on 2027-02-03.", "create_calendar_event", {"title": "sprint review", "date": "2027-02-03"}),
    ("Add 'Mom birthday' to the calendar for 2027-03-21 at 18:00.", "create_calendar_event", {"title": "mom", "date": "2027-03-21"}),
    ("Search the web for the latest llama.cpp release notes.", "search_web", {"query": "llama.cpp"}),
    ("Look up who won the 2026 Tour de France.", "search_web", {"query": "tour de france"}),
    ("Find recipes for vegan lasagna online.", "search_web", {"query": "lasagna"}),
    ("Search the web for reviews of the Fairphone.", "search_web", {"query": "fairphone"}),
    ("Convert 250 euros to US dollars.", "convert_currency", {"amount": "250", "from": "eur", "to": "usd"}),
    ("How many yen is 40 GBP?", "convert_currency", {"amount": "40", "from": "gbp", "to": "jpy"}),
    ("Change 1000 CHF into EUR.", "convert_currency", {"amount": "1000", "from": "chf", "to": "eur"}),
    ("Set a timer for 12 minutes for the pasta.", "set_timer", {"minutes": "12"}),
    ("Start a 5 minute timer.", "set_timer", {"minutes": "5"}),
    ("Timer: 45 minutes, label it 'laundry'.", "set_timer", {"minutes": "45", "label": "laundry"}),
]
NEEDLES = [
    ("The secret code for the blue door is 4417.", "What is the secret code for the blue door?", "4417"),
    ("Captain Ilsa Marrow keeps her spare key under the third floorboard.", "Where does Captain Ilsa Marrow keep her spare key?", "floorboard"),
    ("The password of the night watch is 'saffron lantern'.", "What is the password of the night watch?", "saffron lantern"),
]
LOGIT_PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List five practical tips for writing clear commit messages.",
    "What is the difference between a process and a thread? Answer briefly.",
    "Translate to German: The train leaves at seven, so we should hurry.",
    "Give a short SQL query that returns the ten most recent orders per customer.",
    "Describe how a hash map handles collisions.",
    "Summarize the plot of a heist story set on a space station, in one paragraph.",
]
LOGIT_N = 64


class Server:
    def __init__(self, url, budget):
        self.url, self.budget = url.rstrip("/").removesuffix("/v1"), budget

    def post(self, path, body, timeout=3600):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def chat(self, content, max_tokens, **kw):
        r = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "temperature": 0, "seed": 42,
                                               "max_tokens": int(max_tokens * self.budget), **kw})
        return r["choices"][0]["message"], r


def run_code(code, tests):
    with tempfile.TemporaryDirectory() as d:
        d = str(pathlib.Path(d).resolve())
        pathlib.Path(d, "t.py").write_text(code + "\n\n" + "\n".join(tests) + "\nprint('PASS-MARK')\n")
        rules = f'(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "{d}") (literal "/dev/null"))'
        cmd = ["/usr/bin/sandbox-exec", "-p", rules, sys.executable, "-I", "-B", f"{d}/t.py"]
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0 and "PASS-MARK" in r.stdout, (r.stderr.strip().splitlines() or [""])[-1][:160]


def coding(s, a):
    if not run_code("def f(): return 1", ["assert f() == 1"])[0] or run_code("def f(): return 1", ["assert f() == 2"])[0]:
        sys.exit("coding gate self-test failed: the code runner does not work on this machine")
    out = []
    for sig, spec, tests in CODING:
        msg, _ = s.chat(f"Write a Python function `{sig}`. {spec} Reply with one ```python code block containing only the function.", 700)
        text = msg.get("content") or ""
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
        ok, err = run_code("\n\n".join(blocks) or text, tests)
        out.append({"case": sig, "ok": ok, "error": err})
    return out, 4


def tools(s, a):
    out = []
    for prompt, name, want in CASES:
        got, ok = None, False
        msg, _ = s.chat(prompt, 300, tools=TOOLS, tool_choice="auto")
        calls = msg.get("tool_calls") or []
        if calls:
            got = calls[0]["function"]
            try:
                args = json.loads(got["arguments"]) if isinstance(got["arguments"], str) else got["arguments"]
                ok = got["name"] == name and all(v in str(args.get(k, "")).lower() for k, v in want.items())
            except (ValueError, AttributeError):
                pass
        out.append({"case": prompt[:50], "ok": ok, "got": None if ok else got or (msg.get("content") or "")[:120]})
    return out, 18


def needle(s, a):
    sents = re.split(r"(?<=\.) ", filler(a.needle_words))
    n = len(sents)
    for (fact, _, _), at in sorted(zip(NEEDLES, (0.1, 0.5, 0.9)), key=lambda x: -x[1]):
        sents.insert(int(n * at), fact)
    q = " ".join(f"{i}) {x[1]}" for i, x in enumerate(NEEDLES, 1))
    msg, r = s.chat(" ".join(sents) + "\n\nAnswer from the text above, one short line per question: " + q, 200)
    text = (msg.get("content") or "").lower()
    print(f"  needle prompt: {r.get('usage', {}).get('prompt_tokens')} tokens", file=sys.stderr)
    return [{"case": x[2], "ok": x[2] in text} for x in NEEDLES], 3


def greedy(s, ids, n):
    r = s.post("/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "n_probs": 5, "cache_prompt": True, "samplers": ["top_k"]})
    return [(p["id"], [t["id"] for t in p.get("top_logprobs", [])][:5]) for p in r.get("completion_probabilities", [])]


def logits_ref(s, a):
    ref = []
    for text in LOGIT_PROMPTS:
        prompt = s.post("/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
        ids = s.post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
        gen = greedy(s, ids, LOGIT_N)
        ref.append({"ids": ids, "tokens": [g[0] for g in gen], "top5": [g[1] for g in gen]})
    a.ref.write_text(json.dumps(ref))
    print(f"wrote {a.ref}: {sum(len(r['tokens']) for r in ref)} positions")


def logits(s, a):
    """Decode greedily along the reference; at a disagreement, force the reference token and go on from there."""
    n = top1 = 0
    top5 = 0.0
    for r in json.loads(a.ref.read_text()):
        pos, toks = 0, r["tokens"]
        while pos < len(toks):
            gen = greedy(s, r["ids"] + toks[:pos], len(toks) - pos)
            if not gen:
                break
            for tok, tops in gen:
                top5 += len(set(tops) & set(r["top5"][pos])) / max(1, len(r["top5"][pos]))
                n, pos = n + 1, pos + 1
                if tok != toks[pos - 1]:
                    break
                top1 += 1
    t1, t5 = top1 / max(1, n), top5 / max(1, n)
    return [{"case": f"top-1 {t1:.1%} of {n}", "ok": t1 >= 0.90}, {"case": f"top-5 overlap {t5:.1%}", "ok": t5 >= 0.80}], 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("gate", choices=("coding", "tools", "needle", "logits", "logits-ref", "all"))
    ap.add_argument("--needle-words", type=int, default=8000, help="about 1.4 tokens per word; fill most of the context you claim")
    ap.add_argument("--ref", type=pathlib.Path, default=pathlib.Path("logits_ref.json"))
    ap.add_argument("--thinking-budget", type=float, default=1, help="multiply token limits, e.g. 6 for a thinking model")
    a = ap.parse_args()
    s = Server(a.url, a.thinking_budget)
    if a.gate == "logits-ref":
        return logits_ref(s, a)
    failed = False
    for name in ("coding", "tools", "needle") if a.gate == "all" else (a.gate,):
        t0 = time.time()
        cases, need = {"coding": coding, "tools": tools, "needle": needle, "logits": logits}[name](s, a)
        ok = sum(c["ok"] for c in cases)
        failed |= ok < need
        print(json.dumps({"gate": name, "passed": ok, "total": len(cases), "ok": ok >= need, "seconds": round(time.time() - t0, 1),
                          "failures": [c for c in cases if not c["ok"]], **({"cases": [c["case"] for c in cases]} if name == "logits" else {})}), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
