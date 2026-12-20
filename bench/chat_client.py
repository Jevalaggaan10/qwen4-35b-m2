#!/usr/bin/env python3
"""Minimal llama-server client for E00x runs: streaming chat (TTFT + decode tok/s) and one tool call.

usage: chat_client.py PORT chat|tool [label]
Prints one JSON line with client-side timings plus the server's own `timings` block.
"""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1])
MODE = sys.argv[2]
LABEL = sys.argv[3] if len(sys.argv) > 3 else MODE
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

CHAT_PROMPT = (
    "Write a short explanation (about 150 words) of how a mixture-of-experts "
    "transformer routes each token to a few experts, and why that makes decoding "
    "cheaper than a dense model of the same total size."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]


def post(body, stream):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800)


def chat():
    body = {
        "messages": [{"role": "user", "content": CHAT_PROMPT}],
        "max_tokens": 256, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "presence_penalty": 1.5, "stream": True, "seed": 42,
        "stream_options": {"include_usage": True},
        "timings_per_token": False,
    }
    t0 = time.perf_counter()
    t_first = None
    n_chunks = 0
    text = []
    timings = None
    usage = None
    with post(body, True) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if "timings" in ev:
                timings = ev["timings"]
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    n_chunks += 1
                    text.append(piece)
    t_end = time.perf_counter()
    out = {
        "label": LABEL,
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "total_s": round(t_end - t0, 3),
        "stream_chunks": n_chunks,
        "client_decode_chunks_per_s": round((n_chunks - 1) / (t_end - t_first), 3) if t_first and n_chunks > 1 else None,
        "usage": usage,
        "server_timings": timings,
        "text_head": "".join(text)[:400],
    }
    print(json.dumps(out))


def tool():
    body = {
        "messages": [{"role": "user", "content": "What's the weather in Munich right now? Use celsius."}],
        "tools": TOOLS, "tool_choice": "auto",
        "max_tokens": 256, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42,
    }
    t0 = time.perf_counter()
    with post(body, False) as r:
        resp = json.loads(r.read())
    t1 = time.perf_counter()
    msg = resp["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    args = None
    if ok:
        try:
            args = json.loads(calls[0]["function"]["arguments"])
            ok = "munich" in str(args.get("city", "")).lower()
        except Exception:
            ok = False
    print(json.dumps({
        "label": LABEL, "total_s": round(t1 - t0, 3), "tool_call_ok": ok,
        "tool_calls": calls, "content": (msg.get("content") or "")[:300],
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "server_timings": resp.get("timings"),
    }))


def long():
    # ~16K-token prompt: fixed text prefix (results/ppl_fixed_text.txt) + one question; decode 128 tokens
    import pathlib
    n_chars = int(sys.argv[4]) if len(sys.argv) > 4 else 56000
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("results/ppl_fixed_text.txt").read_text()[:n_chars]
    global CHAT_PROMPT
    CHAT_PROMPT = text + "\n\nIn 100 words: what is this document about?"
    chat_body_max = 128
    body = {
        "messages": [{"role": "user", "content": CHAT_PROMPT}],
        "max_tokens": chat_body_max, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "presence_penalty": 1.5, "stream": True, "seed": 42,
        "stream_options": {"include_usage": True},
    }
    return body


def run_stream(body):
    t0 = time.perf_counter()
    t_first = None
    n_chunks = 0
    text = []
    timings = None
    usage = None
    with post(body, True) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if "timings" in ev:
                timings = ev["timings"]
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    n_chunks += 1
                    text.append(piece)
    t_end = time.perf_counter()
    print(json.dumps({
        "label": LABEL,
        "ttft_s": round(t_first - t0, 3) if t_first else None,
        "total_s": round(t_end - t0, 3),
        "stream_chunks": n_chunks,
        "usage": usage,
        "server_timings": timings,
        "text_head": "".join(text)[:300],
    }))


def edit():
    # copy-heavy edit turn (E015): paste a source file, ask for a one-line change and the whole file back
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("bench/xtrace_parse.py").read_text()[:4000]
    prompt = ("Here is a Python file:\n\n```python\n" + src + "\n```\n\n"
              "Rename the function `text` to `node_text` everywhere it is defined or called. "
              "Reply with the complete updated file in one ```python code block and nothing else.")
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 700, "temperature": 0.2, "top_p": 0.8, "top_k": 20, "seed": 42, "stream": True,
        "stream_options": {"include_usage": True},
    }


def long64():
    # ~62K-token prompt from the calibration docs + one question; decode 128 tokens (needs -c 65536)
    import pathlib
    body = long()
    text = pathlib.Path(__file__).resolve().parents[1].joinpath("results/e007_calib_text.txt").read_text()[:220000]
    body["messages"][0]["content"] = text + "\n\nIn 100 words: what is this document about?"
    return body


{"chat": chat, "tool": tool, "long64": lambda: run_stream(long64()), "long": lambda: run_stream(long()), "edit": lambda: run_stream(edit())}[MODE]()
