#!/usr/bin/env python3
"""Check what an OpenAI-compatible endpoint actually supports.

    python3 conform.py --base-url http://127.0.0.1:8080/v1 --model lfm2.5-2.6b

Prints a pass/fail line per check and writes a JSON receipt. A capability the
engine advertises but cannot demonstrate counts as a fail, which is the point:
the chat template saying "tools" is not the same as a working tool call.
"""

import argparse
import http.client
import json
import os
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from disk",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]


def post(base, payload, timeout, stream=False):
    parts = urlsplit(base)
    path = (parts.path.rstrip("/") if parts.path else "") + "/chat/completions"
    conn = (http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=timeout)
            if parts.scheme == "https"
            else http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout))
    conn.request("POST", path, body=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if stream:
        return conn, resp
    body = resp.read()
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {body.decode('utf-8', 'replace')[:300]}")
    return json.loads(body)


def basic(base, model, timeout):
    return post(base, {"model": model, "messages": [{"role": "user", "content": "Say OK."}],
                       "max_tokens": 32, "temperature": 0}, timeout)


def check_stream(base, model, timeout):
    conn, resp = post(base, {"model": model, "stream": True,
                             "stream_options": {"include_usage": True},
                             "messages": [{"role": "user", "content": "Count to five."}],
                             "max_tokens": 48, "temperature": 0}, timeout, stream=True)
    if resp.status != 200:
        detail = resp.read().decode("utf-8", "replace")[:200]
        resp.close()
        conn.close()
        return False, f"HTTP {resp.status}: {detail}"
    chunks = 0
    usage = None
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("choices"):
            chunks += 1
    resp.close()
    conn.close()
    if chunks == 0:
        return False, "no chunks"
    if not usage:
        return False, f"{chunks} chunks but no usage block"
    return True, f"{chunks} chunks, usage present"


def check_tools(base, model, timeout):
    d = basic_tools(base, model, "What is the weather in Warsaw?", timeout)
    calls = d["choices"][0]["message"].get("tool_calls") or []
    if not calls:
        return False, "no tool call"
    fn = calls[0]["function"]
    ok = fn["name"] == "get_weather" and "Warsaw" in fn.get("arguments", "")
    return ok, f"{fn['name']} {fn.get('arguments', '')[:60]}"


def basic_tools(base, model, prompt, timeout):
    return post(base, {"model": model, "messages": [{"role": "user", "content": prompt}],
                       "tools": TOOLS, "tool_choice": "auto", "max_tokens": 256, "temperature": 0}, timeout)


def check_no_tool(base, model, timeout):
    d = basic_tools(base, model, "Name the capital of France. Do not use any tool.", timeout)
    calls = d["choices"][0]["message"].get("tool_calls") or []
    return (not calls), ("declined" if not calls else f"called {calls[0]['function']['name']}")


def check_parallel(base, model, timeout):
    d = basic_tools(base, model, "Get the weather in Warsaw and read /etc/hosts. Use both tools.", timeout)
    calls = d["choices"][0]["message"].get("tool_calls") or []
    return len(calls) >= 2, f"{len(calls)} calls"


def check_json_mode(base, model, timeout):
    d = post(base, {"model": model, "messages": [{"role": "user", "content": 'Reply with JSON: {"ok": true}'}],
                    "response_format": {"type": "json_object"}, "max_tokens": 64, "temperature": 0}, timeout)
    text = d["choices"][0]["message"].get("content") or ""
    try:
        json.loads(text)
        return True, "valid JSON"
    except json.JSONDecodeError:
        return False, f"not JSON: {text[:60]!r}"


def check_context(base, model, timeout):
    d = post(base, {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}, timeout)
    n = (d.get("usage") or {}).get("prompt_tokens")
    return bool(n), f"prompt_tokens {n}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default=None)
    args = p.parse_args()

    checks = [
        ("chat", lambda: (bool(basic(args.base_url, args.model, args.timeout)["choices"]), "answered")),
        ("streaming", lambda: check_stream(args.base_url, args.model, args.timeout)),
        ("tool_call", lambda: check_tools(args.base_url, args.model, args.timeout)),
        ("no_spurious_tool", lambda: check_no_tool(args.base_url, args.model, args.timeout)),
        ("parallel_tool_calls", lambda: check_parallel(args.base_url, args.model, args.timeout)),
        ("json_mode", lambda: check_json_mode(args.base_url, args.model, args.timeout)),
        ("usage_block", lambda: check_context(args.base_url, args.model, args.timeout)),
    ]

    results = []
    for name, fn in checks:
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, str(exc)[:200]
        dt = round(time.perf_counter() - t0, 2)
        results.append({"check": name, "pass": bool(ok), "detail": detail, "s": dt})
        print(f"{'PASS' if ok else 'FAIL'}  {name:<20} {detail}  ({dt}s)")

    passed = sum(r["pass"] for r in results)
    receipt = {
        "schema": "conform/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": args.base_url,
        "model": args.model,
        "passed": passed,
        "total": len(results),
        "results": results,
    }
    os.makedirs(args.out, exist_ok=True)
    slug = args.label or args.model.replace("/", "_")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(args.out, f"conform-{slug}-{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"\n{passed}/{len(results)} passed, wrote {path}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
