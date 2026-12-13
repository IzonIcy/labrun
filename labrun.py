#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible endpoint and write a receipt.

    python3 labrun.py --model glm-5.3-flash --hardware "1x MI300X 192GB" \
        --engine "vLLM ROCm" --contexts 8192 32768 131072 \
        --concurrency 1 2 4 --out receipts

    python3 labrun.py --smoke --model <name>

Numbers come from what the server reported, not what was requested, so a
truncated context shows up as a smaller prompt_tokens rather than a lie.
Set temperature to 0 for repeatability, which this does for you.
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

WORDS_PER_TOKEN = 1.35
CONTEXT_FILL = 0.9


def filler(target_tokens):
    """Unique numbered lines, so prefix caching cannot inflate prefill.

    Fills to 90% of the target because the chat template and the generated
    tokens also count against the context window.
    """
    lines = []
    words = 0
    i = 0
    want = int(target_tokens * CONTEXT_FILL / WORDS_PER_TOKEN)
    while words < want:
        line = f"Line {i}: the sensor reads a value that drifts with every pass."
        lines.append(line)
        words += len(line.split())
        i += 1
    return "\n".join(lines)


def conn_for(parts, timeout):
    if parts.scheme == "https":
        return http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=timeout)
    return http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)


def stream_once(base, model, prompt, max_tokens, api_key, timeout):
    parts = urlsplit(base)
    path = (parts.path.rstrip("/") if parts.path else "") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn = conn_for(parts, timeout)
    t0 = time.perf_counter()
    conn.request("POST", path, body=json.dumps(payload).encode(), headers=headers)
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read().decode("utf-8", "replace")[:1500]
        raise SystemExit(f"HTTP {resp.status} {path}: {detail}")

    started = None
    last_token = None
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
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content")
            if text:
                now = time.perf_counter()
                if started is None:
                    started = now
                last_token = now
                chunks += 1
    resp.close()
    conn.close()

    if started is None or last_token is None:
        raise SystemExit("no tokens arrived; check the model name and the prompt")

    usage = usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    source = "server"
    if not prompt_tokens:
        prompt_tokens = int(len(prompt) / 3.6)
        source = "estimate"
    completion_tokens = usage.get("completion_tokens") or chunks
    ttft = started - t0
    span = last_token - started
    decode = ((completion_tokens - 1) / span) if completion_tokens > 1 and span > 0 else 0.0

    return {
        "prompt_tokens": int(prompt_tokens),
        "prompt_tokens_source": source,
        "completion_tokens": int(completion_tokens),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode, 2),
        "prefill_tps": round(prompt_tokens / ttft, 1) if ttft > 0 else 0.0,
        "total_s": round(time.perf_counter() - t0, 3),
    }


def run_concurrency(base, model, prompt, max_tokens, api_key, timeout, n):
    results = []
    errors = []
    lock = threading.Lock()

    def worker():
        try:
            r = stream_once(base, model, prompt, max_tokens, api_key, timeout)
            with lock:
                results.append(r)
        except BaseException as exc:
            with lock:
                errors.append(str(exc))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    if errors:
        raise SystemExit(f"concurrency {n} failed: {errors[0]}")

    tokens = sum(r["completion_tokens"] for r in results)
    return {
        "concurrency": n,
        "wall_s": round(wall, 3),
        "aggregate_tps": round(tokens / wall, 2) if wall > 0 else 0.0,
        "per_stream_tps": sorted(r["decode_tps"] for r in results),
        "ttft_s": sorted(r["ttft_s"] for r in results),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.environ.get("LABRUN_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api-key", default=os.environ.get("LABRUN_API_KEY"))
    p.add_argument("--model", required=True)
    p.add_argument("--hardware", default="unspecified")
    p.add_argument("--engine", default="unspecified")
    p.add_argument("--revision", default="unspecified")
    p.add_argument("--kv-type", default="unspecified")
    p.add_argument("--vram-mb", type=int)
    p.add_argument("--contexts", nargs="+", type=int, default=[8192])
    p.add_argument("--concurrency", nargs="+", type=int, default=[1])
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default=None)
    p.add_argument("--note", default=None, help="one line of context stored in the receipt")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        r = stream_once(args.base_url, args.model, "Say OK.", 8, args.api_key, 60)
        print(json.dumps(r, indent=2))
        return

    log = []
    runs = []
    for ctx in args.contexts:
        prompt = filler(ctx)
        try:
            warm = stream_once(args.base_url, args.model, "Warmup.", 8, args.api_key, args.timeout)
            log.append({"kind": "warmup", "result": warm})
            r = stream_once(args.base_url, args.model, prompt, args.max_tokens, args.api_key, args.timeout)
        except SystemExit as exc:
            runs.append({"requested_context": ctx, "error": str(exc)})
            log.append({"kind": "context", "requested_context": ctx, "error": str(exc)})
            print(f"ctx {ctx:>7}  FAILED  {str(exc)[:120]}")
            continue
        r["requested_context"] = ctx
        runs.append(r)
        log.append({"kind": "context", "requested_context": ctx, "result": r})
        print(f"ctx {ctx:>7}  prompt {r['prompt_tokens']:>7}  "
              f"ttft {r['ttft_s']:>7.2f}s  decode {r['decode_tps']:>6.2f}  "
              f"prefill {r['prefill_tps']:>8.1f}")

    ok_runs = [r for r in runs if "decode_tps" in r]
    best = max(ok_runs, key=lambda r: r["decode_tps"]) if ok_runs else {"decode_tps": 0.0}
    conc = []
    if len(args.concurrency) > 1 or args.concurrency[0] > 1:
        prompt = filler(min(args.contexts))
        for n in args.concurrency:
            c = run_concurrency(args.base_url, args.model, prompt, args.max_tokens,
                                args.api_key, args.timeout, n)
            conc.append(c)
            log.append({"kind": "concurrency", "result": c})
            print(f"conc {n:>3}  aggregate {c['aggregate_tps']:>7.2f} tok/s  wall {c['wall_s']:.1f}s")

    blob = json.dumps(log, sort_keys=True).encode()
    receipt = {
        "schema": "labrun/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": args.hardware,
        "model": args.model,
        "revision": args.revision,
        "engine": args.engine,
        "kv_type": args.kv_type,
        "vram_mb": args.vram_mb,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "decode_definition": "(completion_tokens - 1) / time between first and last streamed token",
        "prefill_definition": "prompt_tokens / time to first token, includes network and queue",
        "runs": runs,
        "concurrency": conc,
        "best_decode_tps": best["decode_tps"],
        "notes": [args.note] if args.note else [],
        "log_sha256": hashlib.sha256(blob).hexdigest(),
    }

    os.makedirs(args.out, exist_ok=True)
    slug = args.label or args.model.replace("/", "_")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = os.path.join(args.out, f"{slug}-{stamp}.json")
    log_path = os.path.join(args.out, f"{slug}-{stamp}.jsonl")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    with open(log_path, "w", encoding="utf-8") as fh:
        for row in log:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    print(f"\nwrote {json_path}")
    print(f"wrote {log_path}")
    print(f"log_sha256 {receipt['log_sha256']}")


if __name__ == "__main__":
    main()
