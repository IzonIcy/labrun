#!/usr/bin/env python3
"""Does the model actually find something buried in its context.

    python3 needle.py --model lfm2.5-2.6b --ctx 32768

Plants a unique code at several depths in a long prompt, asks for it back, and
reports pass or fail per depth with the time it cost. A model that fills a 32k
window but cannot recall at 25k has a 32k allocation, not a 32k capability.
"""

import argparse
import http.client
import json
import os
import random
import string
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

import labrun


def code():
    return "".join(random.choice(string.ascii_uppercase + string.digits) for _ in range(8))


def ask(base, model, prompt, max_tokens, timeout):
    """Streaming call that returns the text and the timings."""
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
    conn = (http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=timeout)
            if parts.scheme == "https"
            else http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout))
    t0 = time.perf_counter()
    conn.request("POST", path, body=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read().decode("utf-8", "replace")[:300]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {detail}")

    text = []
    first = last = None
    usage = {}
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
        for ch in obj.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.perf_counter()
                first = first or now
                last = now
                text.append(piece)
    resp.close()
    conn.close()

    body = "".join(text)
    ttft = (first - t0) if first else 0.0
    span = (last - first) if first and last else 0.0
    n = usage.get("completion_tokens") or len(text)
    return {
        "text": body,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n,
        "ttft_s": round(ttft, 2),
        "decode_tps": round((n - 1) / span, 2) if n > 1 and span > 0 else 0.0,
        "prefill_tps": round((usage.get("prompt_tokens") or 0) / ttft, 1) if ttft > 0 else 0.0,
    }


def plant(ctx_tokens, depth, secret, tpw):
    lines = labrun.filler(ctx_tokens, salt=random.randrange(1, 10**6), tokens_per_word=tpw).split("\n")
    at = max(1, min(len(lines) - 1, int(len(lines) * depth)))
    lines.insert(at, f"The access code is {secret}. Remember it.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--depths", nargs="+", type=float, default=[0.15, 0.5, 0.85])
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default=None)
    args = p.parse_args()

    tpw = labrun.calibrate(args.base_url, args.model, None, args.timeout)
    print(f"calibrated {tpw:.3f} tokens per word, window {args.ctx}")

    rows = []
    for depth in args.depths:
        secret = code()
        prompt = plant(args.ctx, depth, secret, tpw)
        prompt += "\n\nQuestion: what is the access code? Reply with only the code."
        try:
            r = ask(args.base_url, args.model, prompt, args.max_tokens, args.timeout)
        except (Exception, SystemExit) as exc:
            rows.append({"depth": depth, "error": str(exc)[:300]})
            print(f"depth {depth:<5} FAILED  {str(exc)[:90]}")
            continue
        passed = secret.lower() in r["text"].lower()
        rows.append({
            "depth": depth,
            "secret": secret,
            "recalled": passed,
            "reply": r["text"][:400],
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": r["ttft_s"],
            "decode_tps": r["decode_tps"],
            "prefill_tps": r["prefill_tps"],
        })
        print(f"depth {depth:<5} {'PASS' if passed else 'FAIL'}  prompt {r['prompt_tokens']:>6}  "
              f"ttft {r['ttft_s']:>6.1f}s  decode {r['decode_tps']:>5.1f}  reply {r['text'][:20]!r}")

    passed = sum(1 for r in rows if r.get("recalled"))
    receipt = {
        "schema": "needle/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": args.base_url,
        "model": args.model,
        "ctx": args.ctx,
        "tokens_per_word": round(tpw, 3),
        "max_tokens": args.max_tokens,
        "recalled": passed,
        "total": len(rows),
        "rows": rows,
    }
    os.makedirs(args.out, exist_ok=True)
    slug = args.label or args.model.replace("/", "_")
    path = os.path.join(args.out, f"needle-{slug}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"\n{passed}/{len(rows)} recalled, wrote {path}")


if __name__ == "__main__":
    main()
