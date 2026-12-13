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
import random
import statistics
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

WORDS_PER_TOKEN = 1.35
CONTEXT_FILL = 0.85
RUN_SALT = random.randrange(1, 10**6)


def build_text(n_words, salt=0):
    """Unique numbered lines, so prefix caching cannot serve a prefix.

    The salt goes into every line, which is why the token-per-word ratio has to
    be calibrated against the server instead of assumed.
    """
    tag = f"{RUN_SALT:x}{salt:x}"
    lines = []
    words = 0
    i = 0
    while words < n_words:
        line = f"L{tag}-{i}: the sensor reads a value that drifts with every pass."
        lines.append(line)
        words += len(line.split())
        i += 1
    return "\n".join(lines)


def filler(target_tokens, salt, tokens_per_word):
    """Fills to 85% of the target; the template and the output share the window."""
    return build_text(int(target_tokens * CONTEXT_FILL / tokens_per_word), salt)


def calibrate(base, model, api_key, timeout, allow_estimate=False):
    r = stream_once(base, model, build_text(500, salt=7), 1, api_key, timeout, allow_estimate)
    return r["prompt_tokens"] / 500.0


def conn_for(parts, timeout):
    if parts.scheme == "https":
        return http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=timeout)
    return http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)


def stream_once(base, model, prompt, max_tokens, api_key, timeout, allow_estimate=False):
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
        if not allow_estimate:
            raise SystemExit("the server sent no usage block, so prompt tokens are unknown. "
                             "Prefill and context numbers would be guesses. Pass --allow-estimate "
                             "to record an estimate and label it.")
        prompt_tokens = int(len(prompt) / 3.6)
        source = "estimate"
    completion_tokens = usage.get("completion_tokens") or chunks
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft = started - t0
    span = last_token - started
    decode = ((completion_tokens - 1) / span) if completion_tokens > 1 and span > 0 else 0.0

    return {
        "prompt_tokens": int(prompt_tokens),
        "prompt_tokens_source": source,
        "cached_tokens": cached,
        "completion_tokens": int(completion_tokens),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode, 2),
        "prefill_tps": round(prompt_tokens / ttft, 1) if ttft > 0 else 0.0,
        "total_s": round(time.perf_counter() - t0, 3),
    }


def stream_once_text(base, model, system, prompt, max_tokens, api_key, timeout):
    """Same call as stream_once, but keeps the reply text. Used by the evals."""
    parts = urlsplit(base)
    path = (parts.path.rstrip("/") if parts.path else "") + "/chat/completions"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}] if system else [{"role": "user", "content": prompt}]
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn = conn_for(parts, timeout)
    t0 = time.perf_counter()
    conn.request("POST", path, body=json.dumps(payload).encode(), headers=headers)
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read().decode("utf-8", "replace")[:1500]
        conn.close()
        raise SystemExit(f"HTTP {resp.status} {path}: {detail}")

    text = []
    started = last_token = None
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
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                now = time.perf_counter()
                started = started or now
                last_token = now
                text.append(piece)
    resp.close()
    conn.close()

    usage = usage or {}
    if not usage.get("prompt_tokens"):
        raise SystemExit("the server sent no usage block; prompt tokens are unknown, "
                         "so any per-token number from this call would be a guess")
    n = usage.get("completion_tokens") or len(text)
    ttft = (started - t0) if started else 0.0
    span = (last_token - started) if started and last_token else 0.0
    return {
        "text": "".join(text),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n,
        "ttft_s": round(ttft, 2),
        "decode_tps": round((n - 1) / span, 2) if n > 1 and span > 0 else 0.0,
    }


def run_concurrency(base, model, prompt, max_tokens, api_key, timeout, n, allow_estimate=False):
    results = []
    errors = []
    lock = threading.Lock()

    def worker():
        try:
            r = stream_once(base, model, prompt, max_tokens, api_key, timeout, allow_estimate)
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
    p.add_argument("--repeats", type=int, default=1, help="runs per context; medians are reported")
    p.add_argument("--tokens-per-word", type=float, default=None, help="skip calibration")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default=None)
    p.add_argument("--note", default=None, help="one line of context stored in the receipt")
    p.add_argument("--allow-estimate", action="store_true",
                   help="record an estimated prompt size when the server sends no usage block")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        r = stream_once(args.base_url, args.model, "Say OK.", 8, args.api_key, 60)
        print(json.dumps(r, indent=2))
        return

    tpw = args.tokens_per_word or calibrate(args.base_url, args.model, args.api_key,
                                           args.timeout, args.allow_estimate)
    print(f"calibrated {tpw:.3f} tokens per word")
    log = []
    runs = []
    for ctx in args.contexts:
        try:
            warm = stream_once(args.base_url, args.model, filler(512, ctx, tpw), 8,
                               args.api_key, args.timeout, args.allow_estimate)
            log.append({"kind": "warmup", "result": warm})
            reps = [stream_once(args.base_url, args.model, filler(ctx, ctx * 64 + r + 1, tpw),
                                args.max_tokens, args.api_key, args.timeout, args.allow_estimate)
                    for r in range(max(1, args.repeats))]
        except SystemExit as exc:
            runs.append({"requested_context": ctx, "error": str(exc)})
            log.append({"kind": "context", "requested_context": ctx, "error": str(exc)})
            print(f"ctx {ctx:>7}  FAILED  {str(exc)[:120]}")
            continue

        def stats(key, rows):
            vals = [r[key] for r in rows]
            return {"median": round(statistics.median(vals), 2),
                    "min": round(min(vals), 2), "max": round(max(vals), 2), "all": vals}

        row = {
            "requested_context": ctx,
            "n": len(reps),
            "prompt_tokens": int(statistics.median([r["prompt_tokens"] for r in reps])),
            "prompt_tokens_source": reps[0]["prompt_tokens_source"],
            "cached_tokens": max(r.get("cached_tokens", 0) for r in reps),
            "ttft_s": stats("ttft_s", reps),
            "decode_tps": stats("decode_tps", reps),
            "prefill_tps": stats("prefill_tps", reps),
        }
        runs.append(row)
        log.append({"kind": "context", "result": {"requested_context": ctx, "repeats": reps}})
        if row["cached_tokens"]:
            print(f"    warning: {row['cached_tokens']} prompt tokens were served from cache; "
                  "this row overstates prefill and understates TTFT")
        print(f"ctx {ctx:>7}  prompt {row['prompt_tokens']:>7}  n {row['n']}  "
              f"ttft {row['ttft_s']['median']:>7.2f}s  "
              f"decode {row['decode_tps']['median']:>6.2f} [{row['decode_tps']['min']:.1f}-{row['decode_tps']['max']:.1f}]  "
              f"prefill {row['prefill_tps']['median']:>8.1f} "
              f"[{row['prefill_tps']['min']:.0f}-{row['prefill_tps']['max']:.0f}]")

    ok_runs = [r for r in runs if "decode_tps" in r]
    ok_runs = [r for r in runs if "decode_tps" in r]
    best = max(ok_runs, key=lambda r: r["decode_tps"]["median"]) if ok_runs else None
    conc = []
    if len(args.concurrency) > 1 or args.concurrency[0] > 1:
        try:
            for n in args.concurrency:
                prompt = filler(min(args.contexts), min(args.contexts) * 64 + n, tpw)
                c = run_concurrency(args.base_url, args.model, prompt, args.max_tokens,
                                    args.api_key, args.timeout, n, args.allow_estimate)
                conc.append(c)
                log.append({"kind": "concurrency", "result": c})
                print(f"conc {n:>3}  aggregate {c['aggregate_tps']:>7.2f} tok/s  wall {c['wall_s']:.1f}s")
        except SystemExit as exc:
            conc.append({"error": str(exc)[:300]})
            print(f"concurrency failed: {str(exc)[:120]}. receipt still written.")

    log_text = "\n".join(json.dumps(row, sort_keys=True) for row in log) + "\n"
    blob = log_text.encode()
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
        "best_decode_tps": best["decode_tps"]["median"] if best else None,
        "tokens_per_word": round(tpw, 3),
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
        fh.write(log_text)

    print(f"\nwrote {json_path}")
    print(f"wrote {log_path}")
    print(f"log_sha256 {receipt['log_sha256']}")


if __name__ == "__main__":
    main()
