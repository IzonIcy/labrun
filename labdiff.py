#!/usr/bin/env python3
"""Compare two receipts and print what changed.

    python3 labdiff.py receipts/a.json receipts/b.json

Both files must carry the same schema. Context rows are keyed by
requested_context, so a flag change shows up as a delta per context instead of
two unrelated tables.
"""

import argparse
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def by_context(receipt):
    out = {}
    for row in receipt.get("runs", []):
        ctx = row.get("requested_context")
        if ctx is None or "decode_tps" not in row:
            continue
        dec = row["decode_tps"]
        pre = row["prefill_tps"]
        ttft = row["ttft_s"]
        out[ctx] = {
            "decode": dec["median"] if isinstance(dec, dict) else dec,
            "prefill": pre["median"] if isinstance(pre, dict) else pre,
            "ttft": ttft["median"] if isinstance(ttft, dict) else ttft,
        }
    return out


def pct(a, b):
    if not a:
        return "n/a"
    return f"{(b - a) / a * 100:+.1f}%"


def label(r):
    return f"{r.get('engine', '?')} | kv {r.get('kv_type', '?')}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args()

    a, b = load(args.a), load(args.b)
    if a.get("schema") != b.get("schema"):
        sys.exit(f"schemas differ: {a.get('schema')} vs {b.get('schema')}")
    if a.get("schema") != "labrun/1":
        sys.exit(f"labdiff only compares labrun/1 receipts, got {a.get('schema')}")

    print(f"A  {label(a)}")
    print(f"B  {label(b)}\n")
    print(f"{'ctx':>8} {'decode A':>9} {'decode B':>9} {'delta':>8} {'ttft A':>8} {'ttft B':>8} {'delta':>8}")
    for ctx in sorted(set(by_context(a)) | set(by_context(b))):
        ra, rb = by_context(a).get(ctx), by_context(b).get(ctx)
        if not ra or not rb:
            # a context measured in only one receipt is reported, not silently skipped
            side = "only in A" if ra else "only in B"
            print(f"{ctx:>8}  {side}")
            continue
        print(f"{ctx:>8} {ra['decode']:>9.2f} {rb['decode']:>9.2f} "
              f"{pct(ra['decode'], rb['decode']):>8} "
              f"{ra['ttft']:>8.2f} {rb['ttft']:>8.2f} {pct(ra['ttft'], rb['ttft']):>8}")

    ca = {c["concurrency"]: c["aggregate_tps"] for c in a.get("concurrency", [])}
    cb = {c["concurrency"]: c["aggregate_tps"] for c in b.get("concurrency", [])}
    if ca or cb:
        print(f"\n{'streams':>8} {'A agg':>9} {'B agg':>9} {'delta':>8}")
        for n in sorted(set(ca) | set(cb)):
            if n in ca and n in cb:
                print(f"{n:>8} {ca[n]:>9.2f} {cb[n]:>9.2f} {pct(ca[n], cb[n]):>8}")
            else:
                print(f"{n:>8} {'only in ' + ('A' if n in ca else 'B')}")

    if a.get("log_sha256") and b.get("log_sha256"):
        print(f"\nlog hashes  A {a['log_sha256'][:16]}  B {b['log_sha256'][:16]}")


if __name__ == "__main__":
    main()
