#!/usr/bin/env python3
"""Turn a bench receipt into a local-ai-registry recipe.

    python3 emit_recipe.py receipts/m1-8gb-ctx-q8_0-20261213T035927Z.json \
        --model lfm2.5-2.6b --weights LiquidAI/LFM2.5-2.6B-GGUF@84022ce \
        --engine llama.cpp-lfm2.5-2.6b-q4-0-32k-metal --card apple-m1-8gb \
        --out recipe.json

The output follows registry/recipes/<vendor>/<card>/<model>.<engine>.<ctx>k.json
in sybil-solutions/local-ai-registry. It is a starting point to review, not a
claim that the run passed their lab gates: the proof is marked owner-measured.
"""

import argparse
import json
import sys
from datetime import datetime, timezone


def main():
    p = argparse.ArgumentParser()
    p.add_argument("receipt")
    p.add_argument("--model", required=True)
    p.add_argument("--weights", required=True, help="repo@commit, as the registry pins it")
    p.add_argument("--engine", required=True, help="engine profile id without the commit")
    p.add_argument("--card", required=True)
    p.add_argument("--ctx", type=int, default=None, help="context for the recipe; defaults to the largest measured")
    p.add_argument("--kv", default=None, help="kv cache type, defaults to the receipt's")
    p.add_argument("--served", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with open(args.receipt, encoding="utf-8") as fh:
        r = json.load(fh)

    runs = [x for x in r.get("runs", []) if "decode_tps" in x]
    if not runs:
        sys.exit("receipt has no successful runs")

    def med(v):
        return v["median"] if isinstance(v, dict) else v

    # a recipe's proof has to be at the context it claims, so pick the largest
    # measured context unless one is named explicitly
    if args.ctx:
        best = min(runs, key=lambda x: abs((x.get("requested_context") or 0) - args.ctx))
    else:
        best = max(runs, key=lambda x: x.get("requested_context") or 0)

    if args.ctx and abs((best.get("requested_context") or 0) - args.ctx) > 0.05 * args.ctx:
        sys.exit(f"no row measured ctx {args.ctx}; closest is {best.get('requested_context')}. "
                 "Refusing to claim a context this receipt does not contain.")

    ctx = best.get("requested_context") or args.ctx
    tps = med(best["decode_tps"])
    prefill = med(best["prefill_tps"])

    proof = {
        "at": (r.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10],
        "on": "owner",
        "gpu": r.get("hardware", "unspecified"),
        # only what a labrun receipt can show: it loaded a model, answered, reached a
        # context, and decoded at speed. Tools, reasoning and recall live in other receipts.
        "gates": "load chat context speed",
        "tps": round(tps, 1),
        "prefill": round(prefill, 1),
        "served": args.served or r.get("model", args.model),
        "log": "sha256:" + (r.get("log_sha256") or "")[:64],
    }

    recipe = {
        "model": args.model,
        "weights": args.weights,
        "engine": args.engine,
        "set": {"ctx": ctx, "kv": args.kv or r.get("kv_type", "unspecified")},
        "card": args.card,
        "proof": [proof],
    }

    out = json.dumps(recipe, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out + "\n")
        print(f"wrote {args.out}")
    print(out)
    print("\nreview before submitting: the proof is marked owner-measured, and the registry"
          " only accepts `accepted` after its own lab run.", file=sys.stderr)


if __name__ == "__main__":
    main()
