#!/usr/bin/env python3
"""Turn a powermetrics log into joules per token and dollars per million tokens.

    sudo powermetrics --samplers gpu_power,cpu_power -i 500 -n 120 -o power.txt
    python3 watt.py --log power.txt --tok-s 22.8 --price-kwh 0.25

powermetrics needs root, so this reads its output instead of spawning it. Run
the sampler in one terminal while a generation is running, then point this at
the file. Package power is not wall power: expect the outlet to read 10 to 20%
higher because of VRM and PSU losses, so treat the result as a floor.
"""

import argparse
import json
import os
import re
import statistics
from datetime import datetime, timezone

GPU = re.compile(r"GPU Power:\s*([0-9.]+)\s*mW")
CPU = re.compile(r"CPU Power:\s*([0-9.]+)\s*mW")
COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([0-9.]+)\s*mW")


def series(path, pattern):
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = pattern.search(line)
            if m:
                out.append(float(m.group(1)) / 1000.0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--tok-s", type=float, required=True, help="decode tokens per second for this window")
    p.add_argument("--price-kwh", type=float, default=0.25)
    p.add_argument("--idle-w", type=float, default=0.0, help="idle wattage to subtract, if you measured it")
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default="watt")
    args = p.parse_args()

    gpu = series(args.log, GPU)
    cpu = series(args.log, CPU)
    combined = series(args.log, COMBINED)

    if combined:
        watts = statistics.median(combined)
        source = "combined"
    elif gpu and cpu:
        watts = statistics.median(gpu) + statistics.median(cpu)
        source = "gpu+cpu"
    elif gpu:
        watts = statistics.median(gpu)
        source = "gpu only"
    else:
        raise SystemExit("no power lines found; expected 'GPU Power: <n> mW'")

    net = max(0.0, watts - args.idle_w)
    j_per_token = net / args.tok_s if args.tok_s > 0 else 0.0
    kwh_per_mtok = j_per_token * 1e6 / 3.6e6
    usd_per_mtok = kwh_per_mtok * args.price_kwh

    print(f"samples         {len(combined) or len(gpu)} ({source})")
    print(f"power           {watts:.2f} W median" + (f", {net:.2f} W net of {args.idle_w} W idle" if args.idle_w else ""))
    print(f"decode          {args.tok_s:.2f} tok/s")
    print(f"energy          {j_per_token:.3f} J/token")
    print(f"per million     {kwh_per_mtok:.4f} kWh, ${usd_per_mtok:.4f} at ${args.price_kwh}/kWh")

    receipt = {
        "schema": "watt/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "log": os.path.basename(args.log),
        "source": source,
        "samples": len(combined) or len(gpu),
        "watts_median": round(watts, 2),
        "idle_w": args.idle_w,
        "watts_net": round(net, 2),
        "tok_s": args.tok_s,
        "j_per_token": round(j_per_token, 4),
        "kwh_per_mtok": round(kwh_per_mtok, 5),
        "price_kwh": args.price_kwh,
        "usd_per_mtok": round(usd_per_mtok, 5),
        "notes": ["Package power from powermetrics, not wall power. Wall is 10 to 20% higher."],
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"watt-{args.label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
