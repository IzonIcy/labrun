#!/usr/bin/env python3
"""Will a model fit on this machine, and with how much context.

    python3 willitfit.py --repo LiquidAI/LFM2.5-2.6B-GGUF --memory-gb 8 --bandwidth-gbs 68.25

Answers with arithmetic instead of vibes: weights on disk, KV bytes per token,
the largest context that fits, and the decode ceiling the bandwidth implies.
Hybrid models with non-attention layers are handled when the config declares
layer_types; otherwise every layer is counted as attention, which overestimates
KV and therefore underestimates context. It says which path it took.
"""

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone

HF = "https://huggingface.co"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def repo_files(repo, rev):
    url = f"{HF}/api/models/{repo}/tree/{rev}?recursive=1"
    try:
        return get_json(url)
    except Exception:
        url = f"{HF}/api/models/{repo}/tree/main?recursive=1"
        return get_json(url)


def config(repo, rev):
    candidates = [repo]
    if repo.endswith("-GGUF"):
        candidates.append(repo[: -len("-GGUF")])
    for name in candidates:
        for revision in (rev, "main"):
            try:
                with urllib.request.urlopen(f"{HF}/{name}/resolve/{revision}/config.json", timeout=30) as r:
                    cfg = json.load(r)
                    cfg["__revision__"] = revision
                    return cfg
            except Exception:
                continue
    return {}


def weights_bytes(files, want=None):
    ggufs = [f for f in files if f.get("path", "").endswith(".gguf")]
    if ggufs:
        if want:
            match = [f for f in ggufs if f["path"].endswith(want)]
            if not match:
                sys.exit("no gguf matches --file; available:\n  " + "\n  ".join(g["path"] for g in ggufs))
            return match[0]["size"], "gguf"
        if len(ggufs) > 1:
            sys.exit("repo holds several quants; pick one with --file:\n  " + "\n  ".join(g["path"] for g in ggufs))
        return ggufs[0]["size"], "gguf"

    total = 0
    kind = "unknown"
    for f in files:
        p = f.get("path", "")
        if p.endswith(".safetensors"):
            total += f.get("size", 0)
            kind = "safetensors"
        elif p.endswith(".bin") and kind == "unknown":
            total += f.get("size", 0)
            kind = "bin"
    return total, kind


def kv_per_token(cfg):
    layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0
    heads = cfg.get("num_key_value_heads") or cfg.get("num_attention_heads") or cfg.get("n_head") or 0
    hidden = cfg.get("hidden_size") or cfg.get("n_embd") or 0
    attn_heads = cfg.get("num_attention_heads") or heads or 1
    head_dim = cfg.get("head_dim") or (hidden // attn_heads if hidden else 0)

    layer_types = cfg.get("layer_types") or []
    attn_layers = layers
    if layer_types:
        attn_layers = sum(1 for t in layer_types if "attention" in str(t).lower() or t == "full_attention")

    return 2 * attn_layers * heads * head_dim, layers, attn_layers, head_dim, heads


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--memory-gb", type=float, required=True)
    p.add_argument("--bandwidth-gbs", type=float, default=None)
    p.add_argument("--file", default=None, help="gguf filename when the repo holds several quants")
    p.add_argument("--kv-bytes", type=float, default=1.0, help="1 for fp8/q8_0, 2 for f16")
    p.add_argument("--overhead-gb", type=float, default=0.8)
    p.add_argument("--out", default="receipts")
    args = p.parse_args()

    files = repo_files(args.repo, args.revision)
    wbytes, kind = weights_bytes(files, args.file)
    if wbytes == 0:
        sys.exit("no .gguf, .safetensors or .bin files found in that repo")

    cfg = config(args.repo, args.revision)
    per_token, layers, attn_layers, head_dim, heads = kv_per_token(cfg)
    per_token_bytes = per_token * args.kv_bytes

    wgb = wbytes / 1e9
    budget = args.memory_gb - args.overhead_gb - wgb
    max_ctx = int(budget * 1e9 / per_token_bytes) if per_token_bytes > 0 and budget > 0 else 0
    decode = (args.bandwidth_gbs / wgb) if args.bandwidth_gbs and wgb > 0 else None

    print(f"repo            {args.repo}@{args.revision[:8]}")
    print(f"weights         {wgb:.2f} GB ({kind})")
    print(f"layers          {layers}, attention layers counted {attn_layers}, head_dim {head_dim}, kv heads {heads}")
    print(f"kv per token    {per_token_bytes/1024:.1f} KiB at {args.kv_bytes} byte/element")
    print(f"budget          {budget:.2f} GB for KV after weights and {args.overhead_gb} GB overhead")
    trained = cfg.get("max_position_embeddings") or cfg.get("n_positions") or 0
    effective = min(max_ctx, trained) if trained else max_ctx
    print(f"max context     {max_ctx:,} tokens by memory")
    if trained:
        print(f"trained context {trained:,} tokens, so use {effective:,}")
    if decode:
        print(f"decode ceiling  {decode:.1f} tok/s at {args.bandwidth_gbs} GB/s (before efficiency loss)")
    if not cfg:
        print("warning         no config.json found, KV estimate came from defaults and is probably wrong")

    receipt = {
        "schema": "willitfit/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": args.repo,
        "revision": args.revision,
        "weights_gb": round(wgb, 3),
        "weights_kind": kind,
        "layers": layers,
        "attention_layers_counted": attn_layers,
        "kv_heads": heads,
        "head_dim": head_dim,
        "kv_bytes": args.kv_bytes,
        "kv_kib_per_token": round(per_token_bytes / 1024, 2),
        "memory_gb": args.memory_gb,
        "overhead_gb": args.overhead_gb,
        "max_context_tokens": max_ctx,
        "trained_context_tokens": trained or None,
        "usable_context_tokens": effective,
        "decode_ceiling_tps": round(decode, 1) if decode else None,
        "config_found": bool(cfg),
        "config_revision": cfg.get("__revision__"),
    }
    import os
    os.makedirs(args.out, exist_ok=True)
    slug = args.repo.replace("/", "_")
    path = os.path.join(args.out, f"willitfit-{slug}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
