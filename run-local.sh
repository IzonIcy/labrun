#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-$HOME/Models/LFM2.5-2.6B-QAD-Q4_0.gguf}"
CTX="${CTX:-32768}"

if [ ! -f "$MODEL" ]; then
  echo "model not found: $MODEL" >&2
  echo "download it from LiquidAI/LFM2.5-2.6B-GGUF at revision 84022ce" >&2
  exit 1
fi

exec llama-server -m "$MODEL" \
  --host 127.0.0.1 --port 8080 \
  -c "$CTX" -ngl 99 -t 4 --jinja -fa on \
  -ctk q8_0 -ctv q8_0
