# labrun

Benchmark an OpenAI-compatible endpoint and write a receipt.

Most local-model numbers on the internet cannot be checked. Someone reports 40 tok/s and there is no way to know the context length, the quantization, the engine, or whether the prompt was cached. This writes a JSON file with all of that plus a hash of the raw log, so another person can rerun it and disagree with you in public.

Python 3 standard library only, no install step, so it runs the same on your Mac and on a rented GPU.

Start with [RESULTS.md](RESULTS.md) for what the harness has measured so far.

## Tools

| Tool | What it does |
|---|---|
| `labrun.py` | Benchmark an endpoint across contexts and concurrency, write a receipt |
| `conform.py` | Seven capability checks: streaming, tools, parallel calls, JSON mode |
| `willitfit.py` | Does a model fit, how much context, what decode ceiling the bandwidth implies |
| `needle.py` | Plant a code at several depths and check whether the model recalls it |
| `agentbench.py` | Five small coding tasks in a temp dir, deleted afterwards |
| `labdiff.py` | Two receipts in, a delta table out |
| `emit_recipe.py` | Receipt to local-ai-registry recipe |
| `watt.py` | powermetrics log to joules per token and dollars per million |

Every one of them writes the same receipt envelope, so the outputs compare.

## Smoke test first

```bash
python3 labrun.py --smoke --model <model-name> --base-url http://127.0.0.1:8000/v1
```

It sends "Say OK." and prints one JSON object. If this fails, nothing after it will work.

## A measured run

```bash
python3 labrun.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model glm-5.3-flash \
  --hardware "1x MI300X 192GB" \
  --engine "vLLM ROCm $(vllm --version 2>/dev/null | tail -1)" \
  --revision <hf-commit-sha> \
  --kv-type fp8 \
  --vram-mb 191000 \
  --contexts 8192 32768 131072 262144 \
  --concurrency 1 2 4 8 \
  --max-tokens 256 \
  --out receipts \
  --label mi300x-glm53flash
```

On a remote box, copy it over first:

```bash
scp labrun.py user@<instance>:/workspace/
```

## What it writes

`receipts/<label>-<timestamp>.json` holds the summary. `receipts/<label>-<timestamp>.jsonl` holds every request in order. `log_sha256` hashes the JSONL, which is what makes the receipt checkable by someone who was not there.

Fields that matter:

| Field | Meaning |
|---|---|
| `prompt_tokens` | What the server counted, not what you asked for |
| `prompt_tokens_source` | `server` or `estimate`. If it says estimate, the server sent no usage block |
| `ttft_s` | Request sent to first streamed token |
| `decode_tps` | `(completion_tokens - 1) / span`, span measured from first to last streamed token |
| `prefill_tps` | `prompt_tokens / ttft`. Includes network and queue time, so it is a floor, not a ceiling |
| `concurrency[].aggregate_tps` | All streams' completion tokens divided by wall time |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Standard library only. The tests run against a mock endpoint in `tests/test_labrun.py`, so they need no model and no GPU. They assert the things that went wrong here first: that a receipt is written, that its hash equals `sha256sum` of the log file, that the concurrency path completes, and that a server sending no usage block fails loudly instead of estimating.

CI runs the same command on Python 3.10 and 3.13, plus `ruff check .`.

## Why prompts are salted and calibrated

Two bugs this harness hit on its first real runs, both worth knowing.

**The KV cache served a prefix.** Repeats sent the same prompt text, so run two returned 0.09 s TTFT and 85,000 tok/s prefill, which is impossible on hardware that reads memory at 68 GB/s. Every line is now numbered with a random salt generated at startup plus a per-repeat salt, so no two prompts in any run share a prefix.

**The token-per-word ratio was guessed.** The salted line numbers tokenize differently than plain prose, so a requested 8,192 tokens became 9,390 and the 32k run failed with a 400. The harness now sends 500 words first, reads the server's `prompt_tokens`, and sizes the real prompt from that measurement.

Reproduce either one and your prefill numbers are fiction.

## Four ways to produce a wrong number

1. **Prefix caching.** Repeated filler text gets cached and prefill looks impossibly fast. This generator numbers every line so no two lines share a long prefix. If your server has prefix caching on, say so in the receipt or turn it off for that run.
2. **No warmup.** The first request after a model load pays for CUDA graph capture and kernel autotune. The harness sends a warmup before each context, and the warmup is excluded from the run.
3. **Truncated context.** If `prompt_tokens` is well below `requested_context` for the large contexts, the server clipped you. That is a finding, not a failure. Write it down.
4. **Billing while idle.** On a cloud GPU, a stopped instance still bills for the disk. Destroy it, do not stop it.

## Reading the result

Decode is bounded by memory bandwidth divided by bytes read per token. If you get 40 tok/s on a 4-bit model where the roofline says 400, you are not compute-bound, you are offloading or swapping. If prefill is the slow part, the context is too long for your compute, not your memory. Those are different fixes.
