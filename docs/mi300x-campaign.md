# MI300X campaign plan

Written before activating the credits, because they expire **30 days after activation** and an unplanned first day burns a tenth of the budget on Docker pulls.

## What we have

- 1x AMD Instinct MI300X: 192 GB HBM3, 5.3 TB/s, 20 vCPU, 240 GiB RAM, 720 GB boot disk, 5 TB scratch.
- AMD Developer Cloud, $100 of credit at **$2.59 per GPU-hour** = about **38 hours**.
- ROCm, preloaded containers, Jupyter, SSH.

## What ships

Three to five recipes that did not exist before, each with decode, prefill, context, and a conformance receipt, published in this repo and offered to the registry. Plus one honest note on what ROCm could not run.

## Budget

| Block | Hours | Why |
|---|---|---|
| Environment, smoke test, image pulls, reruns | 7 | Pulls are 10 to 20 GB and a failed pull is not refundable |
| Big MoE fully in VRAM at 4-bit, 4 configs, long context | 12 | The thing only 192 GB can do |
| 70B dense, fp8 vs 4-bit, 3 configs | 9 | The quality and speed delta at a fixed model |
| Concurrency 1, 2, 4, 8 on the best config | 4 | Where the aggregate curve bends |
| Quality: perplexity and top-k agreement | 6 | Speed without quality is half a result |

Hard stop at 38. Track hours in a plain text file as they are spent.

## Model selection, by arithmetic not by name

4-bit weights are roughly **0.55 GB per billion parameters**. fp8 is about 1.05 GB/B.

| Class | 4-bit weights | fp8 weights | Fits 192 GB with long context |
|---|---|---|---|
| 70B dense | ~39 GB | ~73 GB | yes, both |
| 120B MoE | ~66 GB | n/a | yes |
| 250B MoE, ~10B active | ~138 GB | n/a | yes, tight with 262k KV |
| 400B+ MoE | ~220 GB | n/a | no |

Pick one dense and one MoE from what has a **ROCm-compatible build**: AWQ, GPTQ, or fp8. EXL3 trellis and NVFP4 are CUDA-only and will not load here.

## Commands

Serve, single GPU, long context:

```bash
vllm serve <model> \
  --served-model-name <short> \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code
```

Measure with the harness in this repo:

```bash
python3 conform.py --base-url http://127.0.0.1:8000/v1 --model <short> --out receipts
python3 labrun.py --base-url http://127.0.0.1:8000/v1 --model <short> \
  --hardware "1x MI300X 192GB" --engine "vLLM ROCm" --revision <sha> \
  --kv-type fp8 --contexts 8192 32768 131072 262144 \
  --concurrency 1 2 4 8 --repeats 2 --max-tokens 256 \
  --out receipts --label mi300x-<short>
```

## Rules that protect the budget

1. **Write the plan before activating.** Activation starts the clock.
2. **Smoke test with a 7B first.** One prompt, one number. If ROCm is broken, find out for $3, not $60.
3. **Do not stop the instance to save money.** A stopped instance still bills for the disk. Destroy it at the end of a session and rebuild from the plan.
4. **Pull the image once**, keep the container alive through the whole block.
5. **Record the revision** of every model. A recipe without a commit hash is an anecdote.
6. **Leave three hours unspent.** Something always needs a rerun.

## Known risks

- ROCm image pulls are slow and large; the environment block exists for this.
- `--max-model-len 262144` will OOM if the model was not trained for it or the KV math does not fit. Compute KV before setting it: 2 x layers x KV heads x head_dim x bytes, per token.
- vLLM's ROCm wheels lag the CUDA ones. If a flag is rejected, check the ROCm-specific docs before assuming the hardware is at fault.
- Single GPU means no tensor parallel. Do not plan a TP=2 experiment on one card.
