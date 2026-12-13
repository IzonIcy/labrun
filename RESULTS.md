# Results

Every number below comes from a receipt in `receipts/`, measured on the machine described, on the date given. Each receipt holds the command arguments, the context, the quantization, and a sha256 of the raw log.

Machine: Mac mini (Macmini9,1), Apple M1, 8 GB unified memory, 68.25 GB/s, macOS 27.3.
Runtime: llama.cpp 1.1.1, Homebrew, Metal backend.
Model: `LiquidAI/LFM2.5-2.6B-GGUF` QAD-Q4_0 at revision `84022ce`, 1.59 GB.

## What it does

| Prompt | Decode | Prefill | Time to first token | Receipt |
|---|---|---|---|---|
| 13 tokens | 26.26 tok/s | — | 0.40 s | `m1-8gb-lfm25-qadq4-20261213T032721Z` |
| 1,834 | 20.88 tok/s | 1,772 tok/s | 1.03 s | same, f16 KV, 8k window |
| 3,658 | 22.32 tok/s | 504 tok/s | 7.26 s | same |
| 7,306 | **22.83 tok/s** | 463 tok/s | 15.77 s | same |

Measured with 25% memory free and 1.7 GB of swap in use, so prefill is depressed. Decode is stable across context, which is what you expect from a bandwidth-bound machine.

## How much context actually fits

32k fits. No OOM, no abort, with `-ctk q8_0 -ctv q8_0` on a 32,768 window. Two repeats per row, medians with range.

| Prompt | Decode | Prefill | TTFT |
|---|---|---|---|
| 6,830 | 27.62 tok/s [26.9-28.4] | 332 tok/s [330-334] | 20.6 s |
| 13,630 | 26.64 tok/s [26.6-26.7] | 531 tok/s [518-545] | 25.7 s |
| 27,612 | **20.07 tok/s** [19.8-20.4] | 450 tok/s [450-451] | **61.3 s** |

Receipt: `m1-8gb-ctx-q8_0-20261213T035927Z`.

The answer for anyone using this: long context is usable if you read one document once. It is not usable for an agent that re-reads its context every turn, because the first token costs a minute at 27k.

The 8k row is consistently slower per token than 16k (332 vs 531). That is counterintuitive, it reproduced, and there is no proven explanation yet. Most likely batch chunking. It is published as measured rather than smoothed.

## Concurrency does not scale

| Streams | Aggregate |
|---|---|
| 1 | 21.67 tok/s |
| 2 | 21.09 tok/s |

Receipt: `m1-8gb-lfm25-qadq4-20261213T032721Z`. Two agents on an 8 GB Mac each get half the speed. The ceiling is memory bandwidth, and adding a stream does not add bandwidth.

## Endpoint conformance: 7 of 7

`conform.py` against the same server. A capability the engine advertises but cannot demonstrate counts as a fail.

| Check | Result |
|---|---|
| chat | pass |
| streaming | pass, 44 chunks, usage block present |
| tool call | pass, `get_weather {"city":"Warsaw"}` |
| declines when no tool is needed | pass |
| **parallel tool calls** | pass, 2 calls in one turn |
| JSON mode | pass, valid JSON |
| usage block | pass, `prompt_tokens` reported |

Receipt: `receipts/conform-m1-8gb-lfm25-20261213T045356Z.json`.

A 2.6B model on 8 GB issues correct tool calls, including two in parallel, and it declines when nothing needs calling. That is enough to drive an agent on narrow, single-step tasks. What 14B buys is not tool calling, it is planning across many steps without losing the thread.

## Quantization ladder

Same flags for every row: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, three repetitions. Perplexity on wikitext-2 test, 32 chunks of 512 tokens, default KV. Every file's sha256 was checked against the Hugging Face object hash before measuring.

| Quant | Size | Decode | Perplexity |
|---|---|---|---|
| Q4_K_M | 1.55 GiB | 29.78 ± 1.28 tok/s | **37.94 ± 1.63** |
| QAD-Q4_0 | 1.48 GiB | **30.23 ± 0.17 tok/s** | 39.80 ± 1.69 |
| Q8_0 | 2.67 GiB | 19.24 ± 0.11 tok/s | **45.96 ± 2.05** |
| Q5_K_M | 1.80 GiB | 26.43 ± 0.84 tok/s | 48.54 at 8 chunks, not remeasured |

**Q8_0 is 21% worse on perplexity than Q4_K_M, and it is also 36% slower.** That is backwards from what higher bits are supposed to buy, the gap is eleven times the reported error, and the files are verified intact against the publisher's hashes. So it is not a bad download.

Cause unknown. Candidates: a llama.cpp 1.1.1 conversion issue on LFM2's hybrid convolution-attention layers, or a difference in how the published Q8_0 was produced. Reported to the model repo rather than asserted as a llama.cpp bug.

What it means for anyone on this hardware: **use Q4_K_M.** It is the fastest of the high-quality options, the smallest, and it measured best. Do not assume Q8_0 is the safe choice on this architecture.

## The model was trained for 131k, not 32k

`willitfit.py` on the Q4_K_M file: 1.67 GB of weights, 8 KiB of KV per token, 5.53 GB left for cache after overhead, so memory allows about 674,000 tokens. The config says `max_position_embeddings: 131072`.

So 8 GB holds the model's full trained window. The limit is time, not memory: at 450 tok/s prefill, a 131k prompt costs roughly five minutes before the first token. Anyone claiming 8 GB cannot hold long context is measuring the wrong thing.

## Recall holds at 8k

`needle.py`, a random eight-character code planted at 15% and 85% depth: **2 of 2 recalled**, on prompts of 7,199 and 8,273 tokens, 25 to 28 seconds to first token, 22 to 24 tok/s decode.

Two depths is not a recall curve. It says the window is real at 8k, not that it holds at 120k.

## A 2.6B model passes 5 of 5 small coding tasks

`agentbench.py`, five tasks in throwaway directories: print a fixed string, sum integers from a file, fix an off-by-one, reverse a string, read a key from JSON. **5 of 5.**

**Correction, published rather than quietly replaced.** The first run scored 3 of 5 and that number stood for about ten minutes. The failures were mine. The tasks referred to files without showing their contents, and the model has no tools, so it did the only thing that made sense:

```
<|tool_call_start|>[read(path='buggy.py')]<|tool_call_end|>
```

Once each fixture's contents went into the prompt, all five passed. The phantom tool call is still a real behavior worth knowing, and it tells you something about this tier: asked to work on a file it cannot see, a 2.6B model tries to read it and then stops generating. But it was a defect in the benchmark, not in the model, and the benchmark is the thing that had to change.

Receipt: `receipts/agentbench-m1-8gb-20261213T054826Z.json`.

## What does not work

`-ctk f8_e4m3 -ctv f8_e4m3` aborts at load on Metal:

```
src/ggml-backend.cpp:1372: pre-allocated tensor (cache_k_l2 (view)) in a buffer (MTL0) that cannot run the operation (SET_ROWS)
```

Reported upstream in [llama.cpp #32270](https://github.com/ggml-org/llama.cpp/issues/32270#issuecomment-7665653602) with no draft model attached, which narrows it to the KV type alone. `q8_0` KV works on the same build, so that is the workaround for anyone on 8 GB.

## Reproduce it

```bash
./run-local.sh                      # serves the measured config on 127.0.0.1:8080
python3 labrun.py --smoke --model lfm2.5-2.6b
python3 labrun.py --model lfm2.5-2.6b --hardware "Apple M1 8GB" \
  --engine "llama.cpp 1.1.1 Metal" --contexts 8192 16384 32768 \
  --repeats 2 --concurrency 1 2 --out receipts --label my-run
```

## Next

- Quantization ladder on this card: Q4_0 vs Q4_K_M vs Q5_K_M vs Q8_0, quality by KL and speed by receipt.
- The same model on 16 GB and 24 GB hardware, to find where the tier changes.
- MI300X campaign, when the AMD credits land.
