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
| 7,570 | **27.59 tok/s** [26.75-28.42] | 326.7 tok/s | 23.2 s |
| 15,130 | 26.16 tok/s [26.11-26.20] | 308.8 tok/s | 49.0 s |
| 30,741 | 22.37 tok/s [22.35-22.38] | 265.7 tok/s | **115.7 s** |

Receipt: `m1-8gb-clean-20261213T060647Z`.

**Correction.** The first version of this table was contaminated by the server's prompt cache. The prompt salt did not include the context, so the 16k prompt was an exact prefix of the 8k prompt and the server reused it. That version reported prefill *rising* with context, 332 to 531 tok/s, and I explained it as batch chunking. It was cache reuse. With the context in the salt, prefill falls monotonically and TTFT scales linearly, which is what the hardware should do.

The answer for anyone using this: long context is usable if you read one document once. It is not usable for an agent that re-reads its context every turn, because the first token costs nearly two minutes at 30k.

## Concurrency collapses at long context

| Prompt size | 1 stream | 2 streams |
|---|---|---|
| 1.8k | 21.67 tok/s | 21.09 tok/s |
| 8k | 27.40 tok/s | **8.89 tok/s** |

Two measurements that disagree because they used different prompt sizes, which is the finding. At a short prompt the aggregate is flat: the second stream costs nothing and gains nothing. At an 8k prompt, two streams take three times longer in total than one. The machine is not sharing bandwidth at that size, it is swapping.

So "each stream gets half the speed" was too generous, and it was measured at the wrong size. At a realistic agent context the second stream is a stall, not a split.

Receipts: `m1-8gb-lfm25-qadq4-20261213T032721Z` (1.8k), `m1-8gb-clean-20261213T060647Z` (8k).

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

Receipt: `receipts/conform-m1-8gb-strict-20261213T060711Z.json`. Two of these checks used to return pass unconditionally, including the usage block; the receipt above is from the version where they can fail.

A 2.6B model on 8 GB issues correct tool calls, including two in parallel, and it declines when nothing needs calling. That is enough to drive an agent on narrow, single-step tasks. What 14B buys is not tool calling, it is planning across many steps without losing the thread.

## Quantization ladder

Same flags for every row: `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, three repetitions. Perplexity on wikitext-2 test, 32 chunks of 512 tokens, default KV. Every file's sha256 was checked against the Hugging Face object hash before measuring.

| Quant | Size | Decode | Perplexity |
|---|---|---|---|
| Q4_K_M | 1.55 GiB | 29.78 ± 1.28 tok/s | **37.94 ± 1.63** |
| QAD-Q4_0 | 1.48 GiB | **30.23 ± 0.17 tok/s** | 39.80 ± 1.69 |
| Q8_0 | 2.67 GiB | 19.24 ± 0.11 tok/s | **45.96 ± 2.05** |
| Q5_K_M | 1.80 GiB | 26.43 ± 0.84 tok/s | 47.03 ± 2.10 |

**Q8_0 is 21% worse on perplexity than Q4_K_M, and it is also 36% slower.** That is backwards from what higher bits are supposed to buy, the gap is eleven times the reported error, and the files are verified intact against the publisher's hashes. So it is not a bad download.

### Chasing it down

Seven files measured on wikitext-2 test, 32 chunks of 512 tokens, one command, every row logged:

| Weights | Perplexity |
|---|---|
| Q4_K_M, quantized here from F16 | **37.69 ± 1.61** |
| Q4_K_M, published | **37.94 ± 1.63** |
| QAD-Q4_0, published | 39.80 ± 1.69 |
| Q8_0, published | 45.96 ± 2.05 |
| F16, full precision | 46.41 ± 2.07 |
| Q6_K, quantized here from F16 | 46.65 ± 2.08 |
| Q5_K_M, published | 47.03 ± 2.10 |

Receipts: `receipts/perplexity-ladder-20261213T201926Z/`, one log per row plus `ladder.json` with the sha256 of each log and each model file. F16 ran on the CPU because 5.4 GB of weights do not fit on the GPU beside the context.

**What the table says.** It is not that high precision is worse than low precision. It is that **only four-bit files score well**, and Q5_K_M, a K-quant with more bits than Q4_K_M, is the worst file in the set. The moment the representation goes above four bits the model loses about four perplexity points and never gets them back, through five bits, six, eight and sixteen.

**Five explanations tested and eliminated**, each with a measurement:

- *The published file is corrupt.* Quantizing Q8_0 here from the publisher's own F16 produces a **byte-identical file**, same sha256. Quantizing Q4_K_M from the same source reproduces their 37.94 within 0.7 percent.
- *Quantized KV cache.* Same file, default cache 45.957, `q8_0` cache 45.979. The cache moves perplexity by a hundredth of the error bar.
- *A Metal kernel bug.* Both files ran on the CPU with no GPU at all and returned the same numbers to four decimal places.
- *Flash attention.* With `-fa off`, Q8_0 gives 45.955 and Q4_K_M gives 37.934 against 45.957 and 37.937 with it on.
- *Text-specific luck.* On wikitext-2 valid the gap narrows but holds: 40.33 for Q4_K_M against 46.36 for Q8_0.

Model metadata is identical across the files, tensor shapes are identical, and the per-chunk loss shows a uniform fifteen percent deficit from the second chunk onward rather than a handful of catastrophic windows.

**Mechanism: unresolved, and the dose response is the clue.** A uniform gap that grows with sequence position, in a hybrid architecture with convolution layers that carry state forward, points at accumulated error in the recurrent path rather than a single bad tensor. Why four-bit coarsening would suppress that and five-bit would not is a question this page cannot answer yet, and I would rather write that down than invent a reason.

What it means for anyone on this hardware: **use Q4_K_M.** It is the fastest of the high-quality options, the smallest, and it measured best. Do not assume Q8_0 is the safe choice on this architecture, and do not assume the ladder is monotonic anywhere else either until you have measured it.

## The model was trained for 131k, not 32k

`willitfit.py` on the Q4_K_M file: 1.67 GB of weights, 8 KiB of KV per token, 5.53 GB left for cache after overhead, so memory allows about 674,000 tokens. The config says `max_position_embeddings: 131072`.

So 8 GB holds the model's full trained window. The limit is time, not memory, and the measured cost is worse than a prose estimate: at the 273 tok/s measured up to 32k, a 131k prompt is eight minutes before the first token, and at the 148 tok/s measured at 124k it is fifteen. Anyone claiming 8 GB cannot hold long context is measuring the wrong thing.

One more discrepancy worth recording. llama.cpp clamps the window to `n_ctx_train (128000)` and warns that the request exceeds the trained range, so the effective ceiling is 128,000 tokens, not the 131,072 in the config. A 128,881-token request was rejected outright. Plan against 124,000.

## Recall is steady at 8k and 16k, flips at 32k, and lands one of two at 124k

`needle.py`, a random eight-character code planted at three depths in a prompt of log-shaped filler, all on the fixed harness:

| Window | Recalled | Samples | Prompt tokens | Time to first token | Prefill |
|---|---|---|---|---|---|
| 8k | 3 of 3 | depth 0.15, 0.5, 0.85 | 7,914 to 7,915 | 28 to 29 s | 273 to 277 tok/s |
| 16k | 2 of 2 | depth 0.15, 0.85 | 14,404 to 15,915 | 52 to 58 s | 273 to 276 |
| 32k | 4 of 5 | depth 0.15 twice, 0.5, 0.85 twice | 29,131 to 34,863 | 105 to 149 s | 233 to 276 |
| 124k | 1 of 2 | depth 0.5, 0.85 | 122,686 and 127,839 | 828 and 890 s | 144 to 148 |

Read the counts before the percentages. These are three to five samples per window, and the model is not deterministic even at temperature zero, so a single flip changes the story. What survives that caveat:

Recall held at every sample up to 16k. At 32k it failed two of five, both on the two longest prompts in the set, and a repeat of the same depths passed three of three. At 124k it passed once and failed once, and the failure was the shallower of the two placements.

So the window allocates to 124k and the model can sometimes use it. It does not reliably use it. Anyone depending on a code planted 60,000 tokens back should test their own case rather than trust a window size, and anyone quoting this page should quote the sample counts with it.

Prefill is the clean measurement, because every sample averages over tens of thousands of tokens: it holds near 270 tok/s to 32k, then drops to about 146 at 124k. That is attention cost over a long cache, not memory pressure. The cache is under a gigabyte at 124k and the machine has room for it. Long context on this hardware costs minutes, not bytes.

Decode from these runs is not worth quoting. Each sample generates only about ninety tokens, enough for the model to restate the prompt and then answer, and the per-sample rates ranged from 12 to 25 tok/s with no clean ordering by window. Use the decode figures in `m1-8gb-clean-20261213T060647Z` instead, which come from long generations on a fixed prompt.

Receipts: `receipts/needle-m1-8gb-8192-20261213T063018Z.json`, `-16384-20261213T063242Z`, `-32768-20261213T063753Z`, `-32k-full-20261213T071354Z`, `-124k-20261213T074321Z`.

## Correction: the first recall number was measuring the token budget

An earlier version of this page claimed **2 of 2 at 8k**. That number was produced by a defect in the harness, not by the model.

`needle.py` asked for at most 64 tokens. On a three-word prompt with a known code, the model answered correctly and reported `completion_tokens: 86`. It spends about eighty tokens restating the document before it emits an eight-character code. So the answer never fit in the budget, and generation was cut off mid-sentence at `The user has provided a long list of...`. The earlier passes were the two runs where the preamble happened to run short.

The score was measuring `max_tokens`, not the context window. The default is now 256, every receipt records `max_tokens`, and the table above was produced after the fix. The receipts from the broken era stay committed next to the good ones so the two are distinguishable. They are the four files whose receipt records no `max_tokens`, starting with `receipts/needle-m1-8gb-8k-20261213T062603Z.json` and including the one 128k request the server rejected for exceeding the window.

## Thread count does nothing once the model is on the GPU

Nine server configurations, same 2,048-token prompt, same 256-token answer, three runs each, medians:

| Server flag | Decode | Prefill |
|---|---|---|
| `-t 1` | 32.01 tok/s | 361.9 tok/s |
| `-t 2` | 32.17 | 362.9 |
| `-t 4` | 32.09 | 361.8 |
| `-t 6` | 31.42 | 357.5 |
| `-t 8` | 32.08 | 360.0 |
| `-ub 256` | 32.05 | 380.3 |
| `-ub 512` | 32.13 | 363.1 |
| `-ub 1024` | 32.10 | 340.4 |
| `-ub 2048` | 31.77 | 315.7 |

Decode moves less than three percent between one thread and eight. With `-ngl 99` every layer sits on the Metal GPU, so `-t` only governs the host side, and the host is not the bottleneck. Most thread-count advice dates from the CPU-only era and does not apply here.

Batch size moved prefill from 316 to 380 tok/s and the ordering is monotonic in `-ub`, but the prompts were also not the same length (1,795 to 1,910 tokens across configs), so some of that is fixed cost amortized over a longer prompt rather than a real tuning win. Not worth tuning on this hardware.

## What fraction of peak bandwidth the machine actually reaches

68.25 GB/s divided by the 1.59 GB model is 42.9 tok/s at 100 percent of bandwidth. The measured 32.09 at a 1,910-token prompt is **75 percent**. At 30,741 tokens, 27.59 tok/s is **64 percent**. The gap between those two is KV cache reads growing with context.

That fraction is a property of llama.cpp on this chip, not a constant of nature. Applying it to other hardware is where careless arithmetic goes wrong, and the same arithmetic suggests why: a published GB10 measurement of 8.97 tok/s on a 32B model, if that model is 18.5 GB at 4-bit, implies about 61 percent of its 273 GB/s. A different engine on a different stack reaching a different fraction of peak is a software result, not a law about silicon.

## A 2.6B model passes 5 of 5 small coding tasks

`agentbench.py`, five tasks in throwaway directories: print a fixed string, sum integers from a file, fix an off-by-one, reverse a string, read a key from JSON. **5 of 5.**

**Correction, published rather than quietly replaced.** The first run scored 3 of 5 and that number stood for about ten minutes. The failures were mine. The tasks referred to files without showing their contents, and the model has no tools, so it did the only thing that made sense:

```
<|tool_call_start|>[read(path='buggy.py')]<|tool_call_end|>
```

Once each fixture's contents went into the prompt, all five passed. The phantom tool call is still a real behavior worth knowing, and it tells you something about this tier: asked to work on a file it cannot see, a 2.6B model tries to read it and then stops generating. But it was a defect in the benchmark, not in the model, and the benchmark is the thing that had to change.

Receipt: `receipts/agentbench-m1-8gb-strict-20261213T060821Z.json`. The run executes generated code, so it now requires `--allow-exec`, scrubs the environment, and runs in its own session.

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
