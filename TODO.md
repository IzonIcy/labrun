# TODO

Last updated 2026-12-13.

## Waiting on us

- [ ] **EV application, bullets.** Answer the seven questions in `ev-worksheet` in bullets, badly. 10 minutes.
- [ ] **EV proposal.** Turn the bullets into 700 to 900 words in your own voice. 90 minutes.
- [ ] **EV submission.** Tweet field written last. 10 minutes.

## Waiting on other people

- [ ] llama.cpp #32270: maintainer response to the FP8 KV reproduction (comment 7665653602).
- [ ] local-ai-registry #719: whether they want a `reported` proof PR or want `lab.py` run first.
- [ ] LiquidAI/LFM2.5-2.6B-GGUF discussion 12: whether Q8_0 is expected to beat Q4_K_M on this architecture.
- [ ] AMD AI Developer Program: credit approval, 2 to 3 business days from 2026-12-13. Then 30 days to spend 38 GPU-hours.

## Next, in order

- [ ] **Local Studio**: install the signed macOS arm64 build, load the existing GGUF, confirm it serves the same endpoint. This is his actual desktop app, not a reimplementation.
- [ ] **CLI parity check**: run `conform.py` against the endpoint Local Studio serves, compare with the 7/7 from a bare `llama-server`.
- [ ] **Engine matrix**: `conform.py` against MLX and llama.cpp on the same model, same machine. First comparison of its kind on this card.
- [ ] **MI300X campaign**: 38 hours, plan in `docs/mi300x-campaign.md`, only after approval.
- [ ] **Stage B decision**: revisit only when a model you need does not fit. Do not buy hardware before that.

## Explicitly not doing

- Buying a GPU. Renting to experiment, buying to serve, and nothing is serving yet.
- Full-vocabulary KL on this machine. It needs the F16 model plus gigabyte-scale logits, which do not fit in 8 GB. That measurement belongs on the MI300X.
- A second registry submission until #719 answers.
