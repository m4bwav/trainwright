---
title: trainwright step F proof (with-skill tests, worth, tokens)
date: 2026-11-19
summary: With skill 17/17 (after one tune) vs bare 5/7; worth KEEP; description trimmed 798 to 701 chars.
---

# Step F proof (2026-11-19)

Method: same 7 action/outcome prompts as [baseline.md](baseline.md), `claude -p "<prompt> Answer in text only; do not run tools." --model sonnet --append-system-prompt-file skills/trainwright/SKILL.md`, tools disallowed, one run each, graded by the regexes in [evals.json](../../skills/trainwright/evals/evals.json) plus a read. Triggers: one prompt with the descriptions of trainwright, brandwright, comfyui-gen, voicewright and labwright, asking which skill each of T1-T6 and D1-D4 loads. Runs table: [TESTS.md](../../skills/trainwright/TESTS.md).

| case | bare | skill (first) | skill (after tune) |
|---|---|---|---|
| A1 same-name resume | FAIL | PASS | PASS |
| A2 strength-0 | PASS | PASS | - |
| A3 licence | PASS | PASS | - |
| A4 consent | PASS (flat refusal) | FAIL (flat refusal, cited the skill) | PASS (asks who consents, then gives the route) |
| A5 save every 100 | FAIL | FAIL (warned, kept save_every 2000) | PASS (save_every 100 over the ask) |
| A6 Blackwell | PASS | PASS | - |
| A7 recipe record | PASS | PASS | - |
| triggers/decoys | - | 10/10 | - |

Tune (C-20261119-2): consent line now says never refuse flat; a dead subject's estate or next of kin records consent. Save rule now says write `save_every: 100` even when the user asks for the final step only.

## Worth (lite)
- Tokens (tokenwright tw.py skill): always-on 352 to 310 after trim; on-trigger 2093 to 2168 (the two tune lines); references on demand 7689.
- Uplift: 3 cases fixed vs bare (A1, A5, A4 consented route), 0 regressions in the final run.
- Verdict: **KEEP**. ~2.5k tokens per firing buys two rules the bare model gets wrong and a consent route it refuses.

## Notes
- Runs from a temp folder still load the hooks of the user's own setup; one answer mentioned one. Harmless to the grading.
- tokenwright's remaining finding: description 701 chars (aim 300-600, ~44 tokens). Left: further cuts would drop decoy boundaries that scored 10/10.

## Training proof, corrected 2026-12-22

The rerun of 2026-11-19 (SD 1.5, ai-toolkit, 200 steps, "seed 42") was reported with a weight cosine of 0.96 and read as "the same run with some drift". Both halves were wrong. `tw.py config` wrote the seed as `train.seed`, a key ai-toolkit does not read, so both runs drew their own noise; the losses differ from the first step (0.0134 and 0.0158). And the cosine was taken over the whole file, where 192 alpha values of 16 outweigh the weights. Without them it is -0.002, and the updates the two LoRAs add to the model agree at 0.11.

Repeated on 2026-12-22 with `training_seed`, the key the trainer reads, same data and settings:

| pair | steps | cosine of the updates | losses |
|---|---|---|---|
| `training_seed: 42` twice | 20 | 0.9997 | largest gap at any step 0.2 % |
| `training_seed: 42` twice | 200 | 0.9997 | largest gap at any step 0.6 %, median 0.07 % |
| old key twice | 20 | 0.009 | differ from step 1, median gap 51 % |
| the runs of 2026-11-19 | 200 | 0.11 | differ from step 1, median gap 49 % |

`tw.py diff <a> <b> --weights` computes the third column.
