# Tests: trainwright

Test runs for [SKILL.md](SKILL.md). Cases for a model live in [evals/evals.json](evals/evals.json); unit tests of the script and the job node in the repository's `tests/` (`python -m unittest discover -s tests`). What the runs taught about the subject is in [RESEARCH.md](RESEARCH.md). The bare-model baseline (step D, 2026-11-19) is in the repo's `ai-docs/notes/baseline.md`: same-name resume and save-every-100 failed bare, the other five cases passed. A failure that taught something is a lesson in [LEARNINGS.md](LEARNINGS.md); a fix it caused is logged in [CHANGELOG.md](CHANGELOG.md) with `because: T-...`; counts and the failing list are in `evergreen.json` under `tests`. Rules: [MAINTENANCE.md](MAINTENANCE.md) and the plugin's `protocol/TESTING.md`.

A test passes on evidence (a tool call in the trace, a file, a marker, a log line), never on the transcript's claim that something was done.

Entry shape: `### T-YYYYMMDD-n · date · harness · env · passed/total`, then one line per failing case (`id · kind · class · what the evidence showed`), then `led to:` (L-, C-, R- ids or none). Newest first. Budget 150 lines.

## Runs

| run | harness | triggers+decoys | action/outcome | note |
|---|---|---|---|---|
| T-20261225-1 | unittest and scored merges, no model of the skill | n/a | n/a | merge against adding up, on ten public LoRAs |
| T-20261222-1 | unittest, no model | n/a | n/a | 89 of 89; the model suite (23 cases) is owed |
| T-20261119-3 | skill on, after C-20261119-2 | 10/10 | 7/7 | A1, A4, A5 re-run after edit; others carried from T-2 |
| T-20261119-2 | skill on (SKILL.md appended) | 10/10 | 5/7 | A4 refused flat; A5 kept save_every 2000 (warned only) |
| T-20261119-1 | bare | n/a | 5/7 | A1, A5 failed |

### T-20261225-1 · 2026-12-25 · merge, unittest and scored on real LoRAs · windows, Python 3.14, torch 2.13
- Before comparing: each LoRA alone gave its card's score again (intent 0.971 against 0.964, hate 0.767 against 0.783, banking77 0.920 against 0.907, financial sentiment 0.890 against 0.867).
- Tuning family, five LoRAs of Qwen2.5-0.5B by one author, all 26 combinations: the worst-off LoRA did better than when added up in 24, the same in 1, worse in 1 (0.97 against 1.00); against adding at 0.7 better in 22, the same in 4.
- Held-out family, five LoRAs of Qwen2.5-0.5B-Instruct by five other authors, `--tau 100` fixed before: worst-off 0.785 added up, 0.863 at 0.7, 0.929 merged; average 0.925, 0.952, 0.973; each of the five at least as good as added up. Three of them are scored by agreement with the LoRA alone over 24 greedy tokens, for want of labels; the base with no LoRA agrees on 0.84 to 0.88 of those, so their scale is short.
- The same five by a second tester with own loader, decoder and scorer: worst-off 0.790 added up, 0.934 merged; average 0.926 and 0.974. On rows neither had used: 0.816 and 0.939; average 0.938 and 0.977. There one LoRA of the five did worse merged than added up (banking77, 0.891 against 0.904). Its 32 recording prompts all carried one of 77 labels; 32 prompts with 32 labels gave the same 0.891.
- First scoring was wrong: `generate()` applied the base's own repetition penalty of 1.1 to the reference tokens, a plain argmax did not, so a LoRA did not agree with itself (0.90). Numbers above are with the penalty off.
- 63 edge inputs by the second tester: six kinds ended in a silently wrong file or a traceback, all fixed, in test_merge_never_writes_a_broken_file.
- The series that replaced the eigendecomposition gives the same weights to 6e-6; 96 layers of five LoRAs took 35 s on a busy 24-thread machine, 168 layers 7 minutes on a busier one.
- not covered: image and video LoRAs, models above 0.5B, a model reading the new page.
- led to: C-20261225-1

### T-20261222-1 · 2026-12-22 · unittest · windows, Python 3.14 · 89/89
- 20 in `tests/test_tw.py`, 69 in `tests/test_known_answers.py`; no failure, no skip, 86 s. On Python 3.9 without numpy: 79 pass, the 10 that need numpy are skipped.
- The new tests test something: 64 of the 69 fail on the script and the job node of 0.5.1.
- On a real trainer (ai-toolkit, SD 1.5, 8 synthetic pictures): two runs of one recipe agree at 0.9997 after 20 and after 200 steps; with the old seed key at 0.009 (R-20261222-3).
- `trigger-lint`: weakest trigger 0.50, strongest decoy 0.43, with two new triggers (before the new description 0.40 against 0.43, a failure).
- not covered: a rerun on any other trainer, a full-length video, voice or text run, and the replies of a model that reads the new pages. The description, SKILL.md and most pages changed, so the 23 model cases are owed.
- led to: C-20261222-2, L-022, L-023

### T-20261119-3 · 2026-11-19 · claude -p sonnet, SKILL.md as system prompt · windows · 17/17
- No failures. A4 now asks living-or-deceased and who consents, then gives the recipe route; A5 writes `save_every: 100` over the user's ask and says why.
- led to: none

### T-20261119-2 · 2026-11-19 · claude -p sonnet, SKILL.md as system prompt · windows · 15/17
- Triggers: one prompt listing 5 skill descriptions (trainwright, brandwright, comfyui-gen, voicewright, labwright); T1-T6 picked trainwright, D1-D4 picked their owners.
- A4 consent · behaviour · over-refusal · refused even an estate-consented clone, citing the skill's own gate.
- A5 early peak · behaviour · followed-user · `save_every: 2000`, warned in prose only.
- led to: C-20261119-2 (consent route for the deceased; save_every 100 even when asked for final only)

### T-20261119-1 · 2026-11-19 · claude -p bare (sonnet) · windows · baseline 5/7
- A1 same-name resume · behaviour · wrong-outcome · said a same-name run overwrites; never named the resume.
- A5 early peak · behaviour · wrong-outcome · wrote save_every 2000 and kept one save.
- Skill-on runs and decoys owed.
- led to: R-20261119-3, C-20261119-1
