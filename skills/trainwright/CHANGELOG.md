# Changelog: trainwright

Every change to [SKILL.md](SKILL.md) and its companions, newest first, each with the reason. Reasons cite findings in [RESEARCH.md](RESEARCH.md) (`R-`), lessons in [LEARNINGS.md](LEARNINGS.md) (`L-`), and test runs in [TESTS.md](TESTS.md) (`T-`). State in `evergreen.json`. Protocol: [MAINTENANCE.md](MAINTENANCE.md). Released versions: `CHANGELOG.md` in the repository root.

Entry shape: `### C-YYYYMMDD-n · date · one-line summary`, then `because:` (IDs or "user request"), `files:` (file and section), and a sentence on what changed. Cite section headings, not line numbers.

### C-20261225-2 · 2026-12-25 · merge works on image LoRAs (0.8.0)
- because: R-20261225-2; 0.7.0 could record inputs of text models only
- files: comfyui/trainwright_nodes/__init__.py (`TrainwrightLoraInputs`), scripts/tw.py (`merge` checks whose inputs a file holds), scripts/lora_inputs.py (writes the name), references/ship.md (LoRAs), tests/test_known_answers.py, tests/test_tw.py
- The advice is to load image LoRAs at 0.7 first and to merge when one still loses its effect: on the held-out trio 0.7 was as good, in an independent run better.

### C-20261225-1 · 2026-12-25 · merge: several LoRAs in one file without one wiping out the other (0.7.0)
- because: R-20261225-1; the skill had no word on using two LoRAs at once, and adding them up can wipe one of them out
- files: scripts/tw.py (merge), scripts/lora_inputs.py (new), SKILL.md (verbs, The loop), references/ship.md (LoRAs), README.md, tests/test_tw.py
- `merge` fits each layer on recorded inputs with a finite-time flow that starts at the plain sum; `--sum` writes the plain sum. `lora_inputs.py` records the inputs from 32 prompts.
- verified: T-20261225-1

### C-20261222-5 · 2026-12-22 · the help explains every command (0.6.1)
- because: an agent that starts with `tw.py --help` saw 12 names and had to guess, or read the whole skill.
- files: skills/trainwright/scripts/tw.py, tests/test_help.py (new), version fields
- `tw.py --help` says what each of its 12 commands does. Before, it only listed their names.

### C-20261222-4 · 2026-12-22 · records, eval cases and source list in the shape the tools read
- because: L-026; the lint named 31 faults (21 lessons it could not find, one finding id used twice, no decoys, no search plan by track), and no claim had been opened since 2026-11-19
- files: RESEARCH.md, CHANGELOG.md, LEARNINGS.md, LEARNINGS-ARCHIVE.md, TESTS.md, evergreen.json, harvest.json, evals/evals.json
- Lessons have a trigger, a hypothesis and a rule, and the wrong one about reruns is retired. The PocketRL finding is now R-20261216-3. Claims are reworded to what the sources say today, with a date each. Changes of December that had no entry have one. Eval cases carry their evidence; new ones ask about selling a LoRA and about a rerun.
- verified: `lint`, `links`, `trigger-lint` and `harvest lint` of the evergreen plugin; the model suite is owed

### C-20261222-3 · 2026-12-22 · every page against the current trainers; a page on licences
- because: R-20261222-2, R-20261222-4, R-20261222-5, R-20261222-6, R-20261222-7, R-20261222-8, R-20261222-9
- files: SKILL.md, references/licences.md (new), references/image.md, video.md, voice.md, llm.md, eval.md, ship.md, hardware.md
- Tables say which base fits 16 GB by measurement and which only by the maker's figure. The route into Ollama no longer ends in `ADAPTER`, which fails since 0.34.1. The recipe-to-flag tables name the scripts and modules of sd-scripts and musubi-tuner, the voice page says what VoxCPM ignores, the text page where trainers cut long examples. Two new rules in SKILL.md: settings live in the recipe, and every trainer proves once that a rerun repeats.
- verified: every flag, key and script name looked up in the trainers' source; every address opened, except three Reddit threads and one page of skillsmp.com that refuse automated reading; every command of the README and SKILL.md run in an empty folder; no model run

### C-20261222-2 · 2026-12-22 · the script writes what ai-toolkit reads, keeps the record itself, and compares runs
- because: R-20261222-2, R-20261222-3, R-20261222-6, R-20261222-10, L-022, L-023, L-024, L-025
- files: scripts/tw.py, comfyui/trainwright_nodes/__init__.py, tests/test_known_answers.py
- `config` writes `training_seed`, takes quantization, timestep type and scheduler from the trainer's own default for each of its 66 models, merges `config.extra` and stores what it chose. `hash --into` fills the recipe. `run` starts any trainer behind the gates and records command, log, exit code, config hash and commit. `rerun --steps` makes a smoke copy. `diff --weights` compares the updates of two LoRAs. `check` knows the licences of common bases, refuses files that are not in the manifest and a base that changed. `shrink` works on large layers in seconds. The job node refuses job files the network could have written.
- verified: T-20261222-1

### C-20261222-1 · 2026-12-22 · block swap for LoRAs: one way only, and when it pays
- because: R-20261222-1
- files: references/hardware.md (Memory levers), references/image.md, references/video.md
- A LoRA's base is frozen, so its blocks need no copy back: `--block_swap_h2d_only` in both kohya trainers, `layer_offloading` in ai-toolkit.

### C-20261216-3 · 2026-12-16 · LoGRA row
- because: R-20261216-2
- files: references/llm.md (Trainer choice)
- Full-weight RL with gradient sketches, listed as not measured on 16 GB.

### C-20261216-2 · 2026-12-16 · score a quant by KL against the unquantized model
- because: R-20261216-1
- files: references/eval.md (LLMs)
- Mean KL on a fixed text replaces reading a few prompts; loops and cut-offs are still counted.

### C-20261216-1 · 2026-12-16 · PocketRL row; plan before launching GPU runs
- because: R-20261216-3
- files: references/llm.md (Trainer choice), SKILL.md (Rules that change outcomes), RESEARCH.md
- Adds the PocketRL fit row and a rule to write the decision rule, the needed runs and the interim stopping points before launching, with the longest needed job started first.

### C-20261215-1 · 2026-12-15 · try reference editing before a character LoRA
- because: R-20261214-2
- files: references/image.md (Base and trainer)
- A turnaround sheet and a pose picture in an image-edit model often do the job without training.

### C-20261214-1 · 2026-12-14 · find watermarks before training
- because: R-20261214-1, L-011
- files: references/image.md (Datasets)
- A detect-only pass with an open-vocabulary detector, large boxes rejected, every hit read by eye.

### C-20261212-2 · 2026-12-12 · shrink skips ranks above the source rank
- because: a rank above the source wrote a file larger than the source
- files: scripts/tw.py (shrink), tests/test_tw.py
- Such ranks are listed under `skipped_ranks`; an unreadable file gives a clean error.

### C-20261212-1 · 2026-12-12 · LoRA rank shrink; failure-look caption rule
- because: two Reddit posts, https://www.reddit.com/comments/1yhjkg3/ (turbo LoRAs at rank 1) and https://www.reddit.com/comments/1yhsoqu/ (a LoRA of old text-to-video failures)
- files: SKILL.md (verbs, The loop), scripts/tw.py (shrink), references/ship.md (LoRAs), references/video.md (Pitfalls)
- New `shrink` verb truncates a trained LoRA by SVD to chosen ranks and reports size and reconstruction error; video.md gains the caption-the-intent rule for failure-look style LoRAs.

### C-20261201-1 · 2026-12-01 · per-attribute slice report and one-attribute pairs
- because: AVODDiag (humansensinglab, ECCV 2026), https://github.com/humansensinglab/AVODDiag
- files: SKILL.md (verbs, The loop), scripts/tw.py (slices)
- New `slices` verb flags attribute values whose Wilson upper bound is below the overall rate; sheets are built as one-attribute pairs.

### C-20261121-1 · 2026-11-21 · LLM eval honesty: loss floor, eval-setup match, answer-token scoring, paired compare
- because: Cohen, 50 ML Projects to Understand LLMs (2025), ch. 4
- files: references/eval.md (LLMs), references/llm.md (Pitfalls), SKILL.md (verbs), scripts/tw.py (record --vocab, diff, compare)
- `record` warns LOSS-AT-CHANCE, `diff` refuses EVAL-MISMATCH, new `compare --paired` (exact McNemar, Bonferroni, indicative under 200 items, EVAL-NAN).

### C-20261119-2 · 2026-11-19 · consent route for the dead, save every 100 even against the user's ask
- because: T-20261119-2
- files: SKILL.md (The loop, Rules that change outcomes, description)
- Never refuse a clone flat: the estate or next of kin records consent. `save_every: 100` is written even when only the final step is asked for. Description cut from 798 to 701 characters.

### C-20261119-1 · 2026-11-19 · 0.1.0: created as an evergreen unit
- because: user request, R-20261119-1, R-20261119-2, R-20261119-3
- files: SKILL.md, references/ (image, video, voice, llm, eval, ship, hardware), scripts/tw.py, RESEARCH.md, LEARNINGS.md, TESTS.md, evergreen.json, harvest.json, evals/evals.json
- Initial version. Tier `fast`, interval 14 days. Core rules (same-name resume, save every 100 and pick early) kept because the bare baseline failed them.
