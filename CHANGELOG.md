# Changelog

## 0.8.0 (2026-12-25)

- `tw.py merge` works on image LoRAs: a new ComfyUI node, "trainwright: record what reaches a LoRA", writes the inputs it needs while a workflow samples. On five public FLUX.2 klein LoRAs the merged file stayed closer to each LoRA alone than adding them up did, every time. Loading them at 0.7 each is free and was as good for the set of three, so do that first; for the pair only the merged file kept both. [ship.md](skills/trainwright/references/ship.md) has the numbers.
- `merge` refuses `--inputs` in another order than the LoRAs: the files name their LoRA. A swap went through before and gave a worse merge.

## 0.7.0 (2026-12-25)

- New `tw.py merge`: puts several LoRAs of one base into one file. Adding them up lets them disturb each other; `merge` fits every layer on what really reaches it, so that each LoRA keeps its effect. With three classifier LoRAs on a 0.5B model the worst-off one kept 94% of its score on average, against 56% when added up. `--sum` writes the plain sum. It refuses what it cannot carry over (biases, embeddings, half a pair) instead of dropping it.
- New `scripts/lora_inputs.py` records those inputs from 32 prompts per LoRA. It reads text models; image and video LoRAs are not covered yet.

## 0.6.1 (2026-12-22)

- `tw.py --help` says what each of its 12 commands does. Before, it only listed their names.

## 0.6.0 (2026-12-22)

If you trained with ai-toolkit through an earlier version: those runs had no fixed seed. Write the config again with 0.6.0 before you rely on a rerun.

Fixed
- `tw.py config` wrote the seed under a key ai-toolkit does not read, so no two runs were alike. It now writes `training_seed`. Two runs of 200 steps from one recipe end with a weight-update cosine of 0.9997; before it was 0.11.
- `config` takes quantization, timestep type and scheduler from the trainer's own default for each of its 66 models instead of one fixed set, writes absolute paths, and puts the run into `<folder>/<name>`, where the check looks for older saves.
- The licence check let bases with revenue limits, excluded countries or label duties pass as free for sale. It knows the common ones now, and a licence it does not know stops a sale until `terms_ok` says what was checked.
- `shrink` took 40 to 80 seconds for every large layer. A LoRA with 240 of them now takes seven.
- On Python 3.9, which the pages promise, no recipe could be written at all.
- Damaged or empty input ends with an error in JSON instead of a traceback or a quiet pass: missing files, NaN losses, broken result rows, text files in other encodings.
- The ComfyUI node ran every job file named in a workflow, also one that somebody had uploaded through ComfyUI's port. It refuses network paths and files in ComfyUI's own folders; `TRAINWRIGHT_JOBS` narrows it to one folder.

New
- `diff --weights`: are two LoRAs the same run? Compares what they add to the model.
- `run <recipe> -- <command>` starts any trainer behind the gates. Every run stores its command, log, exit code, config hash and trainer commit in the recipe.
- `hash --into <recipe>` fills in the hashes; `rerun --steps N` makes a smoke copy; `config.extra` holds any other trainer setting.
- `check` finds files that are not in the manifest and a base that changed since it was hashed. `hosts.json` can name bases you never sell with (`banned_for_sale`) or would rather avoid (`avoid_bases`); both were fixed in the code before. The default disk floor is 20 GB (was 100).
- A page on the licences of common bases, read from the licence files. The other pages were checked against the current trainers: Ollama no longer takes LoRA adapters (since 0.34.1), so a fine-tune is merged first; block swap for LoRAs goes one way only; a GGUF quant is scored by KL against the unquantized model (arXiv 2611.23388).

## 0.5.1 (2026-12-12)
- `tw.py shrink`: ranks above the source rank are listed under `skipped_ranks` instead of writing a file larger than the source; an empty or unreadable file gives a clean error and exit 1.

## 0.5.0 (2026-12-12)
- `tw.py shrink <lora> --rank 1,4,16 [--dtype bf16]`: SVD rank reduction of a trained LoRA (kohya and PEFT key layouts), one file per rank with bytes, energy kept and relative error; needs numpy. Idea from a Reddit post on shrinking turbo LoRAs to rank 1, standard SVD truncation, no code used. `tests/lora_fixture.py` makes synthetic LoRAs.
- references/video.md: caption intended content, not artefacts, for failure-look style LoRAs.

## 0.4.0 (2026-12-01)
- `tw.py slices <results.jsonl>`: pass rate per attribute value with a Wilson 95 % interval; a value is WEAK when its upper bound is below the overall rate (exit 1), under `--min-n` it is "too few"; `--save-to` writes `eval.slices` into the recipe. SKILL.md: build eval sheets as pairs differing in one attribute. Idea from AVODDiag (humansensinglab, ECCV 2026), no code used.

## 0.3.0 (2026-11-27)
- ComfyUI node `TrainwrightJob` (skills/trainwright/comfyui) runs a training job on ComfyUI's queue, so training waits behind renders instead of fighting them.
- Smoke runs passed for video (musubi-tuner, Wan2.1 1.3B), voice (VoxCPM2 LoRA) and LLM (Unsloth QLoRA); `tw.py config` now labels those mappings smoke-proven. LEARNINGS L-018 to L-021.

## 0.2.0 (2026-11-21)
- `tw.py compare --paired` (exact McNemar on per-item results), `record --vocab` warns LOSS-AT-CHANCE, `diff` refuses scores from different eval setups (EVAL-MISMATCH); LLM eval and pitfall rules from Cohen's 50 ML Projects to Understand LLMs.

## 0.1.1 (2026-11-19)
- Fix: `config` for trainers other than ai-toolkit no longer overwrites the recipe; configs are named `<name>.<trainer>.yaml|json`. README examples fixed.

## 0.1.0 · 2026-11-19

- First version: the trainwright skill, `tw.py` (new, hash, check, config, run, record, rerun, diff, leak), references for image, video, voice and LLM training, evaluation, shipping and hardware, and the evergreen companions. Skill-level changes: [skills/trainwright/CHANGELOG.md](skills/trainwright/CHANGELOG.md).
