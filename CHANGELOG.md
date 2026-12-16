# Changelog

## Unreleased
- references/eval.md and RESEARCH R-20261216-1: score a GGUF quant by KL against the unquantized model, plus a loop check (from the QDA paper, arXiv 2611.23388).

## 0.5.1 (2026-12-12)
- `tw.py shrink`: ranks above the source rank are listed under `skipped_ranks` instead of writing a file larger than the source; an empty or unreadable file gives a clean error and exit 1. Found by the harvest's independent rerun.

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
