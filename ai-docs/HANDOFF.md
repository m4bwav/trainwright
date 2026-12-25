# trainwright HANDOFF

0.7.0 (2026-12-25): `tw.py merge` and `lora_inputs.py`, several LoRAs in one file ([ship.md](../skills/trainwright/references/ship.md)). Open there: recording inputs in an image or video pipeline, a test above 0.5B. Wiki at 0.7.0 (Merging-LoRAs). `generate()` applies a base's own repetition penalty: switch it off when tokens are compared with an argmax.

0.6.0 (2026-12-22): seed fixed, runs recorded by the script, licences page, every page read again against the trainers' source.

- Proven on a real trainer: an SD 1.5 LoRA in ai-toolkit repeats from its recipe at 0.9997 (notes/proof.md). Not proven for sd-scripts, musubi-tuner, VoxCPM and Unsloth.
- Smoke runs of 2026-11-27 (20 steps each): video in musubi-tuner (Wan 2.1 1.3B), voice (VoxCPM2 LoRA), text (Unsloth). TRL and Axolotl never run here.
- Unit tests: `tests/test_known_answers.py` holds what the trainers' source and the licences say; `TW_SCRIPT` and `TW_NODE` run it on another copy.
- Model evals: the last run was 0.1.0 (17/17 with the skill, 5/7 bare). The description, SKILL.md and most pages changed since, so the suite is owed (23 cases, `evals/evals.json`).
- Wiki: describes 0.7.0 since 2026-12-25; how to update it: [notes/2026-11-19-github-wiki.md](notes/2026-11-19-github-wiki.md).
- Next: a rerun proof for a second trainer, then a first full video or voice run.
- Facts about one owner's machines live in `TRAINWRIGHT_HOME`, never here.
