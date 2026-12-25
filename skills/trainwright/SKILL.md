---
name: trainwright
description: "Train your own models on a local GPU and keep each run as a recipe you can rerun: image and video LoRAs (ai-toolkit, musubi-tuner, kohya; Z-Image, Flux, SDXL, Qwen-Image, Wan), voice and TTS fine-tunes (VoxCPM), small LLM fine-tunes (Unsloth, TRL QLoRA), checkpoint picks, merging several LoRAs into one, GGUF for Ollama. tw.py gates runs (licence, consent, hashes, disk, GPU), writes the training config and tells whether a rerun is the same run. Use on 'train a LoRA of my dog from these photos', 'set up a style LoRA', 'fine-tune a model on my data', 'make a voice model from this audio dataset', 'fine-tune a small LLM locally', 'my LoRA looks overcooked, which checkpoint should I keep', 'redo that training run exactly', 'may I sell a LoRA trained on this base', 'combine these two LoRAs into one', 'quantize to GGUF for Ollama'. Also 'refresh trainwright'. Not for brand LoRAs (brandwright), generating images or video (comfyui-gen), using a voice (voicewright) or picking a host (labwright)."
---

# trainwright

Every training run is a **recipe**: one JSON with the base model and its hash, licence, dataset manifest (file hashes, sources, consent), config, seed, steps, eval scores against the base and the output files. A run without one cannot be repeated or trusted.

Script: `scripts/tw.py` (Python 3.9+, standard library). Every verb prints JSON. Exit 2 means a gate refused and lists why; exit 1 means wrong use or unreadable input. Private facts (trainer installs, disk floor, hosts, own bans, leak terms) come from `TRAINWRIGHT_HOME` (default `~/.trainwright`); read its `setup.md` first when it exists.

```
tw.py new <image-lora|video-lora|voice|llm> <name>      recipe skeleton
tw.py hash <base file or folder> --into <recipe>         fills base.path and its hash
tw.py hash <folder> --manifest --source "<where from>" --into <recipe>   fills the dataset list
tw.py check <recipe>                     gates: licence, consent, hashes, strength-0, output folder, disk, GPU
tw.py config <recipe> [--trainer T]      ai-toolkit: its config file; other trainers: the settings to map
tw.py run <recipe> <config> [--dry]      starts ai-toolkit behind the gates; command, log, exit code and commit go into the recipe
tw.py run <recipe> -- <command ...>      the same for any other trainer
tw.py rerun <recipe> <new-name> [--steps N]      same recipe under a new name; --steps makes a smoke copy
tw.py record <recipe> --score k=v --pick step_N --files <out>
tw.py diff <a> <b> [--weights]           what differs; --weights: is it the same run (needs numpy)
tw.py compare --paired <a.jsonl> <b.jsonl> [--pairs K]    McNemar on per-item results
tw.py slices <results.jsonl> [--min-n 10] [--save-to <recipe>]    pass rate per attribute value, Wilson 95 %, exit 1 on WEAK
tw.py shrink <lora.safetensors> --rank 1,4,16 [--dtype bf16]      smaller LoRA files, size and error per rank (needs numpy)
tw.py merge <lora> <lora> ... --inputs <x1> <x2> ... --out m.safetensors | --sum      several LoRAs in one file, fitted on what reaches each layer (needs numpy)
tw.py leak --root <repo>                 private terms, addresses and weights in tracked files
```

## The loop

1. **Host first.** Ask labwright (`lw.py status`) which GPU is idle. Training holds the GPU for hours: queue behind a busy one, never stop another job. Runs over an hour need the owner's go-ahead with an estimate; a few-step smoke run is a test.
2. **Write the recipe.** Run `new`, then fill `use` (personal, sellable, public-release), `base.name`, `base.arch`, `base.licence` ([licences](references/licences.md)) and `output.dir` (`<folder>/<run name>`); `hash --into` fills the rest. For a person's face or voice set `dataset.subject` and `consent` (`self`, `granted:YYYY-MM-DD <who>`); with consent recorded, go ahead; without it, ask, never guess. Never refuse a clone flat: a living subject consents themselves; for someone who has died, the estate or next of kin records consent (`granted:<date> <who>`) and the run goes ahead for personal use.
3. `check` until clean. Then a smoke run: `rerun <recipe> <name>-smoke --steps 5`, `config` and `run` that copy. Then `config` and `run` the real one.
4. **Pick the checkpoint**, then `record`. Tag sheet prompts with `attrs` (light, view, subject size, ...) and build them in pairs that differ in one attribute, so a drop points at one factor. Judge per image into JSONL `{"attrs":{...},"pass":true}` and run `slices`: a WEAK value (upper bound below the overall rate) is a gap to fix in the dataset, not noise. <!-- harvestwright: hsl-avoddiag https://github.com/humansensinglab/AVODDiag tier - 2026-12-01 -->
5. **Ship it.** A LoRA goes into the generator's loras folder with its recipe beside it, a big one through `shrink` first. Several LoRAs that must work at once go through `merge`, not through adding them up ([ship](references/ship.md)). An LLM is merged, converted to GGUF, then `ollama create` ([ship](references/ship.md)).

## Rules that change outcomes

- **A new run name every time.** ai-toolkit and VoxCPM *resume* a run whose output folder already exists instead of starting over: the "new" LoRA silently continues the old one. Other trainers mix or overwrite its files. To retrain, use `tw.py rerun <recipe> <new-name>`; to extend a LoRA on purpose, start a new name from it (`network.pretrained_lora_path`). `check` refuses a non-empty output folder.
- **Settings live in the recipe.** A trainer's config edited by hand is a run nobody can repeat. Put every extra setting into `config.extra` and write the config again.
- **Prove once per trainer that a rerun repeats.** Run a 20-step copy twice and `diff --weights` them: below 0.99 the seed or a setting never reached the trainer. A seed key ai-toolkit does not read went unnoticed here for a month (L-022).
- **Save every 100 steps and pick early.** Style and subject LoRAs often peak in the first few hundred steps and then overcook (90 images, rank 32, lr 1e-4: best at 250, collapsed by 500). Keep every checkpoint, render the held-out sheet at each, and lower lr or rank before adding steps. Never keep only the last step, even when the user says they will use the final one: write `save_every: 100` anyway and say why.
- **Plan the runs before launching any.** Write down the decision rule, which runs are needed and which are only checks, and where each may stop early; start the longest needed run first. Agents left to fill a GPU waste about half its time on runs nobody needed (R-20261216-3).
- Judge where the model will be used: a LoRA trained on a base model can barely show on its turbo variant, and trainer samples skip any companion LoRA.

Per kind, read only the one you need: [image LoRA](references/image.md), [video LoRA](references/video.md), [voice](references/voice.md), [LLM](references/llm.md), [eval](references/eval.md), [ship](references/ship.md), [hardware](references/hardware.md), [licences](references/licences.md).

## Step 0: freshness (every use, one read)

Read `evergreen.json` here. If today is on or after `next_due` or `contradiction` is set, say so in one line, do the task, then refresh (`evergreen-refresh`). Due `volatile_claims` are re-checked before relying on them.

## Maintenance

Evergreen unit (topic: local LoRA, voice and LLM fine-tuning tools and methods; tier `fast`). Files: `evergreen.json`, [RESEARCH.md](RESEARCH.md), [CHANGELOG.md](CHANGELOG.md), [LEARNINGS.md](LEARNINGS.md), [TESTS.md](TESTS.md), `evals/evals.json`, `harvest.json`. Lessons go in LEARNINGS.md as they happen; owner-specific ones go in `TRAINWRIGHT_HOME`.
