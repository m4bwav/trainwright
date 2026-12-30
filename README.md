![trainwright banner](.github/images/banner.jpg)

# trainwright

An agent plugin for training your own models on a local GPU and keeping each run as a recipe you can rerun: image and video LoRAs (ai-toolkit, musubi-tuner, kohya), voice fine-tunes (VoxCPM), small LLM fine-tunes (Unsloth, TRL QLoRA), checkpoint picks against the base model, GGUF quantize and Ollama import.

Every run is one JSON recipe: base model and its hash, licence, dataset manifest (file hashes, sources, consent), config, seed, steps, eval scores against the base and the output files. Gates run before training: what the licences of base and data allow, consent for a real face or voice, dataset hashes, a fresh output folder, disk and GPU.

Measured on a real trainer: two 200-step LoRA runs from one recipe end with a weight-update cosine of 0.9997. `tw.py diff --weights` gives that number for your own runs.

## Install

New to this? Start with [Getting started](https://github.com/m4bwav/trainwright/wiki/Getting-Started).

```
claude plugin marketplace add m4bwav/trainwright
claude plugin install trainwright@trainwright
```

Google Antigravity: `agy plugin install https://github.com/m4bwav/trainwright`.

## Quick start

Ask "train a style LoRA on this folder", "fine-tune a small LLM on my notes", "which checkpoint is best" or "redo that training run exactly". The skill drives `tw.py`:

```
python skills/trainwright/scripts/tw.py new image-lora my-style
python skills/trainwright/scripts/tw.py hash models/base.safetensors --into my-style.recipe.json
python skills/trainwright/scripts/tw.py hash datasets/my-style --manifest --source "own photos" --into my-style.recipe.json
```

Write `base.name`, `base.arch`, `base.licence`, `dataset.licence` and `output.dir` (`<folder>/my-style`) into `my-style.recipe.json`, then:

```
python skills/trainwright/scripts/tw.py check my-style.recipe.json
python skills/trainwright/scripts/tw.py config my-style.recipe.json
python skills/trainwright/scripts/tw.py run my-style.recipe.json my-style.ai-toolkit.yaml --dry
```

Python 3.9+ ([how to install](https://github.com/m4bwav/trainwright/wiki/Install-Python)), standard library only, plus numpy for `shrink`, `merge` and `diff --weights`; trainers run as subprocesses. Real training needs an NVIDIA card and a trainer such as ai-toolkit ([how to install](https://github.com/m4bwav/trainwright/wiki/Install-AI-Toolkit)).

## Verbs

| verb | does |
|---|---|
| `new <kind> <name>` | recipe skeleton (image-lora, video-lora, voice, llm) |
| `hash <path> [--manifest] [--into <recipe>]` | sha256 of a base, or a dataset manifest; `--into` writes it into the recipe |
| `check <recipe>` | gates: licence, consent, hashes, strength-0 sheet, output folder, disk, GPU |
| `config <recipe> [--trainer T]` | ai-toolkit's config file with the trainer's own defaults per model; for other trainers the settings to map |
| `run <recipe> <config> [--dry]` | runs ai-toolkit behind the gates and logs the run into the recipe |
| `run <recipe> -- <command ...>` | the same for any other trainer |
| `rerun <recipe> <new-name> [--steps N]` | same recipe under a new run name; `--steps` for a smoke copy |
| `record <recipe>` | scores, pick and output files |
| `diff <a> <b> [--weights]` | what differs between two runs, and how close their weights are |
| `compare --paired <a> <b>` | exact McNemar test on per-item results |
| `slices <results.jsonl>` | pass rate per attribute value with a Wilson 95 % interval; exit 1 on a WEAK value |
| `shrink <lora> --rank 1,4,16` | smaller LoRA files, with size and error per rank |
| `merge <lora> <lora> --inputs <x> <x>` | several LoRAs in one file, fitted so that each keeps its own effect |
| `leak --root <repo>` | scan public files for private terms, IPs and media |

## Privacy

Datasets, voice clips and trained weights never go in this repository. Private facts (trainer install paths, hosts, disk floor, recipes, leak terms) live in a folder named by `TRAINWRIGHT_HOME` (default `~/.trainwright`); `tw.py leak` fails on any term from its `leak-terms.txt`, any IP address or any media file in tracked files.

## Licence

MIT
