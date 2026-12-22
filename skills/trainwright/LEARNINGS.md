# Learnings: trainwright

Lessons that shaped [SKILL.md](SKILL.md) and `scripts/tw.py`, newest first. Findings from the web live in [RESEARCH.md](RESEARCH.md), changes in [CHANGELOG.md](CHANGELOG.md), test runs in [TESTS.md](TESTS.md), retired lessons in [LEARNINGS-ARCHIVE.md](LEARNINGS-ARCHIVE.md). Only general lessons are here; facts about one owner's machines, data and speeds belong in the private folder `TRAINWRIGHT_HOME`. Lessons of 2026-11-19 come from one owner's training and generation notes.

## Active

### L-026 · 2026-12-22 · `unknown-kind-drops-the-file`: lint the source list after every edit
- Trigger: `harvest.json` gave six of its ten sources a kind the reader does not know. The reader then skips the whole file, so none of the ten was on its list for a month, and nothing said so
- Hypothesis: the kind was invented when the file was written, and only a person who ran the lint could have seen it
- Rule: run `evergreen.py harvest lint` on the unit; a repository is followed as `rss` with its `releases.atom` or `commits/<branch>.atom`
- Evidence: C-20261222-4
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-025 · 2026-12-22 · `job-file-is-a-command`: accept it only from where the network cannot write
- Trigger: the ComfyUI node ran the commands of any job file named in a workflow, and ComfyUI lets everybody who reaches its port store files
- Hypothesis: the node was written for one person at one machine; the port was not seen as an entrance
- Rule: a file that starts programs must lie outside every folder a server can write to, network shares included
- Evidence: R-20261222-10, C-20261222-2
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-024 · 2026-12-22 · `read-the-licence-not-the-tag`: conditions reach the LoRA and its pictures
- Trigger: the licence gate looked for "non-commercial" in the words the user typed. Bases with revenue limits, excluded countries or label duties passed as free for sale
- Hypothesis: a licence was taken for a yes-or-no tag
- Rule: decide from the licence file of base and data; a name the table does not know stops a sale until somebody writes down what they checked
- Evidence: R-20261222-2, C-20261222-2
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-023 · 2026-12-22 · `compare-updates-not-files`: a cosine over a LoRA file measures its constants
- Trigger: two unrelated runs had a cosine of 0.96 over the whole file, because 192 stored alpha values of 16 outweigh the weights
- Hypothesis: the measure was never tried on a pair that must differ
- Rule: compare what each LoRA adds to the model (up x down x alpha / rank), and try a new measure on a pair that must fail it before quoting a number
- Evidence: R-20261222-3, C-20261222-2
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-022 · 2026-12-22 · `prove-the-seed`: a setting counts only when the trainer reads it
- Trigger: `tw.py config` wrote `train.seed` for a month. ai-toolkit reads `training_seed` and says nothing about an unknown key, so every run drew its own noise
- Hypothesis: the key was taken over from other trainers, and the one rerun that could have shown it was judged by a number that could not fail (L-015)
- Rule: look every key up in the trainer's source, then run a 20-step copy twice and compare with `tw.py diff --weights`; below 0.99 something never arrived
- Evidence: R-20261222-3, C-20261222-2, `tests/test_known_answers.py`
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-021 · 2026-11-27 · `voxcpm2-lora-fits-16gb`: at batch 2
- Trigger: the guide names about 20 GB for a VoxCPM2 LoRA; at batch 2 it trained at about 2.5 s a step on 16 GB, with synthetic clips
- Hypothesis: the guide's figure is for batch 16
- Rule: batch 2 with gradient accumulation for real runs; a synthetic set proves only the pipeline
- Evidence: voice smoke run, R-20261222-6
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-020 · 2026-11-27 · `unsloth-pulls-cpu-torch`: check the GPU again after every install
- Trigger: `pip install unsloth` replaced a cu128 PyTorch with 2.14.1+cpu, and Unsloth then refused to start
- Hypothesis: pip takes the newer version from PyPI, where the Windows wheel has no CUDA
- Rule: reinstall PyTorch at the same version from the CUDA index (cu130 had 2.14.1) and check `torch.cuda.is_available()`
- Evidence: LLM smoke run
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-11-27

### L-019 · 2026-11-27 · `musubi-no-fp8-scaled`: train from the plain files
- Trigger: musubi-tuner refused ComfyUI's fp8_scaled checkpoints and wanted the original T5, `models_t5_umt5-xxl-enc-bf16.pth`. Wan 2.1 1.3B in bf16 with `--fp8_t5` then ran 20 steps on 16 GB (average loss 0.143)
- Hypothesis: the trainer scales to fp8 itself and expects plain weights
- Rule: download the bf16 model, the VAE and the .pth T5 for training; keep ComfyUI's scaled files for inference
- Evidence: video smoke run; musubi-tuner `docs/wan.md`, read again 2026-12-22
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-12-22

### L-018 · 2026-11-27 · `train-on-the-comfy-queue`: one queue for one card
- Trigger: training beside ComfyUI meant waiting on a busy GPU or fighting renders for memory. A custom node that runs the job queued it behind the renders, and later renders waited for it
- Hypothesis: two programs that each want the whole card need one queue
- Rule: queue training as a TrainwrightJob workflow (references/hardware.md), with the job file in a safe place (L-025); restart ComfyUI only with an empty queue
- Evidence: the three smoke runs of 2026-11-27
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-11-27

### L-017 · 2026-11-21 · `perplexity-needs-same-setup`: window length alone moves it
- Trigger: one model's perplexity fell from about 800 to 185 when only the window grew
- Hypothesis: a longer window gives every token more context
- Rule: fix tokens, window, stride and tokenizer; `diff` refuses otherwise
- Evidence: Cohen, 50 ML Projects to Understand LLMs (2025), ch. 4
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-11-21

### L-016 · 2026-11-19 · `comfy-lora-names-backslash`: read the names, do not build them
- Trigger: ComfyUI on Windows lists LoRAs in subfolders with a backslash (`sub\name.safetensors`); a forward slash returned HTTP 400
- Hypothesis: the name is compared as text with the list of files
- Rule: take the names from `/object_info/LoraLoader`
- Evidence: proof run
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-11-19

### L-014 · 2026-11-19 · `launch-detached`: a GPU job outlives a quiet session
- Trigger: long GPU jobs outlived a quiet session
- Hypothesis: a training run takes hours, and nobody writes in the chat meanwhile
- Rule: launch detached, log to a file, keep the render queue empty
- Evidence: one owner's generation notes
- Status: active · helpful 1 · harmful 0 · last_confirmed 2026-11-19

### L-012 · 2026-11-19 · `frozen-voice-ref`: clone from one rendered clip
- Trigger: a voice designed from a prompt drifted between renders
- Hypothesis: a prompt fits many voices, and each render draws one of them
- Rule: render one clean reference clip and clone or train from it
- Status: promoted: references/voice.md (Pitfalls)

### L-011 · 2026-11-19 · `clean-refs-first`: emblems and marks are learned too
- Trigger: small emblems in reference pictures were copied onto the subject
- Hypothesis: the model cannot tell the subject from what is printed on it
- Rule: clean reference and training pictures before use
- Status: promoted: references/image.md (Datasets), with R-20261214-1

### L-010 · 2026-11-19 · `no-wrong-pictures`: drop a view after two failed tries
- Trigger: badly generated views polluted data sets
- Hypothesis: a small set has no majority that could outvote a wrong picture
- Rule: drop a view after two failed reseeds; rerun only the missing views
- Status: promoted: references/image.md (Datasets)

### L-008 · 2026-11-19 · `strength-zero-control`: show the picture without the LoRA
- Trigger: a strength sweep barely moved, and strength 0 already looked right
- Hypothesis: the prompt alone described the look
- Rule: always include strength 0 against the base
- Status: promoted: references/eval.md

### L-007 · 2026-11-19 · `base-loras-weak-on-turbo`: train on the model you will render with
- Trigger: a LoRA trained on the base barely showed on its turbo variant
- Hypothesis: distillation moved the weights away from those the LoRA was fitted to
- Rule: judge and train on the model that will be used
- Status: promoted: SKILL.md (Rules)

### L-006 · 2026-11-19 · `samples-skip-companion-lora`: pick in the real graph
- Trigger: the trainer's samples misled, and they took a third of the run time
- Hypothesis: samples are drawn without the LoRA in `assistant_lora_path` (seen in the source, R-20261222-3)
- Rule: pick by rendering in the real inference graph; draw fewer samples
- Status: promoted: references/image.md (Pitfalls)

### L-005 · 2026-11-19 · `comfy-maps-loaded-loras`: never overwrite a loaded file
- Trigger: overwriting a LoRA that a running ComfyUI had loaded failed on Windows
- Hypothesis: the file is memory-mapped, and Windows locks it
- Rule: ship picks under step-suffixed names
- Status: promoted: references/ship.md (LoRAs)

### L-004 · 2026-11-19 · `llm-encoder-draws-trigger`: no nonsense words
- Trigger: a nonsense trigger was drawn as text in the picture, leaked more and carried less style
- Hypothesis: an LLM text encoder reads the word as text to show
- Rule: quote real visible text in prompts; avoid nonsense triggers on such bases
- Status: promoted: references/image.md (Pitfalls)

### L-003 · 2026-11-19 · `loras-peak-early`: save often, pick early
- Trigger: 90 images, rank 32, lr 1e-4: best at step 250, collapsed from 500
- Hypothesis: a small set is learned in a few hundred steps, after that the LoRA copies it
- Rule: save every 100, keep the saves, pick by eye; lower lr or rank before adding steps
- Status: promoted: SKILL.md (Rules)

### L-001 · 2026-11-19 · `toolkit-resumes-same-name`: a new run name every time
- Trigger: ai-toolkit silently went on from an old run whose output folder had the same name
- Hypothesis: it takes the newest save in `<training_folder>/<name>` (confirmed in the source, R-20261222-3)
- Rule: new name for every run, also when a LoRA is extended on purpose (`network.pretrained_lora_path`); `tw.py check` refuses a non-empty folder, `rerun` takes a new name
- Status: promoted: SKILL.md (Rules)
