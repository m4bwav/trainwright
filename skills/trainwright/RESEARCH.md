# Research: trainwright

Findings that back [SKILL.md](SKILL.md). Changes they caused are in [CHANGELOG.md](CHANGELOG.md); lessons in [LEARNINGS.md](LEARNINGS.md); runs in [TESTS.md](TESTS.md); state in `evergreen.json`. Protocol: [MAINTENANCE.md](MAINTENANCE.md).

Topic: local LoRA, voice and LLM fine-tuning tools and methods on a 16 GB GPU. Tier `fast` (trainers ship weekly).

## Current understanding

As of 2026-12-22.

- A rerun repeats only when the seed reaches the trainer. With the key ai-toolkit reads, two runs of one recipe agree at 0.9997 (cosine of the updates, SD 1.5, 200 steps). Nothing like it has been measured for the other trainers.
- No agent skill or MCP server found covers training of all four kinds with a record of licence, consent, data and scores. What exists wraps one trainer or one method. Trainers now bring their own help for agents: a skill in TRL, a control program and a guide in sd-scripts. Hugging Face withdrew its cloud training skill on 2026-11-26.
- Many of the most used bases carry conditions that reach the LoRA, and some reach even what is made with it. Every kind has an open base that fits this skill: Z-Image, FLUX.2 klein 4B, Wan, VoxCPM, Qwen3.5.
- Run first-hand on 16 GB: Z-Image and SD 1.5 in ai-toolkit, Wan 2.1 1.3B in musubi-tuner, VoxCPM2 at batch 2, a 0.5B text model in Unsloth. Every other fit on the pages is the maker's figure and marked so.
- Trainers cut or skip input without stopping: TRL cuts at 1,024 tokens, Axolotl drops rows over 512, musubi-tuner crops clips to one size without buckets.
- Ollama takes no LoRA adapters since 0.34.1. A fine-tune has to be merged, then converted and quantized with llama.cpp.
- Most published gains of LoRA variants vanish under paired seeds, so plain LoRA stays the default.
- A bare model already knows licence pass-through, consent, the strength-0 control, Blackwell wheels and recipe fields. It fails on same-name resume and early-peak checkpointing (baseline of 2026-11-19), so those two stay the core rules.

## Open questions

- Does a rerun repeat on sd-scripts, musubi-tuner, VoxCPM and Unsloth, and in ai-toolkit on a larger base?
- Fit and speed on 16 GB of Wan 2.2 14B, FLUX.2 klein 4B and SDXL.
- Is a VoxCPM2 LoRA of a real voice better than the zero-shot clone of the same voice?
- Does LoRA training on a packed GGUF (Unsloth, since 2026-12-07) hold the maker's memory figures?
- Does a small LoRA survive the whole way through merge, Q4 and `ollama create`?
- What does the FLUX Kommunity License say in full? Only the model card's summary could be read.

## Search plan

Four tracks; at least one query each, scoped to the time since the last check. The trainers' source is the authority: read a clone and look for the key, because the documentation lags. Files of gated models answer 401; the model page and `https://huggingface.co/api/models/<id>` still answer.

Subject (what the trainers, the bases and their licences do now):

- Most liked per task: `https://huggingface.co/api/models?pipeline_tag=text-to-image&sort=likes&limit=40`, also `text-to-video`, `image-to-video`, `text-to-speech`, `text-generation`; the newest at `https://ollama.com/search?o=newest`
- ai-toolkit publishes no releases: read `https://github.com/ostris/ai-toolkit/commits/main` and `extensions_built_in/diffusion_models/ui.tsx`, where the defaults in `tw.py`'s table `AITK` come from
- Release notes of kohya-ss/sd-scripts, kohya-ss/musubi-tuner, unslothai/unsloth, huggingface/trl, axolotl-ai-cloud/axolotl, OpenBMB/VoxCPM and ollama/ollama; for llama.cpp the history of `convert_hf_to_gguf.py` and `tools/quantize`
- The licence files of the bases in `references/licences.md`
- Official forums: `https://github.com/kohya-ss/musubi-tuner/discussions`, `https://github.com/kohya-ss/sd-scripts/discussions`, `https://github.com/unslothai/unsloth/discussions`, `https://discuss.huggingface.co/`

Tooling (what agents already have for this):

- `gh api "search/code?q=filename:SKILL.md+lora+training"`, also `fine-tune`; the `skills` folders of huggingface/skills and huggingface/trl; `https://skills.sh/`
- `https://registry.modelcontextprotocol.io/v0/servers?search=unsloth`, also `fine-tune` and `training`

Practice (how people train and pick):

- r/StableDiffusion, r/LocalLLaMA, r/unsloth and r/comfyui: threads with settings, a date and pictures or numbers
- `site:arxiv.org LoRA fine-tuning "paired seeds" OR "batch size" <year>`; model cards whose authors publish their settings

Testing (is the run what we think it is):

- `EleutherAI/lm-evaluation-harness` releases, speaker-similarity measures for speech, ways to pick a LoRA checkpoint
- Known answers first: `python -m unittest discover -s tests`, then two 20-step runs of one recipe and `tw.py diff <a> <b> --weights`
- `evergreen.py harvest lint` on this folder after every edit of `harvest.json`

## Findings log

Newest first.

### R-20261225-2 · 2026-12-25 · merging image LoRAs of one base
- summary: own measurement in ComfyUI, FLUX.2 klein 4B (two public LoRAs, tuning) and 9B fp8 (three, held out), 8 recorded prompts and 4 test prompts per LoRA, 4 steps, 768 px. Distance to the picture of the LoRA alone as a share of the distance without a LoRA: added up 0.34, 0.95 | 0.48, 0.92, 0.62; at 0.7 0.63, 0.87 | 0.31, 0.53, 0.56; merged 0.32, 0.55 | 0.39, 0.57, 0.46. Independent run, new pictures and seeds, 3 prompts each: consistency 0.51, 0.31, 0.33 and eyes 0.68, 0.49, 0.62 (added up, at 0.7, merged); the gaze shift itself was mostly lost in all three. `off_target` of the plain sum was above 1 for the panorama LoRA that adding wiped out. Fewer recorded tokens change the merged weights: 256 instead of 1,024 per layer by 12 %, 64 by 18 %; not rendered.
- track: practice
- sources: own measurements; method https://github.com/inclusionAI/Uni-merge
- magnitude: 0.3
- applied: comfyui/trainwright_nodes, references/ship.md

### R-20261225-1 · 2026-12-25 · merging LoRAs of one base: measured inputs beat every data-free rule
- Track: practice
- Sources: https://arxiv.org/abs/2612.38977 (CalibFlow), https://github.com/inclusionAI/Uni-merge (commit d798db0, Apache-2.0, README and method notes); own runs T-20261225-1
- Finding: the paper merges full fine-tunes of 9B and 12B models by solving each layer on measured inputs, stopped at a finite time. It says nothing on LoRAs. Carried over to LoRAs on 0.5B models, the same idea with 32 prompts per LoRA kept 0.86 to 0.99 of the worst-off LoRA's score on average where adding kept 0.02 to 0.88. The data-free variant (the update's own Gram matrix in place of measured inputs) gained little: with five LoRAs an average of 0.68 kept against 0.59 for adding and 0.91 with measured inputs.
- Stopping matters: at five LoRAs tau 10, 100 and 1000 kept 0.73, 0.80 and 0.76 of the worst-off score, the exact solution 0.69.
- Confidence: high for small text models, unknown for image and video LoRAs.
- Effect: `tw.py merge`, `lora_inputs.py`, ship.md.

### R-20261222-11 · 2026-12-22 · Testing: nothing new
- Track: testing
- Summary: lm-evaluation-harness has had no release since 0.4.13 (2026-08-31). No new way to pick a LoRA checkpoint or to compare two training runs turned up. The repository's own measure (R-20261222-3) stands.
- Sources: https://github.com/EleutherAI/lm-evaluation-harness/releases
- Magnitude: 0
- Applied: none

### R-20261222-10 · 2026-12-22 · A job file within reach of ComfyUI's port is a command
- Track: subject
- Summary: ComfyUI's `/upload/image` route stores a file of any name and content in its input, output or temp folder, and `POST /userdata/{file}` writes into the user folder. The TrainwrightJob node ran the commands of any job file named in a workflow. Together that let everybody who reaches the port start programs on the machine. The node now refuses job files on a network share and inside ComfyUI's own folders, and accepts one folder only when `TRAINWRIGHT_JOBS` is set.
- Sources: https://github.com/comfyanonymous/ComfyUI/blob/master/server.py, https://github.com/comfyanonymous/ComfyUI/blob/master/app/user_manager.py
- Magnitude: 0.5
- Applied: C-20261222-2

### R-20261222-9 · 2026-12-22 · Tooling: trainers bring their own help for agents
- Track: tooling
- Summary: TRL ships an agent skill, `trl-training`. sd-scripts 0.13 added `--run_control`, a small command-line program that reads and steers a running training in JSON, and a guide written for agents. Two community skill sets each wrap one stack: dvschultz/ai-toolkit-skills and tarioch/llm-finetune-skills (both MIT). Hugging Face removed `huggingface-llm-trainer`, the cloud skill named in R-20261119-1, on 2026-11-26. The MCP registry has no server for local fine-tuning; it lists hosted ones for RVC voices and wake words. None of these keeps licence, consent, data hashes and scores in one record.
- Sources: https://github.com/huggingface/trl/tree/main/skills/trl-training, https://github.com/kohya-ss/sd-scripts/blob/main/docs/agent_guide.md, https://github.com/kohya-ss/sd-scripts/blob/main/docs/run_control.md, https://github.com/dvschultz/ai-toolkit-skills, https://github.com/tarioch/llm-finetune-skills, https://github.com/huggingface/skills/pull/312, https://registry.modelcontextprotocol.io/v0/servers?search=training
- Magnitude: 0.2
- Applied: C-20261222-3 (image.md, llm.md)

### R-20261222-8 · 2026-12-22 · Image and video trainers since 2026-11-19
- Track: subject
- Summary: ai-toolkit 0.14.4 added SenseNova U1.6, Ideogram 4.6, a faster data loader and an experimental optimizer (Automagic v5), took Automagic v4 out of its interface, fixed Adafactor under bf16, and refuses changing requests from other sites when no password is set. Its FAQ gives 24 GB as the minimum for FLUX.1. sd-scripts 0.13.0 (2026-11-21) brought run control, 0.13.1 averaging of saved LoRAs after training. musubi-tuner is still at 0.3.6 (2026-09-27); its README asks for 12 GB for images and 24 GB for video with 64 GB of RAM, clips of several shapes need `enable_bucket = true`, and block swap stops at one block less than the model has. In sd-scripts a `batch_size` or `resolution` in the dataset file wins over the flag; musubi-tuner reads both only from the file.
- Sources: https://github.com/ostris/ai-toolkit, https://github.com/kohya-ss/sd-scripts/releases, https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md, https://github.com/kohya-ss/sd-scripts/blob/main/docs/flux_train_network.md, https://github.com/kohya-ss/musubi-tuner, https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md, https://github.com/kohya-ss/musubi-tuner/blob/main/docs/qwen_image.md, https://github.com/kohya-ss/musubi-tuner/blob/main/docs/dataset_config.md
- Magnitude: 0.3
- Applied: C-20261222-3 (image.md, video.md)

### R-20261222-7 · 2026-12-22 · LLM trainers: cuts nobody announces, and LoRA training on a GGUF
- Track: subject
- Summary: `SFTConfig` in TRL cuts every example at 1,024 tokens unless `max_length` is set. Axolotl's `sequence_len` is 512 by default and longer rows are dropped. Unsloth draws a LoRA's first weights from `random_state` in `get_peft_model`, not from the trainer's `seed`. The Hugging Face trainers go on from a checkpoint only when told to. Unsloth's table of minimum memory for 4-bit QLoRA: 6 GB for 8B, 8.5 GB for 14B, 22 GB for 27B. Since 2026-12-07 Unsloth can train a LoRA on a packed GGUF with layers kept in RAM; the maker's figures are 5 to 6 GB for Qwen3.8 27B and Qwen4 35B-A3B. TRL is at 1.20.0, Axolotl at 0.22.0.
- Sources: https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements, https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide, https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training, https://github.com/huggingface/trl/releases, https://github.com/huggingface/trl/blob/main/trl/trainer/sft_config.py, https://docs.axolotl.ai/docs/config-reference.html
- Magnitude: 0.3
- Applied: C-20261222-3 (llm.md)

### R-20261222-6 · 2026-12-22 · Voice: what the VoxCPM script really reads
- Track: subject
- Summary: the script seeds 42 in every run, whatever the settings say. The loop ends at `num_iters`; `max_steps` only shapes the learning rate. It resumes from `<save_path>/latest` without asking. `sample_rate` is the model's rate, and the validator, left at 16000, reports good 48 kHz clips as errors. The guide asks for 5 to 50 clips for a clone, silence at the end under 0.5 s, a `ref_audio` on 30 to 50 % of the lines and one to three epochs. Its memory figures are unchanged (12 GB for 1.5, 20 GB for VoxCPM2, batch 16). Qwen3-TTS has a single-speaker fine-tune of the whole model; VibeVoice has training code for speech recognition only, Chatterbox none.
- Sources: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html, https://voxcpm.readthedocs.io/en/latest/finetuning/faq.html, https://voxcpm.readthedocs.io/en/latest/finetuning/walkthrough.html, https://github.com/OpenBMB/VoxCPM (300e426), https://github.com/QwenLM/Qwen3-TTS, https://github.com/microsoft/VibeVoice, https://github.com/resemble-ai/chatterbox
- Magnitude: 0.4
- Applied: C-20261222-2 (seed warning), C-20261222-3 (voice.md)

### R-20261222-5 · 2026-12-22 · Gains of LoRA variants rarely survive paired seeds
- Track: practice
- Summary: Lee and Kim repeated published claims for DoRA, PiSSA, AdaLoRA and rsLoRA against plain LoRA with paired seeds. Of 15 confirmatory comparisons 2 stayed supported and 4 turned round; DoRA had no supported gain in seven. Their power analysis says most comparisons settle at ten seed pairs. A second paper finds that the batch size, left untuned, explains many of the conflicting reports, and that tuned plain LoRA often keeps up. All of it was measured on text models.
- Sources: https://aclanthology.org/2026.aacl-short.32.pdf, https://arxiv.org/abs/2602.09492
- Magnitude: 0.3
- Applied: C-20261222-3 (image.md, eval.md)

### R-20261222-4 · 2026-12-22 · Ollama dropped LoRA adapters; which wheel carries which PyTorch
- Track: subject
- Summary: since Ollama 0.34.1 (2026-09-14) a Modelfile with `ADAPTER` ends with "LoRA adapters are no longer supported" (repeated here with 0.40.25), and `ollama create` neither converts nor quantizes to GGUF. An adapter still works beside its base in llama.cpp. `llama-perplexity` has the KL mode, and its first file is large (11 to 37 GiB for Wikitext-2). lm-evaluation-harness is called as `lm-eval run`. PyTorch's wheel indexes for Windows end at different versions: 2.11.0 on cu128, 2.9.0 on cu129, 2.14.1 on cu130, 2.16.0 on cu132 and cu134. flash-attn has no Windows wheel.
- Sources: https://github.com/ollama/ollama/releases/tag/v0.34.1, https://github.com/ollama/ollama/blob/main/docs/import.mdx, https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py, https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md, https://github.com/EleutherAI/lm-evaluation-harness, https://download.pytorch.org/whl/torch/, https://pypi.org/project/bitsandbytes/, https://pypi.org/project/triton-windows/
- Magnitude: 0.5
- Applied: C-20261222-3 (ship.md, eval.md, hardware.md)

### R-20261222-3 · 2026-12-22 · The seed never reached ai-toolkit, and the wrong cosine hid it
- Track: subject
- Summary: ai-toolkit reads `training_seed` at the level of the process, or the environment variable `SEED`. This skill wrote `train.seed`, which nothing reads, so every run drew its own noise. The proof of 2026-11-19 ("seed 42, cosine 0.96") compared two unrelated runs: 0.96 comes from 192 stored alpha values that are equal in every run. Without them the cosine is -0.002, and the updates agree at 0.11. Repeated with the right key, two runs of 200 steps agree at 0.9997 and their losses differ by at most 0.6 % at any step; with the old key, two runs of 20 steps agree at 0.009. Also read in the source: output goes to `<training_folder>/<name>` and a run resumes from there; without `arch` the trainer takes SD 1.5, an unknown one stops it; each of the 66 models of the interface has its own default for quantization, timestep type and scheduler; samples are drawn without the LoRA in `assistant_lora_path`; `trigger_word` does nothing with cached text embeddings.
- Sources: https://github.com/ostris/ai-toolkit (5686b55: `jobs/process/BaseTrainProcess.py`, `toolkit/config_modules.py`, `toolkit/models/base_model.py`, `extensions_built_in/diffusion_models/ui.tsx`); the runs are in the repository's `ai-docs/notes/proof.md`
- Magnitude: 0.7
- Applied: C-20261222-2, L-015, L-022

### R-20261222-2 · 2026-12-22 · Licences of the bases people train on most
- Track: subject
- Summary: read from the card or the licence file of the most liked models per task on Hugging Face and of those the trainers support. Open (Apache-2.0 or MIT): Z-Image, FLUX.1 schnell, FLUX.2 klein 4B, the Qwen-Image models of 2025, MOSS-Image, Wan 2.1 and 2.2, VoxCPM, Qwen3-TTS, VibeVoice, Chatterbox, and the current small text models. SDXL and SD 1.5 are OpenRAIL, whose list of forbidden uses must be passed on. Conditions that reach a LoRA or its pictures: Qwen-Image 2.x, Krea 2, Ideogram 4.6, LTX-2.x, HunyuanVideo 1.5, MiniMax H3 and H3 Image, Anima, FLUX.1 dev, FLUX.2 klein 9B, FLUX.3 Image klein. MiniMax excludes the United States, the EU, the UK and South Korea, the use of what was made there included. The old check looked for "non-commercial" in the text the user had typed and for one model's name, so every other condition passed as free for sale. Not read: the full text of the FLUX Kommunity License.
- Sources: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE, https://cdn.jsdelivr.net/gh/krea-ai/krea-2@db3984fbc6e13b34c0064990fc2d95ac64d00058/assets/hf_samples/LICENSE.pdf, https://huggingface.co/ideogram-ai/Ideogram-4.6-dev, https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x, https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/master/LICENSE, https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE, https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE, https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md, https://huggingface.co/black-forest-labs/FLUX.1-dev, https://huggingface.co/black-forest-labs/FLUX.2-klein-9B, https://huggingface.co/black-forest-labs/flux-3-image-klein-base, https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md; for the open ones the `license` field of `https://huggingface.co/api/models/<id>`
- Magnitude: 0.5
- Applied: C-20261222-2 (check), C-20261222-3 (licences.md)

### R-20261222-1 · 2026-12-22 · Practice: a LoRA's frozen blocks streamed from RAM, one way only, next block preloaded
- Track: practice
- harvestwright: sion971-ace-step-studio https://github.com/ACE-Music/ACE-Step-1.5/discussions/1371 tier - 2026-12-22
- Summary: an ACE-Step fork trains a 4B music DiT LoRA on an 8 GB card by keeping frozen blocks in pinned RAM and copying each to the card before it runs. Its author's figures for the 2B model: 5.4 GiB and 22 s an epoch whole, 1.13 GiB and 35.6 s streamed, 1.25 GiB and 23.7 s with the next block preloaded on a side stream; the 4B model 2.07 GiB and about 60 s. On a slow 2 GB card preloading gained almost nothing, because the compute was the limit.
- The trainers mapped here have the same mode: `--block_swap_h2d_only` in musubi-tuner (f8a1b03) and sd-scripts (88ff6b5), `layer_offloading` in ai-toolkit (5686b55). musubi's docs give about 14 s against 11 s a sample for Qwen-Image LoRA with 40 blocks swapped. image.md and video.md named only `--blocks_to_swap`.
- Synthetic test: a stack of frozen bf16 blocks with a small trainable adapter on each, fed random data. The same training step was timed with the blocks kept on the card, streamed from pinned RAM, and streamed with the next block preloaded, at low and high token counts. With the next block preloaded, streaming costs little at high token counts and much at low ones; without preloading it costs more at high token counts. No real trainer was run.
- Sources: https://github.com/Sion971/ace-step-studio (c7d680b, MIT), https://github.com/kohya-ss/musubi-tuner/blob/main/docs/block_swap.md, https://github.com/kohya-ss/sd-scripts/blob/main/docs/block_swap.md, https://github.com/ostris/ai-toolkit
- Magnitude: 0.2
- Applied: C-20261222-1

### R-20261221-2 · 2026-12-21 · Practice: edit-LoRA pairs that do not teach a move (registered pairs, forward and reverse, every checkpoint scored on held-out pairs)
- Track: practice
- harvestwright: ausboss-hf https://huggingface.co/ausboss tier - 2026-12-21
- Summary: one Hugging Face author's Qwen Image 2.1 and FLUX 3 Klein edit LoRAs (Consistency, Outfit Swap, Outpaint, Restore), all trained in ai-toolkit. The cards were read; nothing was reproduced. They share a pair-building rule. (1) Each pair starts as a real edit by the base model; the edit's move (scale and shift) is measured and taken out, so the target sits on the source's frame and the target itself is never resampled. A forward pair moves the source onto the edit's frame; a reverse pair ("turn this watercolour into a photo") moves the edit onto the original's frame; a local edit keeps the original's pixels outside the edited thing. (2) Every pair is checked for registration before training. In the Restore LoRA's first run, every video-still pair sat about 12 px off its clean picture, and the later checkpoints learned to move the picture; the second run rebuilt those pairs. Automatic checks dropped 76 of about 1,000 Consistency pairs that were still off after the fix. (3) Settings: the reference kept at the target's size (`match_target_res`), caption dropout 0 (in this trainer a dropped caption also drops the reference), a checkpoint every 250 steps, and each checkpoint scored on held-out pairs with a known original (worst-corner shift in px, SSIM, face match). Restore got closer up to step 1,500 and fell apart by 1,750, so the release is the last good checkpoint, not the last one. Results on held-out edits: restyles 24.3 px off without the LoRA and 1.6 px with it (median, 36 edits); restores 2.70 px and 0.23 px (57 pairs).
- New here: references/image.md has no rule for edit pairs. Untested candidates for it: register every pair before training and report the worst-corner shift per pair (more than 2 px counts as off), and score every checkpoint on held-out pairs instead of taking the last. photowright's `drift` measures the shift.
- Sources: https://huggingface.co/ausboss/Qwen-Image-2.1-Consistency-LoRA, https://huggingface.co/ausboss/Qwen-Image-2.1-Restore-LoRA, https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA, https://huggingface.co/ausboss/FLUX-3-Image-Klein-Consistency-LoRA (Qwen Research License and FLUX Kommunity License; weights not downloaded)
- Magnitude: 0.1
- Applied: none

### R-20261221-1 · 2026-12-21 · Practice: two published edit-LoRA recipes (late blocks only, a resolution curriculum, an add-on trained over a frozen companion)
- Track: practice
- harvestwright: mayradai-hf https://huggingface.co/Mayradai tier - 2026-12-21
- Summary: one Hugging Face author's two model cards, read, not reproduced. (1) A restore LoRA for Ideogram 4.6 dev, trained in ai-toolkit: rank 32 on the late transformer blocks 18-33 only (96 modules), a resolution curriculum of 512/768, then 1024, then 1536 px, the release taken from stage 3 at step 3,300, and every caption the one fixed prompt the user must type. (2) An ID LoRA for face and head swaps on Qwen-Image 2.1, trained on the turbo checkpoint (the model it is used on) with the author's Quality LoRA frozen at 1.0, rank 16, 3,000 steps, and no before/after pairs: the losses compare identity, head pose, expression and the untouched areas with the input photos. The card publishes a strength sweep (0.4, 0.6, 0.8, 1.0) on six swaps and a success rule (ArcFace at least 0.5 and head within 10 degrees), with base and companion-only columns beside it: 30/57 base, 30/57 companion only, 53/57 with the add-on at 0.6.
- Fits rules already here: base vs turbo (train on the variant you serve) and companion LoRAs (judge in the real graph). New, untested here: limiting a task LoRA to late blocks, stepping resolution up during training, and training an add-on with its companion frozen at the strength it will be used at, then scoring it only together. Candidates for references/image.md once a run measures one of them.
- Sources: https://huggingface.co/Mayradai/ID4.6_Upscale_lora, https://huggingface.co/Mayradai/Qwen2.1_quality_lora (both non-commercial licences; weights not downloaded)
- Magnitude: 0.1
- Applied: none

### R-20261218-1 · 2026-12-18 · Harness Evolution Hits a Ceiling: When Weight Training Should Begin
- Summary: Labelling failed agent trajectories by the first signal that fires separates process failures (blocked calls, loops, step-budget exhaustion), which harness evolution fixes, from content failures (a poor delivered plan), which need weight training. LoRA adapters trained on evolved-harness trajectories kept the gain (+0.13 held-out; on 9B the adapter alone matched full harness evolution). For trainwright: classify failures as process vs content before choosing to fine-tune, and fine-tune on trajectories from the improved harness.
- Track: subject
- Sources: https://arxiv.org/abs/2610.11655
- Magnitude: 0.1
- Applied: none

### R-20261217-2 · 2026-12-17 · LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation
- Summary: Describes a LoRA by the CLIP-space difference between matched base and adapted generations on diagnostic prompts, scoring stability, precision and strength. A cheap eval for trainwright's image LoRAs: same prompts and seeds with and without the LoRA, measure the shift.
- Track: subject
- Sources: https://arxiv.org/abs/2612.14821
- Magnitude: 0.1
- Applied: none

### R-20261217-1 · 2026-12-17 · Early-token loss selects SFT reasoning data
- Summary: arXiv 2606.26797 ranks SFT examples by loss on the first 100 reasoning tokens at a randomly perturbed checkpoint and groups them by loss patterns; 91% fewer tokens than full-trace selectors, gain over the next-best selector 1.1 to 1.7 points, no CIs. No trainwright step selects data yet. Seed: tw.py select --early-loss 100 --noise SIGMA, built only for a real SFT job and tested against random selection with mlwright compare on 3 seeds plus a held-out eval set.
- Track: subject
- Sources: https://arxiv.org/abs/2606.26797
- Magnitude: 0.1
- Applied: none

### R-20261216-3 · 2026-12-16 · PocketRL and ComputeWise papers (dair-ai weekly list)
- Summary: PocketRL (arXiv 2611.37942, Apache-2.0 code at github.com/dualverse-ai/pocketrl) runs RL from verifiable rewards on one consumer card. It keeps 16-bit weights plus the 4-bit rounding remainder (plain 16-bit loses about 8 points) and projects the gradient (45.5% of it kept, against 7.3% for random projection). A 7B needs about 18 GiB of persistent memory, with a measured peak of 22.5 GiB, so it does not fit 16 GB. The 1.5B peaked at 14.3 GiB on a 32 GB card; a 16 GB fit is unverified. ComputeWise (arXiv 2611.31027, Apache-2.0) found research agents put only 52% of GPU time into needed runs. Writing the plan before launch (decision rule, needed runs, interim stopping points), with code dispatching the jobs, removed about 90% of the waste. "Keep the GPU busy" hints made it worse.
- Track: subject
- Sources: https://arxiv.org/abs/2611.37942 , https://arxiv.org/abs/2611.31027
- Applied: C-20261216-1
- Magnitude: 0.3

### R-20261216-2 · 2026-12-16 · Practice: LoGRA low-rank gradient sketches for RL post-training
- Track: practice
- harvestwright: 2610.06647 https://arxiv.org/abs/2610.06647 tier - 2026-12-16
- Summary: LoGRA (NVIDIA Molt) runs full-weight RL with rank-256 gradient sketches plus a step size scaled to a predicted-KL budget. Memory fell 45.7 percent at 7B (31.8 to 17.3 GiB average), but per GPU on 4 GPUs of 80 GB sharing one model: no figure for one 16 GB card. At 1.5B LoRA used more memory (13.4 vs 8.7 GiB peak) yet scored higher and ran faster. Licence of Molt not checked. Row added to references/llm.md as unverified for 16 GB.
- Sources: https://arxiv.org/abs/2610.06647
- Magnitude: 0.1
- Applied: references/llm.md (row in Trainer choice)

### R-20261216-1 · 2026-12-16 · Scoring a quant by KL against the unquantized model
- Track: practice
- harvestwright: 2611.23388 https://arxiv.org/abs/2611.23388 tier - 2026-12-16
- Summary: QDA (MIT and NVIDIA) lets an agent design a post-training quantization recipe per model and precision, and makes each round cheap by scoring candidates in minutes by mean KL divergence of their next-token distributions from the unquantized model's, on reasoning traces the agent never sees; promising ones then get the slow benchmark. Two lessons carry over to our case (quantizing a small fine-tune to GGUF): score the quant against the unquantized model on a fixed set of outputs the base model wrote (llama.cpp's perplexity tool has a KL mode) instead of eyeballing a few prompts, and call differences inside the rebuild spread ties; and still generate a few long answers and count loops and cut-offs, since the paper saw a quant with lower KL that looped. Read only, no GPU run.
- Sources: https://arxiv.org/abs/2611.23388
- Magnitude: 0.2
- Applied: C-20261216-2

### R-20261214-2 · 2026-12-14 · Reference editing before a character LoRA
- Summary: a r/StableDiffusion post (score 674, 73 comments) makes a consistent character with no LoRA: a character sheet plus a generated pose stand-in (faceless light grey full-body suit on white) into an image-edit model, keeping the stand-in's pose and the sheet's character. Commenters: separate views beat one multi-panel sheet; the shown case is easy because character and stand-ins share one model and style; reference edits do not yet replace a good LoRA; proportions slipped in one edit. Nothing measured in the thread. A two-picture edit with a rendered mannequin as the pose source was measured in the pixelwright plugin on 2026-11-13: 3 poses copied on 3 people.
- Track: practice
- Sources: https://www.reddit.com/r/StableDiffusion/comments/1yfddj4/use_character_sheet_pose_with_image_edit_models/
- Magnitude: 0.2
- Applied: C-20261215-1

### R-20261214-1 · 2026-12-14 · Finding watermarks in a training set
- Summary: an MIT watermark remover detects marks with Florence-2 open-vocabulary detection (prompt `watermark`, or a named mark such as a stock-photo brand), drops boxes over 10% of the image as false positives, and has a detect-only preview that lists boxes without editing. The detect-only pass is the missing "how" for L-011; read from the source, not run here (model downloads).
- Track: practice
- Sources: https://github.com/ishandutta2007/ultimate-watermark-remover-gui
- Magnitude: 0.2
- Applied: C-20261214-1

### R-20261119-3 · 2026-11-19 · Bare baseline decides which rules stay
- Summary: 7 cases bare; same-name resume and save-every-100/early peak failed, the rest passed.
- Track: testing
- Sources: ai-docs/notes/baseline.md
- Magnitude: 0.6 (decided the skill's scope)
- Applied: C-20261119-1

### R-20261119-2 · 2026-11-19 · Stack state and 16 GB fits
- Summary: the trainer tables in the reference pages. VoxCPM figures checked on the web; other fits from model knowledge, marked unverified (checked since, R-20261222-7 and R-20261222-8).
- Track: subject
- Sources: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html , https://github.com/OpenBMB/VoxCPM/releases
- Magnitude: not rated (first version)
- Applied: C-20261119-1

### R-20261119-1 · 2026-11-19 · Prior art and name
- Summary: no multi-kind local training skill with records exists; HF model-trainer is cloud LLM only. Name "trainwright" free in software.
- Track: tooling
- Sources: https://huggingface.co/blog/hf-skills-training , https://github.com/huggingface/skills , https://glama.ai/mcp/servers/@OtotaO/unsloth-mcp-server
- Magnitude: not rated (first version)
- Applied: C-20261119-1
