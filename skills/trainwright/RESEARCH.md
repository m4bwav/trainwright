# Research: trainwright

Findings that back [SKILL.md](SKILL.md). Changes they caused are in [CHANGELOG.md](CHANGELOG.md); lessons in [LEARNINGS.md](LEARNINGS.md); runs in [TESTS.md](TESTS.md); state in `evergreen.json`. Protocol: [MAINTENANCE.md](MAINTENANCE.md).

Topic: local LoRA, voice and LLM fine-tuning tools and methods on a 16 GB GPU. Tier `fast` (trainers ship weekly).

## Current understanding

- No agent skill or MCP server found covers multi-kind local training with a provenance and eval-vs-base record. The closest is Hugging Face's model-trainer skill (TRL on paid HF Jobs, LLM only); Unsloth MCP servers and community skills wrap one trainer with no records.
- Image LoRAs on 16 GB: ai-toolkit with qfloat8 and `low_vram` is proven first-hand; kohya sd-scripts (SDXL, Flux.1 with fp8 + block swap) and musubi-tuner are mapped but unverified here.
- Video LoRAs: musubi-tuner with fp8 base and block swap is the likely fit for Wan 2.x on 16 GB (unverified).
- Voice: VoxCPM ships an official LoRA fine-tune script; its own estimates put VoxCPM1.5 LoRA at about 12 GB and VoxCPM2 at about 20 GB at batch 16.
- LLMs: Unsloth or TRL 4-bit QLoRA fits 7-8B comfortably (unverified); GGUF via llama.cpp then `ollama create` is the ship route.
- Blackwell needs CUDA 12.8+ torch wheels; SDPA over flash-attn on Windows (model knowledge, unverified; matches first-hand "no kernel image" fix).
- A bare model already knows licence pass-through, consent, strength-0 control, Blackwell wheels and recipe fields; it fails on same-name resume and early-peak checkpointing. Those two are the skill's core rules (baseline 2026-11-19).

## Open questions

- Real 16 GB fits and speeds for Wan 2.2 LoRA in musubi-tuner and ai-toolkit.
- VoxCPM2 LoRA at reduced batch on 16 GB: quality vs zero-shot clone.
- Does Unsloth's Windows install work on Blackwell without WSL?
- Which non-ai-toolkit config mappings survive a real dry run.

## Search plan

Subject: ai-toolkit, sd-scripts, musubi-tuner, unsloth, VoxCPM, llama.cpp release notes since `last_checked` (see `harvest.json`); `Wan 2.2 LoRA 16GB <year>`; `VoxCPM fine-tune VRAM`.
Tooling: `path:SKILL.md lora training` and `path:SKILL.md fine-tune` on GitHub; `registry.modelcontextprotocol.io/v0/servers?search=fine-tune`; huggingface/skills changes.
Practice: r/StableDiffusion, r/LocalLLaMA, r/unsloth, r/comfyui threads on settings and checkpoints, dated only.
Testing: `lm-evaluation-harness` releases; LoRA checkpoint selection methods; speaker-similarity metrics for TTS fine-tunes.

## Findings log

### R-20261222-1 · 2026-12-22 · Practice: a LoRA's frozen blocks streamed from RAM, one way only, next block preloaded
- Track: practice
- harvestwright: sion971-ace-step-studio https://github.com/ACE-Music/ACE-Step-1.5/discussions/1371 tier - 2026-12-22
- Summary: an ACE-Step fork trains a 4B music DiT LoRA on an 8 GB card by keeping frozen blocks in pinned RAM and copying each to the card before it runs. Its author's figures for the 2B model: 5.4 GiB and 22 s an epoch whole, 1.13 GiB and 35.6 s streamed, 1.25 GiB and 23.7 s with the next block preloaded on a side stream; the 4B model 2.07 GiB and about 60 s. On a slow 2 GB card preloading gained almost nothing, because the compute was the limit.
- The trainers mapped here have the same mode: `--block_swap_h2d_only` in musubi-tuner (f8a1b03) and sd-scripts (88ff6b5), `layer_offloading` in ai-toolkit (5686b55). musubi's docs give about 14 s against 11 s a sample for Qwen-Image LoRA with 40 blocks swapped. image.md and video.md named only `--blocks_to_swap`.
- Measured here on a synthetic stack (16 frozen bf16 blocks of width 1536, 864 MiB, a rank 16 adapter on each, random data; median of 4 steps, two runs at 512 and 4,096 tokens): whole, streamed, preloaded = 150, 222, 276 and 130, 225, 170 ms at 512; 404, 520, 451 at 2,048; 1115, 1306, 1130 and 1091, 1338, 1140 at 4,096. Peak at 4,096: 1334, 506 and 560 MiB. Final losses agreed to within 0.001. The 512-token runs are noisy. No real trainer was run.
- Sources: https://github.com/Sion971/ace-step-studio (c7d680b, MIT), https://github.com/kohya-ss/musubi-tuner/blob/main/docs/block_swap.md, https://github.com/kohya-ss/sd-scripts/blob/main/docs/block_swap.md, https://github.com/ostris/ai-toolkit
- Magnitude: minor

### R-20261221-2 · 2026-12-21 · Practice: edit-LoRA pairs that do not teach a move (registered pairs, forward and reverse, every checkpoint scored on held-out pairs)
- Track: practice
- harvestwright: ausboss-hf https://huggingface.co/ausboss tier - 2026-12-21
- Summary: one Hugging Face author's Qwen Image 2.1 and FLUX 3 Klein edit LoRAs (Consistency, Outfit Swap, Outpaint, Restore), all trained in ai-toolkit. The cards were read; nothing was reproduced. They share a pair-building rule. (1) Each pair starts as a real edit by the base model; the edit's move (scale and shift) is measured and taken out, so the target sits on the source's frame and the target itself is never resampled. A forward pair moves the source onto the edit's frame; a reverse pair ("turn this watercolour into a photo") moves the edit onto the original's frame; a local edit keeps the original's pixels outside the edited thing. (2) Every pair is checked for registration before training. In the Restore LoRA's first run, every video-still pair sat about 12 px off its clean picture, and the later checkpoints learned to move the picture; the second run rebuilt those pairs. Automatic checks dropped 76 of about 1,000 Consistency pairs that were still off after the fix. (3) Settings: the reference kept at the target's size (`match_target_res`), caption dropout 0 (in this trainer a dropped caption also drops the reference), a checkpoint every 250 steps, and each checkpoint scored on held-out pairs with a known original (worst-corner shift in px, SSIM, face match). Restore got closer up to step 1,500 and fell apart by 1,750, so the release is the last good checkpoint, not the last one. Results on held-out edits: restyles 24.3 px off without the LoRA and 1.6 px with it (median, 36 edits); restores 2.70 px and 0.23 px (57 pairs).
- New here: references/image.md has no rule for edit pairs. Untested candidates for it: register every pair before training and report the worst-corner shift per pair (more than 2 px counts as off), and score every checkpoint on held-out pairs instead of taking the last. photowright `drift` measures the shift once m4bwav/photowright#96 is merged.
- Sources: https://huggingface.co/ausboss/Qwen-Image-2.1-Consistency-LoRA, https://huggingface.co/ausboss/Qwen-Image-2.1-Restore-LoRA, https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA, https://huggingface.co/ausboss/FLUX-3-Image-Klein-Consistency-LoRA (Qwen Research License and FLUX Kommunity License; weights not downloaded)

### R-20261221-1 · 2026-12-21 · Practice: two published edit-LoRA recipes (late blocks only, a resolution curriculum, an add-on trained over a frozen companion)
- Track: practice
- harvestwright: mayradai-hf https://huggingface.co/Mayradai tier - 2026-12-21
- Summary: one Hugging Face author's two model cards, read, not reproduced. (1) A restore LoRA for Ideogram 4.6 dev, trained in ai-toolkit: rank 32 on the late transformer blocks 18-33 only (96 modules), a resolution curriculum of 512/768, then 1024, then 1536 px, the release taken from stage 3 at step 3,300, and every caption the one fixed prompt the user must type. (2) An ID LoRA for face and head swaps on Qwen-Image 2.1, trained on the turbo checkpoint (the model it is used on) with the author's Quality LoRA frozen at 1.0, rank 16, 3,000 steps, and no before/after pairs: the losses compare identity, head pose, expression and the untouched areas with the input photos. The card publishes a strength sweep (0.4, 0.6, 0.8, 1.0) on six swaps and a success rule (ArcFace at least 0.5 and head within 10 degrees), with base and companion-only columns beside it: 30/57 base, 30/57 companion only, 53/57 with the add-on at 0.6.
- Fits rules already here: base vs turbo (train on the variant you serve) and companion LoRAs (judge in the real graph). New, untested here: limiting a task LoRA to late blocks, stepping resolution up during training, and training an add-on with its companion frozen at the strength it will be used at, then scoring it only together. Candidates for references/image.md once a run measures one of them.
- Sources: https://huggingface.co/Mayradai/ID4.6_Upscale_lora, https://huggingface.co/Mayradai/Qwen2.1_quality_lora (both non-commercial licences; weights not downloaded)

### R-20261216-2 · 2026-12-16 · Practice: LoGRA low-rank gradient sketches for RL post-training
- Track: practice
- harvestwright: 2610.06647 https://arxiv.org/abs/2610.06647 tier - 2026-12-16
- Summary: LoGRA (NVIDIA Molt) runs full-weight RL with rank-256 gradient sketches plus a step size scaled to a predicted-KL budget. Memory fell 45.7 percent at 7B (31.8 to 17.3 GiB average), but per GPU on 4 GPUs of 80 GB sharing one model: no figure for one 16 GB card. At 1.5B LoRA used more memory (13.4 vs 8.7 GiB peak) yet scored higher and ran faster. Licence of Molt not checked. Row added to references/llm.md as unverified for 16 GB.
- Sources: https://arxiv.org/abs/2610.06647

### R-20261216-1 · 2026-12-16 · Scoring a quant by KL against the unquantized model
- Track: practice
- harvestwright: 2611.23388 https://arxiv.org/abs/2611.23388 tier - 2026-12-16
- Summary: QDA (MIT and NVIDIA) lets an agent design a post-training quantization recipe per model and precision, and makes each round cheap by scoring candidates in minutes by mean KL divergence of their next-token distributions from the unquantized model's, on reasoning traces the agent never sees; promising ones then get the slow benchmark. Two lessons carry over to our case (quantizing a small fine-tune to GGUF): score the quant against the unquantized model on a fixed set of outputs the base model wrote (llama.cpp's perplexity tool has a KL mode) instead of eyeballing a few prompts, and call differences inside the rebuild spread ties; and still generate a few long answers and count loops and cut-offs, since the paper saw a quant with lower KL that looped. Read only, no GPU run. Magnitude 0.2.
- Sources: https://arxiv.org/abs/2611.23388

### R-20261216-1 · 2026-12-16 · PocketRL and ComputeWise papers (dair-ai weekly list)
- Summary: PocketRL (arXiv 2611.37942, Apache-2.0 code at github.com/dualverse-ai/pocketrl) runs RL from verifiable rewards on one consumer card. It keeps 16-bit weights plus the 4-bit rounding remainder (plain 16-bit loses about 8 points) and projects the gradient (45.5% of it kept, against 7.3% for random projection). A 7B needs about 18 GiB of persistent memory, with a measured peak of 22.5 GiB, so it does not fit 16 GB. The 1.5B peaked at 14.3 GiB on a 32 GB card; a 16 GB fit is unverified. ComputeWise (arXiv 2611.31027, Apache-2.0) found research agents put only 52% of GPU time into needed runs. Writing the plan before launch (decision rule, needed runs, interim stopping points), with code dispatching the jobs, removed about 90% of the waste. "Keep the GPU busy" hints made it worse.
- Track: subject
- Sources: https://arxiv.org/abs/2611.37942 , https://arxiv.org/abs/2611.31027
- Applied: C-20261216-1

### R-20261214-2 · 2026-12-14 · Reference editing before a character LoRA
- Summary: a r/StableDiffusion post (score 674, 73 comments) makes a consistent character with no LoRA: a character sheet plus a generated pose stand-in (faceless light grey full-body suit on white) into an image-edit model, keeping the stand-in's pose and the sheet's character. Commenters: separate views beat one multi-panel sheet; the shown case is easy because character and stand-ins share one model and style; reference edits do not yet replace a good LoRA; proportions slipped in one edit. Nothing measured in the thread. A two-picture edit with a rendered mannequin as the pose source was measured in pixelwright (R-20261113-1: 3 poses copied on 3 people). Feeds the try-editing-first line in references/image.md. Magnitude 0.2.
- Track: practice
- Sources: https://www.reddit.com/r/StableDiffusion/comments/1yfddj4/use_character_sheet_pose_with_image_edit_models/

### R-20261214-1 · 2026-12-14 · Finding watermarks in a training set
- Summary: an MIT watermark remover detects marks with Florence-2 open-vocabulary detection (prompt `watermark`, or a named mark such as a stock-photo brand), drops boxes over 10% of the image as false positives, and has a detect-only preview that lists boxes without editing. The detect-only pass is the missing "how" for L-011; read from the source, not run here (model downloads). Magnitude 0.2.
- Track: practice
- Sources: https://github.com/ishandutta2007/ultimate-watermark-remover-gui

### R-20261119-3 · 2026-11-19 · Bare baseline decides which rules stay
- Summary: 7 cases bare; same-name resume and save-every-100/early peak failed, the rest passed. Magnitude 0.6 for the skill's scope.
- Track: testing
- Sources: ai-docs/notes/baseline.md

### R-20261119-2 · 2026-11-19 · Stack state and 16 GB fits
- Summary: trainer table above. VoxCPM figures checked on the web; other fits from model knowledge, marked unverified in references.
- Track: subject
- Sources: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html , https://github.com/OpenBMB/VoxCPM/releases

### R-20261119-1 · 2026-11-19 · Prior art and name
- Summary: no multi-kind local training skill with records exists; HF model-trainer is cloud LLM only. Name "trainwright" free in software.
- Track: tooling
- Sources: https://huggingface.co/blog/hf-skills-training , https://github.com/huggingface/skills , https://glama.ai/mcp/servers/@OtotaO/unsloth-mcp-server

### R-20261217-1 · 2026-12-17 · Early-token loss selects SFT reasoning data
- Summary: arXiv 2606.26797 ranks SFT examples by loss on the first 100 reasoning tokens at a randomly perturbed checkpoint and groups them by loss patterns; 91% fewer tokens than full-trace selectors, gain over the next-best selector 1.1 to 1.7 points, no CIs. No trainwright step selects data yet. Seed: tw.py select --early-loss 100 --noise SIGMA, built only for a real SFT job and tested against random selection with mlwright compare on 3 seeds plus a held-out eval set.
- Track: subject
- Sources: https://arxiv.org/abs/2606.26797
- Magnitude: minor (backlog seed)
- Applied: none

### R-20261217-2 · 2026-12-17 · LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation
- Summary: Describes a LoRA by the CLIP-space difference between matched base and adapted generations on diagnostic prompts, scoring stability, precision and strength. A cheap eval for trainwright's image LoRAs: same prompts and seeds with and without the LoRA, measure the shift.
- Track: subject
- Sources: https://arxiv.org/abs/2612.14821
- Magnitude: minor
- Applied: none (note from the institutions backfill, technique-harvest candidates/inst-2026-backfill-keepers.json)

### R-20261218-1 · 2026-12-18 · Harness Evolution Hits a Ceiling: When Weight Training Should Begin
- Summary: Labelling failed agent trajectories by the first signal that fires separates process failures (blocked calls, loops, step-budget exhaustion), which harness evolution fixes, from content failures (a poor delivered plan), which need weight training. LoRA adapters trained on evolved-harness trajectories kept the gain (+0.13 held-out; on 9B the adapter alone matched full harness evolution). For trainwright: classify failures as process vs content before choosing to fine-tune, and fine-tune on trajectories from the improved harness.
- Track: subject
- Sources: https://arxiv.org/abs/2610.11655
- Magnitude: minor
- Applied: none (note from the institutions backfill, technique-harvest candidates/inst-2026-backfill-b1-keepers.json)
