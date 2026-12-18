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
