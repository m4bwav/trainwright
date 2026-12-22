# Image LoRA

Character, style, object and UI LoRAs on a 16 GB GPU. Brand LoRAs belong to brandwright. Trainers as read on 2026-12-22: ai-toolkit 0.14.4, sd-scripts 0.13.1, musubi-tuner 0.3.6.

## Base and trainer

Train on the model you will render with, once its licence allows the use ([licences](licences.md)). Take a third-party LoRA instead when one already does the job.

| Base | `base.arch` in ai-toolkit | On 16 GB |
|---|---|---|
| Z-Image, Z-Image-Turbo | `zimage`, `zimage:turbo` | yes, measured at 1024 px (Turbo needs an adapter, below) |
| FLUX.2 klein 4B | `flux2_klein_4b` | not measured |
| SD 1.5, SDXL | `sd1`, `sdxl` | SD 1.5 measured, SDXL not |
| FLUX.1 dev | `flux` | ai-toolkit names 24 GB as its minimum; sd-scripts trains it at batch 1 with `--fp8_base --blocks_to_swap` |
| Qwen-Image of 2025 | `qwen_image`, `qwen_image:2512`, `qwen_image_edit_plus:2511` | not with the default quant: ai-toolkit's 24 GB example takes 3-bit weights with a recovery adapter. musubi-tuner's table: 12 GB with 45 blocks swapped, 64 GB of RAM advised |
| Krea 2, Qwen-Image 2.1, FLUX.3 klein, Ideogram 4.6, MOSS-Image, Anima | `krea2`, `qwen_image_2`, `flux3`, `ideogram4.6`, `moss_image`, `anima` | not measured |

For a recurring character, try reference editing before a character LoRA: crops of one turnaround sheet (one view per file) plus a pose picture into an image-edit model ("put the character from picture 2 in the pose of picture 1"). The pose picture can be a generated figure in a plain grey suit that hides the face. Train when identity or proportions drift across the poses the project needs, or when its style is far from the edit model's own. Forum reports, unmeasured (R-20261214-2).

## Settings (ai-toolkit)

Rank 16-32, alpha = rank, lr 1e-4, batch 1, 768-1024 px, `save_every: 100`, about 5 steps per image (400-1,500), a fixed seed.

`tw.py config` takes quantization, timestep type and scheduler from the trainer's own default for the model (`quant: auto`) and writes what it chose into the recipe. Every other key of the trainer goes into `config.extra` and is merged into its config, so the recipe stays the whole record:

- A turbo model trains through an adapter: `"extra": {"model": {"assistant_lora_path": "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors"}}`.
- To extend a LoRA on purpose: `"extra": {"network": {"pretrained_lora_path": "<file>"}}` under a new run name.
- Short of memory: `"extra": {"train": {"cache_text_embeddings": true}}`. A `trigger` then does nothing, so write it into the captions.

## sd-scripts and musubi-tuner

Neither reads a recipe. `tw.py config --trainer kohya` (or `musubi-tuner`) lists the settings, you map them, and `tw.py run <recipe> -- <command>` starts the command behind the same gates and records it. No image run has been made with these here.

| Base | Script | `--network_module` |
|---|---|---|
| FLUX.1 | sd-scripts `flux_train_network.py` | `networks.lora_flux` |
| SDXL; SD 1.5 | `sdxl_train_network.py`; `train_network.py` | `networks.lora` |
| MOSS-Image; Anima | `moss_image_train_network.py`; `anima_train_network.py` | `networks.lora_generic`; `networks.lora_anima` |
| Qwen-Image; Z-Image; FLUX.2; Krea 2 | musubi `qwen_image_`, `zimage_`, `flux_2_`, `krea2_train_network.py` | `networks.lora_qwen_image`, `_zimage`, `_flux_2`, `_krea2` |

| recipe | flag in both trainers |
|---|---|
| rank, alpha, lr | `--network_dim`, `--network_alpha`, `--learning_rate` |
| steps, save_every, seed | `--max_train_steps`, `--save_every_n_steps`, `--seed` |
| batch, resolution | `batch_size` and `resolution` in the `--dataset_config` toml. sd-scripts also has flags for them, and the value in the file wins |
| grad_accum | `--gradient_accumulation_steps` |
| base | `--pretrained_model_name_or_path`, for FLUX.1 also `--clip_l`, `--t5xxl`, `--ae` (musubi: `--dit`, `--vae`, `--text_encoder`) |
| output.dir, name | `--output_dir`, `--output_name` |
| fp8 | `--fp8_base` (musubi's image models: with `--fp8_scaled`), then `--blocks_to_swap N` ([hardware](hardware.md)); sd-scripts has no block swap for SDXL and SD 1.5 |

Add `--mixed_precision bf16 --sdpa --gradient_checkpointing --cache_latents` (musubi caches with its `*_cache_latents.py` and `*_cache_text_encoder_outputs.py` scripts first) and, for FLUX.1, `--guidance_scale 1.0 --timestep_sampling flux_shift --model_prediction_type raw --cache_text_encoder_outputs`.

sd-scripts 0.13 can be steered while it trains: with `--run_control`, `python tools/run_control_cli.py <output_dir>/<output_name>_run status` (or `sample`, `save`, `pause`, `resume`, `stop`) answers in JSON. Experimental; its `docs/agent_guide.md` is written for agents.

## Datasets

- Never train on a wrong picture. Drop a generated view after two failed reseeds; rerun only the missing views so dropped ones are not refilled.
- Clean the pictures first: small emblems, logos and watermarks get learned and copied. In a collected set, find them with a detect-only pass: an open-vocabulary detector (Florence-2 `<OPEN_VOCABULARY_DETECTION>`, prompt `watermark` or the mark's own name), boxes over about 10% of the picture rejected as false positives, every hit read by eye. Then crop, inpaint or drop the picture (R-20261214-1, not measured here).
- Captions from a local vision model are fine; read a sample before training.
- For a canon look the generator keeps getting wrong, edit the canon picture instead of re-prompting, and show one face test before any batch.
- ai-toolkit reads every subfolder of the dataset. `tw.py check` refuses files that are not in the manifest.

## Pitfalls

- **Early peak.** 90 images, rank 32, lr 1e-4: best at step 250, collapsed by 500. Lower lr or rank before adding steps.
- **Trigger words on LLM text encoders** (Z-Image): the encoder reads the trigger as text and may draw it. A nonsense token leaked more and carried less style; quote real visible text in the prompt instead.
- **Trainer samples skip the companion.** ai-toolkit draws its samples without the LoRA in `assistant_lora_path`. That is right for a turbo adapter, which you never render with, and misleading for a companion LoRA that sits in your real graph: pick by rendering there. Fewer samples also save time (they took a third of one run).
- **Base vs turbo.** A LoRA trained on the base barely shows on its distilled turbo variant. Train on turbo only when turbo is the target.
- **One run per setting proves nothing.** Most published gains of LoRA variants over plain LoRA did not survive paired runs over several seeds (R-20261222-5). Stay with plain LoRA; when a setting matters, repeat both sides on several seeds (the study asks for ten pairs).
- **Windows file locks.** A running ComfyUI memory-maps loaded LoRAs; copy picks under step-suffixed names (`<name>-s<step>.safetensors`) instead of overwriting.
