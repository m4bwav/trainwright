# Video LoRA

Wan 2.x, HunyuanVideo and similar. Smoke-proven 2026-11-27: Wan2.1 T2V 1.3B LoRA on musubi-tuner, 16 GB, 8 clips of 17 frames at 256 px, 20 steps in about 2 minutes after caching (L-019). Full-length runs are still unmeasured.

## Trainer choice

| Trainer | Models | 16 GB fit (unverified) |
|---|---|---|
| musubi-tuner (kohya-ss) | Wan 2.1/2.2, HunyuanVideo, FramePack | best bet: fp8 base + `--blocks_to_swap`, image-only or short clips |
| ai-toolkit (`tw.py config` writes `num_frames`) | Wan 2.x | 5B fits; 14B tight: low resolution, few frames, layer offload |

Before training, check whether a downloaded LoRA already does it; most video work so far needed none.

## Starting settings

- Start with **images only** (a character or style learned from stills), then add short clips (17-33 frames at 480p or lower).
- rank 16-32, lr 1e-4 to 2e-4, batch 1, `save_every: 100`, steps 500-2,000, seed fixed.
- Cache latents and text-encoder outputs first (musubi `cache_latents.py`, `cache_text_encoder_outputs.py`); training without caches will not fit.

## Mapping for musubi-tuner (smoke-proven on Wan2.1 1.3B)

`tw.py config --trainer musubi-tuner` writes neutral JSON. Map it to `wan_train_network.py` (or `hv_train_network.py`) flags:

| recipe `config` | musubi flag |
|---|---|
| rank / alpha | `--network_dim` / `--network_alpha` (`--network_module networks.lora_wan`) |
| lr | `--learning_rate` |
| steps | `--max_train_steps` |
| save_every | `--save_every_n_steps` |
| seed | `--seed` |
| quant fp8 | `--fp8_base` on a bf16 or plain fp8_e4m3fn checkpoint; ComfyUI's `*_fp8_scaled` files do not load in musubi (L-019) |
| low_vram | `--blocks_to_swap 20-36 --block_swap_h2d_only`, `--gradient_checkpointing` ([hardware.md](hardware.md)) |
| frames / resolution | dataset toml: `target_frames`, `resolution` |
| base / dataset | `--dit`, `--vae`, `--t5` paths / `--dataset_config` toml |

Add `--mixed_precision bf16 --sdpa --timestep_sampling shift --output_name <run name>`. Task flag (`--task t2v-14B` and similar) must match the base.

## Pitfalls

- Same-name resume and early peak apply as for images ([image.md](image.md)).
- Block swap trades GPU memory for system RAM and speed; watch RAM, not only VRAM.
- Judge in the real inference graph (sampler, step count, any speed LoRA loaded), never from trainer previews.
- Training holds the GPU for hours: keep the render queue empty and launch detached.
- Failure-look style LoRAs (old text-to-video dream logic, glitch styles): caption what each clip was meant to show, never the artefacts, so the LoRA turns normal prompts into the look instead of learning a blur; source clips from mundane prompts (eating, cooking, hugging, sports) that make the old model fail, and hand-pick the weirdest (one author kept about 150 of 720). Untested here. <!-- harvestwright: rd-spaghetti-t2v https://www.reddit.com/comments/1yhsoqu/ tier - 2026-12-12 -->
