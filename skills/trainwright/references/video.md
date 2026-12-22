# Video LoRA

Trainers as read on 2026-12-22: musubi-tuner 0.3.6, ai-toolkit 0.14.4. Smoke-proven 2026-11-27: Wan 2.1 T2V 1.3B LoRA on musubi-tuner, 16 GB, 8 clips of 17 frames at 256 px, 20 steps in about 2 minutes after caching (L-019). Full-length runs are unmeasured.

Before training, check whether a published LoRA already does it; most video work so far needed none.

## Base and trainer

| Base | Trainer | On 16 GB |
|---|---|---|
| Wan 2.1 1.3B | musubi-tuner `--task t2v-1.3B`; ai-toolkit `wan21:1b` | yes (smoke run) |
| Wan 2.2 5B | ai-toolkit `wan22_5b`; musubi-tuner has no 5B | not measured |
| Wan 2.1 14B, Wan 2.2 14B | musubi-tuner `t2v-14B`, `i2v-14B`, `t2v-A14B`, `i2v-A14B`; ai-toolkit `wan21:14b`, `wan22_14b:t2v`, `wan22_14b_i2v` | tight. musubi's README asks for 24 GB and 64 GB of RAM for video; ai-toolkit's 24 GB example takes 4-bit weights with a recovery adapter and trains on stills |
| LTX-2.x, HunyuanVideo 1.5, MiniMax H3 | ai-toolkit `ltx2.5`, `minimax_h3`; musubi `hv_1_5_train_network.py`, `minimax_h3_train_network.py` | not measured, and each licence shuts some users out: read [licences](licences.md) first |

## Starting settings

- Start with **images only** (`frames: 1`), a character or style learned from stills. Then add short clips: 17-33 frames (4n+1) at 480p or lower.
- Rank 16-32, lr 1e-4 to 2e-4, batch 1, `save_every: 100`, 500-2,000 steps, a fixed seed.
- Wan 2.2 14B is two models, one for the noisy steps and one for the rest. In ai-toolkit (`tw.py config <recipe> --trainer ai-toolkit`, since a video recipe goes to musubi-tuner otherwise): `"extra": {"model": {"model_kwargs": {"train_high_noise": true, "train_low_noise": true}}, "train": {"switch_boundary_every": 10}}`. In musubi-tuner: `--dit` takes the low-noise file, `--dit_high_noise` the other.

## musubi-tuner, step by step

Cache first; training without caches does not fit. Then start the trainer behind the gates, from its own folder:

```
python src/musubi_tuner/wan_cache_latents.py --dataset_config ds.toml --vae Wan2.1_VAE.pth
python src/musubi_tuner/wan_cache_text_encoder_outputs.py --dataset_config ds.toml --t5 models_t5_umt5-xxl-enc-bf16.pth --fp8_t5
python tw.py run <recipe> -- accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  src/musubi_tuner/wan_train_network.py --task t2v-1.3B --dit <base.path> --dataset_config ds.toml \
  --network_module networks.lora_wan --timestep_sampling shift --discrete_flow_shift 3.0 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing --optimizer_type adamw8bit <flags below>
```

I2V bases need `--i2v` when the latents are cached, and Wan 2.1 also its `--clip` file.

| recipe | flag |
|---|---|
| rank, alpha, lr, steps, save_every, seed, output, name | as in [image](image.md) |
| frames, resolution, batch | dataset toml: `target_frames`, `resolution`, `batch_size`. Set `enable_bucket = true` for clips of several shapes; without it they are all cropped to one size |
| quant | `--fp8_base` on a bf16 or plain fp8 file; ComfyUI's `*_fp8_scaled` files do not load (L-019) |
| block_swap | `--blocks_to_swap N`, at most one less than the model has (39 for 14B, 29 for 1.3B); add `--block_swap_h2d_only` ([hardware](hardware.md)) |

## Pitfalls

- Early peak and companion LoRAs apply as for images ([image](image.md)): judge in the real inference graph (sampler, step count, any speed LoRA loaded), never from trainer previews.
- Block swap trades GPU memory for system RAM and speed; watch RAM, not only VRAM.
- Failure-look style LoRAs (old text-to-video dream logic, glitch styles): caption what each clip was meant to show, never the artefacts, so the LoRA turns normal prompts into the look instead of learning a blur; source clips from mundane prompts (eating, cooking, hugging, sports) that make the old model fail, and hand-pick the weirdest (one author kept about 150 of 720). Untested here. <!-- harvestwright: rd-spaghetti-t2v https://www.reddit.com/comments/1yhsoqu/ tier - 2026-12-12 -->
