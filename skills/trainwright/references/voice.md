# Voice fine-tune

Fine-tuning a TTS model on one speaker. Zero-shot cloning and using voices belong to voicewright; try a zero-shot clone first, and fine-tune only when it misses the voice.

## Consent first

A real person's voice needs `dataset.subject` and `consent` in the recipe (`self`, or `granted:YYYY-MM-DD <who>`). With consent recorded, go ahead. Without it, ask; never refuse outright and never guess. Lab audio stays out of public repos.

## Model

| Model | How | On 16 GB |
|---|---|---|
| VoxCPM 1.5 (750M) | `scripts/train_voxcpm_finetune.py --config_path <yaml>` | LoRA about 12 GB at batch 16 |
| VoxCPM2 (2B) | same script | LoRA about 20 GB at batch 16; at batch 2 it ran here, 2.5 s a step (L-021) |
| Qwen3-TTS 1.7B | `finetuning/prepare_data.py`, then `sft_12hz.py`: the whole model on one speaker, no LoRA; the same `ref_audio` on every line | not measured |

The memory figures are VoxCPM's own estimates (guide read 2026-12-22). VibeVoice has training code only for speech recognition, Chatterbox none. Licences: [licences](licences.md); non-commercial recordings make a non-commercial voice.

## Data

What the VoxCPM guide asks for (read 2026-12-22):

- 5-50 clips of one speaker for a clone, 3-30 s each, 50-500 for a style. One JSONL line per clip: `audio`, `text`.
- Trim silence at the end to under 0.5 s. Long silence is the usual reason why a fine-tuned voice does not stop.
- Transcripts in normal sentence case, never all capitals.
- 30-50 % of the lines with a `ref_audio`, another clip of the same speaker, so that the model keeps both ways of cloning.

A denoise pass made no audible difference on clean takes; skip it unless the source is noisy. Before training, run `voxcpm validate --manifest train.jsonl --sample-rate <rate of your clips>`: with its default of 16000 it reports good 44.1 or 48 kHz clips as errors, although the trainer resamples them.

## VoxCPM settings

Start from `conf/voxcpm_v2/voxcpm_finetune_lora.yaml` and copy the recipe into it (`tw.py config --trainer voxcpm` lists the values), then `tw.py run <recipe> -- python scripts/train_voxcpm_finetune.py --config_path <yaml>`.

| recipe `config` | VoxCPM YAML |
|---|---|
| lr | `learning_rate` |
| steps | `num_iters` and `max_steps`, both the same. The loop ends at `num_iters`; `max_steps` sets the learning-rate schedule and nothing else |
| batch / grad_accum | `batch_size` / `grad_accum_steps`; one step uses batch x grad_accum clips |
| save_every | `save_interval`, and `valid_interval` with a `val_manifest` |
| rank / alpha | `lora.r` / `lora.alpha` |
| seed | none: the script seeds 42 every time, so leave `config.seed` at 42 |
| base / dataset / output.dir | `pretrained_path` / `train_manifest` / `save_path` |

`sample_rate` is what the model reads, not what your clips have: 16000 for VoxCPM2, 44100 for 1.5.

## Pitfalls

- The script goes on from `<save_path>/latest` without asking. A new run needs a new folder.
- Too long is worse than too short. The guide stops after 1-3 epochs, in an example with 1,000 clips and 62 steps an epoch. With a few dozen clips that is fewer steps than the 100 the YAML warms up for, so there save every 50 steps and take the last checkpoint that still says what the text says: ignoring the text is the first sign of overfitting.
- A voice designed from a prompt is not a stable identity: render one clean reference clip and clone or train from that frozen clip.
- Judge checkpoints by ear, blind, against the zero-shot clone ([eval](eval.md)).
