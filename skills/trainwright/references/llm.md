# Small LLM fine-tune

LoRA and QLoRA on a 16 GB GPU. Using local models belongs to local-delegate. Smoke-proven 2026-11-27: Unsloth QLoRA of Qwen2.5-0.5B-Instruct, 20 steps in 30 s, learned the trigger format (L-020). Versions and figures were read on 2026-12-22.

## Trainer choice

| Trainer | Notes | On 16 GB |
|---|---|---|
| Unsloth | fastest; Windows, Linux and Macs (MLX); exports GGUF | its table of minimum memory for 4-bit QLoRA: 8B 6 GB, 14B 8.5 GB, 27B 22 GB. Longer sequences and larger batches add to that |
| Unsloth on a packed GGUF (since 2026-12-07) | trains the LoRA on the GGUF you will run, layers offloaded to RAM: `from_pretrained(model_name, gguf_file=, gguf_packed=True, offload_layers="auto")` | vendor figures: Qwen3.8 27B and Qwen4 35B-A3B in about 5-6 GB with the LoRA on the attention layers and 1,024 tokens; 32 GB of RAM advised. Not run here |
| TRL 1.20 (`SFTTrainer`) + PEFT + bitsandbytes | plain Hugging Face stack, SFT, DPO, GRPO; brings its own agent skill, `trl-training` | by model size in 4-bit, as above |
| Axolotl 0.22 | YAML-driven; Python 3.12 and PyTorch 2.13 or newer; on Windows through WSL2 or Docker | not measured |
| PocketRL (RLVR, arXiv 2611.37942) | RL from verifiable rewards on one card | 7B does not fit (22.5 GiB peak); 1.5B peaked at 14.3 GiB on a 32 GB card |
| LoGRA (arXiv 2610.06647) | full-weight RL with gradient sketches; LoRA beat it at 1.5B on score and speed | none measured |

Take an ungated base with an open licence: Qwen, Gemma 4, Ministral 3, gpt-oss ([licences](licences.md)).

## Starting settings

Rank 16, alpha 16-32, lr 2e-4 (5e-6 for DPO and GRPO), batch 2 with grad accumulation 4-8, 2,048 tokens, 1-3 epochs, `save_every: 100`, a fixed seed, 4-bit base (`quant: 4bit`). A few hundred to a few thousand clean examples beat many noisy ones.

## Mapping (Unsloth smoke-proven; TRL and Axolotl unproven)

`tw.py config --trainer unsloth` or `trl` lists the settings. Write your training script with them and start it with `tw.py run <recipe> -- python train.py`, so that the gates run and the recipe keeps the command, the log and the exit code.

| recipe `config` | Unsloth / TRL |
|---|---|
| rank / alpha | `get_peft_model(r=, lora_alpha=)` / `LoraConfig(r=, lora_alpha=)` |
| lr, steps | `SFTConfig(learning_rate=, max_steps=)` (or `num_train_epochs`) |
| batch / grad_accum | `per_device_train_batch_size` / `gradient_accumulation_steps` |
| save_every | `save_steps` with `save_strategy="steps"` |
| seed | `seed`, and in Unsloth also `get_peft_model(random_state=)`: the LoRA's first weights come from that one |
| max_seq_len | `from_pretrained(max_seq_length=)` / `SFTConfig(max_length=)`; TRL cuts every example at 1,024 tokens when it is left out |
| quant 4bit | `load_in_4bit=True` / `BitsAndBytesConfig(load_in_4bit=True)` |
| base / dataset / output.dir | `model_name` / `load_dataset("json", data_files=)` / `output_dir` |

Axolotl's YAML: `lora_r`, `lora_alpha`, `learning_rate`, `max_steps`, `micro_batch_size`, `gradient_accumulation_steps`, `save_steps`, `seed`, `load_in_4bit`, `output_dir`, and `sequence_len`: left out it is 512, and longer rows are dropped.

## Pitfalls

- Use the base's own chat template for training and inference; a mismatch looks like a broken fine-tune.
- Batched padding needs the attention mask, padded positions left out of the loss, and a pad token (GPT-style tokenizers often have none); without the mask losses are quietly wrong.
- Call `model.eval()` before scoring: dropout left on gives noisy, unrepeatable numbers.
- Hold out 5-10 % of examples and evaluate base vs fine-tune on them ([eval](eval.md)); a falling loss alone proves nothing.
- A second run in the same `output_dir` leaves its checkpoints between the old ones. The Hugging Face trainers go on from a checkpoint only when told to (`resume_from_checkpoint`), so use a new run name.
- Merge the adapter into a 16-bit copy of the base before GGUF conversion, not into the 4-bit one. Cutting the merged model down to few bits can round a small LoRA away: compare afterwards, or ship the adapter beside the base ([ship](ship.md)).
