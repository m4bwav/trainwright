# Ship
<!-- harvestwright: rd-moss-lora-shrink https://www.reddit.com/comments/1yhjkg3/ tier - 2026-12-12 -->

Put the picked checkpoint where it will be used, with its recipe beside it.

## LoRAs (image, video)

- Copy the pick into the generator's `models/loras` folder under a step-suffixed name: `<run>-s<step>.safetensors`. Never overwrite a LoRA a running ComfyUI has loaded (Windows locks memory-mapped files).
- Copy the recipe JSON next to it (`<run>-s<step>.recipe.json`) so anyone can see the base, data, licence and scores.
- Record the shipped file name in the recipe: `tw.py record <recipe> --pick <step> --files <path>`.
- **Shrink before shipping.** `tw.py shrink <lora> --rank 1,4,16 [--dtype bf16] [--out DIR]` truncates each module's update (B @ A x alpha/r) by SVD and writes one file per rank (kohya `lora_down/up` with alpha, or PEFT `lora_A/B`). It reports bytes, energy kept and relative error per rank; then render the same seeds and prompts with each and `tw.py compare`, and keep the smallest rank inside your quality loss. Turbo LoRAs of about 1.2 GB fp32 have been reported to hold their effect at rank 1 (9 MB) and rank 4 (19 MB bf16), with fine text the first thing to degrade. Synthetic test: rank-16 LoRA, 272 KB fp32, to 10 KB at rank 1 and 36 KB at rank 4 bf16, rel. error 0.09 at rank 4. <!-- harvestwright: rd-moss-lora-shrink https://www.reddit.com/comments/1yhjkg3/ tier - 2026-12-12 -->
- **Several LoRAs in one model? Fit them, do not add them up.** Two LoRAs of one base disturb each other wherever their inputs look alike, and adding them (what a loader does with two at strength 1) can wipe one out. `merge` solves each layer so that on every LoRA's own inputs the result answers as that LoRA did alone:
  1. Per LoRA, 32 prompts as it sees them in use, no answers, none of the items you will score: `python lora_inputs.py --base <model> --lora <folder> --prompts p1.jsonl --out x1.safetensors` (text models; needs torch and transformers). Image LoRAs: the ComfyUI node below.
  2. `tw.py merge <lora1> <lora2> --inputs x1.safetensors x2.safetensors --out merged/adapter_model.safetensors`. The rank is the sum of the ranks; `shrink` cuts it.
  3. Score the merged file on every LoRA's own items beside that LoRA alone. `off_target` in the output is a first hint only: the size of the disturbance against the LoRA's own effect. In the five-LoRA test the highest `plain_sum` (3.5) belonged to the LoRA that adding wiped out; in another family a LoRA at 4.3 lost next to nothing.

  Measured on 2026-12-25 on 0.5B text models. Share of a LoRA's own score that the worst-off LoRA kept, average over the combinations of five public classifier LoRAs (50 or 60 items a task; the default `--tau 100` was picked on three of these combinations):

  | LoRAs in the file | combinations | added up | added at 0.7 | `merge` |
  |---|---|---|---|---|
  | 2 | 10 | 0.88 | 0.91 | 0.99 |
  | 3 | 10 | 0.56 | 0.72 | 0.94 |
  | 4 | 5 | 0.34 | 0.59 | 0.90 |
  | 5 | 1 | 0.02 | 0.23 | 0.86 |

  Five LoRAs by five other authors, not used for tuning: worst-off 0.79 added up, 0.86 at 0.7, 0.93 merged; average 0.93, 0.95, 0.97. Dividing by the number of LoRAs (a plain average) was worse than adding on both sets. Not tested: larger text models and video LoRAs. A licence carries over from every LoRA that goes in. <!-- harvestwright: inclusionai-uni-merge https://github.com/inclusionAI/Uni-merge tier - 2026-12-25 -->

  **Image LoRAs: load them at 0.7 each. Merge only when one of them still loses its effect there, and look at the result.** Copy `comfyui/trainwright_nodes` into ComfyUI's `custom_nodes` and restart it. In the workflow you use, put "trainwright: record what reaches a LoRA" where the LoRA loader stands, one LoRA at a time, and run it with 8 prompts of that LoRA's kind (`prompts` says how many, so each gets the same share of the file); it writes `output/trainwright/<name>.safetensors`. Give those files to `tw.py merge --inputs` in the order of the LoRAs. They are big (1.2 GB per LoRA for a 4B model, 2 GB for 9B); delete them afterwards.

  Measured on 2026-12-25, FLUX.2 klein, 4 steps, 768 px, four own test prompts per LoRA: distance of the picture (192 px, RGB) to the one that LoRA makes alone, as a share of the distance with no LoRA at all; lower is better.

  | LoRA, loaded with the others of its set | added up | added at 0.7 | `merge` |
  |---|---|---|---|
  | klein 4B: sprite sheet | 0.34 | 0.63 | 0.32 |
  | klein 4B: 360 degree panorama | 0.95 | 0.87 | 0.55 |
  | klein 9B, held out: sun direction | 0.48 | 0.31 | 0.39 |
  | klein 9B, held out: character consistency | 0.92 | 0.53 | 0.57 |
  | klein 9B, held out: eyes direction | 0.62 | 0.56 | 0.46 |

  The test prompts were new, the input pictures were among the recorded ones. An independent run on new pictures (3 prompts, own seeds) gave consistency 0.51 / 0.31 / 0.33 and eyes 0.68 / 0.49 / 0.62: the merge beat adding every time (seven of seven), and 0.7 beat the merge on both. Only the 4B pair clearly needed the merge: adding lost the panorama, 0.7 lost both. The figure does not see everything: on three faces the gaze that the eyes LoRA turns was mostly gone in all three ways. Few prompts: treat a gap under 0.1 as a tie. <!-- harvestwright: trw-image-lora-inputs https://github.com/inclusionAI/Uni-merge tier - 2026-12-25 -->
- **Changing a LoRA's key names for another tool? Check the row order too.** Names and shapes can all match while the rows are in another order, and the picture still looks plausible. Take the BASE model in both layouts, map a few rows of each kind of layer (attention q/k/v, attention output, both feed-forward layers) and require equality; HTTP Range reads a few kilobytes of a public file. Known case: diffusers' `SwiGLU` keeps the feed-forward input as [value; gate], ComfyUI's MiniMax H3 keeps `mlp.fc1` as [gate; value], so `lora_B`'s two halves must trade places. In three blocks of a published H3 adapter the delta matched "full checkpoint minus base" at a correlation of 0.84-0.97 with the swap and -0.44 to 0.80 without. <!-- harvestwright: nvlabs-anyflow https://github.com/NVlabs/AnyFlow tier A 2026-12-22 -->

## LLMs to GGUF and Ollama

Checked on 2026-12-22 against the source of llama.cpp (1e7cca6) and Ollama 0.40.25. No fine-tune has gone the whole way here yet.

1. Merge the adapter into a 16-bit base: Unsloth `model.save_pretrained_merged(dir, tokenizer, save_method="merged_16bit")`, or PEFT `merge_and_unload()` on a bf16 load.
2. Convert: `python llama.cpp/convert_hf_to_gguf.py <merged-dir> --outfile <name>-f16.gguf --outtype f16`.
3. Quantize: `llama-quantize <name>-f16.gguf <name>-Q4_K_M.gguf Q4_K_M`. Few bits can round a small LoRA away; Q8_0 keeps it best.
4. Modelfile, two lines: `FROM ./<name>-Q4_K_M.gguf` and `PARAMETER temperature 0.7`. Leave `TEMPLATE` out: Ollama then takes the chat template stored in the GGUF, while `TEMPLATE` wants Go syntax and does not understand the base's Jinja template.
5. `ollama create <name> -f Modelfile`, then `ollama run <name>` on two held-out prompts.
6. Unsloth can do steps 1-3 in one call (`save_pretrained_gguf`); check the output with step 5 anyway.

**An adapter alone no longer works in Ollama.** Since 0.34.1 (2026-09-14) `ADAPTER` in a Modelfile ends with "LoRA adapters are no longer supported", and `ollama create` neither converts nor quantizes to GGUF. Merge as above, or keep base and adapter apart in llama.cpp: `python llama.cpp/convert_lora_to_gguf.py <adapter-dir> --base <base-dir> --outfile <adapter>.gguf`, then `llama-cli -m <base>.gguf --lora <adapter>.gguf`.

On Windows, call Ollama at `127.0.0.1`, not `localhost`: `localhost` may resolve to IPv6 first while Ollama listens on IPv4.

AWQ and other GPU quantizations matter only for vLLM-style serving; GGUF is the route for Ollama.

## Voices

Ship the checkpoint plus one rendered reference clip and the recipe into the voice tool's model folder; voicewright uses it from there.

## Licence label

Put the licence into the shipped folder's name or notes when it is non-commercial or has conditions ([licences](licences.md)), so the file never lands in a sellable project by accident. Krea 2, LTX-2.x and Qwen-Image 2.x also ask for a name, a notice or a licence copy beside the weights.
