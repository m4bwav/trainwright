# Licences of common bases

Read on 2026-12-22 from each model's card or licence file; the links are in [RESEARCH.md](../RESEARCH.md) (R-20261222-2). A licence can change with the next release, and the tag on a model page is only a label. Open the file again before you train something to sell or to publish.

A LoRA or fine-tune carries the terms of its base **and** of its data. `tw.py check` knows the names on this page:

- `use: sellable` on a non-commercial base is refused. A commercial licence you hold is written as `licence: "licensed: <reference>"`.
- A base with conditions, or a licence the check does not know, stops a run that is sold or published until `base.terms_ok` (or `dataset.terms_ok`) says what you checked and when. For private use it only warns where a licence leaves countries out.
- Names you never want in something sold go into `hosts.json` as `banned_for_sale`; bases you would rather avoid, as `avoid_bases`. Both are lists of name parts.

## Open: train, sell and publish

| Kind | Base | Licence |
|---|---|---|
| image | Z-Image, Z-Image-Turbo, FLUX.1 schnell, FLUX.2 klein 4B, Qwen-Image and Qwen-Image-Edit of 2025, MOSS-Image | Apache-2.0 |
| image | SDXL 1.0, SD 1.5 | OpenRAIL: its list of forbidden uses has to go into the licence of what you pass on |
| video | Wan 2.1, Wan 2.2 | Apache-2.0 |
| voice | VoxCPM 1.5, VoxCPM2, Qwen3-TTS | Apache-2.0 |
| voice | VibeVoice 1.5B, Chatterbox | MIT |
| text | Qwen3.5 4B and 9B, Qwen3.8 27B, Qwen4 35B-A3B, Gemma 4, Ministral 3 8B, gpt-oss 20B | Apache-2.0 |

## With conditions

| Base | What limits it |
|---|---|
| Qwen-Image 2.x | Qwen Research License: non-commercial, a commercial licence is asked for separately. A model trained on its pictures and passed on has to show "Built with Qwen" or "Improved using Qwen" |
| FLUX.1 dev, FLUX.2 klein 9B | FLUX Non-Commercial License |
| FLUX.3 Image klein | FLUX Kommunity License: non-commercial, except that users under $5M yearly revenue (affiliates included) may use the pictures commercially. Taken from the model card; the licence text itself could not be opened |
| Krea 2 | model, derivatives and pictures commercially only under $1M revenue in the last 12 months, affiliates included. A shared model's name begins with "Krea" and comes with the licence and its notice file; a content filter is required. Krea can end the licence with 30 days' notice |
| Ideogram 4.6 | non-commercial, or commercial under $1M yearly revenue; no hosting, no API |
| LTX-2.x | free under $10M yearly revenue. Fine-tunes, LoRAs and models trained on its output are passed on only under the same agreement, and a receiver above the limit needs a paid licence |
| HunyuanVideo 1.5 | not in the European Union, the United Kingdom or South Korea; output may not improve another AI model |
| MiniMax H3, MiniMax H3 Image | not in the European Union, the United Kingdom, South Korea or the **United States**, and that includes using what they make there. Output may not improve another AI model. H3 also needs written permission above $20M yearly revenue |
| Anima | CircleStone Non-Commercial License. Pictures may be used commercially, and a person acting for themselves may sell LoRA weights they made |

Two traps follow from this table. A dataset generated with HunyuanVideo or MiniMax H3 may not train another model at all, and one generated with Qwen-Image 2.x puts a label on the result. So write the generator into each file's `source` and its terms into `dataset.licence`.

## Data

- Non-commercial data (CC BY-NC) makes a non-commercial model, whatever the base allows. `dataset.licence` takes the licence's own name, or `own` for work you made.
- Share-alike data (CC BY-SA) and most community licences pass their terms on: the model is published under the same licence.
- "No derivatives" means the model stays with you.
- A gated base costs everyone who repeats the run an account and a click on its terms: set `base.gated: true`.
