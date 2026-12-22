# Evaluation against the base

A checkpoint is picked by comparing it with the base model on held-out inputs, never by loss and never by the final step alone. Scores go into the recipe with `tw.py record <recipe> --score name=value --pick <checkpoint>`.

## Image and video LoRAs

1. Write a **held-out sheet** into `eval.sheet`: 6-12 prompts that are not training captions, with fixed seeds.
2. Render the sheet with the **base** and with **each saved checkpoint** (every 100 steps), in the real inference graph: the target model (base or turbo), the sampler and any companion LoRA loaded. Trainer samples skip companion LoRAs and mislead.
3. Add the **strength-0 control**, the same graph with the LoRA at weight 0. If strength 0 already looks right, the prompt is doing the work, not the LoRA. Then sweep strength (0, 0.6, 0.8, 1.0, 1.2).
4. Lay out a contact sheet: rows = checkpoints, columns = seeds.
5. **Blind ranking** with artwright-judge: pairs in both orders, ties when they disagree, batch rank for many checkpoints. Trust a vision judge's yes and check its no.
6. The owner picks by eye from the top few. Expect the best step early; a later step that looks overcooked confirms the peak.
7. **Settings need more than one seed.** Two trainings that differ only in the seed also differ in quality. Before you call a rank, learning rate or trainer better, train both sides with several seeds and compare the pairs (R-20261222-5).

## Voices

- Render the same held-out lines (not in the training set) with the zero-shot clone, the base and each checkpoint.
- A person listens, blind: shuffled names, A/B pairs, picks recorded on a decision page (askwright). Automated speaker similarity can screen out wrecks but does not pick the winner.
- Listen for drift over long lines, mispronounced names and breath artefacts.

## LLMs

- **lm-evaluation-harness** (EleutherAI, 0.4.13 read on 2026-12-22): `pip install "lm_eval[hf]"`, then run the same tasks on base and fine-tune with `lm-eval run --model hf --model_args pretrained=<path>,peft=<adapter> --tasks <tasks>` to catch lost general skill.
- A **held-out prompt sheet** from the target task, answered by base and fine-tune, compared blind by a person or a judge model with the order swapped.
- After GGUF quantization, re-run a few prompts: quantization can undo a small fine-tune.
- Better: score the quant by mean KL against the unquantized model on a fixed text of base-model outputs. In llama.cpp: `llama-perplexity -m <name>-f16.gguf -f sheet.txt --kl-divergence-base f16.kld`, then `llama-perplexity -m <name>-Q4_K_M.gguf --kl-divergence-base f16.kld --kl-divergence`. Keep the text short, the first file holds the odds of every token in the vocabulary (Wikitext-2 gives 11 to 37 GiB). Treat gaps inside the rebuild spread as ties, and count loops and cut-offs in a few long answers, because a lower KL can still loop (R-20261216-1).
- **Know the loss floor.** An untrained model's held-out loss is ln(vocab), about 10.8 for 50k tokens. `tw.py record --score eval_loss=X --vocab N` warns `LOSS-AT-CHANCE` at 0.9 x ln(N) or above: nothing was learned, or labels or template are broken (Cohen 2025, ch. 4, loss project).
- **Compare like with like.** Perplexity moved from about 800 to 185 for one model just by raising the window from 32 to 1024 tokens. Record `eval.window`, `eval.stride`, `eval.tokens_hash`, `eval.tokenizer` and, for generated answers, `eval.decode` (greedy, or temperature, top-p and seed); `tw.py diff` refuses scores from different setups (`EVAL-MISMATCH`) (ch. 4, perplexity project).
- **Own multiple-choice sheet** (when lm-eval-harness does not fit): score each choice by the mean log-probability of the choice's tokens only, context left out, averaged so long answers are not penalised. Use log_softmax, never a hand-written softmax (ch. 4, HellaSwag project).
- **Compare in pairs.** Base and fine-tune answer the same items, so test the items where they disagree: `tw.py compare --paired a.jsonl b.jsonl [--pairs K]` (lines `{"id":..., "correct": true}`) runs an exact McNemar test with threshold 0.05/K for K checkpoint pairs and says "not distinguishable" above it; under 200 items any ranking is indicative and the blind human pass decides; NaN values refuse (`EVAL-NAN`). Dedupe the sheet first: the test assumes independent items (ch. 4, HellaSwag part 6).

## Record

Every eval names the base, the checkpoint, the seeds and the sheet so a rerun can repeat it. `tw.py diff <a> <b>` compares two recipes' settings, data and scores.

**Is the rerun the same run?** `tw.py diff <a> <b> --weights` gives the cosine between the updates the two LoRAs add to the model. Measured on SD 1.5 with ai-toolkit, 200 steps from one recipe: 0.9997 with the same seed, 0.11 when the seed never reached the trainer. Do not take a cosine over the whole file: it counts the stored alpha values, which are equal in every run, and gave 0.96 for the second pair (L-023).
