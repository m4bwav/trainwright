# Retired learnings: trainwright

Lessons taken out of [LEARNINGS.md](LEARNINGS.md), each with the reason.

### L-015 · 2026-11-19 · `same-seed-not-same-weights`: judge a rerun by its outputs, the weights may drift
- Trigger: a rerun from one recipe had a weight cosine of 0.96 and another final loss (0.010 against 0.023)
- Hypothesis: GPU kernels and caption dropout are not deterministic
- Rule: judge a rerun on the held-out sheet, record the cosine as a drift figure
- Evidence: contradicted by R-20261222-3. The seed had not reached the trainer, and 0.96 came from the stored alpha values. With the right key the updates agree at 0.9997
- Scope: skill
- Status: retired 2026-12-22 · wrong · replaced by L-022 and L-023

### L-013 · 2026-11-19 · `licence-carries-through`: a model inherits the terms of its data
- Trigger: non-commercial training data and clauses against training on outputs carry into the model
- Hypothesis: the licence of the data covers what is derived from it
- Rule: record base and data licences; `check` gates sellable use
- Evidence: R-20261222-2
- Scope: skill
- Status: retired 2026-12-22 · merged into L-024

### L-009 · 2026-11-19 · `trainers-comparable`: either image trainer will do
- Trigger: musubi-tuner and ai-toolkit gave comparable image LoRAs
- Hypothesis: both train the same kind of adapter
- Rule: take either; prove each config generator on the real trainer
- Evidence: one owner's runs before 2026-11-19
- Scope: skill
- Status: retired 2026-12-22 · its second half is L-022

### L-002 · 2026-11-19 · `extend-with-new-name`: extend a LoRA under a new run name
- Trigger: updating a LoRA in place mixed two runs in one folder
- Hypothesis: the resume of L-001
- Rule: `network.pretrained_lora_path` under a new run name
- Evidence: one owner's runs before 2026-11-19
- Scope: skill
- Status: retired 2026-12-22 · merged into L-001
