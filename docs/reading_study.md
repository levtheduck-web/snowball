# Reading study: does "learning by reading" show a tipping point? (pre-registration, 2026-12-27, before any data)

Separate from Snowball. Snowball's rule 1 (everything trained from scratch) does not cover this study, because it
uses pretrained open models: **Qwen3.5-0.8B and Qwen3.5-2B** (Apache 2.0). Nothing is trained. The models only read.
This is prediction 3 of the "Snowball Law" (amendment A2): the same tipping point that may show up in training
should also show up when a model learns by reading. In Qwen 3.5, 3 of 4 layers are Gated DeltaNet, whose memory is
updated by a delta-rule step for every token it reads.

## Material (frozen Snowball files, nothing new)
- Towns with dose >= 24 (54 towns). Background sentences: each revealed relation's first planted wording
  (facts/planted.jsonl, mention_index lowest). The order is shuffled once per town (seed 1) and fixed.
- Targets: each town's **fitting** probe items (facts/probe_items.jsonl): first teaching sentence and first quiz
  wording with its 5 choices. They share no content words with the background (checked by the generator).
- Reading amounts k = 0, 2, 4, 8, 12, 16, 20, 24 background sentences: the first k of the town's fixed order, so the
  contexts are nested.
- Two contexts at every k:
  - **related:** k of the town's own background sentences;
  - **control:** k background sentences of the next town in the list (dose >= 24, wrapped around), naming that town.
    Same style and length, nothing about the target town.

## Measurements (per model, item, k, context)
- **surprise_bits:** total -log2 p of the target teaching sentence's tokens after the context (a space joins them;
  sentences are joined by single spaces).
- quiz: the 5 choices scored as summed log p(" " + choice | context + " " + quiz prefix); correct if the right answer is top.
- **Gain** at k = surprise(control, k) - surprise(related, k): bits saved by reading about the town itself.

## Tests, the same for each model (Holm across the two models for R1 and for R2, alpha 0.05)
- **R1 (reading helps):** in OLS of gain on k with item fixed effects and town-clustered SE, the slope is > 0, p < alpha.
- **R2 (tipping point):** gain against k, all items: OLS with item fixed effects, comparing by AIC
  smooth (k, and log2(1 + k)) against threshold max(0, k - c) for c in 2, 4, ..., 20 (best c, charged one extra parameter).
  Score = AIC(best smooth) - AIC(best threshold). **Tipping point** if score >= 10 and the threshold slope > 0;
  **smooth** if score <= -10; otherwise inconclusive. R2 also needs R1 to pass.
- Secondary, descriptive only: quiz accuracy (related vs control) against k.
- Known limits, stated now: k only goes to 24; the control town's sentences change too, so gain mixes "learning
  about this town" with "the other town's sentences being unhelpful"; a 0.8B/2B model may not be like bigger ones.

## Run
`reading/reading_study.py push` sends one Kaggle T4 job (internet on, to download the two models; float32).
Results: results/reading/<model>.jsonl (one row per item, k, context) and results/reading/analysis.json.
