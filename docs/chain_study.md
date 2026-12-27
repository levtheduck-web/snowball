# Chain-reaction training study (pre-registration, 2026-12-27, before any data)

Separate from Snowball: it fine-tunes a pretrained open model (**Qwen3.5-0.8B**, Apache 2.0, LoRA), which
Snowball's rule 1 does not allow. Question: does the **order** of lessons change how many training steps a model needs
to learn the same facts? This is the "invention" of the Snowball Law (amendment A2). Run it whatever P1/P2 show, and
read it with them.

## Material (frozen Snowball files)
- 40 towns: every 5th town of facts/world.json (all doses). For each town: its background facts (first planted wording
  of each revealed relation) and its 8 fitting facts (first teaching sentence). One sentence = one lesson.
- Quiz for every lesson: background facts use facts/background_quiz.jsonl (first wording, 5 choices); fitting facts
  use their first quiz wording. Scored as summed log p(" " + choice | prefix); correct if the right answer is top.
  Learned = correct at two quizzes in a row (as in Snowball).

## Conditions (same lessons, same steps, only the order differs)
1. **random** order, 3 seeds (1, 2, 3).
2. **background first** (readiness): all background lessons (random order, seed 1), then all fitting lessons.
3. **chain reaction**: before each block of 40 steps, every remaining lesson's gradient (LoRA weights, randomly
   projected to 2,048 numbers, seed 0) is measured on the current model. The next 40 steps take, one batch at a time,
   the lessons with the largest summed positive cosine similarity to all other remaining lessons ("detonators first").
- Training: LoRA r = 16 on all attention and MLP projections, AdamW lr 2e-4, batch 8 lessons, one pass (each lesson
  once), float32. Quiz every 10 steps.

## Measures and test
- Main measure: **area under the learned-fraction curve** (mean learned share over all quizzes), all lessons.
- Also: steps until 80% of lessons are learned (or "not reached").
- **Chain-reaction wins** if its area is larger than all 3 random seeds' areas **and** larger than their mean by more
  than 2 standard deviations of the 3. Same rule for background-first. Otherwise: no evidence that order matters.
- With 3 random seeds this is a small, early test (stated now). A win means it is worth a bigger, more powered test
  on Mini and the 9B, not that it is proven.

## Run
`chain/chain_study.py push` (Kaggle T4, internet on to fetch the model). Results in results/chain/.
