# Decision for the lead: the pilot is too short to test anything (2026-12-27 morning)

## What happened
- Pilot (20.6M model, 8 mentions): background quiz 19.0% (chance 20%), no dose effect. Gate FAIL (G1, G2).
- Fallback 2 (46M model, 16 mentions): background quiz 19.9%, no dose effect. Gate FAIL.
- Fallback 1 (20.6M model, 16 mentions): background quiz 19.0%, no dose effect. Gate FAIL (07:44).
  Measured cost with the fast quiz: 5.6 GPU-hours per seed (was 13.3).

## Why (PLAUSIBLE, from the training logs)
Every pilot gets only ~240 learning steps (10M words at ~64k tokens per step) and ends at a loss of ~6.4.
A model at that loss has learned roughly which words are common, not facts about anything. Mentions and model size
cannot fix that, which is what both fallbacks showed. The pilot was meant to predict the main run, but the main run
has ~2,260 steps, so the pilot was never a fair preview.

## Options (lead decides; each is a dated amendment, nothing changed yet)
A. **Recommended: "the first quarter of the real run is the pilot."** Start main seed 0 as frozen. At its first
   checkpoint (25%, ~565 steps, all towns already planted) run the same gate (G1, G2) on it. If it passes, the run
   just continues: nothing is wasted. If it fails, stop and rethink. Cost about 1.5 GPU-hours to the answer.
   The plan already has a "main-run check" at 25%; this moves the go/no-go there.
B. Pilot with a smaller batch (8x more steps on the same 10M words). Cheap, but the pilot then trains differently
   from the main run, which weakens what it predicts.
C. Also worth knowing: even the main run is one pass of ~2,260 steps. If A fails, the next honest change is more
   steps for everyone (e.g. two passes over the curriculum), decided before any main result exists.

## Speed (done overnight, measured on Kaggle)
Background quiz ~10x faster (147 s -> 33 s on a 2.3x bigger model); probe ~4x faster per unit of model;
two chips now overlap training and probing. Estimated main study: from ~13 h per seed to ~4-5 h per seed.
