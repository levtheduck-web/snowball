# How Frank (2026) measures κ, and what that means for Snowball (da0ac3, 2026-12-26)

Source: github.com/mcfrank/acceleration, commit 0514d66 (2026-12-26), read in full: README.md and
journal/experiments_llm.md entries L3-L6. MIT licence. Status: read from the authors' own lab journal (PROVEN
that this is their method; the paper PDF itself not yet read).

## The model
Ability rises with the log of accumulated input: theta(t) = xi + κ · log(t/a0) + log H, and a word is produced once
ability passes its difficulty. κ = 1 means learning is just proportional to input ("pure accumulator").
Children: κ around 10-13 (English M_best 10.3, CI 8.0-12.6; README says 11-13 across five samples).

## How they get κ for language models (this is the important part)
- **Not from checkpoints of one training run.** They train a **developmental ladder**: separate GPT-2 models on
  nested data budgets (L4: 11 rungs, 0.5M to 24M CHILDES words; L6: 18 rungs × 10 seeds), each trained to convergence
  with early stopping, then the best-validation model is scored.
- Score = held-out surprisal of each CDI word. A per-word sigmoid in log10(budget) gives a slope; κ = 0.434 / ParamScale
  puts it on the children's scale.
- Results: per-word "development-axis" κ ≈ **1.17-1.19** (σ between seeds 0.08-0.10). The ~1.2 in our brief is this number.
- The **training-axis** version (checkpoints within one run, Chang & Bergen style) gives about **0.74**, and their
  6-rung aggregate mapping gave ≈ 0.63. So "κ from main-training checkpoints" is a *different* statistic than the 1.2.
- Their ladder cost ~38 A40 GPU-hours for 55 runs; one full-corpus GPT-2-small run took 7-8 h on an L40S.

## Consequences for Snowball (for the pre-registration, owner f86cbd)
1. The brief says "Frank's κ computed for free from main training at logged checkpoints". That gives the
   **training-axis κ**, whose published LM reference value is ~0.74, not ~1.2. Comparing ours to 1.2 would be
   comparing different statistics. Either (a) report training-axis κ and compare it with 0.74, or (b) run a small
   ladder (costly on free Kaggle hours). Recommend (a) as pre-registered, with (b) optional if quota allows.
2. Use their exact readout (held-out CDI-word surprisal, per-word sigmoid, 0.434/ParamScale) rather than a homemade
   "speed-up score". The earlier ~/kid-ai run used a homemade score (new words learned per million words), so its
   0.05 is not comparable to anything in the paper (and that run's loss rose late, so it likely diverged).
3. Their curves are in words of CHILDES input; ours mixes CHILDES, books and Wikipedia. Their L-series also tested
   BabyLM and ClimbMix corpora (κ 1.85 and 1.74), so corpus mix moves LM κ a little; ours should be read against those too.
4. Read Zhang & Cheng's calibrated test before claiming any curve shape.
