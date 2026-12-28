# Pre-registration (FROZEN 2026-12-27 05:15 UTC, before any training run)

Drafted by session f86cbd; frozen by f25963 after the project lead approved decisions D1-D4 (2026-12-26) and
handed the freeze decision to Claude ("you decide what's for the best", 2026-12-26). Changes from here on go
only in the dated "Amendments" section at the end, with a reason. Nothing in the project may edit this file
automatically (rule 7). Items marked **[PILOT]** are fixed by the rule written here, applied once from pilot
data, and recorded as an amendment.

### Frozen materials (SHA-256)
| File | SHA-256 |
|---|---|
| `facts/world.json` | `9a8172faa948b00be7446aefac01b832017fec866494ff7e08d33b682db54a76` |
| `facts/assignments.csv` | `008f214ee0bc6828dbf897c0f890ded9a6f3133ea5bce41e5246e3afe2949d6b` |
| `facts/planted.jsonl` | `000ba924eae7281a7b85e34b6688744d858aeaae20b29c00d16683023b6b89c1` |
| `facts/probe_items.jsonl` | `967d77b91670cceb2ca5ad3dc9aba23ac8d55865167088e3df28e10278d951c3` |
| `facts/background_quiz.jsonl` | `3efed7e59ada62430ce04f678876bbc83bd0c2a4dac241768e6daf6112fb6c1c` |
| `models/tokenizer.json` | `20bf2a0023afbf06612654e1dcba0ce9f8689cd44e69cc441efe13d51f4cf457` |
| `data/clean/curriculum.txt` | `ab9b2026ba03d815a478421389beeda9819a4f204cba2a4346982bc13e6e0fde` |
| `data/clean/pilot.txt` | `78666e47171cc7ca7b17c6f60b3ba4a13739a32aff109c0e0725cac3b5982fde` |
| `data/clean/cdi_contexts.jsonl` | `a469a815f22e03ffb497c75acbc5b38951c0e0d141da9d94f9f5d8197ae893f4` |

---

## 1. Question and the one main test

**Question.** Does a small GPT-style model trained from scratch show "accelerating returns" for knowledge:
does knowing more about a thing make new, related facts about it easier to learn, and does that advantage
**grow over training**?

**Main test (H1), plain model only:** the **Snowball Index** for **fitting** facts is positive. The index is the
dose × training-progress interaction on how fast probe items are learned (section 5.1).
"Richer towns are easier at one checkpoint" alone does **not** count; the advantage must grow.

A result on the plain model counts whatever happens with the add-ons.

## 2. The town world (frozen materials)

- Generator: `generators/towns.py`; word lists and templates: `generators/world_spec.py` (hand-written by us,
  filled in by the program; no AI-model output; the lead confirmed this is allowed under rule 2, D4).
- Seed **20261226**, 200 towns. Names: 2-3 invented syllables, absent from every curriculum file (checked).
- 8 **facets** (economy, landscape, climate, food, festival, founder, water, transport), each with 5 values,
  drawn at random and independently per town.
- 32 **background relations** (4 per facet). A town's facet value fixes all 4 answers.
- **Dose** = number of the 32 background facts planted for a town: 0-32, balanced (each value used 6 or 7
  times), random order. Which facts are planted is a random subset.
- **Equal exposure:** every town gets 32 slots × 8 sentences = **256 mentions**. A planted fact gets 8 distinct
  wordings (2 phrasings × 4 frames). An unplanted slot gets 8 fact-free filler sentences in the same frames
  ("In Gofar, my uncle lost a glove at dusk."). Total planted text: 51,200 sentences, 629,085 words.
- **Schedule:** mention *k* of every town sits in the *k*-th equal slice of the planting span, at a random
  point inside the slice. The planting span is the **first 20% of the curriculum** (`--plant-span 0.2`, decision D1).
- Saved: `facts/world.json`, `facts/assignments.csv` (randomization table), `facts/planted.jsonl`,
  `facts/probe_items.jsonl`, `facts/background_quiz.jsonl`. The SHA-256 of each is in the table at the top.

### Probe items (three tiers, every quiz a 5-way choice, chance = 20%)
| Tier | Per town | What it is |
|---|---|---|
| Reworded (positive control) | min(4, dose) | a planted background fact, taught in a new phrasing |
| Fitting (main test) | 8, one per facet | a new fact that follows from the facet value in the real world (fishing town → children collect *shells*) and shares no content word with any background text |
| Unrelated (secondary) | 8 | a new fact with a random answer, unrelated to the facets (the mayor's dog is named *Rex*) |

For fitting items, **support** = how many of that facet's 4 background facts were planted (0-4). It is used only in exploratory analysis.
Each item has 2 probe-teaching sentences (probe frames) and 3 held-out quiz wordings (quiz frames + a phrasing
never used for teaching). 3,933 items in total.

### Checks that must pass before any training run (`python -m generators.checks`, exit 0)
Equal mention counts; fact sentences = dose × 8 for every town; no answer word inside any template; fitting and
unrelated items share no content word with their town's planted text (a match = equal words, one word starting
with the other at ≥4 letters, or the same first 5 letters); no probe or quiz wording in the planted text; no
fitting/unrelated answer and no unplanted background answer in the town's planted text; no town name in any
curriculum file. Unit tests: `tests/test_world.py`.

## 3. Curriculum and model

- Order: CHILDES (child-age order, 16.2M words) → Gutenberg children's books (easiest first) → Simple English
  Wikipedia (29.5M), about 100M words in total (data/README.md). Planted lines are inserted by `data/prep/build_curriculum.py`.
- Tokenizer: our own byte-level BPE, 16,384 tokens, trained on the curriculum without the planted text (training/tokenizer.py).
- Model: GPT-style decoder, 8 layers, width 384, context 256, 20.6M parameters (models/gpt.py).
- Main training: **AdamW** (β 0.9/0.95, weight decay 0.1), peak LR 6e-4, 1% warm-up then cosine to 10%, batch
  ~64k tokens, bf16, **one pass** over the curriculum. Same for every seed and every add-on.
  **[PILOT]** If the pilot loss rises for >5% of training (divergence), the LR is halved once, before freezing.

## 4. The probe (identical at every checkpoint, for every model)

- **Checkpoints:** 4 by default, at 25 / 50 / 75 / 100% of main-training tokens (all after planting ends, D1).
  **[PILOT]** Use the largest count from {4, 6, 8} for which the full main study fits in 60 GPU-hours (D3).
  Extra checkpoints are spaced evenly in tokens between 25% and 100%.
- At each checkpoint, a throwaway copy of the model is trained on **all probe items at once**.
  - Optimizer: AdamW, fresh state, **constant LR 3e-4**, weight decay 0, batch 32 sequences.
  - Each batch: 16 probe sentences (sampled uniformly from all items' teaching sentences) + 16 lines from a **fixed
    replay buffer** of 4,096 curriculum lines (drawn once with seed 1, identical for every checkpoint and model).
  - Quiz at step 0 (before teaching) and then every **20 steps**; step cap **[PILOT]** (rule below).
- **Quiz scoring (per item, per quiz wording).**
  - For each of the 5 choices, compute the summed log-probability of " " + choice after the quiz prefix.
  - Subtract the same choice's summed log-probability after the same prefix with the town name replaced by a
    **control name**: one of 5 extra names made by the same generator, never planted and never taught.
    This removes the bias from answer length and frequency.
  - The calibrated score is s(choice) = log p(choice | prefix) − mean over the control names of log p(choice | control prefix).
  - The quiz wording is correct if the right answer has the highest s.
  - The item **passes a quiz** if it is correct on at least 2 of its 3 quiz wordings.
- **Learned** = passed two quizzes in a row. Cost = 6 × parameters × probe tokens processed up to the second
  of those two quizzes. With equal model size this is proportional to steps; FLOPs are kept for the add-ons.
- Items not learned by the step cap are **right-censored at the cap**, not dropped.
- **[PILOT] step cap:** the smallest of {500, 1000, 2000, 4000} steps at which ≥80% of **unrelated** items are
  learned at the pilot's last checkpoint.
- Also logged at each checkpoint (no extra teaching): zero-shot accuracy on the 32 × 200 background quiz
  (`background_quiz.jsonl`), with the same scoring rule.

## 5. Analysis

### 5.1 Main test: Snowball Index (fitting tier, plain model)
- Survival model (Cox proportional hazards) of time-to-learned, in probe steps, censored at the cap.
- Predictors: dose (0-32, centred, per 10 facts), progress (log2 of main-training tokens at the checkpoint,
  centred) and **dose × progress**. Strata: relation × seed. Standard errors are robust, clustered by town.
- **Snowball Index** = the dose × progress coefficient. A positive index means the learning-speed advantage of richer towns grows with each doubling of training.
- Inference: a **permutation test**. Shuffle the dose labels across towns 2,000 times, refitting each time.
  The p-value is two-sided.
- **H1 is supported** if the index is > 0 and the permutation p < 0.05.
  A negative index with p < 0.05 is reported as "advantage shrinks", not as support.
- Seeds are pooled in one model, with seed as a stratum. The number of seeds is set in the pilot (section 6).

### 5.2 Positive control (must succeed for any conclusion)
- (a) Zero-shot background quiz: planted facts are answered more accurately than unplanted ones, and above the 20% chance level.
- (b) Probe: reworded items are learned faster than unrelated items, measured as a Cox hazard ratio with town-clustered SE, p < 0.05.
- If the control fails, the probe is declared broken and **no conclusion** is drawn from 5.1.

### 5.3 Secondary tests (stricter bar: Holm-corrected, family α = 0.05)
1. The Snowball Index for **unrelated** items.
2. **Fitting minus unrelated**: the tier × dose × progress three-way interaction (same model, both tiers).
3. Training-axis **κ** compared with 0.74 (section 5.4).

### 5.4 κ for word learning (Frank 2026 method; see docs/kappa_method.md)
- Logged at 40 log-spaced points per main run (`--cdi_points 40`). `analysis/cdi.py`: held-out surprisal of each
  single-token CDI word (`cdi_words.txt`, MIT; with a leading space) in up to 30 contexts per word from `childes_val`,
  using the last 64 tokens of context. This is cheaper than Frank's 200 contexts / 128 tokens, a stated deviation.
- `analysis/kappa.py`: Frank's 4-parameter logistic per word in **log10(words seen)**. Keep words with
  0.01 < ParamScale < 10 and a surprisal range > 1 nat. κ_w = 0.434 / ParamScale. Report the median κ_w with a bootstrap CI.
- This gives the **training-axis κ**. Its published language-model reference is **≈ 0.74**. The ≈ 1.2 in the brief
  comes from a ladder of separately trained models (development-axis κ), so it is **not** the comparison for our number.
  Children ≈ 10-13. We compare with 0.74 (D2). A ladder is optional, only if quota is left.
- Before any statement about curve shape, apply the calibrated test from "When a Learning Curve Bends, Who Bent It?" (NeurIPS 2026).

### 5.5 Exploratory (labelled exploratory, no claims)
Support (0-4) instead of dose; per-facet indexes; zero-shot fitting accuracy before any teaching; forgetting
of background facts across checkpoints.

## 6. Pilot (Phase 2) and its gate

Runs on Kaggle (the lead chose this over a ~3 h laptop run, 2026-12-26), so the Phase 3 runner is built first.
Plain model, ~10M-word slice of the curriculum (same mix and order) plus **all** planted sentences, 1 seed.
Towns are planted in the first 20% of the slice. The probe runs at 2 checkpoints (50% and 100% of the pilot), plus one early probe (25%, just after planting) to see whether anything can be learned that early.

Note on density: towns are ~6% of the pilot text but ~0.6% of the main run. Passing the pilot does not guarantee the
effect survives at the lower density (see the main-run check below).

**Gate (all must pass before main runs):**
- G1. The positive control 5.2(a) holds at the pilot's last checkpoint, and town-level zero-shot background
  accuracy rises with dose (Spearman ρ > 0, p < 0.05).
- G2. Positive control 5.2(b) holds.
- G3. Measured time per main run + probes × checkpoints × seeds fits the compute budget: **≤ 60 Kaggle GPU-hours** for the plain model (D3).
- Fallbacks, in order, if G1 or G2 fails: (1) more mentions per fact (8 → 16: each wording twice), (2) the next
  model size up (12 layers, width 512). Then report to the lead.

**Power check (sets the number of seeds).** From the pilot's fitted model, simulate main-study datasets in which the true
Snowball Index equals the smallest effect worth detecting. That effect is defined as: the dose advantage at the
last checkpoint is 1.5× the advantage at the first. Choose the smallest number of seeds from {3, 4, 5} that gives ≥80% power.
If more than 5 are needed, report to the lead.

**Main-run check:** if the main run's first-checkpoint (25%) background quiz shows no dose effect (G1 test, p ≥ 0.05),
apply fallback (1) before continuing, and record it as an amendment.

## 7. Interpretation table (written before any data)

If the positive control fails: the probe is broken and nothing below applies.

| Fitting index | Unrelated index | Meaning |
|---|---|---|
| > 0, significant | not significant | **Snowball through knowledge**: richer background makes fitting facts increasingly easier; knowledge acts as scaffolding. |
| > 0, significant | > 0, significant | Richer towns get easier for **any** new fact. Familiarity-like rather than knowledge-specific (exposure was equalized, so it isn't raw familiarity). The 5.3(2) difference decides whether fitting is special. |
| not significant | not significant | **No snowball** in the plain model. A real negative result (if the control passed and power was adequate). |
| not significant | > 0, significant | Unexpected; reported as is, with no snowball claim. |
| < 0, significant | any | The advantage **shrinks** over training (e.g. forgetting or interference); reported as such. |

| κ (training-axis) | Meaning |
|---|---|
| CI includes ~0.74 | Word learning like other language models: no acceleration. |
| Clearly above 0.74, below ~10 | More acceleration than reference language models, still far from children. |
| In the 10-13 range | Child-like acceleration. An extraordinary claim; requires the calibrated curve test and every seed to agree. |

## 8. Add-ons (Phase 4b; each pre-registered here before its run)
Flashcards, growing brain, looped depth. Each is compared with the plain model on the Snowball Index (fitting) at
**α = 0.01, Holm-corrected across the three**, at equal compute (FLOPs).

## 9. Decisions by the lead (2026-12-26: all four recommendations accepted)

- **D1. When town sentences appear.** The brief spreads them evenly over all of training. Problem: at the 10%
  checkpoint a town has had only ~10% of its mentions. A growing advantage for richer towns would then appear
  automatically, because the background is still being read, even if the model's learning never speeds up.
  Options:
  (a) Even spread, as in the brief, with the measured background-quiz accuracy added as a control.
  (b) Plant everything in the first 20% of training (`--plant-span 0.2`), and probe at 25 / 50 / 75 / 100%. The knowledge is then fixed and only the learner changes.
  Forgetting would work *against* a snowball, so a positive result is more convincing.
  **Chosen: (b).**
- **D2. κ comparison number:** 0.74 (training-axis), not 1.2. **Chosen: yes.**
- **D3. Compute budget** for the main study, in Kaggle GPU hours (free tier ≈ 30 h/week).
  **Chosen: at most 60 h (about 2 weeks) for the plain model.**
- **D4. Rule 2:** hand-written templates and word lists, filled in by our program. **Chosen: allowed.**

## Amendments

### A1. 2026-12-27 ~03:00 UTC-8 (f25963): pilot gate failed; fallbacks (1) and (2) applied as written in section 6
- Pilot result (results/kaggle/pilot/out/pilot/pilot_gate.json, analysis/pilot_gate.py, unchanged since before the
  data): **G1 fails** (background accuracy revealed 0.190 vs unrevealed 0.196, chance 0.20; dose Spearman
  rho = -0.07, p = 0.31), **G2 fails** (hazard ratio 1.02, p = 0.69). Training did not diverge. Final loss 6.47 after
  237 optimizer steps.
- Fallback (1), more mentions (8 -> 16, each wording twice): facts/planted16.jsonl, made by data/prep/make_planted16.py
  (copy placed halfway to the same town's next mention; last mention copied in place; same rule for every town;
  tested in tests/test_planted16.py). Pilot slice rebuilt with it: data/clean/pilot16.txt (keep 0.1).
  sha256 planted16.jsonl adc83e7105f888408f4b6e09da1941d3d7b96439cb2b78fef282a1c2b2d62465,
  pilot16.txt 698bc118bdde5ec853b8e9cb4f60b491cb373f57651b8cfd7f2eebe64dce2785. Plan kaggle/plans/pilot16.json.
- Fallback (2), next model size (12 layers, width 512), read as **cumulative** with (1): plan
  kaggle/plans/pilot16big.json. It runs at the same time as (1) only to use Kaggle's two job slots; it counts only
  if (1) fails the same gate. If both fail: report to the lead (no further changes made overnight).
- Everything else as frozen (same gate program, same probe settings, cap 2000 in the pilot).


### A2. 2026-12-27 ~11:00 UTC-8 (f25963): two extra predictions ("Snowball Law"), added before any main-run data
- Reason: the lead asked to test a proposed law: how hard a fact is to learn depends on how surprised the model is by
  it given what it already knows, and related knowledge may act like a chain reaction with a tipping point.
  Written before the main run starts, so it is confirmatory; it changes nothing in sections 1-8.
- New measurement: probes/probe.py also logs `surprise_bits` per item: total -log2 p of each teaching sentence
  (with end-of-text tokens, as taught) before any teaching, averaged over the item's sentences. A pure measurement:
  checked to leave every other probe output identical (same snapshot, same seed, old vs new code).
- P1 and P2, exactly as in analysis/snowball_law.py (its docstring is part of this amendment):
  P1: higher surprise -> slower learning (Cox, all tiers, strata relation x seed x checkpoint, town-clustered SE).
  P2: tipping point vs smooth curve for fitting items (AIC, threshold dose c in 4..28 step 2, 200 dose shuffles).
  "Tipping point" needs AIC(best smooth) - AIC(best threshold) >= 10 with a positive slope; <= -10 means smooth
  (the strong law fails for this model); otherwise inconclusive. Holm across P1 and P2, family alpha 0.05, separate
  from section 5.3. No conclusion from either if the positive control (5.2) fails.
- Known limit, stated now: doses only run 0-32, so a tipping point above 28 cannot be seen.
- The third prediction (learning by reading, in a pretrained Qwen model) is a separate study with its own
  pre-registration (docs/reading_study.md), because rule 1 (trained from scratch) covers Snowball.

### A3. 2026-12-27 ~11:00 UTC-8 (f25963): lead chose Option A, the first quarter of the real run is the gate
- Reason: three pilots failed G1/G2 (A1). All got only ~240 optimizer steps and ended at loss ~6.4, which looks
  too short to learn facts at all (PLAUSIBLE, docs/decision_pilot_too_short.md). The lead chose Option A on 2026-12-27.
- Main seed 0 starts with the frozen design: facts/planted.jsonl (8 mentions), the 8x384 model, data/clean/curriculum.txt.
- Settings from the frozen gate program (analysis/pilot_gate.py on the last pilot, pilot16): **8 checkpoints**
  (25% to 100%, evenly spaced in tokens), **step cap 4000** (the >= 80% rule was not met by 2000), quiz every 20 steps.
- Gate: G1 and G2 are tested on main seed 0's **25%** checkpoint (background quiz and probe), with the same
  functions (g1, g2 in analysis/pilot_gate.py). Pass: seed 0 continues, and the number of seeds is set by the
  same power check run on seed 0's 25% data. Fail: stop and report to the lead. This replaces the section 6
  "main-run check" (fallback (1) already failed as a pilot).
- Hardware: Kaggle T4 x2 (training on one card, probes on the other). Training may move to Kaggle's TPU only if a
  test shows the same loss path; that would be recorded in LAB_NOTEBOOK.md before use. The plan is otherwise unchanged.

### A4. 2026-12-27 ~16:50 UTC-8 (f25963): one diagnostic after the failed A3 gate (lead chose this)
- Reason: the A3 gate failed at 25% (G1, G2). The session also finished checkpoints 36%-100%. Before choosing a fix, the
  lead wants to know if the model learned the planted background facts by the end, or never.
- What is looked at: ONLY the background quiz files (bgquiz_*.json) of main seed 0, all 8 checkpoints, with the frozen
  g1() from analysis/pilot_gate.py. The probe files of 36%-100% (new facts, the Snowball Index) stay unopened.
- Reading, fixed now: if G1 passes at 100%, the gate came too early (facts get learned later in training); if G1 fails
  at 100%, the design does not teach the facts (more mentions or a bigger model needed). Either way this is a
  diagnostic: no main-test result is claimed from seed 0, and any new design is a new amendment before its run.

### A5. 2026-12-27 ~17:15 UTC-8 (f25963): 64 mentions per fact, checked first by a short practice run (lead chose this)
- Reason: A4 showed the planted background facts were never learned at 8 mentions (G1 fails at all 8 checkpoints of
  main seed 0). CLAUDE.md order: more mentions first, then a bigger model.
- Change: each planted line appears 8 times instead of once (8 -> 64 mentions per fact): facts/planted64.jsonl, made by
  data/prep/make_planted_n.py 8 (copy j goes j/8 of the way to the same town's next mention; last mention copied in
  place; same rule for every town; with N=2 it gives exactly the frozen 16-mention file, tested). Curriculum rebuilt
  with data/prep/build_curriculum.py (data/clean/curriculum64.txt). Model, tokenizer, schedule, probes, quizzes,
  analysis: unchanged (20.6M model, 8 checkpoints, cap 4000).
- Practice run (plan pilot64q): the main schedule on curriculum64, stopped at 25% of its steps (--max_steps), so it is
  exactly the first quarter of the new main run. Only the background quiz at 25%; no probe items are taught or scored.
  Pass rule: frozen g1() (analysis/pilot_gate.py) passes on that quiz.
- Pass: the new main run (plan main64_s0, seed 0) starts; A3's gate applies to it unchanged (G1 and G2 at 25%, then
  the power check sets the number of seeds). Fail: stop and report; the next step would be a bigger model, as a new
  amendment.
- Old main seed 0 (8 mentions): its probe files of 36%-100% stay unopened and are not part of the study.
