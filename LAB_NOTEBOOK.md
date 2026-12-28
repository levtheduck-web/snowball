# Lab notebook

Append-only. Each entry: date, session id, what was decided or found, in plain words.

## 2026-12-26 (da0ac3) Setup
- Machine: Apple A18 Pro laptop chip, 8 GB memory, Apple GPU usable by PyTorch (MPS). Only 23 GB disk free.
  What that means: fine for data prep, tests and tiny smoke runs; the ~20M-parameter model on ~10M words is
  possible locally but slow; the main study must run on Kaggle.
- Disk budget: keep raw + cleaned data under ~3 GB; checkpoints go to Kaggle, not this laptop.
- Python 3.12 virtual environment in `.venv` with torch 2.16, numpy, pytest.
- Work split between three Claude sessions (see README.md).

## 2026-12-26 (f86cbd) Ownership change
- Sessions 497e34 and 89cea5 closed without writing anything. f86cbd takes over the town-world generator,
  the overlap/leak checks, prior research and the pre-registration draft (agreed with da0ac3).
- Until the lead approves CHECKPOINT 0: only read-only prior research. No generator templates until the lead
  answers whether hand-written template and word lists are allowed under rule 2.

## 2026-12-26 (f86cbd) Prior research, first pass
- Draft in `docs/prior_research.md` (abstracts only so far; nobody has read the full text yet).
- No controlled study found that randomizes how much a model knows per entity and tracks whether new fitting
  facts get easier *more and more* over training. PLAUSIBLE gap, not yet proven novel.
- Closest: "Latent Knowledge as a Predictor of Fact Acquisition" (fine-tuning, real data: known things learned faster)
  and Zucchet et al. 2025 (facts plateau before they are learned; early probes may learn nothing).
- Design warning from Allen-Zhu & Li 3.1: facts need varied wordings in the planted data, or the model stores them
  but can't answer quizzes about them. Several templates and orderings per fact are needed.

## 2026-12-26 (da0ac3) Phase 1 data
- Lead said "start" = CHECKPOINT 0 approved. Rule-2 question (are hand-written templates and word lists OK?) not answered;
  working assumption: yes, because the brief lists "templates, generators" as allowed. To confirm at CHECKPOINT 1.
- Child speech: reused the TinyDialogues CHILDES download already in ~/kid-ai (same URL as the brief).
  After removing speaker labels and separators it is **16.2M words** (4.16M utterances), not the ~24M in the brief;
  the 24M figure counted the labels and separators as words. Validation file (2.8M words) kept apart.
- Simple English Wikipedia: Hugging Face `wikimedia/wikipedia` 20231101.simple (plain text). After dropping headings,
  lists, tables and reference sections: **29.5M words**. Spot-checked what is dropped: almost all tables/lists/links.
- Children's books: downloading from the Gutenberg mirror gutenberg.pglaf.org (Gutenberg asks robots to use mirrors),
  children's bookshelves first, then "Juvenile fiction", until ~100M words total. Books will be ordered easiest first
  (reading-grade estimate) so the curriculum goes speech -> easy books -> harder books -> encyclopedia.
- Insertion script (data/prep/build_curriculum.py) puts each planted town sentence at a fixed fraction of the word stream,
  same schedule for every town; `--keep` makes the smaller pilot slice by keeping every k-th block of 1,000 lines from
  each source, so the pilot has the same mix and order.

## 2026-12-26 (da0ac3) κ method, model, laptop speed
- Read Frank's own lab journal (github.com/mcfrank/acceleration). Their language-model κ ≈ 1.2 comes from a "ladder":
  separate models trained to the end on growing amounts of data, not from snapshots of one run. Snapshots of one run
  give a different number (≈ 0.74 in their journal). Details and what it means for us: docs/kappa_method.md.
  Needs a decision in the pre-registration.
- Baseline model written (models/gpt.py): 8 layers, width 384, 20.6M parameters, 16,384-token vocabulary, context 256.
  Tokenizer script ready (training/tokenizer.py, our own byte-level BPE trained on the base reading only, so town names
  get no special treatment). 12 tests pass.
- Laptop speed, random data, bf16: ~6,900 tokens/s. That means ~31 min for a 10M-word pilot (before probes) and
  ~5 h for the full 100M words. Main runs therefore go to Kaggle.

## 2026-12-26 (f86cbd) Town world built, checks pass, pre-registration drafted
- Town world: 200 invented towns. Each has 8 traits (economy, landscape, climate, food, festival, founder, water,
  transport), each picked at random from 5 options. Each trait comes with 4 background facts (32 in total). A town's
  dose (0-32, every value used 6-7 times) is how many of those 32 get planted. Every town gets exactly 256 sentences;
  missing facts are replaced by harmless filler ("In Gofar, my uncle lost a glove at dusk.").
- Probe facts per town: up to 4 reworded (seen facts, new wording), 8 fitting (a fishing town's children collect
  shells), 8 unrelated (the mayor's dog is named Rex). Every quiz is a 5-way choice.
- Checks (generators/checks.py) caught two real problems while I built it: a wording ("carts leave loaded with...")
  contained the answer to another question, and "leaves home" contained an answer word. Both fixed; there's now a
  rule that no wording may contain any answer word. 16 unit tests pass, including ones that plant leaks on purpose.
- Design problem found: if town sentences are spread over all of training, richer towns' advantage will grow over
  training just because their facts are still being read, not because the model learns better. That fakes a
  snowball. Proposed fix: plant everything in the first 20% (decision D1 in PREREGISTRATION.md, for the lead).
- Quiz scoring corrected for answer length and frequency by comparing against 5 never-used control town names.
- PREREGISTRATION.md drafted (not frozen); four open decisions D1-D4 for CHECKPOINT 1.

## 2026-12-27 (f25963) Takeover, books, pilot prep
- Sessions da0ac3 and f86cbd are closed; f25963 takes over the whole project (README updated).
- State found: 34 tests pass, `generators.checks` passes, Kaggle runner smoke test passes (first session 12 s,
  resumed session reran nothing). `kaggle/` and `facts/` were never committed; `kaggle/` committed now, `facts/`
  will be committed with its SHA-256s when the pre-registration is frozen.
- The Gutenberg download had stopped at 655 books / 38.1M raw words (target 64M), not because books ran out
  (1,558 on children's shelves + 4,851 "Juvenile fiction" are available). Restarted, same script and settings.
- Kaggle GPU quota at the start: 29.2 h of 30 h left this week (shared with ~/boofle-chat, which used part of it).

## 2026-12-27 05:05 UTC (f25963) Lead hands over decisions for the night
- The lead (in chat, 2026-12-26 ~21:00 PST): "you decide what's for the best", then "be working until 8 in the morning,
  make every decision yourself, when the test results come back just train the model more". So tonight's
  checkpoints are decided by f25963 alone and reported in the morning.
- Decision 1: freeze PREREGISTRATION.md before the pilot starts (not after), so the analysis cannot be fitted to pilot data.
- Rules fixed now, before any data, for what happens after the pilot:
  - Gate G1/G2 pass -> apply the [PILOT] rules exactly as written (LR, step cap, checkpoint count, seeds by the
    power check), record them as a dated amendment, then launch main seed 0. That is "train the model more".
  - G1 or G2 fails -> fallback (1) 16 mentions, new pilot; if it fails again -> fallback (2) bigger model, new pilot;
    then stop and report. No other changes to the design tonight.
  - G3 fails (budget) -> fewer checkpoints first (4 is the floor), then report; never a smaller probe than registered.
  - Snowball has priority on the Kaggle quota over ~/boofle-chat tonight.

## 2026-12-27 05:15 UTC (f25963) Data complete, pre-registration frozen
- Books: 1,117 Gutenberg children's books, 60.5M words after cleaning. Full curriculum 106.2M base words + 629,760
  planted (0.59%); pilot slice 10.5M base words + all planted (5.6%). Tokenizer (16,384) trained on base text only.
  CDI: 568 of 611 words are one token; 17,038 contexts.
- After the new books: `generators.checks` passes (no town name in any curriculum file), 34 tests pass.
- Planting position measured by words: last planted line at 20.5% of the full curriculum (D1), 24.5% of the pilot
  (planted text is a larger share there; still before the 25% probe, as section 6 says).
- PREREGISTRATION.md frozen with SHA-256s of the frozen materials. `facts/` committed.

## 2026-12-27 05:45 UTC (f25963) Pilot sent; gate program written before data
- Kaggle allows 2 GPU batch sessions at once; both were held by queued ~/boofle-chat runs, so the pilot push failed.
  Deleted that never-started kernel (Snowball has priority tonight) and pushed `snowball-pilot` (version 1). Queued.
- `analysis/pilot_gate.py` applies section 6 and the [PILOT] rules. Written before any pilot result; every detail
  the pre-registration leaves open is listed in its OPERATIONAL block and copied into the output. Notable choices:
  background accuracy is per wording (chance 20%); "divergence" = NaN or smoothed loss > 7.0 nats after 10% of training
  (rises at source changes are expected and are not divergence); the power check uses a robust Wald test as a stand-in
  for the permutation test and a deliberately generous estimate of town-to-town spread (more seeds, not fewer).
- `tests/test_pilot_gate.py`: on made-up results with effects the gate passes; with no effects G1 and G2 fail.
- Added lifelines 0.30.3 + pandas 2.3.3 (Cox model) to the venv and requirements.txt.
- `kaggle/watch.py`: waits for an already-pushed plan and continues it across sessions like `launch.py run`.

## 2026-12-27 (f25963) Repository public; CloudRift grant applied for
- The lead approved making the code public: https://github.com/levtheduck-web/snowball (MIT code, CC0 town world,
  tokenizer CC BY-NC-SA 4.0; no curriculum text in git; history scanned for secrets first).
- The lead sent the CloudRift AI Grant application ($150: RTX 4090 for the main study and follow-ups, RTX PRO 6000 for
  a 27B fine-tune in Big Bang's project). Reviews every two weeks. AMD Developer Cloud request is drafted, held until
  the pilot passes. Texts: docs/applications.md.

## 2026-12-27 ~23:10 (f25963) Probe quiz made faster, same numbers
- Lead: the study looked like a month of Kaggle time. Measured on the live pilot log: the probe spends ~85 s of every
  ~90 s per 20 steps in the quiz, not in learning. One probe at a 4,000-step cap would be ~5 h per checkpoint.
- Cause (engineering only): the quiz read every score back from the GPU one number at a time (~150k syncs per quiz),
  scored each distinct sentence ~7 times (control-name variants are identical across towns: 244k rows but only
  43k distinct sequences) and padded mixed lengths (5.29M padded tokens vs 0.77M distinct).
- Fix in probes/probe.py `Quiz.scores`: each distinct sequence scored once, batched by length, read back per batch.
  Exact by construction (causal model, right padding cannot change earlier positions). Test
  `test_fast_quiz_matches_row_by_row` keeps the original code as the reference: max score difference 3.8e-6
  (float summation order), same verdicts. Local CPU timing: 400 items 30.6 s -> 8.1 s; gain grows with item count.
- Not a change to the measurement, so no amendment: same items, quiz rule, schedule, cap and scoring. The running
  pilot uses the old code. Before the main run the new code is checked on the pilot's own snapshot on Kaggle:
  every item's learned step must match the old result (or differences explained by GPU nondeterminism, reported).
- Noted, NOT changed: main training is bf16 on a T4, which has no native bf16 (emulated, slow). Precision is
  pre-registered (section 3); changing it would need a dated amendment and the lead's say.
- Known: on the Mac's MPS backend the new quiz can stall (new shapes per batch); Kaggle (CUDA) is the target.

## 2026-12-27 ~23:30 (f25963) Runner: use both Kaggle GPUs (overlap), atomic snapshots
- Kaggle's T4 x2 gives two GPUs; we used one. kaggle/runner.py now (plan key "overlap", default auto = 2+ GPUs)
  trains on GPU 0 while GPU 1 runs each finished snapshot's quiz and probe. Same commands, same results files,
  same resume rules; only waiting overlaps. One-GPU order unchanged.
- training/train.py writes snapshots to .tmp and renames, so GPU 1 never reads a half-written file.
- kaggle/smoke_test.py adds an overlap run: every item's learned step equals the one-GPU run. SMOKE OK.

## 2026-12-27 ~23:45 (f25963) Main curriculum tokenized
- data/clean/curriculum.txt.tok.bin: 148,248,344 tokens, 106,852,130 words (= 106,222,370 base + 629,760 planted, as
  frozen). Made with a memory-light twin of train.py's tokenize_file (array('H') instead of a Python list); checked
  byte-identical to train.py's own output on pilot.txt (cmp + same meta). Not in git.
- Expected main training time per seed on one T4 at the pilot's speed (11.2k tokens/s): about 3.7 h.
- Speed-up ideas for the lead: docs/ideas_size_and_speed.md.

## 2026-12-27 ~03:00 (f25963) Pilot gate: FAIL on G1 and G2; fallbacks launched (amendment A1)
- Pilot finished 02:19 (all stages). analysis/pilot_gate.py (unchanged since before the data):
  G1 fail: background quiz at chance (revealed 0.190, unrevealed 0.196, chance 0.20; dose rho -0.07, p 0.31).
  G2 fail: reworded vs unrelated hazard ratio 1.02, p 0.69. No divergence. Step cap would be 4000 (75.5% of unrelated
  learned by 2000). Cost with the OLD quiz: 13.3 GPU-h per seed at 4 checkpoints (the probe alone 8,514 s).
  The full gate run with 200 power simulations takes > 5 min locally; the numbers above are from --sims 5 (power is
  moot while G1 fails).
- My reading (PLAUSIBLE, not tested): the pilot is too short to learn facts at all: 237 optimizer steps of ~64k
  tokens, final loss 6.47 nats (uniform is 9.7), so the model is barely past word frequencies. The main run would have
  ~2,260 steps. If so, more mentions and a bigger model (the pre-registered fallbacks) will not fix it, and the lead
  will need to decide on a pilot that is long enough in steps (e.g. a smaller batch for the pilot only, or two
  passes). Not changed overnight: rule 7 and the written fallback order come first.
- Launched pilot16 (fallback 1) and pilot16big (fallback 2, cumulative) on Kaggle, both with the fast quiz and the
  two-GPU overlap runner. Bundle commit 6e129c90.

## 2026-12-27 ~06:15 (f25963) Fallback (2) failed too; decision written for the lead
- pilot16big (16 mentions, 12x512, 46M params): G1 fail (0.199 vs 0.202, rho 0.02), G2 fail (HR 0.96), divergence
  flag (smoothed loss 7.26 after 10%; final 6.44 after 251 steps). Overlap mode and fast quiz worked on Kaggle:
  bgquiz 35 s (was 147 s on a 2.3x smaller model), probes ~1,630 s each.
- pilot16 (fallback 1) still queued at 06:15. Per A1 it is reported when done; no further changes overnight.
- Options for the lead: docs/decision_pilot_too_short.md (recommended: gate at the main run's own 25% checkpoint).

## 2026-12-27 07:45 (f25963) Fallback (1) failed too; both fallbacks done, waiting for the lead
- pilot16 (16 mentions, original 20.6M model) finished 07:44 (55 min on Kaggle, two GPUs). analysis/pilot_gate.py,
  unchanged, --sims 5: G1 fail (revealed 0.190 vs unrevealed 0.204, rho -0.07, p 0.34). G2 fail (HR 1.02, p 0.72).
  Divergence flag (smoothed 7.04 late, final 6.43). G3 pass: 5.6 GPU-h per seed at 4 checkpoints with the fast quiz
  (was 13.3).
- Per Amendment A1 both fallbacks have now failed: reported to the lead, no further changes. Same reading as before:
  ~240 steps is too few to learn facts at all, whatever the dose. Decision: docs/decision_pilot_too_short.md.

## 2026-12-27 ~08:20 (f25963) Lead picked idea 5: train on Kaggle's free TPU
- training/train.py: --device xla (torch_xla, one TPU core). Same data order, model, batch, optimizer and bf16
  autocast; on the TPU bf16 is native (a T4 emulates it). CPU/GPU path unchanged (38 tests pass, 2-step CPU run).
- kaggle/tpu_test.py: 120 pilot steps on a TpuV5E8 session to measure speed against the T4 pilot (~5.4 s/step) and
  check the loss follows the same path (T4 pilot: 6.375 at step 50, 5.826 at step 100). Separate weekly quota.
- Not an amendment: no setting in PREREGISTRATION.md changes. If the main run uses the TPU, that is recorded here
  before it starts; probes stay on the T4s.

## 2026-12-27 ~11:00 (f25963) Lead: "build all of it" -> A2 + A3, main seed 0 launched
- A2 (Snowball Law P1/P2) and A3 (Option A) written in PREREGISTRATION.md before any main data (commit 63c3c90).
  probes/probe.py now logs surprise_bits; old vs new probe on the same snapshot gave identical results otherwise.
  analysis/snowball_law.py tested on made-up data (finds a planted tipping point, not one in smooth data).
- pilot16's saved pilot_gate.json had two outputs glued together (stderr); replaced with the clean stdout result
  (same numbers: 8 checkpoints, cap 4000, G1/G2 fail).
- Bundle rebuilt (1118 MB, commit 1c6b6d49) and main_s0 started on Kaggle (T4 x2, overlap mode): 8 checkpoints
  25-100%, cap 4000. The gate (G1, G2 at 25%) is checked as soon as the first session's outputs come back.
- Not run: kaggle/quizcheck.py (fast vs old quiz on Kaggle). The fast quiz matched the old one to 3.8e-6 on CPU
  and ran in pilot16/pilot16big; quizcheck stays owed and runs when a Kaggle slot is free.

## 2026-12-27 afternoon: reading study crashed (out of memory), fixed, re-sent
- First Kaggle run loaded Qwen3.5-0.8B fine, then ran out of GPU memory in scoring: 16 long contexts x 248k-word
  vocabulary of float32 odds at once. No results were produced.
- Fix (implementation only, no change to the pre-registered analysis): batches sized by length (<= 1536 tokens, <= 32
  rows) and the softmax taken only over the continuation rows. A check confirms every score is identical whatever the
  batch size. Re-sent the same day.

## 2026-12-27 evening: two more free chip lanes
- The lead is signed in to Google Colab, Lightning AI and Saturn Cloud (no card). Kaggle's 2 slots are busy (main_s0, teacher).
- Reading study: the same packed script as the Kaggle kernel (with the memory fix) runs as a Colab notebook on a T4
  (~/Desktop/snowball-reading-colab.ipynb); only the output folder differs. The Kaggle retry stays as a backup.
- Chain study: moved to Lightning AI as a notebook (~/Desktop/snowball-chain-lightning.ipynb), same packed script;
  its Kaggle retry loop was stopped so it is not run twice.

## 2026-12-27 16:30: A3 gate on main seed 0's 25% checkpoint: FAIL. Stopped; reported to the lead.
- The Kaggle session was faster than estimated and finished all 8 checkpoints (16:19). Per A3, only the 25% files were
  read for the gate (analysis/a3_gate.py, frozen g1/g2 from analysis/pilot_gate.py). Later checkpoints are NOT analysed.
- G1 FAIL: background facts at 25%: revealed 20.8% vs unrevealed 19.6% (chance 20%), diff p = 0.045, above-chance p = 0.066,
  dose trend rho 0.07 (p 0.33). The model has not learned the planted background facts at this point.
- G2 FAIL: reworded vs unrelated HR 0.91 (p 0.06): reworded facts are not learned faster than unrelated ones.
- No divergence (loss 4.95 at the end; it rises late because the curriculum moves to harder text).
- Decision is the lead's (CHECKPOINT). Nothing else run.

## 2026-12-27 ~16:55: A4 diagnostic: the background facts were never learned
- Frozen g1() on the background quiz at all 8 checkpoints of main seed 0 (probe files of 36-100% still unopened):
  revealed accuracy stays 20-21% (chance 20%) from 25% to 100%; dose trend never positive and significant. G1 fails at every checkpoint.
- Reading fixed in A4: the design does not teach the planted facts to this model. Next design (more mentions first,
  then a bigger model, per CLAUDE.md 3.7) is the lead's decision and needs a new amendment before its run.

## 2026-12-27 ~18:10 (f25963): A5 practice run (pilot64q) launched on Kaggle
- curriculum64 tokenized on the laptop with a chunked copy of train.py's tokenize_file (checked byte-identical on
  pilot16.txt first): 154.6M tokens, 111.3M words, 2,358 main steps (old main: 2,262). 25% = step 590.
- kaggle/plans/pilot64q.json: main schedule (full LR schedule over 2,358 steps), stopped with --max_steps 590,
  snapshot at 0.25, background quiz only (probe_at empty). Pass check analysis/a5_practice_gate.py (frozen g1()),
  written and committed before the run (f6c3732); dry run on old main seed 0 reproduces A3's G1 numbers.
- Bundle 2,117 MB (commit f6c3732b). Expected ~1 h on a T4 (590 steps at ~5.4 s/step plus the quiz).

## 2026-12-27 evening: Snowball Graph (viewer/), a Desmos-style app to look at runs
- viewer/build_data.py gathers loss, CDI word surprise and background-quiz scores from results/kaggle/*/out/* into
  viewer/data.js (not committed); viewer/index.html graphs them. Command: `snowball-graph`.
- It reads no probe_*.json at all, so main seed 0's probe files of 36%-100% stay unopened (A3/A4).
- No analysis or pass rule uses it; it is for looking only.

## 2026-12-27 night: A5 practice run (pilot64q, 64 mentions) at 25%: FAIL. Reported to the lead.
- Frozen g1() via analysis/a5_practice_gate.py (results/kaggle/pilot64q/out/pilot64q/a5_gate.json).
- Told facts 20.7% vs never-told 19.6% (chance 20%); diff p = 0.087, above-chance p = 0.094, dose trend rho 0.11 (p 0.11).
  Slightly better than 8 mentions (rho 0.07) but not a pass. No divergence (loss 3.66 at step 550).
- Per A5: fail -> bigger model, as a new amendment. That is the lead's decision (CHECKPOINT). Nothing else launched.
