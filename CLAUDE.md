# SNOWBALL: project brief (source of truth)

Three Claude sessions share this folder; see README.md for who owns what. Append to LAB_NOTEBOOK.md, edit only your own area.

## 0. Roles
- Claude is the engineer and researcher: writes, runs, tests, debugs and analyzes everything itself.
- The user is project lead: sets direction, makes decisions. Stop and ask at every CHECKPOINT.
- Only ask the user for what only a human can do (approve, sign in, accept terms, click). Give short exact steps.
- Report in plain English; technical detail lives in project files.
- Budget $0. Hardware: the laptop plus free tiers (Kaggle free GPU/TPU, one account).

## 1. The project
Does a small AI's learning speed up the way a child's does? Children show accelerating returns (Frank 2026, arXiv 2608.17120, github.com/mcfrank/acceleration; children kappa ~11-13, GPT-2 on child speech ~1.2). A program we write plants ~200 invented towns into ~100M words of child speech, children's books and Simple Wikipedia. Each town gets a random number of background facts, 0 to 32. Main test = Snowball Index: do new facts that fit a town's background, sharing no words with it, get cheaper to learn faster over training for richer towns, in a plain GPT-style model? A result on the plain model counts even if every add-on fails. Science experiment: an honest answer, positive or negative, is success.

## 2. Hard rules
1. Everything trained from scratch. No pretrained weights, fine-tuning or distillation.
2. No training on outputs of other AI models. Synthetic data only from programs we write.
3. $0. No paid sign-ups, cards or paid APIs. Never create accounts for the user.
4. One account per service.
5. Respect licenses (CHILDES CC BY-NC-SA; Simple Wikipedia CC BY-SA; Gutenberg PD in US, strip header/footer/trademark). Keep DATA_LICENSES.md.
6. Never put passwords, API keys or tokens in code, chat or files.
7. Nothing may change its own evaluation, pass rules or these rules.
8. Honesty over hype: label PROVEN / PLAUSIBLE / SPECULATIVE; report negatives; never round up; check prior work before saying "novel".
9. Pre-register in PREREGISTRATION.md before the runs it governs; frozen once a run starts (dated Amendments with reasons).

## 3. Scientific design (follow exactly)
### 3.1 Town world
- Generator program creates ~200 invented, pronounceable town names, checked absent from the curriculum.
- Each town gets a dose of background facts 0-32 (uniform or a pre-registered spread), about industry, climate, river, festival, food, rival, founder etc., using real concepts the curriculum teaches.
- Every town gets the same number of mentions and the same variety of templates whatever its dose; low-dose towns get fact-free filler.
- Planted sentences spread evenly through the curriculum on the same schedule for every town.
- Recorded seed; full assignment table saved.
### 3.2 Probe facts, three tiers (made before training, frozen)
1. Reworded facts (positive control): seen background facts, new wording.
2. Fitting facts (main test): new facts that fit the background but share no content words with it; a script verifies zero content-word overlap.
3. Unrelated facts (secondary).
- Fitting snowballs with dose and unrelated doesn't = knowledge as scaffolding.
- Several held-out quiz wordings per probe fact, never trained on.
- Leak checks (no probe fact or quiz wording in training data) and overlap checks pass before any training run.
### 3.3 The probe
- At each checkpoint, one throwaway copy learns all probe items at once (new items + a fixed curriculum replay buffer, same for every checkpoint and model).
- Quiz every few steps on held-out wordings; learned = passed two quizzes in a row. Cost = FLOPs (6 x params x tokens) until learned.
- Never-learned items within the step cap are censored (survival-style analysis), not dropped.
- Same optimizer, LR, batch, quiz schedule and step cap everywhere; written in PREREGISTRATION.md.
- Start with 4 checkpoints (10/25/50/100%); pilot times one probe, then use the most (up to 8) the free quota allows, pre-registered before main runs.
### 3.4 Snowball Index (the one main test)
- Per tier, model per-item learning cost vs town dose and training checkpoint, grouped by town (mixed effects or town-clustered).
- Snowball Index = dose x training-progress interaction for fitting facts. Positive and reliable = snowball. "Cheaper at one checkpoint" is not enough; it must grow over training.
- Secondary: same for unrelated; fitting minus unrelated.
- Frank's kappa from main training using the CDI word list (cdi_words.txt, MIT) at logged checkpoints, compared with children (~11-13) and GPT-2 (~1.2).
### 3.5 Not fooling ourselves
- One main test; everything else has a stricter, multiple-test-corrected bar.
- Pilot power check sets the number of seeds; pre-registered.
- Interpretation table written in advance (control x fitting x unrelated x kappa vs baseline).
- Overlap and leak checks run automatically before training.
- Read Zhang & Cheng 2026 ("When a Learning Curve Bends, Who Bent It?") before interpreting kappa.
### 3.6 Curriculum (~100M words), in order
1. CHILDES ordered by child age: https://media.githubusercontent.com/media/styfeng/TinyDialogues/main/data/CHILDES_data.zip (CHILDES_train_ordered.txt ~24M words + validation; utterances separated by a literal `\n\n`; strip speaker labels like `**MOT**:`).
2. Public-domain children's books from Project Gutenberg (strip header/footer/trademark).
3. Simple English Wikipedia.
Then insert planted town sentences on the fixed schedule. data/README.md lists every file's source, license and word count.
### 3.7 Model and training
- Small GPT-style decoder, ~20M params to start; one tokenizer for all runs, our own, trained on the curriculum.
- AdamW or Muon (pick one), bf16/fp16, fixed LR schedule, same for all runs.
- If quiz score does not rise with dose in the pilot: more mentions first, then a larger model.
### 3.8 Add-ons (only after the main test)
1. Flashcards (forgetting-based review of background facts). 2. Growing brain (function-preserving growth at loss plateaus vs fixed size, equal compute). 3. Looped depth (recurrent-depth block). Each vs plain model on the Snowball Index under the stricter bar.

## 4. Phases (stop at every CHECKPOINT)
- Phase 0 Setup: check machine, create structure, venv, start LAB_NOTEBOOK.md. CHECKPOINT 0.
- Phase 1 Town world, data, pre-registration (no training): curriculum download/clean/count, data/README.md, DATA_LICENSES.md; generator with three tiers + unit tests + overlap + leak checks; PREREGISTRATION.md draft (main test, positive control, pilot gate, interpretation table, step caps, quiz schedule, checkpoint/seed rules). CHECKPOINT 1 (user approves before freezing).
- Phase 2 Pilot and gate: plain model on ~10M words + towns, probe at 2 checkpoints. Gate: reworded-fact quiz score rises with dose; positive control detected; timings fit free GPU hours. Also time one probe, run power check, probe early. On failure: more mentions, then bigger model, then report. CHECKPOINT 2 (chart, go/change/stop).
- Phase 3 Kaggle runner: one self-contained resumable script; kaggle/HOW_TO_RUN.md; automate via Kaggle CLI; user puts the token where told, never in chat. CHECKPOINT 3.
- Phase 4 Main study (seeds/checkpoints as pre-registered; Snowball Index + kappa). CHECKPOINT 4a. Then each add-on, CHECKPOINT after each.
- Phase 5 results/REPORT.md, leading with the plain-model Snowball Index and kappa comparison. CHECKPOINT 5.

## 5. How to work
- Small steps; tests for everything testable (generator, overlap, leak, FLOP counter, quiz scoring).
- Reproducible: fixed seeds, saved configs, versioned results; every reported number from a saved results file.
- Tiny smoke test before any long run; say how long a run takes before starting; ask before anything over 30 minutes on the laptop.
- Say how much disk data/checkpoints will use before downloading or saving (laptop has ~23 GB free).
- When stuck, say so and give 2-3 options.
- Search prior work before calling anything new: Frank 2026; Zhang & Cheng 2026; Allen-Zhu & Li 2023 (Physics of LMs 3.1); BabyLM; G_stack (Du et al. 2024); Branch-Train-MiX (Sukhbaatar et al. 2024); recurrent depth (Geiping et al. 2025); LFR (Prakriya et al. 2024); Muon (Liu et al. 2025).

## 6. Plain-English words for reports
Model/AI, training, compute, probe, town/dose, Snowball Index, checkpoint, seed (we use 3), baseline, slope.
