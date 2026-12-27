# Free compute applications (drafts, 2026-12-27, for the lead to check before sending)

Nothing has been sent. Parts in [BRACKETS] are for the lead to fill in. Never add a payment card on either site.

## 1. CloudRift AI Grant (deadline 2026-12-31, reviewed every two weeks)
Form fields: links, 3-5 sentence description, GPUs needed, amount ($100-1,000), past work (optional).
Condition: mention CloudRift when the work is published.

**Links:** [your GitHub profile], [the Snowball repo once it is public]

**Project description:**
Snowball is an open, pre-registered experiment asking whether a small language model's learning speeds up the way
a child's does: does knowing more about something make new, related facts easier to learn, and does that advantage
grow over training? We plant 200 invented towns with randomly assigned amounts of background knowledge into
~100M words of child-directed speech, children's books and Simple English Wikipedia, train a 20M-parameter GPT from
scratch, and measure how fast it learns new facts about each town at several points in training. The analysis plan
is frozen before any main run, and a negative result will be published just as fully as a positive one.
We need about 60 GPU-hours on one RTX 4090 or RTX PRO 6000 for the main study (3-5 training seeds, 4-8 checkpoints
each, probes at every checkpoint); today this runs on Kaggle's free T4s and would take about two weeks of quota.

**GPUs:** 1 x RTX 4090 (or RTX PRO 6000)
**Amount:** $300 [adjust after the pilot timing; the pilot measures exactly how many hours one seed takes]
**Past work:** [optional: GLITCHBOX games, the Snowball repo]

## 2. AMD Developer Cloud complimentary credit (via the AMD AI Developer Program)
Steps: join the AMD AI Developer Program (free) -> Member Perks -> Request Cloud Credits.
Form asks: affiliation, job function, intended use, public profile (GitHub/LinkedIn). Answer in 2-3 business days.
Credit (~$100, MI300X only) expires 10-30 days after deposit: **apply only when the runs are ready to go.**
A powered-off GPU machine still uses credit: destroy it after every run. Never add a card (it auto-charges).

**Affiliation:** Independent
**Job function:** [student / independent developer]
**Intended use:** Training (from scratch) and fine-tuning
**Public profile:** [your GitHub]
**Description of use:**
An open, pre-registered study of whether small language models show child-like "accelerating returns" when learning
facts (Snowball: 20M-parameter GPTs trained from scratch on ~100M words of child-directed text with planted,
randomized knowledge). The MI300X would run the main study's training seeds and probes in PyTorch on ROCm, which
currently take about two weeks on free T4 notebooks. If time is left, we would test whether a 27B open model
(Qwen 3.5, Apache 2.0) can be fine-tuned in full precision on a single MI300X for a small assistant project,
and publish the ROCm setup notes.

## Before sending (lead decides)
- Both forms want a public link. Making the Snowball code public on GitHub would help (the data stays out of git:
  CHILDES is non-commercial and is rebuilt by our scripts).
- Some sites may ask your age or need a grown-up to sign up.
