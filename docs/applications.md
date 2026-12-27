# Free compute applications (drafts, 2026-12-27, for the lead to check before sending)

CloudRift: SENT by the lead on 2026-12-27 (night), asking $150. AMD: lead chose to send on 2026-12-27 (morning), for Snowball and the 27B fine-tune; its credit expires 10-30 days after deposit. Never add a payment card on either site.

## 1. CloudRift AI Grant (deadline 2026-12-31, reviewed every two weeks): https://cloudrift.ai/ai-grant#apply
Form fields: links, 3-5 sentence description, GPUs needed, amount ($100-1,000), past work (optional).
Condition: mention CloudRift when the work is published.

**Links:** https://github.com/levtheduck-web, https://github.com/levtheduck-web/snowball

**Project description:**
Snowball is an open, pre-registered experiment asking whether a small language model's learning speeds up the way
a child's does: does knowing more about something make new, related facts easier to learn, and does that advantage
grow over training? We plant 200 invented towns with randomly assigned amounts of background knowledge into
~100M words of child-directed speech, children's books and Simple English Wikipedia, train a 20M-parameter GPT from
scratch, and measure how fast it learns new facts about each town at several points in training. The analysis plan
is frozen before any main run, and a negative result will be published just as fully as a positive one.
With the grant we would run the main study on an RTX 4090 (about 20 hours, roughly $10 at $0.36/hr) and the three
pre-registered follow-up experiments (about $30 more), and fine-tune an open 27B assistant model (Qwen 3.5, Apache 2.0)
in full precision on an RTX PRO 6000, which today's free notebooks cannot fit (about 15 hours, roughly $30). Everything
is published openly, with CloudRift credited.

**Short version for the form (5 sentences):**
Snowball is an open, pre-registered experiment testing whether a small language model's learning speeds up the way a child's does. We plant 200 invented towns with random amounts of background knowledge into 100M words of child-directed text, train a GPT from scratch, and measure whether new facts that fit a town's background get easier to learn, faster and faster, the more the model already knows. The analysis plan is frozen before any main run, and a negative result will be published as fully as a positive one. We need an RTX 4090 for the main study and follow-ups (about $40), and an RTX PRO 6000 to fine-tune an open 27B assistant model in full precision, which free notebooks cannot fit (about $30). Everything is published openly on GitHub, with CloudRift credited.

**GPUs:** RTX 4090 (Snowball), RTX PRO 6000 (27B fine-tune)
**Amount:** $150 (about $70 of planned work at CloudRift's listed prices, plus room for reruns, since a pilot can fail and need repeating)
**Past work:** https://glitchbox-games.github.io (browser games), https://github.com/levtheduck-web/snowball

## 2. AMD Developer Cloud complimentary credit (via the AMD AI Developer Program)
Steps: join the AMD AI Developer Program (free) -> Member Perks -> Request Cloud Credits.
Form asks: affiliation, job function, intended use, public profile (GitHub/LinkedIn). Answer in 2-3 business days.
Credit (~$100, MI300X only) expires 10-30 days after deposit: **apply only when the runs are ready to go.**
A powered-off GPU machine still uses credit: destroy it after every run. Never add a card (it auto-charges).

**Affiliation:** Independent
**Job function:** Independent developer
**Intended use:** Training (from scratch) and fine-tuning
**Public profile:** https://github.com/levtheduck-web
**Description of use:**
Two open projects. (1) Snowball, an open, pre-registered study of whether small language models show child-like
"accelerating returns" when learning facts (20M-parameter GPTs trained from scratch on ~100M words of child-directed
text with planted, randomized knowledge): https://github.com/levtheduck-web/snowball. The MI300X would run its training
seeds and probes in PyTorch on ROCm, which take about two weeks of free T4 notebook time. (2) Fine-tuning open
assistant models (Qwen 3.5 27B, Apache 2.0) in full precision with LoRA, about 56 GB, which no free notebook can fit,
including training on a larger open teacher model's next-token probabilities. We would publish the ROCm setup notes.

## Before sending (lead decides)
- Snowball is public since 2026-12-27 (lead said yes): https://github.com/levtheduck-web/snowball
- Some sites may ask your age or need a grown-up to sign up.
