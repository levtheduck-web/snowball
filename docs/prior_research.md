# Prior research (draft, f86cbd, 2026-12-26)

Status: first pass from web searches. "Seen" = title and abstract/summary seen; nobody has read the full text yet.
Before any claim of "new" goes in the report, read the closest papers (marked CLOSEST) in full.

## 1. The question Snowball builds on

- **Frank 2026, "Children, but not language models, show accelerating returns in word learning"**, arXiv 2608.17120. Seen.
  Children get more vocabulary from each extra unit of experience than from the last one. Language models,
  even ones trained on child speech, show constant proportional returns instead, in line with scaling laws.
  Authorship not confirmed from the search page; check the PDF. κ: da0ac3 read the authors' code and lab journal
  (docs/kappa_method.md): the LM ≈ 1.2 is a development-axis (ladder) number; checkpoints of one run give ≈ 0.74.
- **"When a Learning Curve Bends, Who Bent It? A Calibrated Test for Children and Language Models"**, NeurIPS 2026
  (neurips.cc/virtual/2026/173604). Seen. It uses one statistical test for both children and models. A bend in the
  averaged curve does not prove that individual learners changed: 164 of 326 Norwegian children and 5 of 18 Pythia
  curve families survived false-discovery correction. Authors not confirmed as "Zhang & Cheng" from the search.
  **Design consequence:** our κ comparison needs this calibrated test, or at least its warning, before we read anything into a curve's shape.

## 2. Does knowing more about something make new related facts easier? (our main test)

No search found a controlled pretraining study that randomizes how much a model knows about each entity and then
measures how the cost of learning new fitting facts changes over training. That is PLAUSIBLE as a gap, not proven.
Closest work:

- CLOSEST: **"Latent Knowledge as a Predictor of Fact Acquisition in Fine-Tuned LLMs"**, arXiv 2601.18468. Seen.
  Ontology terms the base model already had latent knowledge of were learned earlier and faster in fine-tuning.
  It uses real data and fine-tuning, and has no randomized dose or growth over training. This is the "cheaper"
  half of our question, not the "growing" half.
- CLOSEST: **Zucchet et al. 2025, "How do language models learn facts? Dynamics, curricula and hallucinations"**,
  arXiv 2503.21676. Seen. Uses synthetic biographies and finds a plateau before facts are acquired; the data
  distribution changes the plateau. Directly relevant to our probe: new facts may not be learnable at all early in training.
- **"Knowledge That Is Linear Before Fine-Tuning Generalizes After It"**, arXiv 2610.22300. Seen. Whether new
  relations built on a fact generalize depends on how linearly readable the fact was beforehand, not on whether the
  model could recall it. Consequence: we could add a cheap linear probe of town representations as a secondary measure.
- **Chang et al. 2024, "How Do LLMs Acquire Factual Knowledge During Pretraining?"**, NeurIPS 2024, arXiv 2406.11813.
  Seen. Knowledge builds up in small steps with each exposure, and forgetting follows a power law over training
  steps. Duplicated data speeds up forgetting; larger batches slow it down.
  Consequence: the town-mention schedule and the step at which we probe both matter; keep the schedule identical across towns (already in the design).
- **McClelland 2013, rapid neocortical learning of schema-consistent information** (stanford.edu/~jlmcc). Seen.
  In neural-network simulations, new information that fits prior knowledge is learned fast and without interference.
  This is the cognitive-science root of our "fitting facts" tier.
- **"Outlandish" knowledge-insertion study**, ICLR 2025. Seen. Learning a new fact can "prime" the model to apply it where it doesn't
  belong. Consequence: our replay buffer in the probe should be checked for damage, not just the new items.

## 3. Design-critical: making stored facts quizzable

- **Allen-Zhu & Li, Physics of Language Models 3.1**, ICML 2024, arXiv 2309.14316. Seen (abstract level).
  On synthetic biographies, facts are stored but can't be pulled out (0% accuracy) unless training includes varied
  rewrites such as paraphrases and shuffled sentence order.
  **Design consequence (important):** each background fact needs several template wordings and orderings in the
  planted data, or the pilot gate ("quiz score rises with dose") will likely fail for reasons unrelated to the snowball.
  The paper also reports that rewriting only some people's biographies helps extraction for the others; check whether that
  creates spillover between towns.
- **Synthetic continued pretraining (EntiGraph)**, Yang et al., arXiv 2409.07431. Seen. Models need hundreds to
  thousands of varied versions of a fact to learn it. Rough guide for how many mentions per town (budget check in the pilot).

## 4. Curriculum

- **BabyLM findings 2023 (arXiv 2504.08165) and 2024 (arXiv 2412.05149).** Seen. Curriculum learning was popular
  but on average did not help (2024: negative coefficient, not significant). Our age-ordered curriculum is for
  realism, and we should not claim it helps.

## 5. Add-ons (not yet searched this session; names from the brief, to verify)

Model growth / G_stack (Du et al. 2024); Branch-Train-MiX (Sukhbaatar et al. 2024); recurrent depth
(Geiping et al. 2025); LFR spaced review (Prakriya et al. 2024); Muon (Liu et al. 2025). Verify each before Phase 4.

## Sources

- https://arxiv.org/pdf/2608.17120
- https://neurips.cc/virtual/2026/173604
- https://arxiv.org/html/2601.18468
- https://arxiv.org/pdf/2503.21676
- https://arxiv.org/pdf/2610.22300
- https://arxiv.org/abs/2406.11813
- https://stanford.edu/~jlmcc/papers/McClellandOF_JEPGRapidNeocorticalLearning.pdf
- https://proceedings.iclr.cc/paper_files/paper/2025/file/0f85efb1e7545dc35a1b5e4d45aaf3c2-Paper-Conference.pdf
- https://arxiv.org/abs/2309.14316
- https://arxiv.org/abs/2409.07431
- https://arxiv.org/abs/2504.08165
- https://arxiv.org/abs/2412.05149
