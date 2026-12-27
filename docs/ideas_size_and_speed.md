# Ideas for the size, chip and speed problems (2026-12-27 night, for the lead)

Rules for every idea: $0, no cards, one account per service, Snowball stays from-scratch and pre-registered.
Marked DONE / READY (built, needs a yes) / IDEA (not built).

## Snowball (a month -> days)
1. DONE. Quiz reads each distinct sentence once (it read them ~7 times), batched by length, results read back
   in one go. Same numbers (tested). The quiz was ~95% of probe time.
2. DONE. Both Kaggle chips: training on chip 1 while chip 2 quizzes each finished checkpoint.
3. READY. "Relay race": the runner already resumes from any saved point, so a run can hop
   Kaggle -> Colab -> Lightning when one site's weekly hours run out. Colab uses the Google account the lead
   already has. Needs a small Colab launcher.
4. IDEA. "Native number format": the plan says bf16, which Kaggle's T4 chips only fake (slowly). Kaggle's TPU
   quota (about 20 h a week) is separate from the GPU hours and does bf16 natively: training on the TPU, quizzes
   on the GPUs, would roughly double the weekly compute without touching the plan. Costs a port to torch_xla.
5. DECISION. Or keep T4s but switch training to fp16 by a dated amendment before the main run (probably 2-3x faster
   training). Changes a frozen setting, so the lead decides; the pilot would need re-checking.

## Big Bang (size)
6. IDEA. "Skill backpacks": one 9B brain on the Space, many tiny add-ons (~100 MB each: maths, facts, Boofle's voice)
   trained separately on one T4 each and swapped in per question. Small trainings fit free chips; the brain stays big.
7. IDEA. "Big brother answer factory": run the 27B (Apache 2.0, allowed) on Kaggle's two T4s compressed, which is fine
   for answering (only training compressed is bad), overnight. It writes thousands of answers, our code checks them,
   and the 9B learns only the checked ones. The 27B's smarts move into a model that fits.
8. IDEA. "Free CPU lane": Hugging Face's basic CPU Spaces are free with no daily minute limit. Big Bang Mini (2B,
   compressed) runs there slowly but always, saving the 5 GPU minutes for hard questions. Not on the Mac.
9. IDEA. "Shorter thinking": the 5 GPU minutes buy time, not answers. Teaching Big Bang to answer in fewer words
   (lessons that reward short correct answers) gives more answers per day.
10. SENT. CloudRift grant ($150, lead submitted 2026-12-27). AMD Developer Cloud drafted, send after the pilot passes.
