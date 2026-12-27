# Does a small AI learn like a child? A pre-registered, $0 experiment (results to come)

*Draft for the lead to rewrite in their own words before posting. Code, data recipe and the frozen plan:
https://github.com/levtheduck-web/snowball*

## The question
Children show "accelerating returns": the more they know about something, the faster they learn new, related things
(Frank 2026). Do small language models do the same? Does knowing more about a thing make new facts about it cheaper
to learn, and does that advantage grow as training goes on?

## What I'm doing
- I made up 200 towns with names that appear nowhere in the training text. Each town gets a random number of
  background facts, from 0 to 32 (its main industry, climate, river, festival and so on).
- Those facts are planted into about 100 million words of child-directed speech (CHILDES), public-domain children's books
  and Simple English Wikipedia. Every town gets the same number of mentions; towns with fewer facts get filler.
- A 20M-parameter GPT is trained from scratch on this, once, in curriculum order.
- At 8 points during training, a throwaway copy of the model learns new facts about every town, and I count how many
  steps each fact takes. Some new facts **fit** a town's background but share no words with it (a mining town's
  children collect crystals); others are unrelated.
- **Main test (the "Snowball Index"):** do fitting facts get cheaper to learn for richer towns, and does that
  advantage grow over training? A town being easier at one point in time does not count.

## Why I think it's worth posting before the results
The whole analysis was frozen before any training run, with checksums of every file
(`PREREGISTRATION.md`). Changes since then are dated amendments with reasons, all in the repo history.
A negative result will be reported as fully as a positive one.

## What has happened so far (honestly)
- Three small pilot runs **failed** the go/no-go check: the model scored at chance on the town facts. My best guess
  (not proven) is that a pilot is far too short: about 240 training steps, versus about 2,260 in the real run.
- So the real run started, and its first quarter is the go/no-go check (amendment A3). If it fails there, I stop and
  say so.
- Two extra predictions were added before any real data (amendment A2): (1) how surprised the model is by a fact
  before learning it predicts how long it takes to learn; (2) learning speed against background knowledge has a
  **tipping point** (flat, then a sudden drop) rather than a smooth curve. Both have exact, written pass/fail rules,
  including what would count as the tipping point being wrong.

## Limits I know about now
- 20M parameters is tiny. Whatever happens may not hold for big models.
- Doses only go up to 32 facts per town.
- Everything runs on free Kaggle GPUs, so the number of seeds is small (set by a power check).

## What I'd love feedback on
- Is the main test a fair test of "accelerating returns"?
- What would make you believe, or not believe, a positive result?

*AI help: the code and analysis were written with Claude (Anthropic's AI) under my direction; the questions, the decisions
and this post are mine.*
