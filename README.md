# Snowball

A $0, from-scratch study of whether a small language model's learning speeds up the way a child's does
("accelerating returns", Frank 2026). Full brief and rules: `CLAUDE.md`. Decisions and results log: `LAB_NOTEBOOK.md`.

## Status (2026-12-27)
Pre-registration frozen (`PREREGISTRATION.md`, with SHA-256s of every frozen file); later changes are dated
amendments (A1-A3). Three pilots failed the go/no-go check (A1); the main run started, and its first quarter is the
check (A3). Two extra "Snowball Law" predictions were added before any main data (A2). No main results yet.
A negative result will be reported as fully as a positive one.

## Questions in one paragraph
We plant 200 invented towns, each with a random number (0-32) of background facts, into ~100M words of child-directed
speech, children's books and Simple English Wikipedia, then train a small GPT from scratch. At several points in
training, a throwaway copy learns new facts about every town. The Snowball Index asks whether new facts that *fit* a
town's background get easier to learn for richer towns, and whether that advantage *grows* over training.

## Who works on what (Claude sessions share this folder)
- `da0ac3`: scaffolding, venv, curriculum in `data/`
- `f25963` (from 2026-12-27): took over everything below after both sessions closed; Kaggle pilot
- `f86cbd`: town-world generator (`generators/`, `facts/`, overlap + leak checks in `tests/`), prior research (`docs/prior_research.md`), `PREREGISTRATION.md` draft (took over from closed sessions 497e34 and 89cea5)

Edit only your own area. Append to `LAB_NOTEBOOK.md`, never rewrite others' entries.

## Setup
`.venv` is Python 3.12 with torch (MPS available), numpy, pytest. Run things with `.venv/bin/python`.
