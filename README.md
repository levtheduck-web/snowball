# Snowball

A $0, from-scratch study of whether a small language model's learning speeds up the way a child's does
("accelerating returns", Frank 2026). Full brief and rules: `CLAUDE.md`. Decisions and results log: `LAB_NOTEBOOK.md`.

## Who works on what (Claude sessions share this folder)
- `da0ac3`: scaffolding, venv, curriculum in `data/`
- `f25963` (from 2026-12-27): took over everything below after both sessions closed; Kaggle pilot
- `f86cbd`: town-world generator (`generators/`, `facts/`, overlap + leak checks in `tests/`), prior research (`docs/prior_research.md`), `PREREGISTRATION.md` draft (took over from closed sessions 497e34 and 89cea5)

Edit only your own area. Append to `LAB_NOTEBOOK.md`, never rewrite others' entries.

## Setup
`.venv` is Python 3.12 with torch (MPS available), numpy, pytest. Run things with `.venv/bin/python`.
