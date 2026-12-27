# Data

Raw downloads live in `data/raw/` and cleaned files in `data/clean/`. Neither is committed to git (too large);
the scripts in `data/prep/` rebuild them exactly. Word counts below are whitespace-separated words after cleaning,
taken from `data/clean/stats.json`.

| File | Source | License | Words | Notes |
|---|---|---|---|---|
| `clean/childes.txt` | CHILDES via TinyDialogues `CHILDES_data.zip` (`CHILDES_train_ordered.txt`), https://media.githubusercontent.com/media/styfeng/TinyDialogues/main/data/CHILDES_data.zip | CC BY-NC-SA | 16,235,078 | 4,160,204 utterances in child-age order; speaker labels (`**MOT**:`) and the literal `\n\n` separators removed; `_` in compounds (`Pooh_Bear`) turned into spaces |
| `clean/childes_val.txt` | same zip, `CHILDES_val_ordered_no-speaker-labels.txt` | CC BY-NC-SA | 2,808,365 | held out, never trained on |
| `clean/books.txt` | Project Gutenberg children's books via the gutenberg.pglaf.org mirror; list in `raw/gutenberg/manifest.json`, reading order in `clean/books_order.json` | Public domain in the US | BOOKS_WORDS | BOOKS_N books; PG header, footer and trademark text removed; chapter titles, illustration tags and short/all-caps lines dropped; books ordered easiest first by Flesch-Kincaid grade |
| `clean/simplewiki.txt` | Simple English Wikipedia, Hugging Face `wikimedia/wikipedia`, config `20231101.simple` | CC BY-SA 4.0 | 29,470,346 | one paragraph per line; headings, lists, tables and everything after "References"/"Other websites" dropped |
| `clean/curriculum.txt` | the three above in order childes → books → simplewiki, plus planted town sentences from `facts/planted.jsonl` | mixed (see above) + ours | see `curriculum_manifest.json` | built by `prep/build_curriculum.py`; manifest records input hashes and where every planted line went |

`cdi_words.txt` (the toddler word list used for κ) comes from github.com/mcfrank/acceleration
(`studies/llm/cdi_words.txt`, MIT); a copy is in `raw/childes/`.

## Rebuild
```
.venv/bin/python -I data/prep/get_gutenberg.py          # needs raw/gutenberg/pg_catalog.csv
.venv/bin/python -I data/prep/clean.py
.venv/bin/python -I data/prep/build_curriculum.py        # full curriculum
.venv/bin/python -I data/prep/build_curriculum.py --keep 0.1 --name pilot   # ~10M-word pilot slice
```
Downloads used on 2026-12-26: `raw/gutenberg/pg_catalog.csv` from https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv,
`raw/simplewiki/simplewiki-20231101.parquet` from
https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet.

## Disk use
Raw ≈ 0.7 GB, cleaned ≈ 0.6 GB, full curriculum ≈ 0.6 GB more.
