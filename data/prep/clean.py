"""Clean the three curriculum sources into one-line-per-unit text files in data/clean/.

childes.txt     one utterance per line, in the original child-age order, speaker labels removed
childes_val.txt same for the validation file (held out, never trained on)
books.txt       one paragraph per line; PG header/footer/trademark removed; books ordered easiest first
simplewiki.txt  one paragraph per line; headings and reference sections removed
stats.json      word counts per file (the numbers data/README.md quotes)
Usage: .venv/bin/python -I data/prep/clean.py
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
OUT = os.path.join(HERE, "..", "clean")

SPEAKER = re.compile(r"^\s*\*\*[A-Z0-9_]+\*\*:\s*")
SPACES = re.compile(r"\s+")


def clean_childes_text(raw: str):
    """Utterances are separated by a literal backslash-n backslash-n sequence."""
    for utt in raw.split("\\n\\n"):
        utt = SPEAKER.sub("", utt.strip())
        utt = utt.replace("_", " ")
        utt = SPACES.sub(" ", utt).strip()
        if utt:
            yield utt


# --- Project Gutenberg ---------------------------------------------------------
START = re.compile(r"^\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)
END = re.compile(r"^\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)
OLD_END = re.compile(r"^\s*End of (the )?Project Gutenberg", re.I | re.M)
DROP_LINE = re.compile(r"gutenberg|produced by|transcriber'?s? note|^\s*\[?illustration", re.I)
BRACKETS = re.compile(r"\[(Illustration|Footnote|Sidenote)[^\]]*\]", re.I | re.S)


def strip_gutenberg(text: str):
    """Return the book body without the PG header, footer and trademark, or None if markers are missing."""
    text = text.replace("\r\n", "\n").replace("\ufeff", "")
    s = START.search(text)
    if not s:
        return None
    body = text[s.end():]
    e = END.search(body) or OLD_END.search(body)
    if e:
        body = body[:e.start()]
    body = BRACKETS.sub(" ", body)
    return body


def paragraphs(body: str):
    for block in re.split(r"\n\s*\n", body):
        lines = [l for l in block.split("\n") if l.strip() and not DROP_LINE.search(l)]
        if not lines:
            continue
        p = SPACES.sub(" ", " ".join(l.strip() for l in lines)).replace("_", "").strip()
        # skip headings / chapter titles / page furniture: too short or mostly capitals
        letters = [c for c in p if c.isalpha()]
        if len(p.split()) < 4 or (letters and sum(c.isupper() for c in letters) / len(letters) > 0.6):
            continue
        yield p


def syllables(word: str) -> int:
    w = word.lower().strip(".,;:!?\"'()")
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def grade_level(paras) -> float:
    """Flesch-Kincaid grade on a sample, used only to order books easiest first."""
    text = " ".join(paras[:400])
    words = text.split()
    sents = max(1, len(re.findall(r"[.!?]+", text)))
    if not words:
        return 99.0
    return 0.39 * len(words) / sents + 11.8 * sum(syllables(w) for w in words) / len(words) - 15.59


# --- Simple Wikipedia ------------------------------------------------------------
WIKI_STOP = re.compile(r"^(References|Other websites|Related pages|Notes|Sources|Further reading|External links)\s*$", re.I)


def clean_wiki_article(text: str):
    for p in text.split("\n"):
        p = p.strip()
        if WIKI_STOP.match(p):
            break  # everything after these headings is lists of links
        if len(p.split()) < 5 or not re.search(r"[.!?]$", p):
            continue  # headings, list items, table debris
        yield SPACES.sub(" ", p)


def write_lines(path, lines):
    words = n = 0
    with open(path, "w", encoding="utf-8") as f:
        for l in lines:
            f.write(l + "\n")
            words += len(l.split())
            n += 1
    return {"lines": n, "words": words}


def main(which):
    os.makedirs(OUT, exist_ok=True)
    stats_path = os.path.join(OUT, "stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    if "childes" in which:
        raw = open(os.path.join(RAW, "childes", "CHILDES_train_ordered.txt"), encoding="utf-8").read()
        stats["childes"] = write_lines(os.path.join(OUT, "childes.txt"), clean_childes_text(raw))
        raw = open(os.path.join(RAW, "childes", "CHILDES_val_ordered_no-speaker-labels.txt"), encoding="utf-8").read()
        stats["childes_val"] = write_lines(os.path.join(OUT, "childes_val.txt"), clean_childes_text(raw))
    if "books" in which:
        manifest = json.load(open(os.path.join(RAW, "gutenberg", "manifest.json")))
        books, skipped = [], []
        for n, m in manifest.items():
            if not m.get("ok"):
                continue
            body = strip_gutenberg(open(os.path.join(RAW, "gutenberg", "books", f"{n}.txt"), encoding="utf-8").read())
            paras = list(paragraphs(body)) if body else []
            if len(paras) < 20:
                skipped.append(n)
                continue
            books.append((grade_level(paras), int(n), paras))
        books.sort()
        order = [{"id": n, "grade": round(g, 2), "title": manifest[str(n)]["title"]} for g, n, _ in books]
        json.dump({"order": order, "skipped": skipped}, open(os.path.join(OUT, "books_order.json"), "w"), indent=0)
        stats["books"] = write_lines(os.path.join(OUT, "books.txt"), (p for _, _, ps in books for p in ps))
        stats["books"]["n_books"] = len(books)
    if "simplewiki" in which:
        import pyarrow.parquet as pq
        t = pq.read_table(os.path.join(RAW, "simplewiki", "simplewiki-20231101.parquet"), columns=["text"])
        stats["simplewiki"] = write_lines(os.path.join(OUT, "simplewiki.txt"),
                                          (p for a in t.column("text").to_pylist() for p in clean_wiki_article(a)))
    json.dump(stats, open(stats_path, "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["childes", "books", "simplewiki"])
