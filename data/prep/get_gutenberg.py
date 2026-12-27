"""Download public-domain English children's books from a Project Gutenberg mirror.

Selection (deterministic): English 'Text' items on the children's bookshelves listed in SHELVES,
sorted by Gutenberg ID; then, if more words are needed, English items whose subjects contain
'Juvenile fiction'. Stops once the raw downloads reach TARGET_WORDS.
Downloads are polite: at most 4 at a time from the pglaf mirror, with a short pause between batches.
Usage: .venv/bin/python data/prep/get_gutenberg.py [target_words]
"""
import csv, json, os, sys, time, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..", "raw", "gutenberg")
TARGET_WORDS = int(sys.argv[1]) if len(sys.argv) > 1 else 64_000_000
SHELVES = {"Children's Fiction", "Children's Literature", "Children's Picture Books",
           "Children's Myths, Fairy Tales, etc.", "Children's Verse", "Children's Book Series",
           "Children's Anthologies", "Children's History", "Children's Instructional Books",
           "Children's Biography"}
MIRROR = "https://gutenberg.pglaf.org"


def mirror_dir(n: int) -> str:
    s = str(n)
    parts = list(s[:-1]) if len(s) > 1 else ["0"]
    return "/".join(parts + [s])


def fetch(n: int):
    for name in (f"{n}-0.txt", f"{n}.txt", f"{n}-8.txt"):
        url = f"{MIRROR}/{mirror_dir(n)}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                raw = r.read()
            for enc in ("utf-8", "latin-1"):
                try:
                    return raw.decode(enc), url
                except UnicodeDecodeError:
                    pass
        except Exception:
            continue
    return None, None


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "pg_catalog.csv"), encoding="utf-8")))
    en = [r for r in rows if r["Language"] == "en" and r["Type"] == "Text"]
    first = [r for r in en if SHELVES & {s.strip() for s in r["Bookshelves"].split(";")}]
    seen = {r["Text#"] for r in first}
    second = [r for r in en if "Juvenile fiction" in r["Subjects"] and r["Text#"] not in seen]
    order = sorted(first, key=lambda r: int(r["Text#"])) + sorted(second, key=lambda r: int(r["Text#"]))

    manifest_path = os.path.join(ROOT, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    total = sum(m["words"] for m in manifest.values() if m.get("ok"))
    todo = [r for r in order if r["Text#"] not in manifest]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(todo), 8):
            if total >= TARGET_WORDS:
                break
            batch = todo[i:i + 8]
            for r, (text, url) in zip(batch, pool.map(lambda r: fetch(int(r["Text#"])), batch)):
                n = int(r["Text#"])
                if text is None:
                    manifest[str(n)] = {"ok": False, "title": r["Title"]}
                    continue
                open(os.path.join(ROOT, "books", f"{n}.txt"), "w", encoding="utf-8").write(text)
                w = len(text.split())
                total += w
                manifest[str(n)] = {"ok": True, "title": r["Title"], "authors": r["Authors"],
                                    "shelves": r["Bookshelves"], "url": url, "words": w}
            json.dump(manifest, open(manifest_path, "w"), indent=0)
            print(f"{len(manifest)} tried, {total:,} raw words", flush=True)
            time.sleep(0.5)
    json.dump(manifest, open(manifest_path, "w"), indent=0)
    print(f"done: {sum(1 for m in manifest.values() if m.get('ok'))} books, {total:,} raw words")


if __name__ == "__main__":
    main()
