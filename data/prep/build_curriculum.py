"""Build the training stream: childes -> books -> simplewiki, with planted town sentences inserted.

Planted lines come from facts/planted.jsonl (written by the town generator), one JSON object per line:
  {"town": ..., "mention_index": ..., "fraction": 0..1, "text": ...}
Each planted line goes in just before the base line at word position round(fraction * base_words),
so every town follows the same schedule. Ties keep the order of planted.jsonl.

--keep F builds a smaller slice (for the pilot): it keeps every block of BLOCK lines whose index
satisfies a fixed stride, so each source shrinks by the same factor and the order is kept.

Outputs (in --out, default data/clean/):
  curriculum.txt               one unit per line
  curriculum_manifest.json     inputs with sha256, word counts, planted count, line numbers of planted lines
Usage: .venv/bin/python -I data/prep/build_curriculum.py [--planted facts/planted.jsonl] [--keep 0.1] [--out DIR]
"""
import argparse, bisect, hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SOURCES = ["childes", "books", "simplewiki"]
BLOCK = 1000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_lines(clean_dir, keep):
    stride = max(1, round(1 / keep)) if keep < 1 else 1
    for s in SOURCES:
        with open(os.path.join(clean_dir, f"{s}.txt"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                if (i // BLOCK) % stride == 0:
                    yield line.rstrip("\n")


def insert(base, planted):
    """base: list of strings. planted: list of dicts with fraction + text. Returns (lines, planted_line_numbers)."""
    cum, total = [], 0
    for l in base:
        cum.append(total)  # words before this line
        total += len(l.split())
    slots = {}
    for k, p in enumerate(planted):
        f = float(p["fraction"])
        if not 0.0 <= f <= 1.0:
            raise ValueError(f"fraction out of range in planted item {k}: {f}")
        idx = bisect.bisect_left(cum, round(f * total))
        slots.setdefault(idx, []).append(p["text"])
    out, where = [], []
    for i in range(len(base) + 1):
        for t in slots.get(i, []):
            where.append(len(out))
            out.append(t)
        if i < len(base):
            out.append(base[i])
    return out, where, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", default=os.path.join(ROOT, "facts", "planted.jsonl"))
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "clean"))
    ap.add_argument("--name", default="curriculum")
    a = ap.parse_args()
    clean_dir = os.path.join(ROOT, "data", "clean")
    base = list(base_lines(clean_dir, a.keep))
    planted = [json.loads(l) for l in open(a.planted, encoding="utf-8")] if os.path.exists(a.planted) else []
    lines, where, base_words = insert(base, planted)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}.txt")
    with open(path, "w", encoding="utf-8") as f:
        for l in lines:
            f.write(l + "\n")
    planted_words = sum(len(p["text"].split()) for p in planted)
    manifest = {
        "keep": a.keep, "base_words": base_words, "planted_lines": len(planted), "planted_words": planted_words,
        "planted_share": planted_words / max(1, base_words + planted_words),
        "inputs": {s: sha256(os.path.join(clean_dir, f"{s}.txt")) for s in SOURCES},
        "planted_file": a.planted if planted else None,
        "planted_sha256": sha256(a.planted) if planted else None,
        "output_sha256": sha256(path), "planted_line_numbers": where,
    }
    json.dump(manifest, open(os.path.join(a.out, f"{a.name}_manifest.json"), "w"))
    print({k: v for k, v in manifest.items() if k != "planted_line_numbers"})


if __name__ == "__main__":
    main()
