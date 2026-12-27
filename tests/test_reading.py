"""reading/reading_study.py: the material is built as pre-registered, and the analysis reads shapes correctly."""
import json, os, random, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "reading"))
import reading_study as R


def load():
    w = json.load(open(os.path.join(ROOT, "facts", "world.json")))
    pl = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"))]
    it = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "probe_items.jsonl"))]
    return w, pl, it


def test_material():
    w, pl, it = load()
    rows = R.build_rows(w, pl, it)
    towns = {r["town"] for r in rows}
    assert len(towns) == 54 and all(t["dose"] >= 24 for t in w["towns"] if t["name"] in towns)
    a = [r for r in rows if r["item_id"] == rows[0]["item_id"] and r["context"] == "related"]
    texts = [r["text"] for r in sorted(a, key=lambda r: r["k"])]
    assert texts[0] == "" and all(texts[i + 1].startswith(texts[i]) for i in range(len(texts) - 1))      # nested
    r24 = next(r for r in rows if r["k"] == 24 and r["context"] == "related")
    c24 = next(r for r in rows if r["k"] == 24 and r["context"] == "control" and r["item_id"] == r24["item_id"])
    assert r24["town"] in r24["text"] and r24["town"] not in c24["text"] and abs(len(r24["text"]) - len(c24["text"])) < 0.5 * len(r24["text"])
    assert all(r["target"].split()[0] for r in rows)


def fake(shape):
    rng = np.random.default_rng(0); rows = []
    for i in range(300):
        for k in R.KS:
            g = shape(k) + rng.normal(0, 1)
            for ctx, s in (("related", 50 - g), ("control", 50.0)):
                rows.append({"item_id": "i%d" % i, "town": "t%d" % (i // 8), "k": k, "context": ctx, "surprise_bits": s, "quiz_ok": 0})
    return rows


def test_analysis_shapes():
    tip = R.analyze_model(fake(lambda k: 0.8 * max(0, k - 12)))
    assert tip["R1"]["positive"] and tip["R1"]["p"] < 0.05 and tip["R2"]["shape"] == "tipping point" and 10 <= tip["R2"]["threshold_k"] <= 14, tip["R2"]
    smooth = R.analyze_model(fake(lambda k: 0.3 * k))
    assert smooth["R2"]["shape"] != "tipping point", smooth["R2"]
