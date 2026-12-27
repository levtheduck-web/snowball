import collections, importlib.util, json, os
ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("p16", os.path.join(ROOT, "data", "prep", "make_planted16.py"))
p16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p16)


def test_every_line_twice_same_schedule_for_every_town():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"))]
    out = p16.double(rows)
    assert len(out) == 2 * len(rows)
    assert collections.Counter(r["text"] for r in out) == collections.Counter({t: 2 * n for t, n in collections.Counter(r["text"] for r in rows).items()})
    assert set(collections.Counter(r["town"] for r in out).values()) == {512}
    by, at = {}, {(x["town"], x["mention_index"]): x["fraction"] for x in rows}
    for r in rows:
        by.setdefault(r["town"], []).append(r["fraction"])
    for r in out:
        if r["mention_index"] % 2 == 1:   # the copy: halfway to the town's next original mention (or at the last one)
            fr = sorted(by[r["town"]]); k = r["mention_index"] // 2
            orig = at[(r["town"], k)]
            nxt = min([f for f in fr if f > orig], default=orig)
            assert abs(r["fraction"] - (orig + nxt) / 2) < 1e-12 or nxt == orig
    assert max(r["fraction"] for r in out) == max(r["fraction"] for r in rows)
