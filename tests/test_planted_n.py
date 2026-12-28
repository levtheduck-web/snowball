import collections, importlib.util, json, os
ROOT = os.path.join(os.path.dirname(__file__), "..")
def load(name, f):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "data", "prep", f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
pn, p16 = load("pn", "make_planted_n.py"), load("p16", "make_planted16.py")
ROWS = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"))]


def test_n2_is_exactly_the_frozen_16_mention_rule():
    assert pn.spread(ROWS, 2) == p16.double(ROWS)


def test_n8_every_line_8_times_same_schedule_for_every_town():
    out = pn.spread(ROWS, 8)
    assert len(out) == 8 * len(ROWS)
    assert collections.Counter(r["text"] for r in out) == collections.Counter({t: 8 * c for t, c in collections.Counter(r["text"] for r in ROWS).items()})
    assert set(collections.Counter(r["town"] for r in out).values()) == {8 * 256}
    assert max(r["fraction"] for r in out) == max(r["fraction"] for r in ROWS) and min(r["fraction"] for r in out) == min(r["fraction"] for r in ROWS)
