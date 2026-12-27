"""analysis/snowball_law.py finds a planted tipping point, does not invent one in smooth data, and reads surprise."""
import json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import snowball_law as law


def fake_run(d, rate_of_dose, seed, surprise_slope=0.0):
    rng = np.random.default_rng(seed); os.makedirs(d, exist_ok=True)
    for f in (0.25, 1.0):
        items = []
        for t in range(120):
            dose = int(rng.integers(0, 33))
            for tier in ("fitting", "unrelated"):
                for rel in ("a.x", "b.y"):
                    s = float(rng.normal(200, 20)); rate = rate_of_dose(dose) * (1 if tier == "fitting" else 0.5) * np.exp(-surprise_slope * (s - 200) / 20)
                    step = 20 * max(1, round(rng.exponential(1 / rate) / 20))
                    items.append({"town": "T%d" % t, "tier": tier, "dose": dose, "relation": rel, "surprise_bits": s,
                                  "learned_step": step if step <= 2000 else None, "censored": step > 2000})
        json.dump({"snapshot_fraction": f, "settings": {"cap": 2000}, "items": items}, open(os.path.join(d, "probe_%.3f.json" % f), "w"))


def test_finds_tipping_point_and_surprise(tmp_path):
    fake_run(str(tmp_path / "hinge"), lambda d: 0.002 * (1 + 0.6 * max(0, d - 16)), 1, surprise_slope=0.5)
    df = law.load([str(tmp_path / "hinge")])
    r2 = law.p2(df, perms=5)
    assert r2["verdict"] == "tipping point" and 12 <= r2["threshold_dose"] <= 20, r2
    r1 = law.p1(df)
    assert r1["direction_ok"] and r1["p"] < 0.05, r1


def test_smooth_is_not_called_a_tipping_point(tmp_path):
    fake_run(str(tmp_path / "smooth"), lambda d: 0.002 * (1 + 0.15 * d), 2)
    r2 = law.p2(law.load([str(tmp_path / "smooth")]), perms=5)
    assert r2["verdict"] != "tipping point", r2


def test_holm():
    assert law.holm([0.01, 0.04]) == [True, True] and law.holm([0.03, 0.04]) == [False, False] and law.holm([0.001, 0.2]) == [True, False]
