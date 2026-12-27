"""Tests for analysis/kappa.py and analysis/cdi.py (owner: da0ac3)."""
import importlib.util, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "analysis", f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


kappa = _load("kappa")


def test_recovers_known_kappa():
    xs = np.linspace(5, 8, 40)  # log10 words
    recs = [{"words": 10 ** x, "surprisal": {}} for x in xs]
    rng = np.random.default_rng(0)
    true = {}
    for j in range(30):
        sc = rng.uniform(0.2, 1.0)
        mid = rng.uniform(5.5, 7.5)
        true[f"w{j}"] = 0.434 / sc
        for r, x in zip(recs, xs):
            r["surprisal"][f"w{j}"] = 4 + 5 / (1 + np.exp((x - mid) / sc)) + rng.normal(0, 0.02)
    out = kappa.kappa(recs)
    assert out["n_fit"] >= 27
    assert abs(out["kappa_median"] - np.median(list(true.values()))) < 0.1 * np.median(list(true.values()))


def test_flat_words_are_not_fit():
    recs = [{"words": 10 ** x, "surprisal": {"flat": 5.0 + 0.01 * i}} for i, x in enumerate(np.linspace(5, 8, 20))]
    assert kappa.kappa(recs)["n_fit"] == 0
