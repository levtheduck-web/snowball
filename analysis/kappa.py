"""Training-axis κ from logged CDI surprisal, following mcfrank/acceleration (owner: da0ac3).

Per word, fit their four-parameter logistic in x = log10(words seen):
    surprisal = lo + (up - lo) / (1 + exp((x - mid) / sc))
and κ_w = 0.434 / sc (their ladder_analysis_final.R / sigmoid_diagnostics.R). Fits are kept only if
0.01 < sc < 10 and up - lo > 1 nat (their filter). Reported: median κ_w, its bootstrap 95% CI over words, and
how many words were fit. Reference values: children ~10-13; LM development axis ~1.2; LM training axis ~0.74.
Usage: .venv/bin/python -I analysis/kappa.py runs/pilot_s0/cdi.jsonl
"""
import json, sys

import numpy as np
from scipy.optimize import curve_fit


def four_pl(x, up, lo, mid, sc):
    with np.errstate(over="ignore"):
        return lo + (up - lo) / (1 + np.exp((x - mid) / sc))


def fit_word(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    p0 = [y.max(), y.min(), x.mean(), 0.5]
    lb = [y.min() - 5, y.min() - 5, x.min() - 3, 1e-3]
    ub = [y.max() + 5, y.max() + 5, x.max() + 3, 50]
    try:
        (up, lo, mid, sc), _ = curve_fit(four_pl, x, y, p0=p0, bounds=(lb, ub), maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    return {"up": up, "lo": lo, "mid": mid, "sc": sc, "rng": up - lo}


def kappa(records, min_words=1, seed=0):
    """records: list of {"words": int, "surprisal": {word: nats}} at increasing training points."""
    recs = [r for r in records if r["words"] >= min_words]
    words = sorted(set.intersection(*(set(r["surprisal"]) for r in recs)))
    x = np.log10([r["words"] for r in recs])
    ks = {}
    for w in words:
        f = fit_word(x, [r["surprisal"][w] for r in recs])
        if f and 0.01 < f["sc"] < 10 and f["rng"] > 1:
            ks[w] = 0.434 / f["sc"]
    vals = np.array(list(ks.values()))
    if len(vals) == 0:
        return {"n_words": len(words), "n_fit": 0}
    rng = np.random.default_rng(seed)
    boot = [np.median(rng.choice(vals, len(vals))) for _ in range(2000)]
    return {"n_words": len(words), "n_fit": len(vals), "kappa_median": float(np.median(vals)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "per_word": ks}


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1])]
    out = kappa(recs)
    print(json.dumps({k: v for k, v in out.items() if k != "per_word"}, indent=1))
