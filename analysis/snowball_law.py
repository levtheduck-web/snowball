"""Amendment A2: the two "Snowball Law" predictions (written 2026-12-27, before any main-run data exists).

P1 "surprise sets the cost": items whose teaching sentences surprise the model more before teaching (surprise_bits,
   logged by probes/probe.py) take longer to learn. Cox model of time-to-learned on standardised surprise, all three
   tiers, every checkpoint and seed; strata relation x seed x checkpoint; robust SE clustered by town.
   Supported if the coefficient is < 0 with p < alpha (Holm, below).
P2 "tipping point": for fitting items, learning speed against dose is flat below a threshold and rises above it,
   rather than a smooth curve. Compared by partial-likelihood AIC:
     smooth:    dose (linear) and log2(1 + dose)
     threshold: max(0, dose - c), c in 4, 6, ..., 28 (best c chosen, so it is charged one extra parameter)
   Score = AIC(best smooth) - AIC(best threshold). p = share of 200 town-level dose shuffles whose score is at least as
   large (the search over c is redone in every shuffle). Supported if score >= 10, the threshold slope is > 0, and p < alpha.
   Score <= -10 is reported as "smooth, no tipping point" (the strong law is wrong for this model). Otherwise inconclusive.
Holm across P1 and P2, family alpha 0.05. Nothing here changes section 5 (H1, controls, secondary tests). If the
positive control (5.2) fails, no conclusion is drawn from P1 or P2 either.
Usage: .venv/bin/python -I analysis/snowball_law.py <run dir> [<run dir> ...] [--perms 200] > snowball_law.json
"""
import argparse, glob, json, math, os, sys

import numpy as np

THRESHOLDS = list(range(4, 29, 2))


def load(dirs, cap=None):
    rows = []
    for seed, d in enumerate(dirs):
        for p in sorted(glob.glob(os.path.join(d, "probe_*.json"))):
            pr = json.load(open(p)); f = round(pr["snapshot_fraction"], 3); c = cap or pr["settings"]["cap"]
            for it in pr["items"]:
                done = not it["censored"] and it["learned_step"] is not None and it["learned_step"] <= c
                rows.append({"town": it["town"], "tier": it["tier"], "dose": it["dose"], "relation": it["relation"],
                             "surprise": it.get("surprise_bits"), "T": float(it["learned_step"] if done else c), "E": int(done),
                             "stratum": "%s|%d|%s" % (it["relation"], seed, f)})
    import pandas as pd
    return pd.DataFrame(rows)


def cox(df, cols):
    from lifelines import CoxPHFitter
    m = CoxPHFitter(penalizer=0.0)
    m.fit(df[["T", "E", "town", "stratum"] + cols], duration_col="T", event_col="E", cluster_col="town", strata=["stratum"], robust=True)
    return m


def aic(m, k):
    return -2 * float(m.log_likelihood_) + 2 * k


def p1(df):
    d = df[df.surprise.notna()].copy()
    d["surprise_z"] = (d.surprise - d.surprise.mean()) / d.surprise.std()
    m = cox(d, ["surprise_z"])
    coef, p = float(m.params_["surprise_z"]), float(m.summary.loc["surprise_z", "p"])
    learned = d[d.E == 1]      # descriptive only: is log(steps) a straight line in bits among learned items?
    r = float(np.corrcoef(learned.surprise, np.log(learned["T"]))[0, 1]) if len(learned) > 2 else None
    return {"coef_per_sd": coef, "hazard_ratio_per_sd": math.exp(coef), "p": p, "n": len(d), "direction_ok": coef < 0,
            "descriptive_r_log_steps_vs_bits": r}


def p2_score(df):
    d = df.copy()
    d["lin"] = d.dose / 10.0
    d["log"] = np.log2(1 + d.dose)
    smooth = min(aic(cox(d, ["lin"]), 1), aic(cox(d, ["log"]), 1))
    best = None
    for c in THRESHOLDS:
        d["hinge"] = np.maximum(0, d.dose - c) / 10.0
        m = cox(d, ["hinge"]); a = aic(m, 2)
        if best is None or a < best[0]:
            best = (a, c, float(m.params_["hinge"]))
    return smooth - best[0], best[1], best[2]


def p2(df, perms, seed=1):
    f = df[df.tier == "fitting"].copy()
    score, c, slope = p2_score(f)
    rng, towns = np.random.default_rng(seed), sorted(f.town.unique())
    dose_of = f.groupby("town").dose.first()
    ge = 0
    for _ in range(perms):
        shuffled = dict(zip(towns, rng.permutation(dose_of.loc[towns].values)))
        g = f.copy(); g["dose"] = g.town.map(shuffled)
        ge += p2_score(g)[0] >= score
    p = (ge + 1) / (perms + 1)
    verdict = "tipping point" if score >= 10 and slope > 0 else "smooth, no tipping point" if score <= -10 else "inconclusive"
    return {"score_aic_smooth_minus_threshold": score, "threshold_dose": c, "threshold_slope_per_10": slope, "p": p, "perms": perms,
            "n": len(f), "verdict": verdict}


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); ok, still = [False] * len(ps), True
    for rank, i in enumerate(order):
        still = still and ps[i] <= alpha / (len(ps) - rank); ok[i] = still
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--cap", type=int, default=None)
    a = ap.parse_args()
    df = load(a.dirs, a.cap)
    r1, r2 = p1(df), p2(df, a.perms)
    s1, s2 = holm([r1["p"], r2["p"]])
    r1["supported"] = bool(s1 and r1["direction_ok"]); r2["supported"] = bool(s2 and r2["verdict"] == "tipping point")
    print(json.dumps({"written_before_data": "2026-12-27", "P1": r1, "P2": r2}, indent=1))


if __name__ == "__main__":
    main()
