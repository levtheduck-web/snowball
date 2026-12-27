"""Pilot gate (PREREGISTRATION section 6) and the [PILOT] rules (owner: f25963).

Written on 2026-12-27 before any pilot result existed. Where the pre-registration leaves a detail open,
the choice made here is listed in OPERATIONAL and copied into the output, so it is on record.

  .venv/bin/python -I analysis/pilot_gate.py results/kaggle/pilot/out/pilot  [--sims 200]

Writes <dir>/pilot_gate.json and prints a summary. It decides nothing by itself beyond applying the written rules.
"""
import argparse, glob, json, math, os, sys, time

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAPS = (500, 1000, 2000, 4000)
CKPTS = (4, 6, 8)
BUDGET_H = 60.0
MAIN_WORDS = 106_222_370 + 629_760          # data/clean/curriculum_manifest.json: base + planted
OPERATIONAL = {
    "background_accuracy": "per-wording accuracy (initial_acc, chance 20%), averaged per item; 'revealed' from facts/background_quiz.jsonl",
    "planted_vs_unplanted": "difference of mean accuracy, revealed minus unrevealed; one-sided p from 2,000 town-cluster bootstrap resamples (seed 1)",
    "above_chance": "mean accuracy of revealed items > 0.20; one-sided p from the same bootstrap",
    "dose_trend": "Spearman rho between town dose and the town's mean accuracy over all 32 background items; rho > 0 and two-sided p < 0.05",
    "positive_control_b": "Cox model on reworded + unrelated items at the last pilot checkpoint, covariate reworded (0/1), robust SE clustered by town; HR > 1 and p < 0.05",
    "divergence": "NaN/inf loss, or smoothed loss (mean over 1% of steps) above 7.0 nats after 10% of training (uniform guessing is 9.7). "
                  "Ordinary rises at source changes (speech -> books -> encyclopedia) are not divergence.",
    "step_cap": "share of unrelated items with learned_step <= cap at the last pilot checkpoint; smallest cap reaching 80%; "
                "4000 if none of 500/1000/2000 does (4000 is then untested and flagged)",
    "cost": "main-run hours = pilot train time x (main words / pilot words) + checkpoints x (probe + background quiz time at the "
            "last pilot checkpoint, probe time scaled by new cap / pilot cap) + CDI time scaled by 40 / pilot CDI points",
    "power": "simulation from the pilot's fitting-tier Cox fit (section 6). Advantage at first checkpoint a = pilot dose coefficient "
             "(per 10 facts); if it is not positive, a = coefficient + 1 SE; if that is not positive either, power is undefined and 5 seeds are used. "
             "True index = a/4 per doubling (log2 progress 0..2 over 25..100%, so last = 1.5 x first). Exponential times with the pilot's "
             "median rate, lognormal town effect with the pilot's spread, censored at the cap, 4 checkpoints, 200 towns x 8 fitting items. "
             "Each simulated set is fitted with the main model; 'detected' = index > 0 and robust Wald p < 0.05 (the permutation test is too "
             "slow to repeat; Wald is the stand-in). Power = share detected out of --sims.",
}


def load(d):
    def j(p):
        return json.load(open(p))
    probes = {round(j(p)["snapshot_fraction"], 3): j(p) for p in glob.glob(os.path.join(d, "probe_*.json"))}
    bg = {round(j(p)["snapshot_fraction"], 3): j(p) for p in glob.glob(os.path.join(d, "bgquiz_*.json"))}
    log = [json.loads(l) for l in open(os.path.join(d, "train", "log.jsonl")) if l.startswith("{")]
    status = j(os.path.join(d, "status.json")) if os.path.exists(os.path.join(d, "status.json")) else {}
    return probes, bg, log, status


def cluster_boot(towns, values, groups, n=2000, seed=1):
    """Bootstrap over towns. values: per-item numbers; groups: per-item 0/1 (1 = revealed). Returns arrays of
    (mean revealed - mean unrevealed) and (mean revealed)."""
    rng = np.random.default_rng(seed)
    names = sorted(set(towns))
    idx = {t: [i for i, x in enumerate(towns) if x == t] for t in names}
    v, g = np.asarray(values, float), np.asarray(groups, int)
    diff, rev = [], []
    for _ in range(n):
        pick = np.concatenate([idx[names[k]] for k in rng.integers(0, len(names), len(names))])
        vv, gg = v[pick], g[pick]
        if gg.sum() == 0 or (1 - gg).sum() == 0:
            continue
        diff.append(vv[gg == 1].mean() - vv[gg == 0].mean())
        rev.append(vv[gg == 1].mean())
    return np.array(diff), np.array(rev)


def g1(bgq):
    quiz = {(r["town"], r["relation"]): r for r in map(json.loads, open(os.path.join(ROOT, "facts", "background_quiz.jsonl")))}
    towns, acc, revealed, dose = [], [], [], {}
    for it in bgq["items"]:
        q = quiz[(it["town"], it["relation"])]
        towns.append(it["town"]); acc.append(it["initial_acc"]); revealed.append(int(q["revealed"])); dose[it["town"]] = it["dose"]
    acc, revealed = np.array(acc), np.array(revealed)
    diff, rev = cluster_boot(towns, acc, revealed)
    per_town = {t: float(np.mean([a for x, a in zip(towns, acc) if x == t])) for t in dose}
    rho, p_rho = stats.spearmanr([dose[t] for t in per_town], [per_town[t] for t in per_town])
    out = {
        "acc_revealed": float(acc[revealed == 1].mean()), "acc_unrevealed": float(acc[revealed == 0].mean()),
        "diff": float(acc[revealed == 1].mean() - acc[revealed == 0].mean()),
        "p_diff_le_0": float((diff <= 0).mean()), "p_revealed_le_chance": float((rev <= 0.2).mean()),
        "spearman_rho": float(rho), "spearman_p": float(p_rho),
    }
    out["control_a"] = out["diff"] > 0 and out["p_diff_le_0"] < 0.05 and out["acc_revealed"] > 0.2 and out["p_revealed_le_chance"] < 0.05
    out["pass"] = bool(out["control_a"] and rho > 0 and p_rho < 0.05)
    return out


def rows(probe, tiers, cap):
    out = []
    for it in probe["items"]:
        if it["tier"] in tiers:
            done = not it["censored"] and it["learned_step"] is not None and it["learned_step"] <= cap
            out.append({"town": it["town"], "tier": it["tier"], "dose": it["dose"], "relation": it["relation"],
                        "T": float(it["learned_step"] if done else cap), "E": int(done)})
    return out


def cox(df, formula_cols, strata=None):
    from lifelines import CoxPHFitter
    m = CoxPHFitter(penalizer=0.0)
    cols = ["T", "E", "town"] + formula_cols + ([strata] if strata else [])
    m.fit(df[cols], duration_col="T", event_col="E", cluster_col="town", strata=[strata] if strata else None, robust=True)
    return m


def g2(probe, cap):
    import pandas as pd
    df = pd.DataFrame(rows(probe, ("reworded", "unrelated"), cap))
    df["reworded"] = (df["tier"] == "reworded").astype(int)
    m = cox(df, ["reworded"])
    hr, p = float(m.hazard_ratios_["reworded"]), float(m.summary.loc["reworded", "p"])
    return {"hazard_ratio": hr, "p": p, "n": len(df), "learned_share": {t: float(df[df.tier == t].E.mean()) for t in ("reworded", "unrelated")},
            "pass": bool(hr > 1 and p < 0.05)}


def divergence(log):
    loss = np.array([r["loss"] for r in log if "loss" in r], float)
    if len(loss) == 0:
        return {"diverged": None, "note": "no loss in log"}
    if not np.all(np.isfinite(loss)):
        return {"diverged": True, "note": "non-finite loss"}
    w = max(1, len(loss) // 100)
    sm = np.convolve(loss, np.ones(w) / w, mode="valid")
    late = sm[len(sm) // 10:]
    return {"diverged": bool((late > 7.0).any()), "final_loss": float(sm[-1]), "max_late_smoothed": float(late.max()) if len(late) else None}


def step_cap(probe):
    un = [it for it in probe["items"] if it["tier"] == "unrelated"]
    share = {c: float(np.mean([(not it["censored"]) and it["learned_step"] is not None and it["learned_step"] <= c for it in un])) for c in CAPS}
    pilot_cap = probe["settings"]["cap"]
    pick = next((c for c in CAPS if c <= pilot_cap and share[c] >= 0.8), 4000)
    return {"share_learned_by": share, "cap": pick, "tested": pick <= pilot_cap}


def cost(probes, bg, status, log, cap, pilot_words):
    last = max(probes)
    train_s = log[-1].get("seconds") if log else None          # cumulative training time; includes the CDI readouts (40 points, as in main runs)
    probe_s = probes[last]["seconds"] * cap / probes[last]["settings"]["cap"]
    bg_s = bg[last]["seconds"] if last in bg else 0.0
    if train_s is None:
        return {"note": "no training time found"}
    train_main = train_s * MAIN_WORDS / pilot_words
    per = {n: (train_main + n * (probe_s + bg_s)) / 3600 for n in CKPTS}
    return {"train_s_pilot": train_s, "probe_s": probe_s, "bgquiz_s": bg_s, "hours_per_seed": per}


def fit_index(df):
    m = cox(df, ["dose_c", "prog_c", "dxp"], strata="stratum")
    return float(m.params_["dxp"]), float(m.summary.loc["dxp", "p"])


def power(probe, cap, sims, seeds_list=(3, 4, 5), seed=7):
    import pandas as pd
    df = pd.DataFrame(rows(probe, ("fitting",), cap))
    df["dose10"] = (df["dose"] - 16) / 10.0
    m = cox(df, ["dose10"])
    b, se = float(m.params_["dose10"]), float(m.standard_errors_["dose10"])
    a = b if b > 0 else (b + se if b + se > 0 else None)
    info = {"pilot_dose_coef": b, "se": se, "a": a}
    if a is None:
        return {**info, "note": "power undefined (no positive dose effect even at +1 SE); use 5 seeds", "seeds": 5}
    rate = math.log(2) / max(1.0, float(np.median(df["T"])))
    town_ev = df.groupby("town").E.mean().clip(0.02, 0.98)
    sd = float(np.std(np.log(town_ev / (1 - town_ev)))) * 0.5          # crude spread of town speed (logit scale halved)
    beta = a / 10.0                                                     # per fact
    dxp = beta / 4.0                                                    # per doubling: last (log2 = 2) = 1.5 x first
    rng = np.random.default_rng(seed)
    towns = df.groupby("town").dose.first()
    prog = np.log2(np.array([0.25, 0.5, 0.75, 1.0]) / 0.25)
    res = {}
    for n in seeds_list:
        hits = 0
        for _ in range(sims):
            recs = []
            for s in range(n):
                u = {t: rng.normal(0, sd) for t in towns.index}
                for k, p in enumerate(prog):
                    for t, d in towns.items():
                        lam = rate * np.exp(beta * (d - 16) + dxp * (d - 16) * p + u[t])
                        tt = rng.exponential(1 / lam, 8)
                        for i, x in enumerate(tt):
                            recs.append((t, d, p, f"r{i}_s{s}", min(x, cap), int(x <= cap)))
            sim = pd.DataFrame(recs, columns=["town", "dose", "prog", "stratum", "T", "E"])
            sim["dose_c"] = (sim.dose - 16) / 10.0; sim["prog_c"] = sim.prog - sim.prog.mean(); sim["dxp"] = sim.dose_c * sim.prog_c
            idx, p = fit_index(sim)
            hits += idx > 0 and p < 0.05
        res[n] = hits / sims
    pick = next((n for n in seeds_list if res[n] >= 0.8), None)
    return {**info, "town_sd": sd, "rate": rate, "power": res, "seeds": pick or 5, "enough": pick is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--pilot_words", type=float, default=10_538_988 + 629_760)
    a = ap.parse_args()
    probes, bg, log, status = load(a.dir)
    last = max(probes)
    t0 = time.time()
    out = {"written_before_data": "2026-12-27", "operational": OPERATIONAL, "checkpoints_seen": sorted(probes)}
    out["divergence"] = divergence(log)
    out["G1"] = g1(bg[max(bg)])
    capinfo = step_cap(probes[last]); out["step_cap"] = capinfo
    out["G2"] = g2(probes[last], probes[last]["settings"]["cap"])
    out["power"] = power(probes[last], min(capinfo["cap"], probes[last]["settings"]["cap"]), a.sims)
    out["cost"] = cost(probes, bg, status, log, capinfo["cap"], a.pilot_words)
    hp = out["cost"].get("hours_per_seed", {})
    fits = [n for n in CKPTS if n in hp and hp[n] * out["power"]["seeds"] <= BUDGET_H]
    out["checkpoints"] = max(fits) if fits else None
    out["G3"] = {"pass": bool(fits), "seeds": out["power"]["seeds"], "budget_h": BUDGET_H}
    out["gate_pass"] = bool(out["G1"]["pass"] and out["G2"]["pass"] and out["G3"]["pass"] and not out["divergence"].get("diverged"))
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(a.dir, "pilot_gate.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k != "operational"}, indent=1))


if __name__ == "__main__":
    main()
