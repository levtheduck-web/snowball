"""The pilot gate passes on made-up results with real effects and fails on made-up results without them."""
import csv, json, os, subprocess, sys
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis"))


def fake(d, effect, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(d, "train"))
    towns = {r["town"]: int(r["dose"]) for r in csv.DictReader(open(os.path.join(ROOT, "facts", "assignments.csv")))}
    quiz = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "background_quiz.jsonl"))]
    for f in (0.5, 1.0):
        bg = []
        for q in quiz:
            p = 0.2 + (0.5 if effect and q["revealed"] else 0.0)
            bg.append({"town": q["town"], "relation": q["relation"], "tier": "background", "dose": q["dose"], "initial_acc": float(rng.binomial(3, p) / 3),
                       "learned_step": None, "censored": True})
        json.dump({"snapshot_fraction": f, "seconds": 60.0, "settings": {"cap": 0}, "items": bg}, open(os.path.join(d, f"bgquiz_{f:.3f}.json"), "w"))
        items = []
        for t, dose in towns.items():
            for tier, n in (("reworded", min(4, dose)), ("fitting", 8), ("unrelated", 8)):
                for i in range(n):
                    rate = 1 / 300 * (np.exp(0.06 * (dose - 16)) if effect and tier == "fitting" else 1) * (3 if effect and tier == "reworded" else 1)
                    x = rng.exponential(1 / rate)
                    done = x <= 2000
                    items.append({"town": t, "tier": tier, "dose": dose, "relation": f"{tier}{i}", "learned_step": int(max(40, x)) if done else None, "censored": not done})
        json.dump({"snapshot_fraction": f, "seconds": 1800.0, "settings": {"cap": 2000}, "items": items}, open(os.path.join(d, f"probe_{f:.3f}.json"), "w"))
    with open(os.path.join(d, "train", "log.jsonl"), "w") as fh:
        for s in range(1, 401):
            fh.write(json.dumps({"step": s, "loss": 9.7 * np.exp(-s / 40) + 3.5, "seconds": s * 3.0}) + "\n")
    json.dump({"done": True}, open(os.path.join(d, "status.json"), "w"))


@pytest.mark.parametrize("effect", [True, False])
def test_gate(tmp_path, effect):
    fake(str(tmp_path), effect)
    p = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "analysis", "pilot_gate.py"), str(tmp_path), "--sims", "4"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    g = json.load(open(tmp_path / "pilot_gate.json"))
    assert g["G1"]["pass"] is effect and g["G2"]["pass"] is effect
    assert g["divergence"]["diverged"] is False
    assert g["step_cap"]["cap"] in (500, 1000, 2000, 4000)
    if effect:
        assert g["power"]["pilot_dose_coef"] > 0 and g["G3"]["pass"] and g["checkpoints"] in (4, 6, 8)
