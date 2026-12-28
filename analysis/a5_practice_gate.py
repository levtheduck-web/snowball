"""Amendment A5 practice run (plan pilot64q): pass = the frozen g1() from analysis/pilot_gate.py on the background quiz
at 25% of the 64-mention main schedule. Written before the run. Owner: f25963.
  .venv/bin/python -I analysis/a5_practice_gate.py results/kaggle/pilot64q/out/pilot64q  -> <dir>/a5_gate.json
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_gate as P

d = sys.argv[1]
bg = json.load(open(os.path.join(d, "bgquiz_0.250.json")))
log = [json.loads(l) for l in open(os.path.join(d, "train", "log.jsonl")) if l.startswith("{")]
out = {"amendment": "A5", "plan": "pilot64q", "checkpoint": 0.25, "G1": P.g1(bg), "divergence": P.divergence(log),
       "final_loss": log[-1]["loss"] if log else None, "steps": log[-1]["step"] if log else None}
out["pass"] = bool(out["G1"]["pass"])
json.dump(out, open(os.path.join(d, "a5_gate.json"), "w"), indent=1); print(json.dumps(out, indent=1))
