"""Amendment A3 gate: G1 and G2 on main seed 0's 25% checkpoint, with the frozen functions in analysis/pilot_gate.py.
Pass -> the same power check on the 25% data sets the number of seeds. Fail -> stop and report to the lead.
Only the 25% files are read, even though the session went on to finish later checkpoints.
  .venv/bin/python -I analysis/a3_gate.py results/kaggle/main_s0/out/main_s0  -> <dir>/a3_gate.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_gate as P

d = sys.argv[1]; t0 = time.time()
probe = json.load(open(os.path.join(d, "probe_0.250.json"))); bg = json.load(open(os.path.join(d, "bgquiz_0.250.json")))
log = [json.loads(l) for l in open(os.path.join(d, "train", "log.jsonl")) if l.startswith("{")]
cap = probe["settings"]["cap"]
out = {"amendment": "A3", "checkpoint": 0.25, "cap": cap, "G1": P.g1(bg), "G2": P.g2(probe, cap)}
out["divergence"] = P.divergence([r for r in log if r.get("frac", r.get("progress", 0)) <= 0.25] or log)
out["gate_pass"] = bool(out["G1"]["pass"] and out["G2"]["pass"])
if out["gate_pass"]:
    out["power"] = P.power(probe, cap, 200)
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(d, "a3_gate.json"), "w"), indent=1); print(json.dumps(out, indent=1))
