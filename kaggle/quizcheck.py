"""Check the fast quiz (commit 2817085) on Kaggle's GPU against the pilot's own results (owner: f25963).

  .venv/bin/python -I kaggle/quizcheck.py prepare   # after the pilot is fetched: plan + state with the pilot's final snapshot
  .venv/bin/python -I kaggle/launch.py bundle                   # upload the new code
  .venv/bin/python -I kaggle/quizcheck.py push                  # push the check with the pilot snapshot as its state
  .venv/bin/python -I kaggle/watch.py quizcheck 1               # wait and fetch
  .venv/bin/python -I kaggle/quizcheck.py compare   # after it ran: verdicts and timings, old code vs new code

The background quiz has no learning, so its verdicts must match exactly. The probe trains, and GPU training is not
bit-for-bit repeatable (atomic adds), so learned steps are compared as an agreement rate and a mean shift.
"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch as L

ROOT = L.ROOT
PILOT = os.path.join(ROOT, "results", "kaggle", "pilot", "out", "pilot")
CHECK = os.path.join(ROOT, "results", "kaggle", "quizcheck", "out", "quizcheck")


def prepare():
    plan = json.load(open(os.path.join(ROOT, "kaggle", "plans", "pilot.json")))
    plan.update(description="Fast-quiz check: re-run bgquiz + probe on the pilot's final snapshot with the new quiz code",
                snapshots=[1.0], overlap=False)
    json.dump(plan, open(os.path.join(ROOT, "kaggle", "plans", "quizcheck.json"), "w"), indent=1)
    s = os.path.join(L.BUILD, "state-quizcheck")
    shutil.rmtree(s, ignore_errors=True)
    os.makedirs(os.path.join(s, "quizcheck", "train"))
    for f in ("snap_1.000.pt", "config.json"):
        shutil.copy(os.path.join(PILOT, "train", f), os.path.join(s, "quizcheck", "train", f))
    json.dump({"plan": "quizcheck"}, open(os.path.join(s, "snowball_state.json"), "w"))
    L.upload_dataset(s, "snowball-state-quizcheck", "snowball-state-quizcheck")
    print("prepared")


def compare():
    out = {}
    for name in ("bgquiz_1.000", "probe_1.000"):
        a = json.load(open(os.path.join(PILOT, name + ".json")))
        b = json.load(open(os.path.join(CHECK, name + ".json")))
        A = {i["item_id"]: i for i in a["items"]}
        B = {i["item_id"]: i for i in b["items"]}
        assert A.keys() == B.keys()
        same0 = sum(A[k]["initial_acc"] == B[k]["initial_acc"] for k in A) / len(A)
        r = {"items": len(A), "same_step0_quiz": round(same0, 4), "seconds_old": a["seconds"], "seconds_new": b["seconds"],
             "speedup": round(a["seconds"] / max(b["seconds"], 0.1), 2)}
        if name.startswith("probe"):
            same = sum(A[k]["learned_step"] == B[k]["learned_step"] for k in A) / len(A)
            both = [k for k in A if A[k]["learned_step"] and B[k]["learned_step"]]
            r.update(same_learned_step=round(same, 4),
                     learned_old=sum(1 for k in A if A[k]["learned_step"]), learned_new=sum(1 for k in B if B[k]["learned_step"]),
                     mean_step_shift=round(sum(B[k]["learned_step"] - A[k]["learned_step"] for k in both) / max(1, len(both)), 2))
        out[name] = r
    json.dump(out, open(os.path.join(ROOT, "results", "quizcheck.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "compare": compare, "push": lambda: L.push("quizcheck", True)}[sys.argv[1]]()
