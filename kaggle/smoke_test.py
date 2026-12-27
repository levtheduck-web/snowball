"""Local end-to-end smoke test of kaggle/runner.py (a few minutes on the laptop, owner: f86cbd).

Builds a tiny bundle in a scratch folder: real code + facts, a small tokenizer, ~3k lines of child speech with
the planted lines of 3 towns, a 2-layer model, 40-step probes on a handful of items. Runs the runner twice:
the second run must skip everything (resume check). Nothing goes to Kaggle.
  .venv/bin/python -I kaggle/smoke_test.py --scratch /path/to/empty/dir
"""
import argparse, json, os, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "training"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args()
    s = os.path.abspath(a.scratch)
    shutil.rmtree(s, ignore_errors=True)
    b = os.path.join(s, "bundle")
    for d in ["generators", "models", "training", "probes", "analysis", "facts"]:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(b, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.tok.bin*"))
    os.makedirs(os.path.join(b, "data"))
    os.makedirs(os.path.join(b, "plans"))

    planted = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"))]
    towns = sorted({r["town"] for r in planted})[:3]
    mine = [r for r in planted if r["town"] in towns]
    base = []
    with open(os.path.join(ROOT, "data", "clean", "childes.txt")) as f:
        for i, l in enumerate(f):
            if i >= 3000:
                break
            base.append(l.rstrip("\n"))
    # planted lines go in the first 20%, like the real schedule
    out, j = [], 0
    for i, l in enumerate(base):
        while j < len(mine) and mine[j]["fraction"] * len(base) <= i:
            out.append(mine[j]["text"]); j += 1
        out.append(l)
    out += [r["text"] for r in mine[j:]]
    data = os.path.join(b, "data", "smoke.txt")
    open(data, "w").write("\n".join(out) + "\n")

    import tokenizer as T
    tok = T.train([data, os.path.join(ROOT, "data", "clean", "childes_val.txt")][:1], 1024)
    tok.save(os.path.join(b, "models", "tokenizer.json"))

    items = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "probe_items.jsonl"))]
    small = [i for i in items if i["town"] in towns][:12]
    bg = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "background_quiz.jsonl"))]
    bgs = [q for q in bg if q["town"] in towns][:20]
    for name, rows in (("smoke_items.jsonl", small), ("smoke_bgquiz.jsonl", bgs)):
        with open(os.path.join(b, "data", name), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    plan = {"data": "smoke.txt", "seed": 0, "snapshots": [0.25, 1.0],
            "train_args": ["--n_layer", "2", "--d", "64", "--n_head", "2", "--ctx", "64", "--batch", "8",
                           "--accum", "1", "--resume_every", "20", "--device", "cpu"],
            "items": "data/smoke_items.jsonl", "bgquiz": "data/smoke_bgquiz.jsonl",
            "probe_args": ["--cap", "40", "--quiz_every", "20", "--batch", "8", "--replay_size", "64", "--device", "cpu"],
            "session_seconds": 1800, "save_margin_seconds": 60}
    json.dump(plan, open(os.path.join(b, "plans", "smoke.json"), "w"))
    json.dump({"smoke": True}, open(os.path.join(b, "snowball_bundle.json"), "w"))

    work = os.path.join(s, "work")
    cmd = [sys.executable, "-I", os.path.join(ROOT, "kaggle", "runner.py"), "--plan", "smoke",
           "--bundle", b, "--code", os.path.join(s, "code"), "--work", work, "--state", os.path.join(s, "nostate")]
    t = time.time()
    subprocess.run(cmd, check=True)
    st = json.load(open(os.path.join(work, "out", "smoke", "status.json")))
    assert st["done"], st
    for f in ["bgquiz_0.250.json", "probe_0.250.json", "bgquiz_1.000.json", "probe_1.000.json"]:
        r = json.load(open(os.path.join(work, "out", "smoke", f)))
        print(f, "keys:", sorted(r)[:8])
    t1 = time.time() - t

    # Resume: a second session restoring the first one's output must skip every stage quickly.
    state = os.path.join(s, "state")
    shutil.copytree(os.path.join(work, "out"), state)
    open(os.path.join(state, "snowball_state.json"), "w").write("{}")
    work2 = os.path.join(s, "work2")
    t = time.time()
    p = subprocess.run(cmd[:-1] + [state] + ["--work"] + [work2], capture_output=True, text=True, check=True)
    assert "RUN" not in p.stdout, p.stdout
    t2 = time.time() - t

    # Overlap mode (two GPUs on Kaggle; here both "GPUs" are the CPU): same stages, same item verdicts.
    plan["overlap"] = True
    json.dump(plan, open(os.path.join(b, "plans", "smoke.json"), "w"))
    work3 = os.path.join(s, "work3")
    subprocess.run(cmd[:-1] + [os.path.join(s, "nostate"), "--work", work3], check=True)
    for f in ["bgquiz_0.250.json", "probe_0.250.json", "bgquiz_1.000.json", "probe_1.000.json"]:
        r1 = json.load(open(os.path.join(work, "out", "smoke", f)))
        r3 = json.load(open(os.path.join(work3, "out", "smoke", f)))
        assert [(i["item_id"], i["learned_step"]) for i in r1["items"]] == [(i["item_id"], i["learned_step"]) for i in r3["items"]], f
    print(f"SMOKE OK: first session {t1:.0f}s, resumed session {t2:.0f}s with nothing rerun, overlap mode same results")


if __name__ == "__main__":
    main()
