"""Gather run results into viewer/data.js for the Snowball Graph app (viewer/index.html).

Reads only: train/log.jsonl (loss), train/cdi.jsonl (word surprisal), train/config.json, bgquiz_*.json.
Never reads probe_*.json: main seed 0's probe files of 36%-100% stay unopened (PREREGISTRATION A3/A4).
Run: .venv/bin/python -I viewer/build_data.py
"""
import glob, json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
quiz = {}
for line in open(os.path.join(ROOT, "facts", "background_quiz.jsonl")):
    r = json.loads(line)
    quiz[(r["town"], r["relation"])] = bool(r["revealed"])


def jl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # a half-written last line
    return out


runs = {}
for d in sorted(glob.glob(os.path.join(ROOT, "results", "kaggle", "*", "out", "*"))):
    name = os.path.basename(d)
    if not os.path.isdir(os.path.join(d, "train")):
        continue
    cfg = {}
    cp = os.path.join(d, "train", "config.json")
    if os.path.exists(cp):
        cfg = json.load(open(cp))
    log = jl(os.path.join(d, "train", "log.jsonl"))
    loss = [[r["words"], round(r["loss"], 4)] for r in log if "loss" in r and math.isfinite(r["loss"])]
    words = {}
    for r in jl(os.path.join(d, "train", "cdi.jsonl")):
        for w, s in r["surprisal"].items():
            words.setdefault(w, []).append([r["words"], round(s, 3)])
    total_words = cfg.get("words") or (log[-1]["words"] if log else None)
    quizzes = []
    for p in sorted(glob.glob(os.path.join(d, "bgquiz_*.json"))):
        q = json.load(open(p))
        rev, unrev, town = [], [], {}
        for it in q["items"]:
            a = it["initial_acc"]
            (rev if quiz.get((it["town"], it["relation"])) else unrev).append(a)
            town.setdefault(it["town"], [it["dose"], []])[1].append(a)
        quizzes.append({
            "frac": q["snapshot_fraction"], "words": q.get("snapshot_words"),
            "revealed": sum(rev) / max(len(rev), 1), "unrevealed": sum(unrev) / max(len(unrev), 1),
            "towns": sorted([[v[0], round(sum(v[1]) / len(v[1]), 4)] for v in town.values()]),
        })
    model = cfg.get("model", {})
    runs[name] = {
        "params": cfg.get("params"), "layers": model.get("n_layer"), "width": model.get("d"),
        "total_words": total_words, "data": os.path.basename(cfg.get("data", "")),
        "loss": loss, "words": words, "quiz": quizzes,
    }

out = os.path.join(ROOT, "viewer", "data.js")
with open(out, "w") as f:
    f.write("window.SNOWBALL = ")
    json.dump({"built": __import__("time").strftime("%Y-%m-%d %H:%M"), "runs": runs}, f, separators=(",", ":"))
    f.write(";\n")
print(f"{out}: {len(runs)} runs ({', '.join(runs)}), {os.path.getsize(out) // 1024} KB")
