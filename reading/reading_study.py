"""Reading study (docs/reading_study.md, pre-registered 2026-12-27): does learning by reading show a tipping point?

  .venv/bin/python -I reading/reading_study.py push        send the Kaggle job (T4, internet on to fetch the models)
  .venv/bin/python -I reading/reading_study.py analyze <dir with <model>.jsonl files>   R1 and R2 -> stdout JSON
In the kernel (no argument) it scores every row with each model and writes /kaggle/working/<model>.jsonl.
Pretrained models only read; nothing is trained. Not part of Snowball (its rule 1 is from-scratch only).
"""
import base64, json, math, os, random, shutil, subprocess, sys, time

MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"]
KS = [0, 2, 4, 8, 12, 16, 20, 24]
MIN_DOSE = 24
THRESHOLDS = list(range(2, 21, 2))
FACTS_B64 = "__FACTS__"      # push() packs the three frozen fact files in here


# ---------- material (also used by tests) ----------
def build_rows(world, planted, items):
    towns = [t["name"] for t in world["towns"] if t["dose"] >= MIN_DOSE]
    first = {}
    for p in planted:
        if p["kind"] == "fact":
            key = (p["town"], p["relation"])
            if key not in first or p["mention_index"] < first[key]["mention_index"]:
                first[key] = p
    background = {}
    for t in towns:
        sents = [first[k]["text"] for k in sorted(first) if k[0] == t]
        random.Random("%s|1" % t).shuffle(sents)
        background[t] = sents
    rows = []
    for i, t in enumerate(towns):
        other = towns[(i + 1) % len(towns)]
        for it in items:
            if it["town"] != t or it["tier"] != "fitting":
                continue
            for k in KS:
                for ctx, src in (("related", t), ("control", other)):
                    rows.append({"item_id": it["item_id"], "town": t, "k": k, "context": ctx, "text": " ".join(background[src][:k]),
                                 "target": it["train_texts"][0], "prefix": it["quiz_prefixes"][0], "choices": it["choices"], "answer": it["answer"]})
    return rows


# ---------- analysis ----------
def ols_fe(y, X, groups, clusters):
    """OLS with fixed effects for groups (by demeaning), cluster-robust SE. Returns coef, se, aic."""
    import numpy as np
    y, X = np.asarray(y, float), np.asarray(X, float).reshape(len(y), -1)
    g = np.asarray(groups)
    yd, Xd = y.copy(), X.copy()
    for u in np.unique(g):
        m = g == u; yd[m] -= y[m].mean(); Xd[m] -= X[m].mean(0)
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    e = yd - Xd @ b; n = len(y)
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    meat = sum(np.outer(Xd[c == clusters].T @ e[c == clusters], Xd[c == clusters].T @ e[c == clusters]) for c in np.unique(clusters))
    se = np.sqrt(np.diag(XtXi @ meat @ XtXi))
    aic = n * math.log(float(e @ e) / n) + 2 * X.shape[1]
    return b, se, aic


def gains(rows):
    by = {}
    for r in rows:
        by.setdefault((r["item_id"], r["k"]), {})[r["context"]] = r
    out = []
    for (item, k), d in by.items():
        if "related" in d and "control" in d:
            out.append({"item_id": item, "town": d["related"]["town"], "k": k, "gain": d["control"]["surprise_bits"] - d["related"]["surprise_bits"],
                        "quiz_related": d["related"]["quiz_ok"], "quiz_control": d["control"]["quiz_ok"]})
    return out


def analyze_model(rows):
    import numpy as np
    from scipy import stats
    g = gains(rows)
    y = np.array([r["gain"] for r in g]); k = np.array([r["k"] for r in g], float)
    items = np.array([r["item_id"] for r in g]); towns = np.array([r["town"] for r in g])
    b, se, _ = ols_fe(y, k, items, towns)
    t = b[0] / se[0]; p1 = float(2 * stats.norm.sf(abs(t)))
    smooth = min(ols_fe(y, k, items, towns)[2], ols_fe(y, np.log2(1 + k), items, towns)[2])
    best = min(((ols_fe(y, np.maximum(0, k - c), items, towns)[2] + 2, c, ols_fe(y, np.maximum(0, k - c), items, towns)[0][0]) for c in THRESHOLDS))
    score = smooth - best[0]
    shape = "tipping point" if score >= 10 and best[2] > 0 else "smooth" if score <= -10 else "inconclusive"
    quiz = {kk: {"related": float(np.mean([r["quiz_related"] for r in g if r["k"] == kk])), "control": float(np.mean([r["quiz_control"] for r in g if r["k"] == kk]))} for kk in KS}
    mean_gain = {kk: float(np.mean(y[k == kk])) for kk in KS}
    return {"R1": {"slope_bits_per_sentence": float(b[0]), "se": float(se[0]), "p": p1, "positive": bool(b[0] > 0)},
            "R2": {"score_aic_smooth_minus_threshold": float(score), "threshold_k": best[1], "threshold_slope": float(best[2]), "shape": shape},
            "mean_gain_bits_by_k": mean_gain, "quiz_accuracy_by_k": quiz, "n_pairs": len(g)}


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); ok, still = [False] * len(ps), True
    for rank, i in enumerate(order):
        still = still and ps[i] <= alpha / (len(ps) - rank); ok[i] = still
    return ok


def analyze(d):
    res = {}
    for m in MODELS:
        p = os.path.join(d, m.split("/")[1] + ".jsonl")
        if os.path.exists(p):
            res[m] = analyze_model([json.loads(l) for l in open(p)])
    names = list(res)
    for n, ok in zip(names, holm([res[n]["R1"]["p"] for n in names])):
        res[n]["R1"]["supported"] = bool(ok and res[n]["R1"]["positive"])
        res[n]["R2"]["counts"] = res[n]["R1"]["supported"]      # R2 needs R1
    return {"written_before_data": "2026-12-27", "models": res}


# ---------- kernel ----------
def score_all(model, tok, pairs, device, tokens=1536):
    """Summed log p (nats) of each continuation given its context; contexts and continuations tokenised separately.
    Batches are sized by length (at most `tokens` per batch) and only the continuation rows get a softmax, so a
    248k-word vocabulary fits in memory (2026-12-27 fix after an out-of-memory crash; same numbers as before)."""
    import torch
    out = [None] * len(pairs)
    enc = [(tok(c, add_special_tokens=False)["input_ids"] if c else [], tok(x, add_special_tokens=False)["input_ids"]) for c, x in pairs]
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    order = sorted(range(len(pairs)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    s = 0
    while s < len(order):
        L = 1 + len(enc[order[s]][0]) + len(enc[order[s]][1]); e = s + 1
        while e < len(order) and (e - s + 1) * (1 + len(enc[order[e]][0]) + len(enc[order[e]][1])) <= tokens and e - s < 32:
            e += 1
        idx = order[s:e]; s = e
        seqs = [[bos] + enc[i][0] + enc[i][1] for i in idx]; L = max(map(len, seqs))
        x = torch.full((len(idx), L), tok.pad_token_id or 0, dtype=torch.long); att = torch.zeros_like(x)
        for j, q in enumerate(seqs):
            x[j, :len(q)] = torch.tensor(q); att[j, :len(q)] = 1
        with torch.no_grad():
            logits = model(input_ids=x.to(device), attention_mask=att.to(device)).logits
            for j, i in enumerate(idx):
                a = 1 + len(enc[i][0]); n = len(enc[i][1])
                tgt = torch.tensor(enc[i][1], device=logits.device)
                lp = torch.log_softmax(logits[j, a - 1:a - 1 + n].float(), -1)
                out[i] = float(lp.gather(1, tgt[:, None]).sum())
            del logits
    return out


def kernel():
    t0 = time.time()
    def log(m): print(f"[reading {time.time() - t0:6.0f}s] {m}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.5"], check=False)
    import torch, transformers
    from transformers import AutoTokenizer
    log(f"torch {torch.__version__} transformers {transformers.__version__} gpus {torch.cuda.device_count()}")
    facts = json.loads(base64.b64decode(FACTS_B64))
    rows = build_rows(facts["world"], facts["planted"], facts["items"])
    log(f"{len(rows)} rows")
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        except Exception as e:
            log(f"causal LM load failed ({str(e)[:200]}); trying image-text-to-text")
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float32)
        model.to("cuda").eval(); log(f"{name} loaded")
        sb = score_all(model, tok, [(r["text"], (" " if r["text"] else "") + r["target"]) for r in rows], "cuda")
        log(f"{name}: surprise done")
        pairs = [((r["text"] + " " if r["text"] else "") + r["prefix"], " " + c) for r in rows for c in r["choices"]]
        qs = score_all(model, tok, pairs, "cuda")
        with open(f"/kaggle/working/{name.split('/')[1]}.jsonl", "w") as f:
            for i, r in enumerate(rows):
                s = qs[5 * i:5 * i + 5]
                f.write(json.dumps({"item_id": r["item_id"], "town": r["town"], "k": r["k"], "context": r["context"],
                                    "surprise_bits": -sb[i] / math.log(2), "quiz_ok": int(r["choices"][s.index(max(s))] == r["answer"])}) + "\n")
        log(f"{name}: done")
        del model; torch.cuda.empty_cache()
    json.dump(analyze("/kaggle/working"), open("/kaggle/working/analysis.json", "w"), indent=1)
    log("all done")


def push():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(root, "kaggle"))
    import launch
    user = launch.username()
    world = json.load(open(os.path.join(root, "facts", "world.json")))
    keep = {t["name"] for t in world["towns"] if t["dose"] >= MIN_DOSE}
    first = {}
    for l in open(os.path.join(root, "facts", "planted.jsonl")):
        p = json.loads(l)
        if p["kind"] == "fact" and p["town"] in keep and ((p["town"], p["relation"]) not in first or p["mention_index"] < first[(p["town"], p["relation"])]["mention_index"]):
            first[(p["town"], p["relation"])] = p
    items = [json.loads(l) for l in open(os.path.join(root, "facts", "probe_items.jsonl"))]
    facts = {"world": world, "planted": list(first.values()), "items": [i for i in items if i["town"] in keep and i["tier"] == "fitting"]}
    rows = build_rows(facts["world"], facts["planted"], facts["items"]); print(len(rows), "rows; packed", len(json.dumps(facts)) // 1000, "KB")
    k = os.path.join(launch.BUILD, "kernel-reading")
    shutil.rmtree(k, ignore_errors=True); os.makedirs(k)
    src = open(__file__).read().replace('FACTS_B64 = "__FACTS__"', 'FACTS_B64 = "%s"' % base64.b64encode(json.dumps(facts).encode()).decode(), 1)
    open(os.path.join(k, "reading_study.py"), "w").write(src)
    json.dump({"id": f"{user}/snowball-reading", "title": "snowball-reading", "code_file": "reading_study.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(os.path.join(k, "kernel-metadata.json"), "w"), indent=1)
    print(launch.sh(["kaggle", "kernels", "push", "-p", k]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["push"]:
        push()
    elif sys.argv[1:2] == ["analyze"]:
        print(json.dumps(analyze(sys.argv[2]), indent=1))
    else:
        kernel()
