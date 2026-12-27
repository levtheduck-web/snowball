"""Chain-reaction training study (docs/chain_study.md, pre-registered 2026-12-27): does lesson order change learning speed?

  .venv/bin/python -I chain/chain_study.py push     send the Kaggle job (T4, internet on to fetch Qwen3.5-0.8B)
In the kernel (no argument) it runs every condition and writes /kaggle/working/chain_results.json.
Pretrained model + LoRA: not part of Snowball (rule 1 there is from-scratch only).
"""
import base64, json, math, os, random, shutil, subprocess, sys, time

MODEL = "Qwen/Qwen3.5-0.8B"
EVERY_NTH_TOWN, BATCH, LR, QUIZ_EVERY, BLOCK, SKETCH = 5, 8, 2e-4, 10, 40, 2048
FACTS_B64 = "__FACTS__"


# ---------- material (tested on the Mac) ----------
def build_lessons(world, planted, items, bgquiz):
    towns = [t["name"] for i, t in enumerate(world["towns"]) if i % EVERY_NTH_TOWN == 0]
    first = {}
    for p in planted:
        if p["kind"] == "fact" and p["town"] in towns:
            k = (p["town"], p["relation"])
            if k not in first or p["mention_index"] < first[k]["mention_index"]:
                first[k] = p
    quiz = {(q["town"], q["relation"]): q for q in bgquiz}
    lessons = []
    for (town, rel), p in sorted(first.items()):
        q = quiz[(town, rel)]
        lessons.append({"id": "%s|background|%s" % (town, rel), "town": town, "kind": "background", "text": p["text"],
                        "prefix": q["quiz_prefixes"][0], "choices": q["choices"], "answer": q["answer"]})
    for it in items:
        if it["town"] in towns and it["tier"] == "fitting":
            lessons.append({"id": it["item_id"], "town": it["town"], "kind": "fitting", "text": it["train_texts"][0],
                            "prefix": it["quiz_prefixes"][0], "choices": it["choices"], "answer": it["answer"]})
    return lessons


def learned_curve(history):
    """history: list over quizzes of {lesson id: correct}. Learned = correct at two quizzes in a row; stays learned."""
    done, prev, curve = set(), {}, []
    for q in history:
        for i, ok in q.items():
            if ok and prev.get(i):
                done.add(i)
        prev = q
        curve.append(len(done) / max(1, len(q)))
    return curve


def verdict(areas):
    import statistics
    rnd = [areas["random_%d" % s] for s in (1, 2, 3)]
    mu, sd = statistics.mean(rnd), statistics.stdev(rnd)
    win = lambda a: a > max(rnd) and a > mu + 2 * sd
    return {"random_mean": mu, "random_sd": sd, "chain_wins": win(areas["chain"]), "background_first_wins": win(areas["background_first"])}


def chain_pick(F, n):
    """Indices (into F's rows) of the n lessons with the largest summed positive cosine to all others, best first."""
    import torch
    F = torch.nn.functional.normalize(F, dim=1)
    S = (F @ F.T).clamp(min=0); S.fill_diagonal_(0)
    return S.sum(1).argsort(descending=True)[:n].tolist()


# ---------- kernel ----------
def kernel():
    t0 = time.time()
    def log(m): print(f"[chain {time.time() - t0:6.0f}s] {m}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.5", "peft"], check=False)
    import torch
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    facts = json.loads(base64.b64decode(FACTS_B64))
    lessons = build_lessons(facts["world"], facts["planted"], facts["items"], facts["bgquiz"])
    log(f"{len(lessons)} lessons ({sum(l['kind'] == 'fitting' for l in lessons)} fitting)")
    tok = AutoTokenizer.from_pretrained(MODEL)
    try:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    except Exception as e:
        log(f"causal LM load failed ({str(e)[:200]}); trying image-text-to-text")
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32)
    names = {n.split(".")[-1] for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = sorted(names & {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"})
    torch.manual_seed(0)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules=targets)).to("cuda")
    lora = [p for p in model.parameters() if p.requires_grad]
    init = [p.detach().clone() for p in lora]
    log(f"LoRA on {targets}: {sum(p.numel() for p in lora) / 1e6:.1f}M weights")
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    enc = {l["id"]: [bos] + tok(l["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for l in lessons}

    def batch_loss(ids):
        seqs = [enc[i] for i in ids]; L = max(map(len, seqs))
        x = torch.full((len(seqs), L), tok.pad_token_id or 0, dtype=torch.long); y = torch.full_like(x, -100); att = torch.zeros_like(x)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s); y[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        return model(input_ids=x.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss

    def quiz():
        pairs = [(l["prefix"], " " + c) for l in lessons for c in l["choices"]]
        model.eval(); out = {}
        sc = score_all(model, tok, pairs)
        for i, l in enumerate(lessons):
            s = sc[5 * i:5 * i + 5]; out[l["id"]] = int(l["choices"][s.index(max(s))] == l["answer"])
        model.train(); return out

    def score_all(model, tok, pairs, batch=32):
        res = [None] * len(pairs)
        e = [(tok(c, add_special_tokens=False)["input_ids"], tok(x, add_special_tokens=False)["input_ids"]) for c, x in pairs]
        order = sorted(range(len(pairs)), key=lambda i: len(e[i][0]) + len(e[i][1]))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]; seqs = [[bos] + e[i][0] + e[i][1] for i in idx]; L = max(map(len, seqs))
            x = torch.full((len(idx), L), tok.pad_token_id or 0, dtype=torch.long); att = torch.zeros_like(x)
            for j, q in enumerate(seqs):
                x[j, :len(q)] = torch.tensor(q); att[j, :len(q)] = 1
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=x.cuda(), attention_mask=att.cuda()).logits.float(), -1)
            for j, i in enumerate(idx):
                a, n = 1 + len(e[i][0]), len(e[i][1])
                res[i] = float(lp[j, a - 1:a - 1 + n].gather(1, torch.tensor(e[i][1], device=lp.device)[:, None]).sum())
        return res

    total = sum(p.numel() for p in lora)
    g = torch.Generator().manual_seed(0)
    bucket = torch.randint(0, SKETCH, (total,), generator=g).cuda(); sign = (torch.randint(0, 2, (total,), generator=g) * 2 - 1).float().cuda()

    def features(ids):
        F = torch.zeros(len(ids), SKETCH, device="cuda")
        for j, i in enumerate(ids):
            model.zero_grad(set_to_none=True); batch_loss([i]).backward()
            flat = torch.cat([p.grad.reshape(-1) for p in lora])
            F[j].index_add_(0, bucket, flat * sign)
        model.zero_grad(set_to_none=True); return F

    def run(cond):
        with torch.no_grad():
            for p, v in zip(lora, init):
                p.copy_(v)
        opt = torch.optim.AdamW(lora, lr=LR, weight_decay=0.0)
        ids = [l["id"] for l in lessons]
        if cond.startswith("random"):
            order = ids[:]; random.Random(int(cond.split("_")[1])).shuffle(order)
        elif cond == "background_first":
            bg = [l["id"] for l in lessons if l["kind"] == "background"]; ft = [l["id"] for l in lessons if l["kind"] == "fitting"]
            random.Random(1).shuffle(bg); random.Random(1).shuffle(ft); order = bg + ft
        else:
            order = None
        history, left, step, done = [quiz()], ids[:], 0, []
        while left if order is None else step * BATCH < len(order):
            if order is None:      # chain reaction: measure, then take the next block's lessons, detonators first
                n = min(len(left), BLOCK * BATCH); pick = chain_pick(features(left), n) if len(left) > 1 else [0]
                block = [left[i] for i in pick]; left = [x for x in left if x not in set(block)]
            else:
                block = order[step * BATCH:(step + BLOCK) * BATCH]
            for b in range(0, len(block), BATCH):
                loss = batch_loss(block[b:b + BATCH]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; done += block[b:b + BATCH]
                if step % QUIZ_EVERY == 0:
                    history.append(quiz())
        history.append(quiz())
        curve = learned_curve(history)
        hit = next((i * QUIZ_EVERY for i, c in enumerate(curve) if c >= 0.8), None)
        log(f"{cond}: area {sum(curve) / len(curve):.3f}, final {curve[-1]:.3f}, 80% at step {hit}")
        return {"curve": curve, "area": sum(curve) / len(curve), "steps_to_80": hit, "steps": step,
                "fitting_final": sum(history[-1][l["id"]] for l in lessons if l["kind"] == "fitting") / sum(l["kind"] == "fitting" for l in lessons)}

    out = {"model": MODEL, "lessons": len(lessons), "written_before_data": "2026-12-27", "conditions": {}}
    for cond in ("random_1", "random_2", "random_3", "background_first", "chain"):
        out["conditions"][cond] = run(cond)
        json.dump(out, open("/kaggle/working/chain_results.json", "w"), indent=1)
    out["verdict"] = verdict({c: r["area"] for c, r in out["conditions"].items()})
    json.dump(out, open("/kaggle/working/chain_results.json", "w"), indent=1); log(f"verdict {out['verdict']}")


def push():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(root, "kaggle"))
    import launch
    world = json.load(open(os.path.join(root, "facts", "world.json")))
    towns = {t["name"] for i, t in enumerate(world["towns"]) if i % EVERY_NTH_TOWN == 0}
    keep = lambda f, cond: [r for r in (json.loads(l) for l in open(os.path.join(root, "facts", f))) if r["town"] in towns and cond(r)]
    facts = {"world": world, "planted": keep("planted.jsonl", lambda r: r["kind"] == "fact"), "items": keep("probe_items.jsonl", lambda r: r["tier"] == "fitting"),
             "bgquiz": keep("background_quiz.jsonl", lambda r: r.get("revealed"))}
    print(len(build_lessons(**facts)), "lessons; packed", len(json.dumps(facts)) // 1000, "KB")
    k = os.path.join(launch.BUILD, "kernel-chain")
    shutil.rmtree(k, ignore_errors=True); os.makedirs(k)
    open(os.path.join(k, "chain_study.py"), "w").write(open(__file__).read().replace('FACTS_B64 = "__FACTS__"', 'FACTS_B64 = "%s"' % base64.b64encode(json.dumps(facts).encode()).decode(), 1))
    json.dump({"id": f"{launch.username()}/snowball-chain", "title": "snowball-chain", "code_file": "chain_study.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(os.path.join(k, "kernel-metadata.json"), "w"), indent=1)
    print(launch.sh(["kaggle", "kernels", "push", "-p", k], check=False))


if __name__ == "__main__":
    push() if sys.argv[1:2] == ["push"] else kernel()
