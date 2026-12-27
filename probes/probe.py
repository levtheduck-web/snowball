"""The Snowball probe (owner: da0ac3).

Given one training snapshot, make a throwaway copy that learns ALL probe items at once and record, per item,
how much compute it took until the item was learned.

- Learning batches: half new-item sentences (each item's train_texts), half a fixed replay buffer of curriculum lines
  (same buffer for every snapshot and model; --replay_frac sets the share).
- Quiz: for each held-out quiz prefix, score each of the 5 choices by the summed log-probability of its tokens
  after the prefix ("prefix" + " " + choice). The prefix is correct if the answer scores highest. An item passes a quiz
  if it is correct on a majority of its prefixes.
- Learned = passed two quizzes in a row; the learning step is the step of the second pass. Items still unlearned at
  --cap steps are censored (learned_step = None), never dropped. Once learned, an item is no longer quizzed.
- Cost = 6 x params x probe tokens trained up to the learning step (training compute only, quizzes not counted).

Also usable without learning (--cap 0) as a plain quiz, e.g. for the background facts in the pilot gate.
Quiz defaults follow PREREGISTRATION.md section 4 (draft): quiz every 20 steps, 4,096 replay lines (seed 1).
Usage: .venv/bin/python -I probes/probe.py --snapshot runs/pilot_s0/snap_0.250.pt --items facts/probe_items.jsonl \
          --replay data/clean/pilot.txt --out results/pilot/probe_s0_0.250.json
"""
import argparse, json, os, random, sys, time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "models"))
import gpt  # noqa: E402


def load_snapshot(path, device):
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = gpt.GPT(gpt.GPTConfig(**st["config"]))
    m.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return m.to(device), st


def pad(seqs, pad_id, ignore=-100):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), L), ignore, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        y[i, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


class Quiz:
    """Pre-tokenised quiz with control-name calibration (PREREGISTRATION section 4).

    s(choice) = summed log p(" " + choice | prefix)
                - mean over control names of summed log p(" " + choice | prefix with the town swapped for the control).
    A wording is correct if the answer has the top s; an item passes if a majority (>= 2 of 3) of wordings are correct.
    Exact speed-up: one forward pass per prefix variant scores every single-token choice at once; choices of
    several tokens get their own full pass.
    """

    def __init__(self, items, tok, eot, controls=()):
        self.items = items
        self.answer = [it["choices"].index(it["answer"]) for it in items]
        self.n_var = 1 + len(controls)
        self.choice_ids = [[tok.encode(ch).ids for ch in it["choices"]] for it in items]  # leading space via pre-tokenizer
        self.prefix_rows = []  # (i, p, v, ids)
        self.multi_rows = []   # (i, p, v, c, ids, n_prefix)
        for i, it in enumerate(items):
            for p, pre in enumerate(it["quiz_prefixes"]):
                for v, name in enumerate([None] + list(controls)):
                    text = pre if name is None else pre.replace(it["town"], name)
                    pre_ids = [eot] + tok.encode(text).ids
                    self.prefix_rows.append((i, p, v, pre_ids))
                    for c, ch in enumerate(self.choice_ids[i]):
                        if len(ch) > 1:
                            self.multi_rows.append((i, p, v, c, pre_ids + ch, len(pre_ids)))

    @torch.no_grad()
    def scores(self, model, device, active, batch=512, pad_id=0):
        """Return {(i, p, v, c): summed log-prob of choice c} for items in `active`."""
        out = {}
        was_training = model.training
        model.eval()
        rows = [r for r in self.prefix_rows if r[0] in active]
        for b in range(0, len(rows), batch):
            chunk = rows[b:b + batch]
            x, _ = pad([r[3] for r in chunk], pad_id)
            logits = model(x.to(device))
            for j, (i, p, v, ids) in enumerate(chunk):
                lp = torch.log_softmax(logits[j, len(ids) - 1].float(), dim=-1)
                for c, ch in enumerate(self.choice_ids[i]):
                    if len(ch) == 1:
                        out[(i, p, v, c)] = lp[ch[0]].item()
        rows = [r for r in self.multi_rows if r[0] in active]
        for b in range(0, len(rows), batch):
            chunk = rows[b:b + batch]
            x, _ = pad([r[4] for r in chunk], pad_id)
            logits = model(x.to(device))
            for j, (i, p, v, c, ids, npre) in enumerate(chunk):
                lp = torch.log_softmax(logits[j, npre - 1:len(ids) - 1].float(), dim=-1)
                tgt = torch.tensor(ids[npre:], device=lp.device)
                out[(i, p, v, c)] = lp.gather(1, tgt[:, None]).sum().item()
        if was_training:
            model.train()
        return out

    def run(self, model, device, active, batch=512, pad_id=0):
        """Return {item_index: fraction of quiz wordings answered correctly} for the items in `active`."""
        sc = self.scores(model, device, active, batch, pad_id)
        res = {}
        for i in active:
            it = self.items[i]
            right = 0
            for p in range(len(it["quiz_prefixes"])):
                def s(c):
                    base = sc[(i, p, 0, c)]
                    if self.n_var == 1:
                        return base
                    return base - sum(sc[(i, p, v, c)] for v in range(1, self.n_var)) / (self.n_var - 1)
                best = max(range(len(it["choices"])), key=s)
                right += best == self.answer[i]
            res[i] = right / len(it["quiz_prefixes"])
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replay", help="curriculum file for the fixed replay buffer")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "tokenizer.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--replay_frac", type=float, default=0.5)
    ap.add_argument("--replay_size", type=int, default=4096)
    ap.add_argument("--replay_seed", type=int, default=1)
    ap.add_argument("--world", default=os.path.join(ROOT, "facts", "world.json"), help="for config.control_names")
    ap.add_argument("--no_controls", action="store_true")
    ap.add_argument("--quiz_every", type=int, default=20)
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    pad_id = tok.token_to_id("<|pad|>")
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    model, st = load_snapshot(a.snapshot, a.device)
    params = gpt.n_params(model)
    controls = [] if a.no_controls else json.load(open(a.world))["config"]["control_names"]
    quiz = Quiz(items, tok, eot, controls)

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    new = [[eot] + tok.encode(t).ids + [eot] for it in items for t in it["train_texts"]] if a.cap else []
    replay = []
    if a.cap and a.replay_frac > 0:
        # Fixed replay buffer: --replay_size curriculum lines drawn once with --replay_seed (same for every snapshot/model).
        lines = [l.rstrip("\n") for l in open(a.replay, encoding="utf-8") if l.strip()]
        picked = random.Random(a.replay_seed).sample(lines, min(a.replay_size, len(lines)))
        replay = [[eot] + tok.encode(l).ids[:126] + [eot] for l in picked]
    n_replay = round(a.batch * a.replay_frac) if replay else 0
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    t0 = time.time()
    active = set(range(len(items)))
    first = quiz.run(model, a.device, active, pad_id=pad_id)
    history = {i: [round(first[i], 3)] for i in active}  # quiz at step 0 counts toward "two in a row"
    passed_prev = {i: first[i] > 0.5 for i in active}
    learned = {}
    tokens = 0
    for step in range(1, a.cap + 1):
        batch = rng.sample(new, a.batch - n_replay) + (rng.sample(replay, n_replay) if n_replay else [])
        x, y = pad(batch, pad_id)
        tokens += int((y != -100).sum()) + len(batch)
        x, y = x.to(a.device), y.to(a.device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.quiz_every == 0 and active:
            res = quiz.run(model, a.device, active, pad_id=pad_id)
            for i, acc in res.items():
                ok = acc > 0.5
                history[i].append(round(acc, 3))
                if ok and passed_prev[i]:
                    learned[i] = {"step": step, "tokens": tokens, "flops": gpt.train_flops(params, tokens)}
                    active.discard(i)
                passed_prev[i] = ok
            print(f"step {step}: learned {len(learned)}/{len(items)}, loss {loss.item():.3f}, {time.time() - t0:.0f}s", flush=True)

    out = {
        "snapshot": a.snapshot, "snapshot_fraction": st.get("fraction"), "snapshot_words": st.get("words"),
        "params": params, "settings": {k: v for k, v in vars(a).items() if k not in ("out",)},
        "seconds": round(time.time() - t0, 1), "probe_tokens": tokens,
        "items": [{
            "item_id": it.get("item_id", f'{it["town"]}|{it.get("relation")}'), "town": it["town"],
            "tier": it.get("tier", "background"), "dose": it["dose"], "relation": it.get("relation"),
            "initial_acc": round(first[i], 3),
            "learned_step": learned.get(i, {}).get("step"), "learned_flops": learned.get(i, {}).get("flops"),
            "censored": i not in learned, "quiz_history": history[i],
        } for i, it in enumerate(items)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(json.dumps({"learned": len(learned), "censored": len(items) - len(learned), "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
