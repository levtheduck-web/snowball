"""CDI-word surprisal readout, following Frank (2026) / mcfrank/acceleration (owner: da0ac3).

extract: for each CDI word that is ONE token (with a leading space) in our tokenizer, collect up to --max_per_word
         occurrences in the held-out CHILDES validation file, with the left context (last --max_ctx tokens).
         Same rule as their studies/llm/extract_cdi_contexts.py.
score:   mean negative log-likelihood in nats of the word given its left context (their surprisal_callback.py).
Usage:   .venv/bin/python -I analysis/cdi.py extract --out data/clean/cdi_contexts.jsonl
"""
import argparse, json, os, random
from collections import defaultdict

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def extract(tok, words, val_lines, max_per_word=30, max_ctx=64, seed=2026):
    eot = tok.token_to_id("<|endoftext|>")
    ids = {}
    for w in words:
        e = tok.encode(w).ids  # pre-tokenizer adds the leading space
        if len(e) == 1:
            ids[e[0]] = w
    found = defaultdict(list)
    stream = []
    for line in val_lines:
        stream.extend(tok.encode(line).ids + [eot])
    for pos, t in enumerate(stream):
        if t in ids and pos > 0:
            found[ids[t]].append(stream[max(0, pos - max_ctx + 1):pos + 1])
    rng = random.Random(seed)
    rows = []
    for w in sorted(found):
        occ = found[w]
        if len(occ) > max_per_word:
            occ = rng.sample(occ, max_per_word)
        rows.extend({"word": w, "ctx": c} for c in occ)
    return rows, {"cdi_words": len(words), "single_token": len(ids), "with_contexts": len(found)}


@torch.no_grad()
def score(model, rows, device, batch=256):
    """Return {word: mean NLL in nats}."""
    was_training = model.training
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ctx"]))
    for b in range(0, len(order), batch):
        chunk = [rows[i] for i in order[b:b + batch]]
        L = max(len(r["ctx"]) for r in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, r in enumerate(chunk):
            x[i, :len(r["ctx"])] = torch.tensor(r["ctx"])
        x = x.to(device)
        logits = model(x)
        for i, r in enumerate(chunk):
            n = len(r["ctx"])
            lp = torch.log_softmax(logits[i, n - 2].float(), dim=-1)[r["ctx"][-1]].item()
            sums[r["word"]] += -lp
            counts[r["word"]] += 1
    if was_training:
        model.train()
    return {w: sums[w] / counts[w] for w in sums}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract"])
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "tokenizer.json"))
    ap.add_argument("--cdi", default=os.path.join(ROOT, "data", "raw", "childes", "cdi_words.txt"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data", "clean", "childes_val.txt"))
    ap.add_argument("--max_per_word", type=int, default=30)
    ap.add_argument("--max_ctx", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "clean", "cdi_contexts.jsonl"))
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    words = [w.strip() for w in open(a.cdi) if w.strip()]
    rows, info = extract(tok, words, [l.rstrip("\n") for l in open(a.val, encoding="utf-8")], a.max_per_word, a.max_ctx)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({**info, "contexts": len(rows)}))


if __name__ == "__main__":
    main()
