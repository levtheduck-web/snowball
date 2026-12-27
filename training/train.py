"""Train the plain GPT on a curriculum file, in order, one pass (owner: da0ac3).

- Text is read in curriculum order (no shuffling: the order IS the "growing up"). Each line is one unit,
  followed by <|endoftext|>. The token stream is cut into consecutive windows of ctx+1 tokens; batch i holds
  windows i*B .. i*B+B-1, so the model sees the curriculum front to back.
- Optimizer step = --accum micro-batches of --batch windows (default 65,536 tokens).
- AdamW, linear warmup then cosine decay to 10% of peak, gradient clipping 1.0, bf16 autocast on GPU.
- --device xla runs the same steps on a TPU (torch_xla; bf16 autocast there is native, on a T4 it is emulated).
  Files it writes are the same as on GPU (tensors are moved to the CPU before saving).
- Snapshots (weights only, bf16) at the fractions in --snapshots; a full resumable state in last.pt
  every --resume_every steps, so a killed session (e.g. Kaggle) restarts where it stopped.
- cdi.jsonl (with --cdi): mean surprisal of each toddler-list word at --cdi_points log-spaced steps, for κ.
- log.jsonl gets one line per --log_every steps: step, tokens, words_seen, loss, lr, seconds.
Usage: .venv/bin/python -I training/train.py --data data/clean/pilot.txt --out runs/pilot_s0 --seed 0
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "models"))
import gpt  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import cdi  # noqa: E402


def tokenize_file(data, tok_path, cache):
    """Encode the curriculum once into a uint16 token file plus a words-per-token map for logging."""
    if os.path.exists(cache) and os.path.exists(cache + ".json"):
        return np.memmap(cache, dtype=np.uint16, mode="r"), json.load(open(cache + ".json"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    eot = tok.token_to_id("<|endoftext|>")
    ids, words, marks = [], 0, []  # marks: (token_index, words_so_far) every ~1M tokens
    buf = []
    with open(data, encoding="utf-8") as f:
        for line in f:
            buf.append(line.rstrip("\n"))
            if len(buf) == 10000:
                for e, l in zip(tok.encode_batch(buf), buf):
                    ids.extend(e.ids); ids.append(eot); words += len(l.split())
                marks.append((len(ids), words)); buf = []
    for e, l in zip(tok.encode_batch(buf), buf):
        ids.extend(e.ids); ids.append(eot); words += len(l.split())
    marks.append((len(ids), words))
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(cache)
    meta = {"tokens": len(arr), "words": words, "marks": marks, "source": data}
    json.dump(meta, open(cache + ".json", "w"))
    return np.memmap(cache, dtype=np.uint16, mode="r"), meta


def words_at(meta, tokens):
    xs = [0] + [m[0] for m in meta["marks"]]
    ys = [0] + [m[1] for m in meta["marks"]]
    return int(np.interp(tokens, xs, ys))


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "tokenizer.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.01)
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation; default batch = 32 x 256 x 8 = 65,536 tokens")
    ap.add_argument("--snapshots", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--resume_every", type=int, default=500)
    ap.add_argument("--cdi", default="", help="CDI contexts jsonl (analysis/cdi.py extract); logs surprisal to cdi.jsonl")
    ap.add_argument("--cdi_points", type=int, default=40, help="number of log-spaced steps at which CDI surprisal is logged")
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data, meta = tokenize_file(a.data, a.tokenizer, a.data + ".tok.bin")
    from tokenizers import Tokenizer
    vocab = Tokenizer.from_file(a.tokenizer).get_vocab_size()
    cfg = gpt.GPTConfig(vocab=vocab, ctx=a.ctx, n_layer=a.n_layer, d=a.d, n_head=a.n_head)
    win = a.ctx + 1
    n_windows = (len(data) - 1) // a.ctx
    total = n_windows // (a.batch * a.accum)
    warmup = max(1, int(a.warmup_frac * total))
    snaps = sorted(float(x) for x in a.snapshots.split(","))
    snap_steps = {max(1, round(f * total)): f for f in snaps}

    xla = a.device == "xla"
    if xla:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
    else:
        dev = a.device
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = gpt.GPT(cfg).to(dev)
    params = gpt.n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    step, elapsed = 0, 0.0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu" if xla else a.device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]; elapsed = st["elapsed"]
        torch.set_rng_state(st["rng"].cpu())
        print(f"resumed at step {step}/{total}")
    config = {**vars(a), "model": cfg.to_dict(), "params": params, "total_steps": total, "warmup": warmup,
              "tokens": meta["tokens"], "words": meta["words"], "snap_steps": snap_steps}
    json.dump(config, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    cdi_rows = [json.loads(l) for l in open(a.cdi)] if a.cdi else []
    cdi_steps = set()
    if cdi_rows:
        cdi_steps = {int(round(math.exp(math.log(total) * i / (a.cdi_points - 1)))) for i in range(a.cdi_points)}
        cdi_log = open(os.path.join(a.out, "cdi.jsonl"), "a")
    use_amp = a.device in ("cuda", "mps", "xla")
    save = (lambda obj, path: xm.save(obj, path)) if xla else torch.save  # xm.save moves tensors to the CPU
    t0 = time.time()
    model.train()
    while step < total and (not a.max_steps or step < a.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, a.lr, warmup)
        opt.zero_grad(set_to_none=True)
        for m in range(a.accum):
            start = (step * a.accum + m) * a.batch * a.ctx
            x = np.stack([data[start + i * a.ctx: start + i * a.ctx + win] for i in range(a.batch)]).astype(np.int64)
            x = torch.from_numpy(x).to(dev)
            with torch.autocast(a.device if a.device != "cpu" else "cpu", dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x[:, :-1], x[:, 1:])
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if xla:
            xm.mark_step()  # run the traced step on the TPU
        step += 1
        if not math.isfinite(loss.item()):
            raise SystemExit(f"loss is not finite at step {step}")
        tokens = step * a.accum * a.batch * a.ctx
        if step % a.log_every == 0 or step == total:
            rec = {"step": step, "tokens": tokens, "words": words_at(meta, tokens), "loss": round(loss.item(), 4),
                   "lr": opt.param_groups[0]["lr"], "seconds": round(elapsed + time.time() - t0, 1),
                   "flops": gpt.train_flops(params, tokens)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if step in cdi_steps:
            cdi_log.write(json.dumps({"step": step, "tokens": tokens, "words": words_at(meta, tokens),
                                      "surprisal": cdi.score(model, cdi_rows, dev)}) + "\n"); cdi_log.flush()
        if step in snap_steps:
            f = snap_steps[step]
            save({"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, "config": cfg.to_dict(),
                        "step": step, "tokens": tokens, "words": words_at(meta, tokens), "fraction": f},
                       os.path.join(a.out, f"snap_{f:.3f}.pt.tmp"))
            os.replace(os.path.join(a.out, f"snap_{f:.3f}.pt.tmp"), os.path.join(a.out, f"snap_{f:.3f}.pt"))  # never half-written
        if step % a.resume_every == 0 or step == total:
            save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "elapsed": elapsed + time.time() - t0, "rng": torch.get_rng_state()}, last + ".tmp")
            os.replace(last + ".tmp", last)
    print(json.dumps({"done": step >= total, "step": step, "total": total}))


if __name__ == "__main__":
    main()
