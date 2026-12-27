"""Tests for probes/probe.py quiz scoring (owner: da0ac3)."""
import importlib.util, os, sys
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("probe", os.path.join(ROOT, "probes", "probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
sys.path.insert(0, os.path.join(ROOT, "training"))
import tokenizer as tk  # noqa: E402

ITEM = {"town": "Zub", "quiz_prefixes": ["in Zub people like", "the folk of Zub like", "Zub is fond of"],
        "choices": ["apples", "boats", "cats"], "answer": "boats"}


def _tok(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("\n".join(["in Zub people like apples boats cats", "the folk of Zub like it", "Zub is fond of"] * 50))
    return tk.train([str(p)], 300)


class Favour(torch.nn.Module):
    """Stub model: gives a high logit to the given token ids at every position."""

    def __init__(self, vocab, good):
        super().__init__()
        self.vocab, self.good = vocab, good

    def forward(self, x):
        out = torch.zeros(x.shape[0], x.shape[1], self.vocab)
        out[:, :, self.good] = 10.0
        return out


def test_rows_are_prefix_then_choice(tmp_path):
    tok = _tok(tmp_path)
    q = probe.Quiz([ITEM], tok, eot=0)
    assert len(q.prefix_rows) == 3
    assert tok.decode(q.prefix_rows[0][3][1:]).strip() == "in Zub people like"
    assert q.choice_ids[0][1] == tok.encode("boats").ids
    for (i, p, v, c, ids, npre) in q.multi_rows:   # multi-token choices get prefix + choice tokens
        assert ids[npre:] == q.choice_ids[0][c] and len(q.choice_ids[0][c]) > 1


def test_quiz_scores_answer_and_wrong_choice(tmp_path):
    tok = _tok(tmp_path)
    q = probe.Quiz([ITEM], tok, eot=0)
    V = tok.get_vocab_size()
    right = Favour(V, tok.encode("boats").ids)
    wrong = Favour(V, tok.encode("cats").ids)
    assert q.run(right, "cpu", {0})[0] == 1.0
    assert q.run(wrong, "cpu", {0})[0] == 0.0


def test_pad_masks_targets():
    x, y = probe.pad([[5, 6, 7], [8]], pad_id=1)
    assert x.tolist() == [[5, 6, 7], [8, 1, 1]]
    assert y.tolist() == [[6, 7, -100], [-100, -100, -100]]


def test_control_names_cancel_a_choice_the_model_likes_everywhere(tmp_path):
    tok = _tok(tmp_path)
    q = probe.Quiz([ITEM], tok, eot=0, controls=["Kip", "Lom"])
    assert q.n_var == 3
    assert any("Kip" in tok.decode(r[3]) for r in q.prefix_rows)
    # raw scores: "cats" (c=2) is liked everywhere; "boats" (c=1) gets a smaller boost only for the real town.
    sc = {}
    for p in range(3):
        for v in range(3):
            sc[(0, p, v, 0)] = -5.0
            sc[(0, p, v, 1)] = -3.0 if v == 0 else -6.0
            sc[(0, p, v, 2)] = -1.0
    q.scores = lambda *a, **k: sc
    assert q.run(None, "cpu", {0})[0] == 1.0   # calibrated: boats wins (+3 vs 0 vs 0)
    q.n_var = 1
    assert q.run(None, "cpu", {0})[0] == 0.0   # uncalibrated: cats wins


# ---- the vectorised quiz must give the same scores and the same verdicts as the original row-by-row version ----
@torch.no_grad()
def slow_scores(self, model, device, active, batch=512, pad_id=0):
    """Return {(i, p, v, c): summed log-prob of choice c} for items in `active`."""
    out = {}
    was_training = model.training
    model.eval()
    rows = [r for r in self.prefix_rows if r[0] in active]
    for b in range(0, len(rows), batch):
        chunk = rows[b:b + batch]
        x, _ = probe.pad([r[3] for r in chunk], pad_id)
        logits = model(x.to(device))
        for j, (i, p, v, ids) in enumerate(chunk):
            lp = torch.log_softmax(logits[j, len(ids) - 1].float(), dim=-1)
            for c, ch in enumerate(self.choice_ids[i]):
                if len(ch) == 1:
                    out[(i, p, v, c)] = lp[ch[0]].item()
    rows = [r for r in self.multi_rows if r[0] in active]
    for b in range(0, len(rows), batch):
        chunk = rows[b:b + batch]
        x, _ = probe.pad([r[4] for r in chunk], pad_id)
        logits = model(x.to(device))
        for j, (i, p, v, c, ids, npre) in enumerate(chunk):
            lp = torch.log_softmax(logits[j, npre - 1:len(ids) - 1].float(), dim=-1)
            tgt = torch.tensor(ids[npre:], device=lp.device)
            out[(i, p, v, c)] = lp.gather(1, tgt[:, None]).sum().item()
    if was_training:
        model.train()
    return out


class RandomLM(torch.nn.Module):
    """Stub model with fixed random logits that depend on the current and previous token."""

    def __init__(self, vocab):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.a = torch.randn(vocab, vocab, generator=g) * 3
        self.b = torch.randn(vocab, vocab, generator=g)

    def forward(self, x):
        prev = torch.cat([x[:, :1], x[:, :-1]], 1)
        return self.a[x] + self.b[prev]


def test_fast_quiz_matches_row_by_row(tmp_path):
    import random as _r
    tok = _tok(tmp_path)
    eot = tok.token_to_id("<|endoftext|>")
    rng = _r.Random(3)
    words = ["apples", "boats", "cats", "people", "folk", "fond", "like", "apples boats", "cats like", "Zub folk"]
    items = []
    for k in range(40):
        ch = rng.sample(words, 5)
        items.append({"town": "Zub", "choices": ch, "answer": ch[0], "quiz_prefixes": ITEM["quiz_prefixes"][: 1 + k % 3]})
    quiz = probe.Quiz(items, tok, eot, ["Qor", "Lim"])
    assert quiz.multi_rows, "test must cover choices of several tokens"
    model = RandomLM(tok.get_vocab_size())
    active = set(range(40)) - {5, 17}
    fast = quiz.scores(model, "cpu", active, batch=7)
    slow = slow_scores(quiz, model, "cpu", active, batch=7)
    assert fast.keys() == slow.keys() and len(fast) > 100
    assert max(abs(fast[k] - slow[k]) for k in fast) < 1e-4
