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
