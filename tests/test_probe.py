"""Tests for probes/probe.py quiz scoring (owner: da0ac3)."""
import importlib.util, os, sys
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("probe", os.path.join(ROOT, "probes", "probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
sys.path.insert(0, os.path.join(ROOT, "training"))
import tokenizer as tk  # noqa: E402

ITEM = {"quiz_prefixes": ["in Zub people like", "the folk of Zub like", "Zub is fond of"],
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
    assert len(q.rows) == 3 * 3
    i, p, c, ids, npre = q.rows[1]
    assert ids[npre:] == tok.encode("boats").ids
    assert tok.decode(ids[1:]).strip() == "in Zub people like boats"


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
