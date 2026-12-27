"""Tests for training/tokenizer.py (owner: da0ac3)."""
import importlib.util, os

spec = importlib.util.spec_from_file_location(
    "tokenizer", os.path.join(os.path.dirname(__file__), "..", "training", "tokenizer.py"))
tk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tk)


def test_roundtrip_and_determinism(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("\n".join(["the cat sat on the mat", "a dog ran to the big red barn"] * 200))
    a = tk.train([str(p)], 300)
    b = tk.train([str(p)], 300)
    s = "the dog sat on the barn, Zorvelle!"
    assert a.decode(a.encode(s).ids) == " " + s or a.decode(a.encode(s).ids) == s
    assert a.encode(s).ids == b.encode(s).ids
