"""Tests for models/gpt.py (owner: da0ac3)."""
import importlib.util, os
import torch

spec = importlib.util.spec_from_file_location("gpt", os.path.join(os.path.dirname(__file__), "..", "models", "gpt.py"))
gpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt)


def test_default_is_about_20m_params():
    m = gpt.GPT(gpt.GPTConfig())
    assert 18e6 < gpt.n_params(m) < 22e6


def test_causal_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = gpt.GPT(gpt.GPTConfig(vocab=50, ctx=16, n_layer=2, d=32, n_head=4)).eval()
    a = torch.randint(0, 50, (1, 10))
    b = a.clone(); b[0, 7:] = (b[0, 7:] + 1) % 50
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[0, :7], lb[0, :7], atol=1e-5)
    assert not torch.allclose(la[0, 7:], lb[0, 7:])


def test_loss_drops_when_overfitting_one_batch():
    torch.manual_seed(0)
    m = gpt.GPT(gpt.GPTConfig(vocab=30, ctx=16, n_layer=2, d=32, n_head=4))
    x = torch.randint(0, 30, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        _, loss = m(x[:, :-1], x[:, 1:])
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.3 * first


def test_flops():
    assert gpt.train_flops(20_000_000, 1_000) == 120_000_000_000
