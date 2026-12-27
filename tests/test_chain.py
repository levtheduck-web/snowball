"""chain/chain_study.py: lessons as pre-registered; learned curve, picking and verdict rules."""
import json, os, sys
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "chain"))
import chain_study as C


def test_lessons():
    f = lambda n: [json.loads(l) for l in open(os.path.join(ROOT, "facts", n))]
    w = json.load(open(os.path.join(ROOT, "facts", "world.json")))
    les = C.build_lessons(w, f("planted.jsonl"), f("probe_items.jsonl"), f("background_quiz.jsonl"))
    towns = {l["town"] for l in les}
    assert len(towns) == 40 and sum(l["kind"] == "fitting" for l in les) == 40 * 8
    doses = {t["name"]: t["dose"] for t in w["towns"]}
    assert sum(l["kind"] == "background" for l in les) == sum(doses[t] for t in towns)
    assert len({l["id"] for l in les}) == len(les) and all(l["answer"] in l["choices"] for l in les)


def test_learned_curve_needs_two_in_a_row():
    h = [{"a": 1, "b": 0}, {"a": 0, "b": 1}, {"a": 1, "b": 1}, {"a": 1, "b": 0}]
    assert C.learned_curve(h) == [0, 0, 0.5, 1.0]      # b learned at quiz 3 and stays learned


def test_chain_pick_takes_the_hub_first():
    F = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0], [0.5, 0.5]])
    assert C.chain_pick(F, 2)[0] in (1, 2, 4) and C.chain_pick(F, 5)[-1] == 3


def test_verdict():
    v = C.verdict({"random_1": .50, "random_2": .51, "random_3": .49, "chain": .60, "background_first": .505})
    assert v["chain_wins"] and not v["background_first_wins"]
