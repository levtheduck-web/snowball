"""Tests for the town-world generator and the overlap/leak checks (owner: f86cbd)."""
import json
from collections import Counter

import pytest

from generators import towns as T
from generators import checks as C
from generators import world_spec as S


@pytest.fixture(scope="module")
def world():
    return T.build_world(seed=7, n_towns=66, vocab={"banana", "sunday"})


@pytest.fixture(scope="module")
def world_dir(world, tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    T.write_world(world, d)
    return d


def test_spec_passes():
    assert C.check_spec() == []


def test_collide_rule():
    assert C.collide("fish", "fishermen")
    assert C.collide("boat", "boats")
    assert C.collide("celebration", "celebrate")  # shared first 5 letters
    assert C.collide("hear", "heart")  # beginnings match: flagged (strict on purpose)
    assert not C.collide("read", "bread")  # only beginnings count
    assert not C.collide("sea", "seat")  # 3-letter words only match exactly


def test_deterministic():
    a = T.build_world(seed=3, n_towns=20)
    b = T.build_world(seed=3, n_towns=20)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = T.build_world(seed=4, n_towns=20)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_doses_balanced(world):
    counts = Counter(t["dose"] for t in world["towns"])
    assert set(counts) == set(range(33))
    assert max(counts.values()) - min(counts.values()) <= 1


def test_names(world):
    names = [t["name"].lower() for t in world["towns"]]
    assert len(set(names)) == len(names)
    assert len({n[:3] for n in names}) == len(names)
    assert "banana" not in names
    spec = T.spec_words()
    assert not set(names) & spec


def test_equal_exposure(world):
    m = world["config"]["mentions_per_fact"]
    per = Counter(r["town"] for r in world["planted"])
    assert set(per.values()) == {32 * m}
    facts = Counter(r["town"] for r in world["planted"] if r["kind"] == "fact")
    for t in world["towns"]:
        assert facts.get(t["name"], 0) == t["dose"] * m


def test_same_schedule(world):
    """Mention k of every town lies in the same slice of the curriculum."""
    n = world["config"]["mentions_per_town"]
    span = world["config"]["plant_span"]
    for r in world["planted"]:
        k = r["mention_index"]
        assert span * k / n <= r["fraction"] <= span * (k + 1) / n


def test_plant_span():
    w = T.build_world(seed=5, n_towns=10, plant_span=0.25)
    assert max(r["fraction"] for r in w["planted"]) <= 0.25


def test_revealed_facts_are_planted(world):
    by = {}
    for r in world["planted"]:
        if r["kind"] == "fact":
            by.setdefault(r["town"], set()).add(r["relation"])
    for t in world["towns"]:
        assert by.get(t["name"], set()) == set(t["revealed"])


def test_fact_wordings_distinct(world):
    seen = Counter((r["town"], r["text"]) for r in world["planted"] if r["kind"] == "fact")
    assert max(seen.values()) == 1


def test_probe_tiers(world):
    by = {}
    for it in world["items"]:
        by.setdefault((it["town"], it["tier"]), []).append(it)
    for t in world["towns"]:
        assert len(by.get((t["name"], "fitting"), [])) == 8
        assert len(by.get((t["name"], "unrelated"), [])) == 8
        assert len(by.get((t["name"], "reworded"), [])) == min(4, t["dose"])
        for it in by.get((t["name"], "reworded"), []):
            assert it["relation"] in t["revealed"]
        for it in by.get((t["name"], "fitting"), []):
            exp = sum(1 for r in t["revealed"] if r.split(".")[0] == it["facet"])
            assert it["support"] == exp
            assert it["answer"] == S.FACETS[it["facet"]]["fitting"][1][S.FACETS[it["facet"]]["values"].index(t["facets"][it["facet"]])]


def test_quiz_prefix_completes_to_sentence(world):
    for it in world["items"][:200]:
        assert len(it["choices"]) == 5 and it["answer"] in it["choices"]
        for p in it["quiz_prefixes"]:
            assert it["town"] in p and not p.endswith(" ")


def test_checks_pass_on_clean_world(world_dir):
    assert C.check_world(world_dir) == []


def test_checker_catches_answer_leak(world, tmp_path):
    """Plant a fitting answer in a town's text: the leak check must fail."""
    w = json.loads(json.dumps(world))
    it = next(i for i in w["items"] if i["tier"] == "fitting")
    row = next(r for r in w["planted"] if r["town"] == it["town"])
    row["text"] += f" They like {it['answer']}."
    T.write_world(w, tmp_path)
    errs = C.check_world(tmp_path)
    assert any("leak" in e for e in errs) and any("overlap" in e for e in errs)


def test_checker_catches_quiz_wording_leak(world, tmp_path):
    w = json.loads(json.dumps(world))
    q = w["bgquiz"][0]
    w["planted"][0]["text"] += " " + q["quiz_prefixes"][0]
    T.write_world(w, tmp_path)
    assert any("quiz wording" in e for e in C.check_world(tmp_path))


def test_checker_catches_names_in_curriculum(world_dir, tmp_path):
    name = json.loads((world_dir / "world.json").read_text())["towns"][0]["name"]
    f = tmp_path / "cur.txt"
    f.write_text(f"we went to {name.lower()} today\n")
    assert C.check_curriculum(world_dir, [str(f)])
    assert C.check_curriculum(world_dir, [str(tmp_path / "missing.txt")])  # missing file is an error
