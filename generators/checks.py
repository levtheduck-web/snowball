"""Overlap and leak checks. Must pass before any training run.

Usage:
  .venv/bin/python -m generators.checks --world facts/ [--curriculum data/clean/*.txt]
Exit code 0 = all checks pass; 1 = a failure (each one is printed).

Content words = lowercase words minus STOPWORDS, FRAME_WORDS and the town's name.
Two words "collide" if they are equal, one starts with the other (shorter one >= 4 letters),
or they share a first 5 letters. This is stricter than exact word match on purpose
(it catches fish/fishermen, boat/boats).
"""
import argparse, json, re, sys
from pathlib import Path

from generators import world_spec as S
from generators.towns import (background_relations, fitting_relations, unrelated_relations, WORD)


def content_words(text, extra_ignore=()):
    ign = S.STOPWORDS | S.FRAME_WORDS | {w.lower() for w in extra_ignore}
    return {w for w in WORD.findall(text.lower()) if w not in ign}


def collide(a, b):
    if a == b:
        return True
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    if len(s) >= 4 and l.startswith(s):
        return True
    return len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5]


def collisions(words_a, words_b):
    return sorted({(a, b) for a in words_a for b in words_b if collide(a, b)})


def rel_words(rels):
    out = set()
    for _, _, values, phr in rels:
        for t in list(values) + [p.replace("{V}", "") for p in phr]:
            out |= content_words(t)
    return out


# ---------------------------------------------------------------- spec-level checks
def check_spec():
    errs = []
    bg, fit, unr = background_relations(), fitting_relations(), unrelated_relations()
    for facet, rel, values, phr in bg + fit + unr:
        name = f"{facet}.{rel}"
        if len(values) != 5 or len(set(values)) != 5:
            errs.append(f"{name}: needs 5 distinct values")
        need = 4 if (facet, rel, values, phr) in bg else 2
        if len(phr) != need:
            errs.append(f"{name}: needs {need} phrasings")
        if len(set(phr)) != len(phr):
            errs.append(f"{name}: repeated phrasing")
        for p in phr:
            if not p.endswith("{V}") or p.count("{V}") != 1:
                errs.append(f"{name}: phrasing must end with the single {{V}}: {p!r}")
    if len(bg) != 32:
        errs.append(f"need 32 background relations, have {len(bg)}")
    bg_words = rel_words(bg)
    for label, rels in (("fitting", fit), ("unrelated", unr)):
        c = collisions(rel_words(rels), bg_words)
        if c:
            errs.append(f"{label} vs background word collisions: {c}")
    c = collisions(rel_words(fit), rel_words(unr))
    if c:
        errs.append(f"fitting vs unrelated word collisions: {c}")
    filler = set()
    for t in S.FILLER_WHO + S.FILLER_DID + S.FILLER_WHEN:
        filler |= content_words(t)
    c = collisions(filler, rel_words(bg + fit + unr))
    if c:
        errs.append(f"filler vs fact word collisions: {c}")
    # No phrasing, frame or filler may contain any answer word (it would plant a wrong answer).
    all_values = {v for _, _, values, _ in bg + fit + unr for v in values}
    texts = [p for *_, phr in bg + fit + unr for p in phr] + S.TRAIN_FRAMES + S.PROBE_FRAMES + S.QUIZ_FRAMES \
        + S.FILLER_WHO + S.FILLER_DID + S.FILLER_WHEN
    for t in texts:
        hit = set(WORD.findall(t.lower())) & all_values
        if hit:
            errs.append(f"answer word(s) {sorted(hit)} inside wording {t!r}")
    # A background value must not be another relation's value (a planted sentence would then
    # contain an answer to a different question).
    seen = {}
    for facet, rel, values, _ in bg + fit + unr:
        for v in values:
            if v in seen and seen[v] != (facet, rel):
                errs.append(f"value {v!r} used by {seen[v]} and {(facet, rel)}")
            seen[v] = (facet, rel)
    return errs


# ---------------------------------------------------------------- world-level checks
def load_world(d):
    d = Path(d)
    world = json.loads((d / "world.json").read_text())
    rd = lambda f: [json.loads(l) for l in open(d / f)]
    return world, rd("planted.jsonl"), rd("probe_items.jsonl"), rd("background_quiz.jsonl")


def check_world(d):
    errs = []
    world, planted, items, bgquiz = load_world(d)
    towns = {t["name"]: t for t in world["towns"]}
    by_town = {}
    for r in planted:
        by_town.setdefault(r["town"], []).append(r)
    n_per = {len(v) for v in by_town.values()}
    if len(n_per) != 1:
        errs.append(f"towns have different mention counts: {sorted(n_per)}")
    if set(by_town) != set(towns):
        errs.append("planted towns != world towns")
    for name, rows in by_town.items():
        n_fact = sum(r["kind"] == "fact" for r in rows)
        if n_fact != towns[name]["dose"] * world["config"]["mentions_per_fact"]:
            errs.append(f"{name}: fact sentences {n_fact} do not match dose {towns[name]['dose']}")
        idx = sorted(r["mention_index"] for r in rows)
        if idx != list(range(len(rows))):
            errs.append(f"{name}: mention indexes not 0..n-1")

    planted_text = {n: " ".join(r["text"] for r in rows) for n, rows in by_town.items()}
    all_planted = "\n".join(r["text"] for r in planted)
    for cn in world["config"].get("control_names", []):
        if re.search(rf"\b{cn}\b", all_planted):
            errs.append(f"control name {cn} appears in planted text")
    if len(world["config"].get("control_names", [])) != 5:
        errs.append("need 5 control names")
    for it in items:
        name = it["town"]
        # Overlap: fitting and unrelated items share no content word with the town's planted text.
        if it["tier"] in ("fitting", "unrelated"):
            iw = content_words(" ".join(it["train_texts"] + it["quiz_prefixes"] + [it["answer"]]), [name])
            # Probe frames are shared by all tiers; their words are not part of the fact.
            for fr in S.PROBE_FRAMES + S.QUIZ_FRAMES:
                iw -= content_words(fr.replace("{T}", "").replace("{P}", ""))
            pw = content_words(planted_text[name], [name])
            c = collisions(iw, pw)
            if c:
                errs.append(f"overlap {it['item_id']}: {c}")
        # Leak: no probe training text or quiz wording appears in the planted text.
        for txt in it["train_texts"] + it["quiz_prefixes"]:
            if txt in all_planted:
                errs.append(f"leak: probe text in planted data: {txt!r}")
        if it["tier"] in ("fitting", "unrelated") and re.search(rf"\b{re.escape(it['answer'])}\b", planted_text[name], re.I):
            errs.append(f"leak: answer {it['answer']!r} of {it['item_id']} appears in {name}'s planted text")
    for q in bgquiz:
        for p in q["quiz_prefixes"]:
            if p in all_planted:
                errs.append(f"leak: quiz wording in planted data: {p!r}")
        if not q["revealed"] and re.search(rf"\b{re.escape(q['answer'])}\b", planted_text[q["town"]], re.I):
            errs.append(f"leak: unrevealed {q['relation']} answer appears for {q['town']}")
    return errs


def check_curriculum(d, files):
    """Town names must not occur in the curriculum; reports missing files instead of skipping them."""
    errs = []
    world = json.loads((Path(d) / "world.json").read_text())
    names = {t["name"].lower() for t in world["towns"]}
    names |= {n.lower() for n in world["config"].get("control_names", [])}
    for f in files:
        p = Path(f)
        if not p.exists():
            errs.append(f"curriculum file missing: {f}")
            continue
        found = set()
        with open(p, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                ws = set(WORD.findall(line.lower()))
                found |= ws & names
        if found:
            errs.append(f"town names found in {f}: {sorted(found)[:20]}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="facts")
    ap.add_argument("--curriculum", nargs="*", default=[])
    a = ap.parse_args()
    errs = check_spec() + check_world(a.world) + check_curriculum(a.world, a.curriculum)
    for e in errs:
        print("FAIL", e)
    print("ALL CHECKS PASS" if not errs else f"{len(errs)} FAILURES")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
