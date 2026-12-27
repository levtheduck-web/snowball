"""Town-world generator for Snowball.

Usage:
  .venv/bin/python -m generators.towns --seed 20261226 --out facts/ \
      --vocab data/clean/childes.txt data/clean/childes_val.txt data/clean/simplewiki.txt data/clean/books.txt

Writes into --out:
  world.json            config + every town (name, dose, facet values, revealed relations)
  assignments.csv       one row per town: name, dose, facet values (the randomization table)
  planted.jsonl         {town, mention_index, fraction, kind, relation, text}: sentences to insert
  probe_items.jsonl     items the probe teaches (tiers: reworded, fitting, unrelated)
  background_quiz.jsonl zero-shot quiz on all 32 background relations of every town (pilot gate)
"""
import argparse, csv, json, random, re
from pathlib import Path

from generators import world_spec as S

WORD = re.compile(r"[a-z]+")


# ---------------------------------------------------------------- relations
def background_relations():
    """List of (facet, relation, values, phrasings) in fixed order, 32 entries."""
    out = []
    for facet, spec in S.FACETS.items():
        for rel, (values, phr) in spec["background"].items():
            out.append((facet, rel, values, phr))
    return out


def fitting_relations():
    return [(facet, spec["fitting"][0], spec["fitting"][1], spec["fitting"][2])
            for facet, spec in S.FACETS.items()]


def unrelated_relations():
    return [(None, rel, values, phr) for rel, (values, phr) in S.UNRELATED.items()]


def fill(frame, town, phrase, value):
    return frame.format(T=town, P=phrase.format(V=value))


def quiz_prefix(frame, town, phrase):
    """Quiz text up to (not including) the answer. The answer is scored as ' ' + value."""
    head = phrase.split("{V}")[0].rstrip()
    return frame.format(T=town, P=head)


# ---------------------------------------------------------------- names
ONSETS = list("bdfgklmnprstvz")
VOWELS = list("aeiou")
CODAS = ["", "", "", "l", "n", "r", "s"]


def make_name(rng):
    n_syl = rng.choice([2, 2, 3])
    s = ""
    for i in range(n_syl):
        s += rng.choice(ONSETS) + rng.choice(VOWELS)
    s += rng.choice(CODAS)
    return s.capitalize()


def load_vocab(paths):
    vocab = set()
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                vocab.update(WORD.findall(line.lower()))
    return vocab


def spec_words():
    """Every lowercase word used anywhere in the spec (values, phrasings, frames, filler)."""
    words = set()
    rels = background_relations() + fitting_relations() + unrelated_relations()
    for _, _, values, phr in rels:
        for t in list(values) + list(phr):
            words.update(WORD.findall(t.lower()))
    for t in S.TRAIN_FRAMES + S.PROBE_FRAMES + S.QUIZ_FRAMES + S.FILLER_WHO + S.FILLER_DID + S.FILLER_WHEN:
        words.update(WORD.findall(t.lower()))
    return words


def make_names(rng, n, vocab):
    banned = vocab | spec_words()
    names, prefixes = [], set()
    tries = 0
    while len(names) < n:
        tries += 1
        if tries > 200000:
            raise RuntimeError("could not make enough names")
        nm = make_name(rng)
        low = nm.lower()
        if not (5 <= len(low) <= 8) or low in banned or low[:3] in prefixes:
            continue
        names.append(nm)
        prefixes.add(low[:3])
    return names


# ---------------------------------------------------------------- world
def balanced_doses(rng, n, max_dose):
    """Each dose 0..max_dose appears as equally often as possible, in random order."""
    k = max_dose + 1
    doses = [i % k for i in range(n)]
    rng.shuffle(doses)
    return doses


def build_world(seed=20261226, n_towns=200, max_dose=32, mentions_per_fact=8,
                n_reworded=4, vocab=(), plant_span=1.0):
    rng = random.Random(seed)
    bg = background_relations()
    assert len(bg) == max_dose == 32
    fit = fitting_relations()
    unrel = unrelated_relations()
    # 5 extra control names, never planted or taught: used to calibrate quiz scores.
    all_names = make_names(rng, n_towns + 5, set(vocab))
    names, control_names = all_names[:n_towns], all_names[n_towns:]
    doses = balanced_doses(rng, n_towns, max_dose)
    n_frames_x_phr = len(S.TRAIN_FRAMES) * 2
    assert 1 <= mentions_per_fact <= n_frames_x_phr, "more mentions than distinct wordings"

    towns = []
    for name, dose in zip(names, doses):
        facet_idx = {f: rng.randrange(5) for f in S.FACETS}
        revealed = sorted(rng.sample(range(len(bg)), dose))
        towns.append({"name": name, "dose": dose, "facets": {f: S.FACETS[f]["values"][i] for f, i in facet_idx.items()},
                      "facet_idx": facet_idx, "revealed": [f"{bg[i][0]}.{bg[i][1]}" for i in revealed],
                      "_revealed_idx": revealed,
                      "unrelated_idx": {r: rng.randrange(5) for _, r, _, _ in unrel}})

    # ---- planted sentences: every town has 32 slots x mentions_per_fact sentences.
    wordings = [(f, p) for p in (0, 1) for f in range(len(S.TRAIN_FRAMES))]  # 8 distinct
    planted = []
    filler_combos = [(a, b, c) for a in S.FILLER_WHO for b in S.FILLER_DID for c in S.FILLER_WHEN]
    n_mentions = len(bg) * mentions_per_fact
    for t in towns:
        sents = []
        rev = set(t["_revealed_idx"])
        for slot, (facet, rel, values, phr) in enumerate(bg):
            chosen = rng.sample(wordings, mentions_per_fact)
            if slot in rev:
                v = values[t["facet_idx"][facet]]
                for fi, pi in chosen:
                    sents.append(("fact", f"{facet}.{rel}", fill(S.TRAIN_FRAMES[fi], t["name"], phr[pi], v)))
            else:
                for fi, _ in chosen:
                    a, b, c = rng.choice(filler_combos)
                    sents.append(("filler", None, S.TRAIN_FRAMES[fi].format(T=t["name"], P=f"{a} {b} {c}")))
        rng.shuffle(sents)
        # Same schedule for every town: mention k sits in the k-th equal slice of the curriculum,
        # at a random point inside that slice (jitter is independent of dose).
        for k, (kind, rel, text) in enumerate(sents):
            frac = plant_span * (k + rng.random()) / n_mentions
            planted.append({"town": t["name"], "mention_index": k, "fraction": round(frac, 6),
                            "kind": kind, "relation": rel, "text": text})
    planted.sort(key=lambda r: r["fraction"])

    # ---- probe items
    items = []

    def add_item(t, tier, facet, rel, values, answer_idx, train_phr, quiz_phr, support):
        items.append({
            "item_id": f"{t['name']}|{tier}|{rel}", "town": t["name"], "tier": tier,
            "facet": facet, "relation": rel, "dose": t["dose"], "support": support,
            "answer": values[answer_idx], "choices": list(values),
            "train_texts": [fill(fr, t["name"], train_phr, values[answer_idx]) for fr in S.PROBE_FRAMES],
            "quiz_prefixes": [quiz_prefix(fr, t["name"], quiz_phr) for fr in S.QUIZ_FRAMES],
        })

    for t in towns:
        rev = t["_revealed_idx"]
        support = {f: sum(1 for i in rev if bg[i][0] == f) for f in S.FACETS}
        for i in sorted(rng.sample(rev, min(n_reworded, len(rev)))):
            facet, rel, values, phr = bg[i]
            add_item(t, "reworded", facet, f"{facet}.{rel}", values, t["facet_idx"][facet], phr[2], phr[3], support[facet])
        for facet, rel, values, phr in fit:
            add_item(t, "fitting", facet, f"{facet}.{rel}", values, t["facet_idx"][facet], phr[0], phr[1], support[facet])
        for _, rel, values, phr in unrel:
            add_item(t, "unrelated", None, f"unrelated.{rel}", values, t["unrelated_idx"][rel], phr[0], phr[1], None)

    # ---- zero-shot background quiz (pilot gate: does score rise with dose?)
    bgquiz = []
    for t in towns:
        rev = set(t["_revealed_idx"])
        for i, (facet, rel, values, phr) in enumerate(bg):
            bgquiz.append({"town": t["name"], "dose": t["dose"], "relation": f"{facet}.{rel}",
                           "revealed": i in rev, "answer": values[t["facet_idx"][facet]], "choices": list(values),
                           "quiz_prefixes": [quiz_prefix(fr, t["name"], phr[3]) for fr in S.QUIZ_FRAMES]})

    for t in towns:
        del t["_revealed_idx"]
    config = {"seed": seed, "n_towns": n_towns, "max_dose": max_dose, "mentions_per_fact": mentions_per_fact,
              "n_reworded": n_reworded, "dose_spread": "balanced uniform 0..32",
              "mentions_per_town": n_mentions, "plant_span": plant_span, "control_names": control_names}
    return {"config": config, "towns": towns, "planted": planted, "items": items, "bgquiz": bgquiz}


def write_world(w, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.json").write_text(json.dumps({"config": w["config"], "towns": w["towns"]}, indent=1))
    with open(out / "assignments.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["town", "dose"] + list(S.FACETS))
        for t in w["towns"]:
            cw.writerow([t["name"], t["dose"]] + [t["facets"][k] for k in S.FACETS])
    for fname, rows in (("planted.jsonl", w["planted"]), ("probe_items.jsonl", w["items"]),
                        ("background_quiz.jsonl", w["bgquiz"])):
        with open(out / fname, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--n-towns", type=int, default=200)
    ap.add_argument("--mentions-per-fact", type=int, default=8)
    ap.add_argument("--plant-span", type=float, default=1.0,
                    help="planted sentences go in the first this-fraction of the curriculum (1.0 = spread over all)")
    ap.add_argument("--out", default="facts")
    ap.add_argument("--vocab", nargs="*", default=[], help="curriculum text files; names must not occur in them")
    a = ap.parse_args()
    vocab = load_vocab(a.vocab)
    w = build_world(a.seed, a.n_towns, 32, a.mentions_per_fact, vocab=vocab, plant_span=a.plant_span)
    w["config"]["vocab_files"] = a.vocab
    w["config"]["vocab_size_checked"] = len(vocab)
    write_world(w, a.out)
    words = sum(len(r["text"].split()) for r in w["planted"])
    print(f"towns={len(w['towns'])} planted_sentences={len(w['planted'])} planted_words={words} "
          f"probe_items={len(w['items'])} vocab_checked={len(vocab)}")


if __name__ == "__main__":
    main()
