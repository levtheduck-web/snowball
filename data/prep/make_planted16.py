"""Pilot fallback (1), PREREGISTRATION section 6: more mentions per fact, 8 -> 16 (each wording twice). Owner: f25963.

Every planted line is kept and gets one copy. The copy goes halfway (in curriculum fraction) between the line and the
same town's next mention; a town's last mention is copied right after itself. Same rule for every town, so every town
still follows the same schedule, has the same number of mentions (512) and the same template variety.
  .venv/bin/python -I data/prep/make_planted16.py   # facts/planted.jsonl -> facts/planted16.jsonl
"""
import json, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def double(rows):
    by = {}
    for r in rows:
        by.setdefault(r["town"], []).append(r)
    out = []
    for town, rs in by.items():
        rs = sorted(rs, key=lambda r: r["mention_index"])
        for k, r in enumerate(rs):
            nxt = rs[k + 1]["fraction"] if k + 1 < len(rs) else r["fraction"]
            out.append(dict(r, mention_index=2 * r["mention_index"]))
            out.append(dict(r, mention_index=2 * r["mention_index"] + 1, fraction=(r["fraction"] + nxt) / 2))
    return sorted(out, key=lambda r: (r["fraction"], r["mention_index"], r["town"]))


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"), encoding="utf-8")]
    out = double(rows)
    with open(os.path.join(ROOT, "facts", "planted16.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(len(rows), "->", len(out))
