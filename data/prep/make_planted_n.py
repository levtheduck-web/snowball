"""Amendment A5: N times the mentions per planted line (N=8: 8 -> 64 mentions per fact, each wording 8 times). Owner: f25963.

Same rule as make_planted16.py (which is N=2): copy j of a line (j = 0..N-1) goes j/N of the way (in curriculum fraction)
from the line to the same town's next mention; a town's last mention is copied in place. Same rule for every town.
  .venv/bin/python -I data/prep/make_planted_n.py 8      # facts/planted.jsonl -> facts/planted64.jsonl
"""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def spread(rows, n):
    by = {}
    for r in rows:
        by.setdefault(r["town"], []).append(r)
    out = []
    for town, rs in by.items():
        rs = sorted(rs, key=lambda r: r["mention_index"])
        for k, r in enumerate(rs):
            nxt = rs[k + 1]["fraction"] if k + 1 < len(rs) else r["fraction"]
            for j in range(n):
                out.append(dict(r, mention_index=n * r["mention_index"] + j, fraction=(r["fraction"] * (n - j) + nxt * j) / n))
    return sorted(out, key=lambda r: (r["fraction"], r["mention_index"], r["town"]))


if __name__ == "__main__":
    n = int(sys.argv[1])
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "facts", "planted.jsonl"), encoding="utf-8")]
    out = spread(rows, n)
    with open(os.path.join(ROOT, "facts", f"planted{8 * n}.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(len(rows), "->", len(out))
