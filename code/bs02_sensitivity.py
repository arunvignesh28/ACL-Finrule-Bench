#!/usr/bin/env python3
"""
bs02_sensitivity.py -- Hard joint exact (run 1) under the BS-02 evidence convention used throughout (gold rows =
the rows the edit moved) and under a looser one: a BS-02 answer is also accepted if it contains every gold row and its
other rows all lie on the same, unclassified side of the balance sheet (same section, no subsection). Everything else
is scored as in score.py.

  python code/bs02_sensitivity.py      # -> results/analysis/bs02_sensitivity_run1.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import prompts as P  # noqa: E402
import score as S  # noqa: E402

MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
PROTOS = ["zero_shot", "few_shot", "few_shot_cc"]
OUT = ROOT / "results" / "analysis" / "bs02_sensitivity_run1.csv"


def side_ok(s, it, gold, pred):
    """pred = gold plus only rows of a gold row's section that carry no subsection (the unclassified side)"""
    if not gold <= pred:
        return False
    rows = P._task_data("hard", s)[0][it["header"]]     # rows[0] is the header row; rows[i] is R<i>
    try:
        secs = {rows[i][0] for i in gold}
        return all(rows[i][0] in secs and not rows[i][1].strip() for i in pred - gold)
    except (IndexError, TypeError):
        return False


def joint_exact(items, rec, proto, relax):
    ok = n = 0
    for s, k, it in items:
        r = rec.get(("hard", s, proto, k))
        if r is None:
            continue
        n += 1
        a = S.task_answer("hard", it, r)
        if a is None:
            continue
        g, pr = S.gold_sets(it), a["violated_rules"]
        if set(g) != set(pr):
            continue
        ok += all(pr[x] == g[x] or (relax and x == "BS-02" and side_ok(s, it, g[x], pr[x])) for x in g)
    return ok, n


def main():
    ex = S.load_exclusions()
    items = [(s, it["id"], it) for s in P.STMTS for it in P.items("hard", s) if ("hard", s, it["id"]) not in ex]
    out = []
    for m in MODELS:
        rec = S.load(m, 1)
        for p in PROTOS:
            (a, n), (b, n2) = joint_exact(items, rec, p, False), joint_exact(items, rec, p, True)
            assert n == n2
            out.append(dict(model=m, protocol=p, n=n, strict=a / n, relaxed=b / n, extra_tables=b - a))
            print(f"{m:22} {p:12} n={n}  {a / n:.3f} -> {b / n:.3f}  (+{b - a})", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print("max increase %.3f" % max(r["relaxed"] - r["strict"] for r in out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
