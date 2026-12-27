#!/usr/bin/env python3
"""
slices.py -- where the models still fail: Hard results by number of violations, per-rule detection and
localization on Hard against the same rule in Easy (the compositional gap), and false alarms on clean tables.
Reads only; scoring rules are score.py's (strict parse, exclusions, BS-04 empty list accepted).

  python code/slices.py                  # run 1, main protocols, writes results/analysis/slices_*.csv
  python code/slices.py --protocols zero_shot,few_shot_cc

Outputs
  slices_by_k_run1.csv     Hard by number of injected violations (0 = clean table): n, step-1 accuracy, rules exact,
                           row F1, joint exact, with 95% company-clustered bootstrap CIs for row F1 and joint exact
  slices_rules_run1.csv    per rule: Easy recall (VIOLATED tables flagged) and Easy false-alarm rate (COMPLIANT tables
                           flagged) vs Hard recall (rule named when violated), Hard false-positive rate (rule named when
                           not violated) and Hard row-exact rate (rows exactly right when the rule was named);
                           gap = Easy recall - Hard recall
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402


def hard_pred(it, r):
    """(gold, pred, answer) after the acceptance rules of score.task_answer (BS-04, SI-01)"""
    a = S.task_answer("hard", it, r)
    return S.gold_sets(it), ({} if a is None else a["violated_rules"]), a


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--protocols", default="zero_shot,few_shot,few_shot_cc")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    protos = a.protocols.split(",")
    excl = S.load_exclusions()
    cfg = {m["name"]: m for m in RC.load_models(include_disabled=True)}
    names = [n for n in cfg if S.has_records(n, a.run)
             and not cfg[n].get("ablation_of")]          # effort ablation (Hard only): code/effort.py
    rec = {n: S.load(n, a.run) for n in names}
    rng = np.random.default_rng(a.seed)
    out = RC.OUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- Hard by number of violations
    hard = T.item_list("hard", excl)
    by_k = defaultdict(list)
    for x in hard:
        by_k[len(x[2].get("per_rule") or {})].append(x)
    krows = []
    for k in sorted(by_k):
        items = by_k[k]
        W, n_iss = T.cluster_weights(items, a.boot, rng)
        ones = np.ones((1, len(items)))
        for n in names:
            for p in protos:
                if p not in RC.model_protocols(cfg[n]):
                    continue
                v = T.vectors("hard", items, rec[n], p)
                pt, bs = T.metrics("hard", v, ones), T.metrics("hard", v, W)
                step1 = float((v["tp"] + v["tn"]).mean())
                row = dict(model=n, protocol=p, k=k, n=len(items), issuers=n_iss, step1_acc=step1,
                           rules_exact=float(pt["rules_exact"][0]))
                for m in ("row_f1", "joint_exact"):
                    row[m] = float(pt[m][0])
                    row[f"{m}_lo"], row[f"{m}_hi"] = T.ci(bs[m])
                krows.append(row)

    # ---------------- per rule: Easy vs Hard
    easy = T.item_list("easy", excl)
    rrows = []
    for n in names:
        for p in protos:
            if p not in RC.model_protocols(cfg[n]):
                continue
            e = defaultdict(lambda: [0, 0, 0, 0])      # rule -> [violated n, flagged, compliant n, flagged]
            for s, key, it in easy:
                ans = S.task_answer("easy", it, rec[n][("easy", s, p, key)])
                flag = ans is not None and ans["label"] == "VIOLATED"
                c = e[it["rule"]]
                if it["label"] == "VIOLATED":
                    c[0] += 1
                    c[1] += flag
                else:
                    c[2] += 1
                    c[3] += flag
            h = defaultdict(lambda: [0, 0, 0, 0, 0])   # rule -> [violated n, named, rows exact, not-violated n, named]
            for s, key, it in hard:
                gold, pred, _ = hard_pred(it, rec[n][("hard", s, p, key)])
                for r in RULES_BY_STMT[s]:
                    c = h[r]
                    if r in gold:
                        c[0] += 1
                        c[1] += r in pred
                        c[2] += r in pred and pred[r] == gold[r]
                    else:
                        c[3] += 1
                        c[4] += r in pred
            for r in sorted(h):
                ev, eh = e[r], h[r]
                er = ev[1] / ev[0] if ev[0] else float("nan")
                hr = eh[1] / eh[0] if eh[0] else float("nan")
                rrows.append(dict(model=n, protocol=p, rule=r, easy_n=ev[0] + ev[2], easy_recall=er,
                                  easy_far=ev[3] / ev[2] if ev[2] else float("nan"), hard_n_violated=eh[0],
                                  hard_recall=hr, hard_row_exact=eh[2] / eh[1] if eh[1] else float("nan"),
                                  hard_fp_rate=eh[4] / eh[3] if eh[3] else float("nan"), gap=er - hr))

    for rows, name in ((krows, "slices_by_k"), (rrows, "slices_rules")):
        with open(out / f"{name}_run{a.run}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"run {a.run}; CSVs in {out}")
    print("\n== Hard by number of violations: joint exact [95% CI] | row F1")
    for r in krows:
        print(f"  {r['model']:22} {r['protocol']:12} k={r['k']} n={r['n']:4}  joint {r['joint_exact']:.3f} "
              f"[{r['joint_exact_lo']:.3f}, {r['joint_exact_hi']:.3f}]  rowF1 {r['row_f1']:.3f}  step1 {r['step1_acc']:.3f}")
    print("\n== per rule (few_shot_cc if run, else first protocol): Easy recall / FAR vs Hard recall / row-exact / FP rate")
    want = "few_shot_cc" if "few_shot_cc" in protos else protos[0]
    for r in rrows:
        if r["protocol"] == want:
            print(f"  {r['model']:22} {r['rule']}  easy rec {r['easy_recall']:.2f} far {r['easy_far']:.2f} | hard rec "
                  f"{r['hard_recall']:.2f} rows {r['hard_row_exact']:.2f} fp {r['hard_fp_rate']:.3f}  gap {r['gap']:+.2f}")


if __name__ == "__main__":
    main()
