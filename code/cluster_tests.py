#!/usr/bin/env python3
"""
cluster_tests.py -- company-clustered paired permutation tests for the 90 protocol comparisons of stats.py.

Why: McNemar (stats.py) tests per-item correctness and treats items as independent. Items built from the same
company's filings are correlated, and the Medium headline metric (macro-F1) is not a per-item quantity. This test
works on the reported metric itself and respects the clustering:

  for each comparison (model, task, protocol a vs b) on the same items, and each of B random draws, every company
  independently swaps (with probability 1/2) the answers of a and b on ALL of its items; the statistic is the
  difference of the task's main metric (Easy bAcc, Medium macro-F1, Hard joint exact). Two-sided p =
  (1 + #{|d_perm| >= |d_obs|}) / (B + 1). Holm correction over the same 90-test family as stats.py.

Reads only (scoring rules are score.py's, through stats.vectors). Writes
results/analysis/cluster_tests_run{k}[ _strictgold].csv

  python code/cluster_tests.py               # run 1, B = 100,000
  python code/cluster_tests.py --strict-gold
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402

MAIN = {"easy": "bacc", "medium": "macro_f1", "hard": "joint_exact"}


def metric_from_sums(task, s, n):
    """same formulas as stats.metrics, from already-summed columns"""
    if task == "easy":
        return T._binary(s["tp"], s["fn"], s["fp"], s["tn"])["bacc"]
    if task == "medium":
        labels = sorted({k.split("|", 1)[1] for k in s if "|" in k})
        return sum(T._f1(s[f"tp|{L}"], s[f"fp|{L}"], s[f"fn|{L}"]) for L in labels) / len(labels)
    return s["correct"] / n


def perm_test(task, va, vb, member, n_clusters, B, rng, chunk=2000):
    keys = list(va)
    N = len(member)
    ones = np.ones(N)
    obs = (metric_from_sums(task, {k: ones @ va[k] for k in keys}, N)
           - metric_from_sums(task, {k: ones @ vb[k] for k in keys}, N))
    A = np.stack([va[k] for k in keys], axis=1)      # (N, K)
    Bm = np.stack([vb[k] for k in keys], axis=1)
    hits, done = 0, 0
    while done < B:
        b = min(chunk, B - done)
        flip = rng.integers(0, 2, size=(b, n_clusters)).astype(float)[:, member]   # (b, N): 1 = swap a and b
        sa = (1 - flip) @ A + flip @ Bm
        sb = flip @ A + (1 - flip) @ Bm
        da = metric_from_sums(task, {k: sa[:, i] for i, k in enumerate(keys)}, N)
        db = metric_from_sums(task, {k: sb[:, i] for i, k in enumerate(keys)}, N)
        hits += int((np.abs(da - db) >= abs(obs) - 1e-12).sum())
        done += b
    return float(obs), (1 + hits) / (B + 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--perms", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--strict-gold", action="store_true")
    a = ap.parse_args()
    S.PARSE = "strict"
    S.ACCEPT_SI01 = not a.strict_gold
    tag = f"run{a.run}" + ("_strictgold" if a.strict_gold else "")
    excl = S.load_exclusions()
    cfg = {m["name"]: m for m in RC.load_models(include_disabled=True)}
    names = [n for n in cfg if S.has_records(n, a.run)
             and not cfg[n].get("ablation_of")]
    rec = {n: S.load(n, a.run) for n in names}
    protos = {n: [p for p in P.PROTOCOLS if p in RC.model_protocols(cfg[n])] for n in names}
    rng = np.random.default_rng(a.seed)
    rows = []
    for task in P.TASKS:
        items = T.item_list(task, excl)
        issuers = sorted({it["issuer"] for _, _, it in items})
        idx = {c: i for i, c in enumerate(issuers)}
        member = np.array([idx[it["issuer"]] for _, _, it in items])
        for n in names:
            vec = {p: T.vectors(task, items, rec[n], p) for p in protos[n]}
            for pa, pb in T.COMPARISONS:
                if pa not in vec or pb not in vec:
                    continue
                va, vb = vec[pa], vec[pb]
                for k in set(va) | set(vb):          # medium: a label column may exist in one protocol only
                    va.setdefault(k, np.zeros(len(items)))
                    vb.setdefault(k, np.zeros(len(items)))
                d, p = perm_test(task, va, vb, member, len(issuers), a.perms, rng)
                rows.append(dict(model=n, task=task, a=pa, b=pb, metric=MAIN[task], n=len(items),
                                 companies=len(issuers), diff=d, p_perm=p))
                print(f"{n:22} {task:6} {pa:24} - {pb:24} {d:+.3f}  p={p:.4g}", flush=True)
    for r, ph in zip(rows, T.holm([r["p_perm"] for r in rows])):
        r["p_perm_holm"] = ph
    out = T.OUTDIR / f"cluster_tests_{tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} tests, {a.perms} company-level permutations each -> {out}")
    print("significant after Holm (p < .05):", sum(r["p_perm_holm"] < 0.05 for r in rows))


if __name__ == "__main__":
    main()
