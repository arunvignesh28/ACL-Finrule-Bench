#!/usr/bin/env python3
"""
stats.py -- uncertainty and significance of the results. Reads only; scoring rules are score.py's
(strict parse, invalid = wrong, data/eval_exclusions.tsv applied, BS-04 empty list accepted).

  python code/stats.py                       # run 1, writes results/analysis/*.csv and prints a summary
  python code/stats.py --boot 5000 --lenient

What it computes
  * point estimate + 95% percentile CI for every (model, protocol, task, metric), from a company-clustered bootstrap:
    issuers are resampled with replacement and every item of a drawn issuer enters with that multiplicity, so the
    correlation between items built from the same filings is respected
  * paired protocol comparisons within each model (same bootstrap draws for both protocols -> CI of the difference),
    plus an exact McNemar test on per-item correctness (Easy label, Medium answer, Hard joint exact); Holm correction
    over the whole family of McNemar tests
  * repeat-run spread (runs 1-3: mean, SD, range) from results/scores_run{k}.csv (write them with score.py --csv)
  * trivial baselines (constant answers) on the same item set
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402

OUTDIR = RC.OUT / "analysis"
METRICS = {"easy": ["acc", "bacc", "mcc", "far"], "medium": ["acc", "macro_f1", "none_f1"],
           "hard": ["step1_bacc", "rules_exact", "rule_f1", "row_f1", "joint_exact"]}
HEADLINE = {"easy": "bacc", "medium": "macro_f1", "hard": "row_f1"}
CORRECT = {"easy": "Easy label correct", "medium": "Medium answer correct", "hard": "Hard joint exact"}
COMPARISONS = [("few_shot", "zero_shot"), ("few_shot_cc", "few_shot"), ("few_shot_cc", "zero_shot"),
               ("few_shot_cc", "few_shot_length_control"), ("few_shot_cc", "few_shot_cause"),
               ("few_shot_cc", "few_shot_counterfactual"), ("few_shot_cause", "few_shot_length_control"),
               ("few_shot_counterfactual", "few_shot_length_control")]


# ------------------------------------------------------------------ per-item vectors
def item_list(task, excl):
    out = []
    for s in P.STMTS:
        for it in P.items(task, s):
            key = it["qid"] if task == "easy" else it["id"]
            if (task, s, key) not in excl:
                out.append((s, key, it))
    return out


def vectors(task, items, rec, proto):
    """per-item numeric columns from which every metric is a ratio of (weighted) sums"""
    cols = defaultdict(list)
    for s, key, it in items:
        r = rec.get((task, s, proto, key))
        if r is None or r.get("status") not in RC.FINAL:
            raise SystemExit(f"missing record {task}/{s}/{proto}/{key}; run score.py to see what is missing")
        a = S.task_answer(task, it, r)      # acceptance rules applied (BS-04, SI-01)
        if task == "easy":
            g = it["label"] == "VIOLATED"
            p = (not g) if a is None else a["label"] == "VIOLATED"
            for k, v in dict(tp=g and p, fn=g and not p, fp=(not g) and p, tn=(not g) and not p, correct=g == p).items():
                cols[k].append(float(v))
        elif task == "medium":
            cols["gold"].append(it["answer"])
            cols["pred"].append((a or {}).get("violated_rule", "INVALID"))
        else:
            gold = S.gold_sets(it)
            pred = {} if a is None else a["violated_rules"]
            g, p = bool(gold), (not bool(gold)) if a is None else a["violation"] == "YES"
            gp = {(k, x) for k, v in gold.items() for x in v}
            pp = {(k, x) for k, v in pred.items() for x in v}
            ok = a is not None and set(gold) == set(pred)
            joint = ok and all(gold[k] == pred[k] for k in gold)
            for k, v in dict(tp=g and p, fn=g and not p, fp=(not g) and p, tn=(not g) and not p,
                             rtp=len(gold.keys() & pred.keys()), rfp=len(pred.keys() - gold.keys()),
                             rfn=len(gold.keys() - pred.keys()), wtp=len(gp & pp), wfp=len(pp - gp), wfn=len(gp - pp),
                             exact=ok, correct=joint).items():
                cols[k].append(float(v))
    if task == "medium":
        gold, pred = cols.pop("gold"), cols.pop("pred")
        for L in sorted(set(gold)):
            cols[f"tp|{L}"] = [float(g == L and p == L) for g, p in zip(gold, pred)]
            cols[f"fp|{L}"] = [float(g != L and p == L) for g, p in zip(gold, pred)]
            cols[f"fn|{L}"] = [float(g == L and p != L) for g, p in zip(gold, pred)]
        cols["correct"] = [float(g == p) for g, p in zip(gold, pred)]
    return {k: np.asarray(v) for k, v in cols.items()}


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 1.0)


def _binary(tp, fn, fp, tn):
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr, tnr = tp / (tp + fn), tn / (tn + fp)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
        return dict(acc=(tp + tn) / (tp + fn + fp + tn), bacc=(tpr + tnr) / 2, mcc=mcc, far=fp / (fp + tn))


def metrics(task, v, W):
    """W: (B, N) weight matrix (one row = one bootstrap draw; a row of ones = the point estimate)"""
    s = {k: W @ x for k, x in v.items()}
    n = W.sum(axis=1)
    if task == "easy":
        return _binary(s["tp"], s["fn"], s["fp"], s["tn"])
    if task == "medium":
        labels = sorted({k.split("|", 1)[1] for k in v if "|" in k})
        per = {L: _f1(s[f"tp|{L}"], s[f"fp|{L}"], s[f"fn|{L}"]) for L in labels}
        return dict(acc=s["correct"] / n, macro_f1=sum(per.values()) / len(per), none_f1=per.get("NONE", np.nan * n))
    b = _binary(s["tp"], s["fn"], s["fp"], s["tn"])
    return dict(step1_bacc=b["bacc"], rules_exact=s["exact"] / n, rule_f1=_f1(s["rtp"], s["rfp"], s["rfn"]),
                row_f1=_f1(s["wtp"], s["wfp"], s["wfn"]), joint_exact=s["correct"] / n)


def cluster_weights(items, boot, rng):
    issuers = sorted({it["issuer"] for _, _, it in items})
    idx = {c: i for i, c in enumerate(issuers)}
    member = np.array([idx[it["issuer"]] for _, _, it in items])
    counts = rng.multinomial(len(issuers), [1 / len(issuers)] * len(issuers), size=boot)   # (B, n_issuers)
    return counts[:, member].astype(float), len(issuers)


# ------------------------------------------------------------------ tests
def mcnemar(a, b):
    """exact two-sided McNemar on paired 0/1 vectors; returns (a better, b better, p)"""
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n10, n01, min(1.0, p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def ci(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ baselines
def baselines(task, items):
    rows = []
    if task == "easy":
        g = np.array([it["label"] == "VIOLATED" for _, _, it in items], dtype=float)
        for name, p in (("always VIOLATED", 1.0), ("always COMPLIANT", 0.0)):
            pv = np.full_like(g, p)
            m = _binary(*(np.array([x]) for x in ((g * pv).sum(), (g * (1 - pv)).sum(), ((1 - g) * pv).sum(),
                                                  ((1 - g) * (1 - pv)).sum())))
            rows.append(dict(baseline=name, **{k: float(m[k][0]) for k in METRICS[task]}))
    elif task == "medium":
        gold = [it["answer"] for _, _, it in items]
        labels = sorted(set(gold))
        for name, guess in (("always NONE", "NONE"), ("most frequent label", max(labels, key=gold.count))):
            per = [float(_f1(np.array(sum(g == L and guess == L for g in gold)), np.array(sum(g != L and guess == L for g in gold)),
                             np.array(sum(g == L and guess != L for g in gold)))) for L in labels]
            rows.append(dict(baseline=f"{name} ({guess})", acc=gold.count(guess) / len(gold), macro_f1=sum(per) / len(per),
                             none_f1=per[labels.index("NONE")]))
        rows.append(dict(baseline=f"uniform random over {len(labels)} labels (expected)", acc=1 / len(labels),
                         macro_f1=float("nan"), none_f1=float("nan")))
    else:
        clean = sum(not (it.get("per_rule") or {}) for _, _, it in items)
        rows.append(dict(baseline="always NO", step1_bacc=0.5, rules_exact=clean / len(items), rule_f1=0.0, row_f1=0.0,
                         joint_exact=clean / len(items)))
    return rows


# ------------------------------------------------------------------ main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--lenient", action="store_true")
    ap.add_argument("--no-exclusions", action="store_true")
    ap.add_argument("--strict-gold", action="store_true", help="no SI-01 both-readings acceptance (sensitivity)")
    a = ap.parse_args()
    S.PARSE = "lenient" if a.lenient else "strict"
    S.ACCEPT_SI01 = not a.strict_gold
    tag = f"run{a.run}" + ("_lenient" if a.lenient else "") + ("_noexcl" if a.no_exclusions else "") + ("_strictgold" if a.strict_gold else "")
    excl = set() if a.no_exclusions else S.load_exclusions()
    cfg = {m["name"]: m for m in RC.load_models(include_disabled=True)}
    names = [n for n in cfg if S.has_records(n, a.run)
             and not cfg[n].get("ablation_of")]          # effort ablation (Hard only): code/effort.py
    rec = {n: S.load(n, a.run) for n in names}
    protos = {n: [p for p in P.PROTOCOLS if p in RC.model_protocols(cfg[n])] for n in names}
    rng = np.random.default_rng(a.seed)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    est_rows, cmp_rows, base_rows = [], [], []
    for task in P.TASKS:
        items = item_list(task, excl)
        W, n_iss = cluster_weights(items, a.boot, rng)
        ones = np.ones((1, len(items)))
        for b in baselines(task, items):
            base_rows.append(dict(task=task, n=len(items), **b))
        for n in names:
            vec = {p: vectors(task, items, rec[n], p) for p in protos[n]}
            pt = {p: metrics(task, vec[p], ones) for p in protos[n]}
            bs = {p: metrics(task, vec[p], W) for p in protos[n]}
            for p in protos[n]:
                for m in METRICS[task]:
                    lo, hi = ci(bs[p][m])
                    est_rows.append(dict(model=n, task=task, protocol=p, metric=m, n=len(items), issuers=n_iss,
                                         value=float(pt[p][m][0]), lo=lo, hi=hi))
            for pa, pb in COMPARISONS:
                if pa not in vec or pb not in vec:
                    continue
                n10, n01, pv = mcnemar(vec[pa]["correct"], vec[pb]["correct"])
                row = dict(model=n, task=task, a=pa, b=pb, test_on=CORRECT[task], a_only=n10, b_only=n01, p_mcnemar=pv)
                for m in METRICS[task]:
                    d = bs[pa][m] - bs[pb][m]
                    row[f"d_{m}"] = float(pt[pa][m][0] - pt[pb][m][0])
                    row[f"d_{m}_lo"], row[f"d_{m}_hi"] = ci(d)
                cmp_rows.append(row)
    for r, p in zip(cmp_rows, holm([r["p_mcnemar"] for r in cmp_rows])):
        r["p_holm"] = p

    def dump(rows, name):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUTDIR / f"{name}_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    dump(est_rows, "estimates")
    dump(cmp_rows, "comparisons")
    dump(base_rows, "baselines")

    # repeat-run spread from the score CSVs
    rep = defaultdict(list)
    for k in (1, 2, 3):
        f = RC.OUT / f"scores_run{k}.csv"
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r["statement"] == "all" and r["parse"] == S.PARSE:
                    for m in METRICS[r["task"]]:
                        if r.get(m):
                            rep[(r["model"], r["task"], r["protocol"], m)].append(float(r[m]))
    rep_rows = [dict(model=k[0], task=k[1], protocol=k[2], metric=k[3], runs=len(v), mean=float(np.mean(v)),
                     sd=float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), min=min(v), max=max(v))
                for k, v in rep.items() if len(v) > 1]
    if rep_rows:
        dump(rep_rows, "repeats")

    # summary
    print(f"run {a.run}, {S.PARSE} parse, {a.boot} company-clustered bootstrap draws, "
          f"{'no exclusions' if a.no_exclusions else f'{len(excl)} items excluded'}; CSVs in {OUTDIR}")
    for task in P.TASKS:
        m = HEADLINE[task]
        print(f"\n== {task.upper()} {m} [95% CI]")
        for r in est_rows:
            if r["task"] == task and r["metric"] == m:
                print(f"  {r['model']:22} {r['protocol']:24} {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
    print("\n== paired comparisons: headline-metric difference [95% CI]; McNemar on per-item correctness (Holm)")
    for r in cmp_rows:
        m = HEADLINE[r["task"]]
        star = "*" if r["p_holm"] < 0.05 else " "
        print(f"  {r['model']:22} {r['task']:6} {r['a']:24} - {r['b']:24} {r[f'd_{m}']:+.3f} "
              f"[{r[f'd_{m}_lo']:+.3f}, {r[f'd_{m}_hi']:+.3f}]  {r['a_only']:4}/{r['b_only']:<4} p_holm={r['p_holm']:.3g}{star}")
    if rep_rows:
        print("\n== repeat runs (headline metric): mean ± SD (range)")
        for r in rep_rows:
            if r["metric"] == HEADLINE[r["task"]]:
                print(f"  {r['model']:22} {r['task']:6} {r['protocol']:12} {r['mean']:.3f} ± {r['sd']:.3f} "
                      f"({r['min']:.3f}-{r['max']:.3f}, {r['runs']} runs)")
    print("\n== baselines")
    for r in base_rows:
        print(f"  {r['task']:6} {r['baseline']:40} " + "  ".join(f"{k}={r[k]:.3f}" for k in METRICS[r['task']] if k in r))


if __name__ == "__main__":
    main()
