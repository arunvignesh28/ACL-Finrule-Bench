#!/usr/bin/env python3
"""
effort.py -- reasoning-effort ablation (Hard task, zero_shot + few_shot_cc). Reads only; scoring rules are
score.py's (strict parse, invalid = wrong, exclusions, BS-04 empty list accepted) and statistics are stats.py's.

Levels of one model = the base model's run 1 (its configured effort: medium, DeepSeek high) + every models.json entry
with "ablation_of" = that model (names <model>@<effort>).

  python code/effort.py --pilot        # quick check of a partial run: tokens and cost per level, no bootstrap
  python code/effort.py                # full analysis -> results/analysis/ablation_effort*_run1.csv

Per level, on the items every level of that model has answered (so a partial run compares like with like):
  joint exact, row F1, rules exact, step-1 balanced accuracy, joint exact on k = 3 tables, false-alarm rate on clean
  tables, with 95% company-clustered bootstrap CIs; median output tokens (thinking + answer: the one count every
  provider reports; reasoning tokens alone are not reported by Anthropic), mean cost per call, truncations.
Paired differences vs the base level: bootstrap CI (same draws) + exact McNemar on joint exact, Holm over the family.
"""
import argparse
import csv
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402

PROTOS = ["zero_shot", "few_shot_cc"]
RANK = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
METRICS = ["joint_exact", "row_f1", "rules_exact", "step1_bacc"]


def effort_of(m):
    p = m.get("params", {})
    return (p.get("reasoning_effort") or (p.get("thinking_config") or {}).get("thinking_level")
            or (p.get("output_config") or {}).get("effort") or ((p.get("extra_body") or {}).get("reasoning") or {}).get("effort")
            or "default")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="diagnostics and cost projection only (no bootstrap)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    cfg = {m["name"]: m for m in RC.load_models(include_disabled=True)}
    groups = defaultdict(list)
    for n, m in cfg.items():
        if m.get("ablation_of"):
            groups[m["ablation_of"]].append(n)
    excl = S.load_exclusions()
    hard = T.item_list("hard", excl)
    total = {p: sum(len(P.items("hard", s)) for s in P.STMTS) for p in PROTOS}
    rng = np.random.default_rng(a.seed)
    lvl_rows, cmp_rows = [], []

    for base, abl in groups.items():
        levels = sorted([base] + abl, key=lambda n: RANK.get(effort_of(cfg[n]), 99))
        rec = {n: S.load(n, 1) for n in levels}
        print(f"\n######## {base}: levels " + " < ".join(f"{n} ({effort_of(cfg[n])})" for n in levels))
        for p in PROTOS:
            # diagnostics on everything recorded
            print(f"\n== {p}")
            for n in levels:
                rs = [r for (t, s, pp, k), r in rec[n].items() if t == "hard" and pp == p]
                stat = Counter(r.get("status") for r in rs)
                ok = [r for r in rs if r.get("status") == "ok"]
                cost = [r.get("cost_usd") or 0 for r in rs if r.get("status") in RC.FINAL]
                proj = (sum(cost) / len(cost) * total[p]) if cost else float("nan")
                vers = Counter(str(r.get("model_version")) for r in ok).most_common(2)
                print(f"  {n:28} records {len(rs):5} {dict(stat)}  med out {st.median([r['usage']['output'] or 0 for r in ok]) if ok else 0:>6.0f}"
                      f"  $/call {sum(cost) / max(len(cost), 1):.5f}  full {p}: ${proj:7.2f}  version {vers}")
                errs = Counter((r.get("error") or "")[:160] for r in rs if r.get("status") not in RC.FINAL)
                for e, c in errs.most_common(3):
                    print(f"      {c} x {e}")
            # common items, over the levels that have any final record for this protocol (a dropped level is skipped)
            fin = lambda n, s, k: (rec[n].get(("hard", s, p, k)) or {}).get("status") in RC.FINAL  # noqa: E731
            present = [n for n in levels if any(fin(n, s, k) for s, k, _ in hard)]
            skipped = [n for n in levels if n not in present]
            if base not in present or len(present) < 2:
                print("  nothing to compare yet")
                continue
            items = [x for x in hard if all(fin(n, x[0], x[1]) for n in present)]
            print(f"  -- on the {len(items)} items answered by every level with records ({len(hard)} in the full set)"
                  + (f"; no records: {', '.join(skipped)}" if skipped else "") + ":")
            for n in present:
                rs = [rec[n][("hard", s, p, k)] for s, k, _ in items]
                out = [((r.get("usage") or {}).get("output") or 0) for r in rs]
                print(f"  {n:28} med out {st.median(out):6.0f}  p90 {sorted(out)[int(.9 * (len(out) - 1))]:6.0f}"
                      f"  trunc {sum(r['status'] == 'truncated' for r in rs):3}  invalid {sum(S.answer(r) is None for r in rs):3}")
            if a.pilot:
                for n in present:
                    v = T.vectors("hard", items, rec[n], p)
                    print(f"  {n:28} joint exact {v['correct'].mean():.3f}  (pilot sample; no CI)")
                continue

            # full analysis
            W, n_iss = T.cluster_weights(items, a.boot, rng)
            ones = np.ones((1, len(items)))
            k = np.array([len(it.get("per_rule") or {}) for _, _, it in items])
            k3, k0 = k == 3, k == 0
            vec, pt, bs = {}, {}, {}
            for n in present:
                v = T.vectors("hard", items, rec[n], p)
                vec[n] = v
                pt[n] = T.metrics("hard", v, ones)
                bs[n] = T.metrics("hard", v, W)
                c3, fp, tn = v["correct"][k3], v["fp"][k0], v["tn"][k0]
                with np.errstate(invalid="ignore", divide="ignore"):   # a slice can be empty in a draw (or in a partial run)
                    pt[n]["joint_k3"] = np.array([c3.mean() if c3.size else np.nan])
                    bs[n]["joint_k3"] = (W[:, k3] @ c3) / W[:, k3].sum(axis=1)
                    pt[n]["clean_far"] = np.array([fp.sum() / (fp.sum() + tn.sum()) if fp.size else np.nan])
                    bs[n]["clean_far"] = (W[:, k0] @ fp) / (W[:, k0] @ (fp + tn))
                rs = [rec[n][("hard", s, p, kk)] for s, kk, _ in items]
                row = dict(base=base, model=n, effort=effort_of(cfg[n]), protocol=p, n=len(items), issuers=n_iss,
                           med_output_tokens=float(st.median(((r.get("usage") or {}).get("output") or 0) for r in rs)),
                           mean_cost=float(np.mean([r.get("cost_usd") or 0 for r in rs])),
                           truncated=sum(r["status"] == "truncated" for r in rs),
                           invalid=sum(S.answer(r) is None for r in rs))
                for m in METRICS + ["joint_k3", "clean_far"]:
                    row[m] = float(pt[n][m][0])
                    row[f"{m}_lo"], row[f"{m}_hi"] = T.ci(bs[n][m])
                lvl_rows.append(row)
            for n in present:
                if n == base:
                    continue
                n10, n01, pv = T.mcnemar(vec[n]["correct"], vec[base]["correct"])
                row = dict(base=base, model=n, effort=effort_of(cfg[n]), vs=effort_of(cfg[base]), protocol=p,
                           n=len(items), better=n10, worse=n01, p_mcnemar=pv)
                for m in METRICS + ["joint_k3", "clean_far"]:
                    row[f"d_{m}"] = float(pt[n][m][0] - pt[base][m][0])
                    row[f"d_{m}_lo"], row[f"d_{m}_hi"] = T.ci(bs[n][m] - bs[base][m])
                cmp_rows.append(row)

    if a.pilot or not lvl_rows:
        return
    for r, ph in zip(cmp_rows, T.holm([r["p_mcnemar"] for r in cmp_rows])):
        r["p_holm"] = ph
    out = RC.OUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for rows, name in ((lvl_rows, "ablation_effort_run1"), (cmp_rows, "ablation_effort_cmp_run1")):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    print(f"\nCSVs in {out}")
    print("\n== per level: joint exact [95% CI] | row F1 | joint exact k=3 | clean false alarms | median output tokens | $/call")
    for r in lvl_rows:
        print(f"  {r['model']:28} {r['protocol']:12} {r['joint_exact']:.3f} [{r['joint_exact_lo']:.3f}, {r['joint_exact_hi']:.3f}]"
              f"  rowF1 {r['row_f1']:.3f}  k3 {r['joint_k3']:.3f}  FA {r['clean_far']:.3f}  tok {r['med_output_tokens']:6.0f}"
              f"  ${r['mean_cost']:.5f}  trunc {r['truncated']}")
    print("\n== vs the base effort: joint-exact difference [95% CI]; McNemar better/worse (Holm)")
    for r in cmp_rows:
        star = "*" if r["p_holm"] < 0.05 else " "
        print(f"  {r['model']:28} {r['protocol']:12} {r['effort']:>6} - {r['vs']:<6} {r['d_joint_exact']:+.3f} "
              f"[{r['d_joint_exact_lo']:+.3f}, {r['d_joint_exact_hi']:+.3f}]  rowF1 {r['d_row_f1']:+.3f}  k3 {r['d_joint_k3']:+.3f}"
              f"  {r['better']:3}/{r['worse']:<3} p_holm={r['p_holm']:.3g}{star}")


if __name__ == "__main__":
    main()
