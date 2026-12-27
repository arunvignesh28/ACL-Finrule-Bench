#!/usr/bin/env python3
"""
nearmiss.py -- results of the near-miss set (code/build_nearmiss.py). The primary analysis was fixed before any
model saw the set.

Every near-miss table is compliant; its unedited original is a compliant table of the main Hard set, answered in run 1
with the same prompt. Scoring = Hard scoring of score.py (strict parse; SI-01 / BS-04 acceptance rules).
  correct      = a valid answer that reports no violated rule (joint exact on a compliant table)
  PRIMARY      per model x protocol: correct(decoy) - correct(original), paired over the 119 pairs; 95% company-clustered
               bootstrap interval (2,000 draws) and a paired company-clustered permutation test (each company's
               differences flip sign jointly; 100,000 permutations); Holm over the 15 model x protocol tests.
  SECONDARY    share of answers naming the rule the decoy mimics (decoy vs original); results per decoy type (small
               cells for SI-03 and SI-05: descriptive only); invalid replies; the keyword baseline of analysis_extra.py
               (fires on a table when a line label contains the word a lexical rule names).

  python code/nearmiss.py   -> results/nearmiss_run1.txt, results/analysis/nearmiss{,_types}_run1.csv
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402

TASK = "nearmiss"
STMTS = ("BS", "CF", "SI")
MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
SHORT = dict(zip(MODELS, ["Sol", "Gemini", "Haiku", "DeepSeek", "Llama"]))
PROTOS = ["zero_shot", "few_shot", "few_shot_cc"]
KEYWORD = {   # = analysis_extra.LEXICAL for the decoyed lexical rules
    "BS-03": lambda lab: bool(re.search(r"\bfunds?\b", lab, re.I)),
    "CF-03": lambda lab: bool(re.search(r"\bfunds\b", lab, re.I)),
    "SI-05": lambda lab: bool(re.search(r"net\s+of\s+(income\s+)?tax|after[-\s]tax", lab, re.I)),
    "SI-06": lambda lab: bool(re.search(r"goodwill", lab, re.I) and re.search(r"amortiz", lab, re.I)),
}
LEX_BY_STMT = {"BS": ["BS-03"], "CF": ["CF-02", "CF-03"], "SI": ["SI-04", "SI-05", "SI-06"]}


def pairs():
    hard = {(s, it["id"]): it for s in STMTS for it in P.items("hard", s)}
    out = []
    for s in STMTS:
        for it in P.items(TASK, s):
            out.append((s, it, hard[(s, it["base_id"])]))
    return out


def score(task, it, r, mimic):
    """(correct, named the rule the decoy mimics, invalid)"""
    a = S.task_answer(task, it, r) if r is not None and r.get("status") in RC.FINAL else None
    if a is None:
        return 0.0, 0.0, 1.0
    rules = a["violated_rules"]
    return float(not rules and a["violation"] == "NO"), float(mimic in rules), 0.0


def keyword_fires(s, rows):
    lc = 1 if s == "SI" else 2
    return any(KEYWORD[r](row[lc]) for r in LEX_BY_STMT[s] if r in KEYWORD for row in rows[1:])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perms", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    P_ = pairs()
    items = [(s, it["id"], it) for s, it, _ in P_]
    issuers = sorted({it["issuer"] for _, _, it in items})
    member = np.array([issuers.index(it["issuer"]) for _, _, it in items])
    W, _ = T.cluster_weights(items, a.boot, rng)
    lines = []
    out = lines.append
    types = sorted({it["decoy"]["type"] for _, it, _ in P_})
    out(f"Near-miss set: {len(P_)} compliant tables, {len(issuers)} issuers; decoys "
        + ", ".join(f"{t} {sum(1 for _, it, _ in P_ if it['decoy']['type'] == t)}" for t in types))

    # keyword baseline (model-free)
    kw = defaultdict(lambda: [0, 0, 0])
    for s, it, b in P_:
        k = kw[it["decoy"]["type"]]
        k[0] += 1
        k[1] += keyword_fires(s, P._task_data(TASK, s)[0][it["header"]])
        k[2] += keyword_fires(s, P._task_data("hard", s)[0][b["header"]])
    out("\nKeyword baseline (false alarm on decoy / on original):  " + "  ".join(
        f"{t} {v[1] / v[0]:.2f}/{v[2] / v[0]:.2f}" for t, v in sorted(kw.items())))

    rows_csv, types_csv, tests = [], [], []
    for m in MODELS:
        recs = S.load(m, a.run)
        if not any(k[0] == TASK for k in recs):
            out(f"\n{SHORT[m]}: no near-miss records yet")
            continue
        for p in PROTOS:
            d = [score(TASK, it, recs.get((TASK, s, p, it["id"])), it["decoy"]["type"]) for s, it, _ in P_]
            b = [score("hard", bi, recs.get(("hard", s, p, bi["id"])), it["decoy"]["type"]) for s, it, bi in P_]
            missing = sum(1 for s, it, _ in P_ if (recs.get((TASK, s, p, it["id"])) or {}).get("status") not in RC.FINAL)
            if missing:      # absent or API error: run the runner again, it resumes
                out(f"   {SHORT[m]:8} {p:12} incomplete ({missing} calls missing or failed with an API error) -- skipped")
                continue
            cd, nd, idd = map(np.array, zip(*d))
            cb, nb, ib = map(np.array, zip(*b))
            diff = cd - cb
            n = W.sum(axis=1)
            lo, hi = T.ci((W @ diff) / n)
            obs = diff.mean()
            hits, done = 0, 0
            while done < a.perms:
                k = min(5000, a.perms - done)
                sign = (rng.integers(0, 2, size=(k, len(issuers))) * 2 - 1).astype(float)[:, member]
                hits += int((np.abs((sign * diff).mean(axis=1)) >= abs(obs) - 1e-12).sum())
                done += k
            pval = (1 + hits) / (a.perms + 1)
            tests.append(pval)
            rows_csv.append(dict(model=m, protocol=p, n=len(P_), correct_decoy=cd.mean(), correct_original=cb.mean(),
                                 diff=obs, diff_lo=lo, diff_hi=hi, p_perm=pval, named_mimic_decoy=nd.mean(),
                                 named_mimic_original=nb.mean(), invalid_decoy=idd.mean(), invalid_original=ib.mean()))
            for t in types:
                sel = np.array([it["decoy"]["type"] == t for _, it, _ in P_])
                types_csv.append(dict(model=m, protocol=p, decoy=t, n=int(sel.sum()), correct_decoy=cd[sel].mean(),
                                      correct_original=cb[sel].mean(), named_mimic_decoy=nd[sel].mean(),
                                      named_mimic_original=nb[sel].mean()))
    for r, ph in zip(rows_csv, T.holm(tests)):
        r["p_holm"] = ph

    out("\n== PRIMARY: correct (no violation reported) on decoy vs original table; paired difference [95% CI], "
        "clustered permutation p (Holm over the model x protocol tests)")
    for r in rows_csv:
        out(f"   {SHORT[r['model']]:8} {r['protocol']:12} decoy {r['correct_decoy']:.3f}  original {r['correct_original']:.3f}  "
            f"diff {r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]  p_holm {r['p_holm']:.4f}"
            f"{' *' if r['p_holm'] < 0.05 else ''} | names mimicked rule {r['named_mimic_decoy']:.3f} vs "
            f"{r['named_mimic_original']:.3f} | invalid {r['invalid_decoy']:.3f}")
    out("\n== By decoy type: correct decoy / original (names mimicked rule decoy / original)")
    for m in MODELS:
        for p in PROTOS:
            rs = [r for r in types_csv if r["model"] == m and r["protocol"] == p]
            if rs:
                out(f"   {SHORT[m]:8} {p:12} " + "  ".join(
                    f"{r['decoy']}(n={r['n']}) {r['correct_decoy']:.2f}/{r['correct_original']:.2f} "
                    f"({r['named_mimic_decoy']:.2f}/{r['named_mimic_original']:.2f})" for r in rs))
    # post hoc (defined after the per-decoy results): decoys grouped by kind of cue
    groups = {"lexical": ("BS-03", "CF-03", "SI-05", "SI-06"), "presentation": ("BS-04", "SI-03"),
              "all_but_BS-04": ("BS-03", "CF-03", "SI-03", "SI-05", "SI-06")}
    group_csv = []
    out("\n== POST HOC: paired difference by kind of cue [95% clustered CI] -- lexical: the word a rule names "
        "(BS-03, CF-03, SI-05, SI-06); presentation: compliant but unconventional presentation (BS-04, SI-03)")
    for m in MODELS:
        recs = S.load(m, a.run)
        for p in PROTOS:
            if any((recs.get((TASK, s, p, it["id"])) or {}).get("status") not in RC.FINAL for s, it, _ in P_):
                continue
            cells = []
            for g, ts in groups.items():
                sel = [(s, it, b) for s, it, b in P_ if it["decoy"]["type"] in ts]
                dd = np.array([score(TASK, it, recs.get((TASK, s, p, it["id"])), it["decoy"]["type"])[0]
                               - score("hard", b, recs.get(("hard", s, p, b["id"])), it["decoy"]["type"])[0] for s, it, b in sel])
                Wg, _ = T.cluster_weights([(s, it["id"], it) for s, it, _ in sel], a.boot, rng)
                glo, ghi = T.ci((Wg @ dd) / Wg.sum(axis=1))
                group_csv.append(dict(model=m, protocol=p, group=g, n=len(sel), diff=dd.mean(), lo=glo, hi=ghi))
                cells.append(f"{g} {dd.mean():+.3f} [{glo:+.3f}, {ghi:+.3f}] (n={len(sel)})")
            out(f"   {SHORT[m]:8} {p:12} " + " | ".join(cells))
    if group_csv:
        with open(RC.OUT / "analysis" / f"nearmiss_groups_run{a.run}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(group_csv[0]))
            w.writeheader()
            w.writerows(group_csv)
    txt = RC.OUT / f"nearmiss_run{a.run}.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for name, rows in (("nearmiss", rows_csv), ("nearmiss_types", types_csv)):
        if rows:
            with open(RC.OUT / "analysis" / f"{name}_run{a.run}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("\n".join(lines))
    print(f"\nwritten: {txt}")


if __name__ == "__main__":
    main()
