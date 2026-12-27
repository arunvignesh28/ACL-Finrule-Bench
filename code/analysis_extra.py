#!/usr/bin/env python3
"""
analysis_extra.py -- four additional analyses of run 1 (scoring as in score.py):

  python code/analysis_extra.py                # all four -> results/analysis/extra_*_run1.csv + results/extra_run1.txt
  python code/analysis_extra.py --only audit   # audit | keyword | contamination | consistency

  audit          SI-01 / SI-04 false positives on Hard: which line items the models cite, whether they are another
                 rule's injected rows, and a sensitivity score that forgives false positives of these judgement rules
  keyword        a keyword baseline for the lexical rules (fires on words the rule text itself names), and model scores
                 on the Hard tables with and without a lexical violation
  contamination  Llama 3.3 (cutoff Dec 2023) on periods public before vs after its cutoff; all models by fiscal year
  consistency    Step-1 vs Step-2 consistency within Hard answers; agreement across tasks on identical tables
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402

AN = RC.OUT / "analysis"
MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
MAIN = ["zero_shot", "few_shot", "few_shot_cc"]
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def dump(rows, name):
    if not rows:
        return
    AN.mkdir(parents=True, exist_ok=True)
    with open(AN / f"extra_{name}_run1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def tables(task, s):
    return P._task_data(task, s)[0]


def label_col(rows):
    h = [c.lower() for c in rows[0]]
    for name in ("item", "line item", "transaction"):
        if name in h:
            return h.index(name)
    return 0


def gold_pred(it, r):
    """gold / predicted {rule: set(rows)} after score's acceptance rules; pred None = invalid"""
    a = S.task_answer("hard", it, r)
    return S.gold_sets(it), (None if a is None else a["violated_rules"]), a


def joint(gold, pred):
    return pred is not None and gold.keys() == pred.keys() and all(gold[k] == pred[k] for k in gold)


def strat_diff(items, flag_a, flag_b, val, strata, boot=2000, seed=20261220):
    """mean(val | a) - mean(val | b) within strata (statement x number of violations), averaged over the strata that
    contain both groups with weight = their size; point estimate and clustered-bootstrap 95% CI"""
    W, _ = T.cluster_weights(items, boot, np.random.default_rng(seed))
    a, b, v = np.array(flag_a, bool), np.array(flag_b, bool), np.array(val, float)
    st = np.array(strata)
    num_p, num_b, den = 0.0, np.zeros(boot), 0.0
    for s in sorted(set(strata)):
        ia, ib = a & (st == s), b & (st == s)
        if not ia.any() or not ib.any():
            continue
        w = ia.sum() + ib.sum()
        num_p += w * (v[ia].mean() - v[ib].mean())
        with np.errstate(invalid="ignore", divide="ignore"):
            d = (W[:, ia] @ v[ia]) / W[:, ia].sum(1) - (W[:, ib] @ v[ib]) / W[:, ib].sum(1)
        num_b += w * np.nan_to_num(d)
        den += w
    return num_p / den, T.ci(num_b / den), int(den)


def boot_diff(items, flag_a, flag_b, val, boot=2000, seed=20261220):
    """clustered bootstrap of mean(val | a) - mean(val | b) over issuers"""
    W, _ = T.cluster_weights(items, boot, np.random.default_rng(seed))
    a, b, v = np.array(flag_a, float), np.array(flag_b, float), np.array(val, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (W @ (a * v)) / (W @ a) - (W @ (b * v)) / (W @ b)
    return T.ci(d)


# ------------------------------------------------------------------ 4. judgement-rule audit
OPEX = re.compile(r"operating\s+(expenses|costs)|costs\s+and\s+expenses|^expenses$", re.I)


def label_kind(label):
    l = label.lower()
    for k, rx in (("gain / loss", r"gain|loss"), ("interest / investment income", r"interest|investment|dividend"),
                  ("other income / expense", r"other"), ("restructuring / impairment / litigation",
                                                           r"restructur|impair|litigation|settlement|severance|acquisition"),
                  ("equity method / affiliates", r"equity|affiliate|joint venture")):
        if re.search(rx, l):
            return k
    return "other line"


def audit(rec):
    keep, S.ACCEPT_SI01 = S.ACCEPT_SI01, False      # the audit looks at the raw answers against the strict gold
    try:
        _audit(rec)
    finally:
        S.ACCEPT_SI01 = keep


def _audit(rec):
    out("\n" + "=" * 100 + "\n4. SI-01 / SI-04 false positives on Hard, raw answers against the strict gold "
        "(rule named on a table where it is not violated; 'strict' below = without the SI-01 acceptance)")
    items = [x for x in T.item_list("hard", S.load_exclusions()) if x[0] == "SI"]
    tab = tables("hard", "SI")
    rows_csv, examples = [], defaultdict(Counter)
    for rule in ("SI-01", "SI-04"):
        out(f"\n-- {rule}")
        for m in MODELS[:4]:
            for p in ("zero_shot", "few_shot_cc"):
                c, kinds, groups = Counter(), Counter(), Counter()
                for s, key, it in items:
                    gold, pred, _ = gold_pred(it, rec[m][("hard", s, p, key)])
                    if pred is None or rule in gold or rule not in pred:
                        continue
                    c["fp"] += 1
                    rows = tab[it["header"]]
                    lc = label_col(rows)
                    other_ev = set().union(*gold.values()) if gold else set()
                    if not pred[rule]:
                        c["no rows cited"] += 1
                    for i in sorted(pred[rule]):
                        if not 1 <= i < len(rows):
                            c["row out of range"] += 1
                            continue
                        lab, grp = rows[i][lc], rows[i][0]
                        src = "another rule's injected row" if i in other_ev else "row of the original filing"
                        c[src] += 1
                        kinds[label_kind(lab)] += 1
                        groups[grp] += 1
                        examples[rule][(src, grp, lab)] += 1
                n_neg = sum(1 for _, _, it in items if rule not in (it.get("per_rule") or {}))
                row = dict(rule=rule, model=m, protocol=p, tables_not_violated=n_neg, false_positives=c["fp"],
                           fp_rate=c["fp"] / n_neg, rows_original=c["row of the original filing"],
                           rows_other_rule=c["another rule's injected row"], no_rows=c["no rows cited"])
                rows_csv.append(row)
                n_orig, n_other = c["row of the original filing"], c["another rule's injected row"]
                out(f"  {m:22} {p:12} FP {c['fp']:3}/{n_neg} ({c['fp'] / n_neg:.3f})  cited rows: original filing "
                    f"{n_orig:3}, another rule's injected row {n_other:3}, none {c['no rows cited']:2} | "
                    f"groups {dict(groups.most_common(3))} | kinds {dict(kinds.most_common(3))}")
        out(f"  most cited lines ({rule}, all four models and both protocols):")
        for (src, grp, lab), n in examples[rule].most_common(25):
            out(f"    {n:3}  [{grp}] {lab}   <- {src}")
    dump(rows_csv, "audit")

    # sensitivity: forgive false positives of the judgement rules (the gold rows of violated rules still count)
    out("\n-- Hard joint exact, strict vs forgiving false positives of judgement rules (all statements, run 1)")
    allitems = T.item_list("hard", S.load_exclusions())
    sens = []
    for m in MODELS:
        for p in MAIN:
            v = Counter()
            for s, key, it in allitems:
                gold, pred, _ = gold_pred(it, rec[m][("hard", s, p, key)])
                v["strict"] += joint(gold, pred)
                for name, forgive in (("forgive SI-04 FP", {"SI-04"}), ("forgive SI-01+SI-04 FP", {"SI-01", "SI-04"})):
                    pp = None if pred is None else {k: r for k, r in pred.items() if not (k in forgive and k not in gold)}
                    v[name] += joint(gold, pp)
                g2 = {k: r for k, r in gold.items() if k != "SI-04"}
                p2 = None if pred is None else {k: r for k, r in pred.items() if k != "SI-04"}
                v["SI-04 removed"] += joint(g2, p2)
            n = len(allitems)
            row = dict(model=m, protocol=p, n=n, **{k: v[k] / n for k in
                                                     ("strict", "forgive SI-04 FP", "forgive SI-01+SI-04 FP", "SI-04 removed")})
            sens.append(row)
            out(f"  {m:22} {p:12} strict {row['strict']:.3f} | forgive SI-04 FP {row['forgive SI-04 FP']:.3f} | "
                f"forgive SI-01+SI-04 FP {row['forgive SI-01+SI-04 FP']:.3f} | SI-04 removed {row['SI-04 removed']:.3f}")
    dump(sens, "sensitivity")


# ------------------------------------------------------------------ 5. keyword baseline
LEXICAL = {
    "BS-03": lambda lab: bool(re.search(r"\bfunds?\b", lab, re.I)),
    "CF-02": lambda lab: bool(re.search(r"per\s+share", lab, re.I)),
    "CF-03": lambda lab: bool(re.search(r"\bfunds\b", lab, re.I)),
    "SI-04": lambda lab: bool(re.search(r"miscellaneous", lab, re.I)),
    "SI-05": lambda lab: bool(re.search(r"net\s+of\s+(income\s+)?tax|after[-\s]tax", lab, re.I)),
    "SI-06": lambda lab: bool(re.search(r"goodwill", lab, re.I) and re.search(r"amortiz", lab, re.I)),
}
KW_TEXT = {"BS-03": "'fund(s)'", "CF-02": "'per share'", "CF-03": "'funds'", "SI-04": "'miscellaneous'",
           "SI-05": "'net of tax' / 'after-tax'", "SI-06": "'goodwill' and 'amortiz'"}


def kw_rows(rule, rows):
    lc = label_col(rows)
    return {i for i in range(1, len(rows)) if LEXICAL[rule](rows[i][lc])}


def keyword(rec):
    out("\n" + "=" * 100 + "\n5. Keyword baseline for the lexical rules (fires when a line label contains a word the rule names)")
    excl = S.load_exclusions()
    rows_csv = []
    out("\n-- Easy (per rule): keyword baseline vs models, few-shot + CC (recall / false-alarm rate)")
    easy = T.item_list("easy", excl)
    for rule in LEXICAL:
        s = rule[:2]
        tab = tables("easy", s)
        its = [(k, it) for st, k, it in easy if st == s and it["rule"] == rule]
        g = np.array([it["label"] == "VIOLATED" for _, it in its])
        kw = np.array([bool(kw_rows(rule, tab[it["header"]])) for _, it in its])
        rec_, far = kw[g].mean(), kw[~g].mean()
        row = dict(rule=rule, keyword=KW_TEXT[rule], n=len(its), kw_recall=rec_, kw_far=far, kw_bacc=(rec_ + 1 - far) / 2)
        mtxt = []
        for m in MODELS:
            pr = np.array([(S.task_answer("easy", it, rec[m][("easy", s, "few_shot_cc", k)]) or {}).get("label") == "VIOLATED"
                           for k, it in its])
            row[f"{m}_bacc"] = (pr[g].mean() + 1 - pr[~g].mean()) / 2
            mtxt.append(f"{m.split('-')[0]} {row[f'{m}_bacc']:.3f}")
        rows_csv.append(row)
        out(f"  {rule} {KW_TEXT[rule]:28} keyword recall {rec_:.3f} FAR {far:.3f} bAcc {row['kw_bacc']:.3f} | models bAcc: "
            + ", ".join(mtxt))
    dump(rows_csv, "keyword_easy")

    out("\n-- Hard: keyword baseline (names every lexical rule whose keyword fires, with the matching rows; nothing else)")
    hard = T.item_list("hard", excl)
    kw_pred = {}
    per = defaultdict(Counter)
    for s, key, it in hard:
        rows = tables("hard", s)[it["header"]]
        pred = {r: kw_rows(r, rows) for r in LEXICAL if r[:2] == s and kw_rows(r, rows)}
        kw_pred[(s, key)] = pred
        gold = {k: set(v["evidence_rows"]) for k, v in (it.get("per_rule") or {}).items()}
        for r in LEXICAL:
            if r[:2] != s:
                continue
            c = per[r]
            if r in gold:
                c["pos"] += 1
                c["hit"] += r in pred
                c["rows"] += r in pred and pred[r] == gold[r]
            else:
                c["neg"] += 1
                c["fp"] += r in pred
    for r, c in per.items():
        out(f"  {r}: recall {c['hit'] / c['pos']:.3f} ({c['pos']} violated), rows exact when named "
            f"{c['rows'] / max(c['hit'], 1):.3f}, false-positive rate {c['fp'] / c['neg']:.3f}")
    lex_tab = [(s, k, it) for s, k, it in hard if set(it.get("per_rule") or {}) & set(LEXICAL)]
    non_tab = [(s, k, it) for s, k, it in hard if not set(it.get("per_rule") or {}) & set(LEXICAL)]
    kwj = lambda sub: np.mean([joint({k: set(v["evidence_rows"]) for k, v in (it.get("per_rule") or {}).items()},  # noqa: E731
                                     kw_pred[(s, k)]) for s, k, it in sub])
    out(f"  keyword baseline joint exact: all {kwj(hard):.3f} | tables with a lexical violation {kwj(lex_tab):.3f} "
        f"(n={len(lex_tab)}) | tables without (n={len(non_tab)}, incl. compliant) {kwj(non_tab):.3f}")

    out("\n-- Models: Hard joint exact on tables with vs without a lexical violation (difference with clustered 95% CI)")
    rows_csv = [dict(model="keyword baseline", protocol="-", all=kwj(hard), with_lexical=kwj(lex_tab), without_lexical=kwj(non_tab))]
    for m in MODELS:
        for p in ("zero_shot", "few_shot_cc"):
            j = [joint(*gold_pred(it, rec[m][("hard", s, p, k)])[:2]) for s, k, it in hard]
            fl = [bool(set(it.get("per_rule") or {}) & set(LEXICAL)) for _, _, it in hard]
            a = np.mean([x for x, f in zip(j, fl) if f])
            b = np.mean([x for x, f in zip(j, fl) if not f])
            lo, hi = boot_diff(hard, [not f for f in fl], fl, j)
            rows_csv.append(dict(model=m, protocol=p, all=np.mean(j), with_lexical=a, without_lexical=b,
                                 diff_without_minus_with=b - a, lo=lo, hi=hi))
            out(f"  {m:22} {p:12} with lexical {a:.3f} | without {b:.3f} | without - with {b - a:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    dump(rows_csv, "keyword_hard")


# ------------------------------------------------------------------ 6. contamination by period
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def period_end(p):
    """(year, month or None) of the period end from the normalised period string"""
    ys = re.findall(r"(20\d\d)", p)
    if not ys:
        return None, None
    mo = next((MONTHS[w[:3]] for w in p.split() if w[:3] in MONTHS), None)
    return int(ys[-1]), mo


def llama_bucket(y, mo):
    """public ~3 months after period end; Llama 3.3 cutoff December 2023"""
    if y is None:
        return "unknown"
    if y <= 2022:
        return "before"
    if y >= 2024 or (y == 2023 and (mo is None or mo >= 10)):
        return "after"
    return "ambiguous"


def contamination(rec):
    out("\n" + "=" * 100 + "\n6. Contamination: Llama 3.3 70B (training cutoff December 2023) on periods public before vs after it")
    out("   (period end + ~3 months to filing; 2023 periods ending January-September are 'ambiguous' and left out;\n"
        "    year-only 2023 titles are taken as calendar 2023, i.e. after)")
    out("   Differences are stratified: computed within statement type (Easy/Medium: x rule or answer; Hard: x number of\n"
        "   violations) and averaged, because statement types are spread unevenly over years (balance sheets cover only\n"
        "   two fiscal years, so they are absent from the oldest periods).")
    excl = S.load_exclusions()
    rows_csv = []
    strat_of = {"easy": lambda s, it: f"{s}|{it['rule']}|{it['label']}", "medium": lambda s, it: f"{s}|{it['answer']}",
                "hard": lambda s, it: f"{s}|{len(it.get('per_rule') or {})}"}
    for task in ("easy", "medium", "hard"):
        items = T.item_list(task, excl)
        b = [llama_bucket(*period_end(it["period"])) for _, _, it in items]
        strata = [strat_of[task](s, it) for s, _, it in items]
        cnt = Counter(b)
        for p in MAIN:
            v = T.vectors(task, items, rec["llama-3.3-70b"], p)["correct"]
            before = np.array([x == "before" for x in b])
            after = np.array([x == "after" for x in b])
            d, (lo, hi), cov = strat_diff(items, after, before, v, strata)
            rows_csv.append(dict(model="llama-3.3-70b", task=task, protocol=p, n_before=int(before.sum()),
                                 n_after=int(after.sum()), n_ambiguous=cnt["ambiguous"], before=v[before].mean(),
                                 after=v[after].mean(), stratified_diff=d, lo=lo, hi=hi))
            out(f"  {task:6} {p:12} before {v[before].mean():.3f} (n={before.sum()}) | after {v[after].mean():.3f} "
                f"(n={after.sum()}) | stratified after - before {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  (ambiguous {cnt['ambiguous']})")
    out("\n-- All models, Hard joint exact: periods ending 2023 or later vs 2021 or earlier (all precede the other\n"
        "   models' cutoffs; a difference would point to memorization of older, more often republished figures)")
    hard = T.item_list("hard", excl)
    yrs = [period_end(it["period"])[0] for _, _, it in hard]
    grp = ["<=2021" if y is not None and y <= 2021 else "2022" if y == 2022 else ">=2023" if y else "?" for y in yrs]
    strata = [strat_of["hard"](s, it) for s, _, it in hard]
    cnt = Counter(grp)
    out("   n: " + ", ".join(f"{g} {cnt[g]}" for g in ("<=2021", "2022", ">=2023")))
    for m in MODELS:
        for p in ("zero_shot", "few_shot_cc"):
            v = T.vectors("hard", hard, rec[m], p)["correct"]
            vals = {g: v[np.array([x == g for x in grp])].mean() for g in ("<=2021", "2022", ">=2023")}
            new, old = [x == ">=2023" for x in grp], [x == "<=2021" for x in grp]
            d, (lo, hi), cov = strat_diff(hard, new, old, v, strata)
            rows_csv.append(dict(model=m, task="hard", protocol=p, **{f"year {g}": vals[g] for g in vals},
                                 raw_diff=vals[">=2023"] - vals["<=2021"], stratified_diff=d, lo=lo, hi=hi, tables_in_strata=cov))
            out(f"  {m:22} {p:12} " + " | ".join(f"{g} {vals[g]:.3f}" for g in vals)
                + f" | raw {vals['>=2023'] - vals['<=2021']:+.3f} | stratified {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    dump(rows_csv, "contamination")


# ------------------------------------------------------------------ 7. consistency
def consistency(rec):
    out("\n" + "=" * 100 + "\n7a. Step consistency within Hard answers (valid answers only)")
    excl = S.load_exclusions()
    hard = T.item_list("hard", excl)
    rows_csv = []
    for m in MODELS:
        for p in P.PROTOCOLS:
            if ("hard", "BS", p, hard[0][1]) not in rec[m] and not any(k[2] == p for k in rec[m]):
                continue
            c = Counter()
            for s, k, it in hard:
                r = rec[m].get(("hard", s, p, k))
                a = S.answer(r)
                if a is None:
                    continue
                c["valid"] += 1
                if a["violation"] == "YES" and not a["violated_rules"]:
                    c["yes_no_rules"] += 1
                if a["violation"] == "NO" and a["violated_rules"]:
                    c["no_with_rules"] += 1
            if c["valid"]:
                rows_csv.append(dict(model=m, protocol=p, valid=c["valid"], yes_without_rules=c["yes_no_rules"],
                                     no_with_rules=c["no_with_rules"]))
                out(f"  {m:22} {p:24} valid {c['valid']:4}  YES without rules {c['yes_no_rules']:3}  NO with rules {c['no_with_rules']:3}")
    dump(rows_csv, "step_consistency")

    out("\n7b. Agreement across tasks on identical tables (same table text; Hard answers restricted to the rule asked)")
    key = lambda rows: json.dumps(rows, ensure_ascii=False)  # noqa: E731
    hard_by = {}
    for s, k, it in hard:
        hard_by.setdefault((s, key(tables("hard", s)[it["header"]])), (k, it))
    rows_csv = []
    for task in ("easy", "medium"):
        its = T.item_list(task, excl)
        pairs = []
        for s, k, it in its:
            h = hard_by.get((s, key(tables(task, s)[it["header"]])))
            if h:
                pairs.append((s, k, it, h))
        out(f"  {task}: {len(pairs)} of {len(its)} items have an identical Hard table")
        for m in MODELS:
            for p in ("zero_shot", "few_shot_cc"):
                c = Counter()
                for s, k, it, (hk, hit) in pairs:
                    a = S.task_answer(task, it, rec[m][(task, s, p, k)])
                    _, hp, _ = gold_pred(hit, rec[m][("hard", s, p, hk)])
                    if a is None or hp is None:
                        c["invalid"] += 1
                        continue
                    if task == "easy":
                        r = it["rule"]
                        x, y, g = a["label"] == "VIOLATED", r in hp, it["label"] == "VIOLATED"
                    else:
                        x, y, g = a["violated_rule"], (next(iter(hp)) if len(hp) == 1 else ("NONE" if not hp else "MULTI")), it["answer"]
                    c["n"] += 1
                    c["agree"] += x == y
                    c["single_right_hard_wrong"] += (x == g) and (y != g)
                    c["single_wrong_hard_right"] += (x != g) and (y == g)
                if c["n"]:
                    rows_csv.append(dict(task=task, model=m, protocol=p, n=c["n"], agreement=c["agree"] / c["n"],
                                         single_right_hard_wrong=c["single_right_hard_wrong"],
                                         single_wrong_hard_right=c["single_wrong_hard_right"], invalid=c["invalid"]))
                    out(f"    {m:22} {p:12} agree {c['agree'] / c['n']:.3f} (n={c['n']}) | {task} right & Hard wrong "
                        f"{c['single_right_hard_wrong']:3} | {task} wrong & Hard right {c['single_wrong_hard_right']:3}")
    dump(rows_csv, "cross_task")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["audit", "keyword", "contamination", "consistency"])
    a = ap.parse_args()
    rec = {m: S.load(m, 1) for m in MODELS}
    for name, fn in (("audit", audit), ("keyword", keyword), ("contamination", contamination), ("consistency", consistency)):
        if a.only in (None, name):
            fn(rec)
    if a.only is None:
        (RC.OUT / "extra_run1.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8", newline="\n")
        print(f"\nwrote {RC.OUT / 'extra_run1.txt'}")


if __name__ == "__main__":
    main()
