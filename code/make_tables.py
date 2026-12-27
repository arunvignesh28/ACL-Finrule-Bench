#!/usr/bin/env python3
"""
make_tables.py -- every table of the paper as LaTeX, computed from the data and the result files.

  python code/make_tables.py            # -> results/tables/*.tex

Inputs: data/ (rules, base tables, evaluation sets, injection log, SI-01 lines), results/answers (model records),
results/scores_run*.csv (score.py) and results/analysis/*.csv (stats.py, slices.py, analysis_extra.py, effort.py,
cluster_tests.py, nearmiss.py, bs02_sensitivity.py). The tables use booktabs and longtable and the macros in
results/tables/preamble.tex.
"""
import csv
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402
import score as S  # noqa: E402
import stats as T  # noqa: E402
import validators as V  # noqa: E402

ROOT = P.ROOT
DATA = ROOT / "data"
AN = RC.OUT / "analysis"
OUT = RC.OUT / "tables"
MODELS = ["gpt-6.2-sol", "gemini-4-hydrogen", "claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
SHORT = {"gpt-6.2-sol": "Sol", "gemini-4-hydrogen": "Gemini", "claude-haiku-5-5": "Haiku",
         "deepseek-v4.1-flash": "DeepSeek", "llama-3.3-70b": "Llama"}
CONTROL = ["claude-haiku-5-5", "deepseek-v4.1-flash", "llama-3.3-70b"]
PROTO = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "few_shot_cc": "Few-shot + CC", "few_shot_cause": "Cause only",
         "few_shot_counterfactual": "Counterfactual only", "few_shot_length_control": "Length control"}
ABBR = {"zero_shot": "ZS", "few_shot": "FS", "few_shot_cc": "CC", "few_shot_cause": "C",
        "few_shot_counterfactual": "CF", "few_shot_length_control": "LN"}
MAIN = ["zero_shot", "few_shot", "few_shot_cc"]
STMT = {"BS": "Balance sheet", "CF": "Cash flow", "SE": "Equity", "SI": "Income"}
TASKMET = {"easy": ("bacc", "Easy balanced accuracy"), "medium": ("macro_f1", "Medium macro-F1"),
           "hard": ("joint_exact", "Hard joint exact")}


# ====================================================================================================== helpers
def f3(x):
    """.854 style; nan -> --"""
    if x is None or x != x:
        return "--"
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def sg(x, digits=3):
    s = f"{x:+.{digits}f}"
    return s.replace("+0.", "+.").replace("-0.", "-.")


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tex(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def bold_max(vals):
    """indices of the maximum (ties all bold), ignoring None"""
    v = [x for x in vals if x is not None and x == x]
    m = max(v) if v else None
    return {i for i, x in enumerate(vals) if m is not None and x is not None and abs(x - m) < 5e-4}


EST = {(r["model"], r["task"], r["protocol"], r["metric"]): r for r in rows(AN / "estimates_run1.csv")}
CMP = {(r["model"], r["task"], r["a"], r["b"]): r for r in rows(AN / "comparisons_run1.csv")}
CLU = {(r["model"], r["task"], r["a"], r["b"]): r for r in rows(AN / "cluster_tests_run1.csv")}
BASE = rows(AN / "baselines_run1.csv")
EXCL = S.load_exclusions()


def est(m, task, p, metric):
    r = EST.get((m, task, p, metric))
    return (float(r["value"]), float(r["lo"]), float(r["hi"])) if r else (None, None, None)


def small(s):
    return "{\\fontsize{8}{9}\\selectfont" + s + "}"


def ci_d(lo, hi):            # interval of a difference: signed
    return small(f"[{sg(lo)}, {sg(hi)}]")


def ci_e(lo, hi):            # interval of an estimate
    return small(f"[{f3(lo)}, {f3(hi)}]")


def pv(p):
    return "$<$.001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1)


def star(m, task, a, b):
    return float(CLU[(m, task, a, b)]["p_perm_holm"]) < 0.05


def delta_cell(m, task, a, b):
    """difference in the task metric, bootstrap CI, star = clustered permutation Holm < .05, bold = star and CI excludes 0"""
    k = "d_" + TASKMET[task][0]
    r = CMP[(m, task, a, b)]
    d, lo, hi = float(r[k]), float(r[k + "_lo"]), float(r[k + "_hi"])
    s = star(m, task, a, b)
    num = sg(d)
    if s and (lo > 0 or hi < 0):
        num = f"\\textbf{{{num}}}"
    return num + ("$^{*}$" if s else "") + " " + ci_d(lo, hi)


def longtable(colspec, caption, labels, header, groups, ncols, needspace=None, keep=True, space=True):
    lab = "".join(f"\\label{{{x}}}" for x in labels)
    out = [f"\\Needspace{{{needspace}\\baselineskip}}" if needspace else "",
           r"\begingroup\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.15}",
           f"\\begin{{longtable}}{{{colspec}}}",
           f"\\caption{{{caption}}}{lab}\\\\",
           r"\toprule", header + r" \\", r"\midrule\endfirsthead",
           f"\\multicolumn{{{ncols}}}{{l}}{{\\small\\textit{{Continued from previous page}}}}\\\\",
           r"\toprule", header + r" \\", r"\midrule\endhead",
           f"\\midrule\\multicolumn{{{ncols}}}{{r}}{{\\small\\textit{{Continued on next page}}}}\\\\\\endfoot",
           r"\bottomrule\endlastfoot"]
    for gi, g in enumerate(groups):
        if gi and space:
            out.append(r"\addlinespace[3pt]")
        for ri, row in enumerate(g):
            end = r" \\*" if keep and ri < len(g) - 1 else r" \\"
            out.append(" & ".join(row) + end)
    out.append(r"\end{longtable}\endgroup")
    return "\n".join(out) + "\n"


def tabular_float(env, colspec, caption, labels, header, body):
    lab = "\n".join(f"\\label{{{x}}}" for x in labels)
    return "\n".join([f"\\begin{{{env}}}[t]", r"\centering",
                      r"\begingroup\scoresize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}",
                      f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule"] + body +
                     [r"\bottomrule", r"\end{tabular}", r"\endgroup", f"\\caption{{{caption}}}", lab,
                      f"\\end{{{env}}}"]) + "\n"


def model_groups(build, models=MODELS):
    return [build(m) for m in models]


def hard_records(m, p, run=1):
    rec = S.load(m, run)
    return [(s, it, rec[("hard", s, p, key)]) for s, key, it in T.item_list("hard", EXCL)]


def error_type(it, r):
    gold = S.gold_sets(it)
    a = S.task_answer("hard", it, r)          # acceptance rules applied (BS-04, SI-01)
    if a is None:
        return "invalid"
    pred = a["violated_rules"]
    if not gold:
        return "correct" if not pred else "false alarm"
    miss, extra = gold.keys() - pred.keys(), pred.keys() - gold.keys()
    if not miss and not extra:
        return "correct" if all(gold[k] == pred[k] for k in gold) else "wrong rows"
    if miss and extra:
        return "mixed"
    return "missed rule" if miss else "extra rule"


ETYPES = ["correct", "false alarm", "extra rule", "missed rule", "mixed", "wrong rows", "invalid"]


# ====================================================================================================== main text
def data_stat():
    frozen = Counter(r["stmt"] for r in csv.DictReader(open(DATA / "FROZEN_00.tsv", encoding="utf-8"), delimiter="\t")
                     if r["kind"] == "TABLE")
    body, tot = [], Counter()
    for s in P.STMTS:
        e = [it for it in P.items("easy", s) if ("easy", s, it["qid"]) not in EXCL]
        md = [it for it in P.items("medium", s) if ("medium", s, it["id"]) not in EXCL]
        hd = [it for it in P.items("hard", s) if ("hard", s, it["id"]) not in EXCL]
        iss = {it["issuer"] for t in ("easy", "medium", "hard") for it in P.items(t, s)}
        k = Counter(len(it.get("per_rule") or {}) for it in hd)
        none = sum(it["answer"] == "NONE" for it in md)
        kd = "/".join(str(k.get(i, 0)) for i in range(3 if s == "SE" else 4)) + ("/--" if s == "SE" else "")
        nr = sum(v["stmt"] == s for v in P.RULES.values())
        body.append(f"{STMT[s]} ({s}) & {nr} & {frozen[s]} & {len(iss)} & {len(e)} & {len(md)} ({none}) & {len(hd)} & "
                    f"{kd} \\\\")
        tot.update(rules=nr, tables=frozen[s], easy=len(e), medium=len(md), none=none, hard=len(hd))
        for i in range(4):
            tot[f"k{i}"] += k.get(i, 0)
    all_iss = {it["issuer"] for s in P.STMTS for t in ("easy", "medium", "hard") for it in P.items(t, s)}
    body.append(f"Total & {tot['rules']} & {tot['tables']:,} & {len(all_iss)} & {tot['easy']:,} & {tot['medium']:,} "
                f"({tot['none']}) & {tot['hard']:,} & {'/'.join(str(tot[f'k{i}']) for i in range(4))} \\\\")
    return tabular_float(
        "table*", "@{}llrrrrrr@{}",
        "Benchmark statistics after the 19 exclusions (Section~\\ref{sec:audit}). Base tables: the corrected corpus. "
        "Issuers: companies in the evaluation sets (the four exemplar companies are excluded). Easy questions are "
        "compliant--violating pairs; Medium includes \\textsc{none}; Hard $k$ is the number of violations (at most two "
        "for SE, which has three rules).",
        ["tab:dataset"],
        "Statement & Rules & \\shortstack{Base\\\\tables} & Issuers & \\shortstack{Easy\\\\questions} & "
        "\\shortstack{Medium\\\\(NONE)} & Hard & Hard $k=0/1/2/3$", body)


def overall_perf():
    cols = [("easy", "bacc"), ("medium", "macro_f1"), ("hard", "step1_bacc"), ("hard", "rules_exact"),
            ("hard", "row_f1"), ("hard", "joint_exact")]
    allv = {c: [est(m, c[0], p, c[1])[0] for m in MODELS for p in MAIN] for c in cols}
    best = {c: bold_max(allv[c]) for c in cols}
    body = []
    for mi, m in enumerate(MODELS):
        if mi:
            body.append(r"\addlinespace[3pt]")
        for pi, p in enumerate(MAIN):
            cells = []
            for c in cols:
                v, lo, hi = est(m, c[0], p, c[1])
                s = f3(v)
                if mi * 3 + pi in best[c]:
                    s = f"\\textbf{{{s}}}"
                if c[1] == "joint_exact":
                    s += " " + ci_e(lo, hi)
                cells.append(s)
            body.append(f"{SHORT[m] if pi == 0 else ''} & {PROTO[p]} & " + " & ".join(cells) + " \\\\")
    b = {r["task"] + "|" + r["baseline"]: r for r in BASE}
    eb, mb = b["easy|always VIOLATED"], next(r for k, r in b.items() if k.startswith("medium|always NONE"))
    hb = b["hard|always NO"]
    body.append(f"Constant & Baseline & {f3(float(eb['bacc']))} & {f3(float(mb['macro_f1']))} & "
                f"{f3(float(hb['step1_bacc']))} & {f3(float(hb['rules_exact']))} & {f3(float(hb['row_f1']))} & "
                f"{f3(float(hb['joint_exact']))} \\\\")
    return tabular_float(
        "table*", "@{}llrrrrrr@{}",
        "Main results, run 1 (Easy $n$=1,860, Medium $n$=1,164, Hard $n$=1,009). Higher is better. Joint exact "
        "requires the accepted rule set and every evidence row to match; row F1 is micro-F1 over rule--row pairs. "
        "Intervals: company-clustered bootstrap, 95\\%. Bold: best per column. The constant baseline always returns "
        "VIOLATED for Easy, NONE for Medium, and NO for Hard.",
        ["tab:main"],
        "Model & Protocol & \\shortstack{Easy\\\\bAcc} & \\shortstack{Medium\\\\Macro-F1} & "
        "\\shortstack{Hard\\\\Step-1 bAcc} & \\shortstack{Rules\\\\exact} & \\shortstack{Row\\\\F1} & "
        "Joint exact [95\\% CI]", body)


def cross_task_main():
    d = {(r["model"], r["protocol"]): r for r in rows(AN / "extra_cross_task_run1.csv") if r["task"] == "medium"}
    body = []
    for mi, m in enumerate(MODELS):
        if mi:
            body.append(r"\addlinespace[3pt]")
        for p in ("zero_shot", "few_shot_cc"):
            r = d[(m, p)]
            body.append(f"{SHORT[m]} & {ABBR[p]} & {r['n']} & {f3(float(r['agreement']))} & "
                        f"{r['single_right_hard_wrong']} & {r['single_wrong_hard_right']} \\\\")
    return tabular_float(
        "table", "@{}llrrrr@{}",
        "Medium vs.\\ Hard on identical tables, run 1. ZS: zero-shot; CC: few-shot + CC. Agreement and correctness "
        "compare violated-rule sets, ignoring Hard evidence rows. Medium only: Medium right, Hard wrong; Hard only: "
        "the reverse; these counts do not exhaust disagreements. Pairs require two valid answers and row-for-row "
        "identical tables, so $n$ varies slightly.",
        ["tab:cross-task-main", "tab:cross"],
        "Model & Prompt & $n$ & Agree & \\shortstack{Medium\\\\only} & \\shortstack{Hard\\\\only}", body)


def cc_components_main():
    comps = [("few_shot_length_control", "length control"), ("few_shot_cause", "cause only"),
             ("few_shot_counterfactual", "counterfactual only")]
    body = []
    for mi, m in enumerate(CONTROL):
        if mi:
            body.append(r"\addlinespace[3pt]")
        for ci, (b, lab) in enumerate(comps):
            body.append(f"{SHORT[m] if ci == 0 else ''} & {lab} & {delta_cell(m, 'medium', 'few_shot_cc', b)} & "
                        f"{delta_cell(m, 'hard', 'few_shot_cc', b)} \\\\")
    return tabular_float(
        "table*", "@{}llP{.31\\linewidth}P{.31\\linewidth}@{}",
        "CC against the length-matched and component controls, run 1. Positive differences favor CC; intervals are "
        "company-clustered bootstrap, 95\\%. $^{*}$: company-clustered permutation test of the task metric, "
        "Holm-adjusted $p<.05$ over 90 comparisons; bold: significant and the interval excludes zero. Easy and the "
        "comparison with few-shot are in Table~\\ref{tab:cc-controls}.",
        ["tab:cc-components-main", "tab:cc"],
        "Model & CC minus control & $\\Delta$ Medium macro-F1 [95\\% CI] & $\\Delta$ Hard joint [95\\% CI]", body)


# ====================================================================================================== appendix
EDITS = {
    "BS-01": ("Change one asset line item (not cash) by 3--15\\%.", "Its subtotals and total assets; only $A=L+E$ breaks."),
    "BS-02": ("Remove the current/non-current split on one side (alternating): blank its subsections, delete its "
              "``total current'' subtotal.", "None."),
    "BS-03": ("Replace ``cash'' in the main cash caption with an ambiguous term (rotated list).", "None."),
    "BS-04": ("Fold retained earnings into the paid-in-capital line under that line's caption.", "Sum preserved."),
    "BS-05": ("Move treasury stock to non-current assets as a positive amount.", "Assets, equity and total L\\&E; still balances."),
    "CF-01": ("Change one operating, investing or financing line (not net income or D\\&A) by 3--15\\%.",
              "Its section subtotal; only the net-change identity breaks."),
    "CF-02": ("Insert ``cash flow from operations per share'' (operating cash flow $\\div$ diluted shares of the same year).",
              "None."),
    "CF-03": ("Replace ``cash (and cash equivalents)'' with ``funds'' in the net-change caption.", "None."),
    "CF-04": ("Move capex, dividends paid or debt repayment to an activity wrong under both U.S.\\ GAAP and IFRS.",
              "Both section subtotals; CF-01 still holds."),
    "CF-05": ("Flip the sign of the depreciation and amortization add-back.", "Not propagated."),
    "SE-01": ("Change one component cell of one transaction row.",
              "Carried down the column; the row total no longer equals its components."),
    "SE-02": ("Delete the net income row(s).", "Not propagated."),
    "SE-03": ("Delete the other comprehensive income row(s).", "Not propagated."),
    "SI-01": ("Move one non-operating income or gain into operating expenses as an expense offset.",
              "Operating expenses and income; pre-tax income unchanged."),
    "SI-02": ("Move the depreciation line from operating expenses to non-operating items.",
              "Operating expenses and income; pre-tax income unchanged."),
    "SI-03": ("Delete the diluted EPS (and diluted share) lines; relabel a combined line ``basic''.", "None."),
    "SI-04": ("Merge the largest descriptively labelled non-operating income line with other income into "
              "``Miscellaneous income, net''.", "Sum preserved."),
    "SI-05": ("Move one unusual or infrequent pre-tax item below the tax line as ``\\ldots, net of tax''.",
              "Subtotals and tax at the effective rate; net income unchanged."),
    "SI-06": ("Relabel amortization of intangibles as ``amortization of goodwill and intangible assets'', or carve "
              "goodwill $\\div$ 40 out of the largest operating expense.", "Operating expenses unchanged."),
}
REASON = {
    "BS-03": "no cash caption among assets", "BS-05": "treasury stock nil in the year",
    "CF-02": "no EPS / share data for the year", "CF-03": "no cash caption in the reconciliation",
    "CF-04": "no capex, dividend or repayment row", "CF-05": "edit changed another validator",
    "SE-02": "no separate net income row", "SE-03": "edit changed another validator; AOCI unchanged",
    "SI-01": "no non-operating gain or income line", "SI-02": "no separate depreciation line",
    "SI-03": "single EPS line, simple capital structure", "SI-04": "no descriptively labelled non-operating income",
    "SI-05": "no material unusual or infrequent item", "SI-06": "no goodwill on the balance sheet",
}


def injection_log():
    return list(csv.DictReader(open(DATA / "injection_summary.tsv", encoding="utf-8"), delimiter="\t"))


def injectors():
    rule_rows, tot = [], [0, 0, 0, 0]
    for r in injection_log():
        rule, base, inj, na, skip = r["rule"], int(r["00_tables"]), int(r["injected"]), int(r["not_applicable"]), int(r["no_clean_edit"])
        assert base == inj + na + skip, rule
        e, p = EDITS[rule]
        rule_rows.append([rule, e, p, str(base - na), str(inj), f"{skip}" + (f" ({REASON[rule]})" if skip else "")])
        for i, x in enumerate((base, na, skip, inj)):
            tot[i] += x
    total = ["Total", "", "", f"{tot[0] - tot[1]:,}", f"{tot[3]:,}", f"{tot[2]}"]
    hdr = "Rule & Edit & Propagation & \\shortstack{Appli-\\\\cable} & Injected & \\shortstack{No accepted edit\\\\(main reason)}"
    return longtable("@{}P{.06\\linewidth}P{.33\\linewidth}P{.24\\linewidth}rrP{.19\\linewidth}@{}",
                     "Single-rule injectors and the injection log. Applicable: base tables on which the rule's validator "
                     "is not \\textsc{na}. Injected: edits that pass all acceptance checks (Section~\\ref{sec:inject}); an "
                     f"applicable table without such an edit is counted with its main logged reason. Of {tot[0]:,} "
                     f"table--rule pairs, {tot[1]} are not applicable, {tot[2]} have no accepted edit and {tot[3]:,} are "
                     "injected; the injected counts sum to the single-violation tables of Table~\\ref{tab:structure}.",
                     ["tab:injectors"], hdr, [rule_rows, [total]], 6, keep=False)


def by_k():
    d = {(r["model"], r["protocol"], int(r["k"])): r for r in rows(AN / "slices_by_k_run1.csv")}
    n = {k: d[(MODELS[0], "zero_shot", k)]["n"] for k in range(4)}
    hdr = "Model & Protocol & " + " & ".join(f"$k={k}$ ({n[k]})" for k in range(4))
    g = model_groups(lambda m: [[SHORT[m], PROTO[p]] + [
        f"\\pairci{{{f3(float(d[(m, p, k)]['joint_exact']))}}}{{[{f3(float(d[(m, p, k)]['joint_exact_lo']))},"
        f"{f3(float(d[(m, p, k)]['joint_exact_hi']))}]}}" for k in range(4)] for p in MAIN])
    return longtable("@{}p{.09\\linewidth}p{.19\\linewidth}*{4}{p{.16\\linewidth}}@{}",
                     "Hard joint exact by the number of violations $k$, run 1, with 95\\% company-clustered bootstrap "
                     "intervals; parentheses give the number of scored tables. At $k=0$ the table is compliant and the "
                     "score is one minus the false-alarm rate.", ["tab:by-k"], hdr, g, 6, needspace=12)


def cc_controls():
    comps = [("few_shot_length_control", "CC $-$ length control"), ("few_shot_cause", "CC $-$ cause only"),
             ("few_shot_counterfactual", "CC $-$ counterfactual only"), ("few_shot", "CC $-$ few-shot")]
    g = [[[SHORT[m], lab] + [delta_cell(m, t, "few_shot_cc", b) for t in ("easy", "medium", "hard")]
          for b, lab in comps] for m in CONTROL]
    return longtable("@{}p{.09\\linewidth}p{.19\\linewidth}p{.22\\linewidth}p{.22\\linewidth}p{.22\\linewidth}@{}",
                     "Paired CC contrasts, run 1, with 95\\% company-clustered bootstrap intervals. Positive values favor "
                     "CC. $^{*}$: company-clustered permutation test of the task metric, Holm-adjusted over 90 "
                     "comparisons, $p<.05$; bold: significant and the interval excludes zero. Test statistics for all 90 "
                     "comparisons are in Tables~\\ref{tab:cmp-easy}--\\ref{tab:cmp-hard}.",
                     ["tab:cc-controls"],
                     "Model & Comparison & $\\Delta$ Easy bAcc & $\\Delta$ Medium Macro-F1 & $\\Delta$ Hard joint",
                     g, 5, needspace=12)


def comparisons(task):
    k, name = TASKMET[task]
    rs = [r for r in rows(AN / "cluster_tests_run1.csv") if r["task"] == task]
    groups = []
    for m in MODELS:
        g = []
        for r in [x for x in rs if x["model"] == m]:
            cm = CMP[(m, task, r["a"], r["b"])]
            d, lo, hi = float(cm["d_" + k]), float(cm["d_" + k + "_lo"]), float(cm["d_" + k + "_hi"])
            st_ = "$^{*}$" if float(r["p_perm_holm"]) < 0.05 else ""
            g.append([SHORT[m], f"{ABBR[r['a']]} $-$ {ABBR[r['b']]}", sg(d) + st_, f"[{sg(lo)}, {sg(hi)}]",
                      pv(float(r["p_perm"])), pv(float(r["p_perm_holm"])), f"{cm['a_only']} / {cm['b_only']}",
                      pv(float(cm["p_holm"]))])
        groups.append(g)
    hdr = (" & & & & \\multicolumn{2}{c}{Clustered perm.} & \\multicolumn{2}{c}{McNemar} \\\\\n"
           "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
           "Model & $a-b$ & $\\Delta$ & 95\\% CI & $p$ & Holm & $a$/$b$ only & Holm")
    return longtable("@{}llrcrrrr@{}",
                     f"{name}: all protocol comparisons of the 90-comparison family, run 1. ZS zero-shot, FS few-shot, CC "
                     "few-shot + CC, C cause only, CF counterfactual only, LN length control. $\\Delta$ and CI: difference "
                     "in the task metric with a paired company-clustered bootstrap interval. Clustered perm.: paired "
                     "permutation test on the metric that swaps the two protocols' answers for whole companies (100,000 "
                     "permutations). McNemar: exact test on per-item correctness; $a$/$b$ only: items only $a$ or only $b$ "
                     "answers correctly. Holm: adjusted over all 90 comparisons. $^{*}$: clustered permutation, Holm "
                     "$p<.05$.", [f"tab:cmp-{task}", f"tab:comparisons-{task}"], hdr, groups, 8)


def errors():
    out, groups = [], []
    for m in MODELS:
        g = []
        for p in ("zero_shot", "few_shot_cc"):
            c = Counter(error_type(it, r) for _, it, r in hard_records(m, p))
            n = sum(c.values())
            out.append(dict(model=m, protocol=p, n=n, **{e: c[e] for e in ETYPES}))
            g.append([SHORT[m], PROTO[p]] + [f"{100 * c[e] / n:.1f}" for e in ETYPES])
        groups.append(g)
    with open(AN / "errors_hard_run1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    hdr = ("Model & Protocol & Correct & \\shortstack{False\\\\alarm} & \\shortstack{Extra\\\\rule} & "
           "\\shortstack{Missed\\\\rule} & Mixed & \\shortstack{Wrong\\\\rows} & Invalid")
    return longtable("@{}llrrrrrrr@{}",
                     "Hard outcomes as percentages of the 1,009 scored tables, run 1; categories are mutually exclusive. "
                     "False alarm: a compliant table reported as violating. Extra rule: every violated rule plus at least "
                     "one other. Missed rule: a strict subset of the violated rules (including answering no violation). "
                     "Mixed: both. Wrong rows: the accepted rule set with at least one wrong evidence set. Invalid: no "
                     "valid JSON answer.", ["tab:errors"], hdr, groups, 9, needspace=12)


def effort():
    lv = rows(AN / "ablation_effort_run1.csv")
    order = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 3}
    groups = []
    for base in MODELS[:4]:
        g = []
        for p in ("zero_shot", "few_shot_cc"):
            for r in sorted([r for r in lv if r["base"] == base and r["protocol"] == p], key=lambda r: order[r["effort"]]):
                g.append([SHORT[base], PROTO[p], r["effort"], f3(float(r["joint_exact"])),
                          f"{int(float(r['med_output_tokens'])):,}", f3(float(r["joint_k3"])), f3(float(r["clean_far"]))])
        groups.append(g)
    hdr = ("Model & Protocol & Effort & Joint exact & \\shortstack{Median output\\\\tokens} & Joint, $k=3$ & "
           "\\shortstack{False-alarm\\\\rate}")
    return longtable("@{}llrrrrr@{}",
                     "Reasoning-effort study on Hard, run 1. Effort names are provider-specific; output tokens include "
                     "thinking. Main settings: medium (Sol, Gemini, Haiku) and high (DeepSeek). False-alarm rate: share "
                     "of the 203 compliant tables flagged.", ["tab:effort"], hdr, groups, 7)


def keyword_easy():
    g = [[r["rule"], r["keyword"], f3(float(r["kw_recall"])), f3(float(r["kw_far"])), f3(float(r["kw_bacc"]))] +
         [f3(float(r[f"{m}_bacc"])) for m in MODELS] for r in rows(AN / "extra_keyword_easy_run1.csv")]
    return longtable("@{}llrrrrrrrr@{}",
                     "Keyword baseline on the six lexical rules (Easy, run 1). The baseline reports a rule when a line "
                     "label contains the word(s) the rule names. Recall, FAR and bAcc are the baseline's; model columns "
                     "give few-shot + CC balanced accuracy. Groups are descriptive, not a matched intervention on "
                     "lexical content.", ["tab:keyword"],
                     "Rule & Keyword & Recall & FAR & bAcc & Sol & Gemini & Haiku & DeepSeek & Llama",
                     [g], 10, needspace=12, keep=False)


def keyword_hard():
    hd = rows(AN / "extra_keyword_hard_run1.csv")
    kw = next(r for r in hd if r["model"] == "keyword baseline")
    groups = [[["Keyword baseline", "--", f3(float(kw["all"])), f3(float(kw["with_lexical"])),
                f3(float(kw["without_lexical"])), "--"]]]
    for m in MODELS:
        groups.append([[SHORT[m], PROTO[r["protocol"]], f3(float(r["all"])), f3(float(r["with_lexical"])),
                        f3(float(r["without_lexical"])),
                        sg(float(r["diff_without_minus_with"])) + " " + ci_d(float(r["lo"]), float(r["hi"]))]
                       for r in hd if r["model"] == m])
    return longtable("@{}llrrrr@{}",
                     "Hard joint exact on tables with and without a lexical violation, run 1, with the company-clustered "
                     "95\\% interval of the difference. Groups differ in composition, so the contrast is descriptive.",
                     ["tab:keyword-hard"],
                     "Model & Protocol & All & With lexical & Without & Without $-$ with [95\\% CI]", groups, 6,
                     needspace=12)


def main_ci(task):
    mets = {"easy": [("easy", "acc", "Accuracy"), ("easy", "bacc", "bAcc"), ("easy", "mcc", "MCC"), ("easy", "far", "FAR")],
            "medium": [("medium", "acc", "Accuracy"), ("medium", "macro_f1", "Macro-F1"), ("medium", "none_f1", "NONE F1"),
                       ("hard", "step1_bacc", "Hard Step-1 bAcc")],
            "hard": [("hard", "rules_exact", "Rules exact"), ("hard", "rule_f1", "Rule F1"), ("hard", "row_f1", "Row F1"),
                     ("hard", "joint_exact", "Joint exact")]}[task]
    groups = []
    for m in MODELS:
        g = []
        for p in P.PROTOCOLS:
            if (m, "easy", p, "acc") not in EST:
                continue
            cells = []
            for t, k, _ in mets:
                v, lo, hi = est(m, t, p, k)
                cells.append(f"\\pairci{{{f3(v)}}}{{[{f3(lo)},{f3(hi)}]}}")
            g.append([SHORT[m], PROTO[p]] + cells)
        groups.append(g)
    what = {"easy": "Easy metrics", "medium": "Medium metrics and Hard detection (Step-1 balanced accuracy)",
            "hard": "Hard metrics"}[task]
    lab = {"easy": "tab:main-ci", "medium": "tab:main-ci-medium", "hard": "tab:main-ci-hard"}[task]
    return longtable("@{}p{.09\\linewidth}p{.19\\linewidth}*{4}{p{.16\\linewidth}}@{}",
                     f"All {what} with 95\\% company-clustered bootstrap intervals, run 1. Each cell shows the estimate "
                     "above its interval. The controls (cause only, counterfactual only, length control) were run for "
                     "Haiku, DeepSeek and Llama only.", [lab],
                     "Model & Protocol & " + " & ".join(h for _, _, h in mets), groups, 6)


def per_rule(m):
    d = {(r["model"], r["protocol"], r["rule"]): r for r in rows(AN / "slices_rules_run1.csv")}
    g = [[rule, f3(float(r["easy_recall"])), f3(float(r["easy_far"])), f3(float(r["hard_recall"])),
          f3(float(r["hard_row_exact"])), f3(float(r["hard_fp_rate"]))]
         for rule in P.RULES for r in [d[(m, "few_shot_cc", rule)]]]
    name = SHORT[m]
    lab = "tab:per-rule" if m == MODELS[0] else f"tab:per-rule-{name.lower()}"
    return longtable("@{}llrrrr@{}",
                     f"{name}: per rule, few-shot + CC, run 1. Easy recall on violating questions and false-alarm rate "
                     "(FAR) on their compliant partners. Hard recall: share of the tables violating the rule on which it "
                     "is named; rows exact: share of those with exactly the gold evidence rows; FP rate: share of the "
                     "statement's Hard tables not violating the rule (including tables where it does not apply) on which "
                     "it is named. All after the acceptance rules.", [lab],
                     "Rule & Easy recall & Easy FAR & Hard recall & Hard rows exact & Hard FP rate", [g], 6,
                     needspace=27, keep=False)


def repeats():
    d = {(r["model"], r["task"], r["protocol"], r["metric"]): r for r in rows(AN / "repeats_run1.csv")}

    def ms(m, t, p, k):
        r = d[(m, t, p, k)]
        return f"{f3(float(r['mean']))} $\\pm$ {f3(float(r['sd']))}"
    g = [[[SHORT[m], PROTO[p], ms(m, "easy", p, "bacc"), ms(m, "medium", p, "macro_f1"), ms(m, "hard", p, "row_f1"),
           ms(m, "hard", p, "joint_exact")] for p in MAIN] for m in CONTROL]
    return longtable("@{}llrrrr@{}",
                     "Mean $\\pm$ standard deviation over three independent runs of the main protocols (Haiku, "
                     "DeepSeek, Llama); all other results use run 1.", ["tab:repeats"],
                     "Model & Protocol & Easy bAcc & Medium F1 & Hard row F1 & Hard joint", g, 6, needspace=12)


def rules_tab():
    g = [[r, v["category"], v["localization"].replace("_", " "), tex(v["text"]), tex(v["applies"]), tex(v["citation"])]
         for r, v in P.RULES.items()]
    return longtable("@{}P{.06\\linewidth}P{.085\\linewidth}P{.075\\linewidth}P{.36\\linewidth}P{.24\\linewidth}P{.14\\linewidth}@{}",
                     "The 19 rules as given to the model, each with its applicability condition (a rule whose condition is "
                     "not met counts as not violated). Evidence: the gold rows of a violation -- \\emph{edited row}: the "
                     "line items the edit changed; \\emph{identity}: all rows of the violated arithmetic identity; "
                     "\\emph{multi row}: all rows changed; \\emph{omission}: none, because the violation removes a line, "
                     "so it is scored at the rule level only. SI-01 and SI-04 have contested boundaries "
                     "(Section~\\ref{sec:audit}).", ["tab:rules"],
                     "Rule & Category & Evidence & Rule text given to the model & Applies when & Source", [g], 6, keep=False)


def sensitivity(task):
    def load(path):
        return {(r["model"], r["task"], r["protocol"]): r for r in rows(path) if r["statement"] == "all"}
    main = {k: v for k, v in load(RC.OUT / "scores_run1.csv").items() if v["parse"] == "strict"}
    sets = [main, load(RC.OUT / "scores_run1_lenient.csv"), load(RC.OUT / "scores_run1_noexcl.csv"),
            load(RC.OUT / "scores_run1_strictgold.csv")]
    k, name = TASKMET[task]
    groups = []
    for m in MODELS:
        g = []
        for p in ("zero_shot", "few_shot_cc"):
            cells = [f3(float(x[(m, task, p)][k])) for x in sets]
            if task == "hard":
                cells.append(f"{100 * max(float(main[(m, t, p)]['inv']) for t in ('easy', 'medium', 'hard')):.1f}")
            g.append([SHORT[m], PROTO[p]] + cells)
        groups.append(g)
    hdr = "Model & Protocol & Main & Lenient & All items & SI-01 strict" + (" & Max invalid (\\%)" if task == "hard" else "")
    cap = (f"{name}: sensitivity to the scoring choices, run 1. Lenient: the last valid JSON object in the reply is "
           "scored. All items: the 19 excluded items included. SI-01 strict: without the two-reading acceptance of SI-01.")
    if task == "hard":
        cap += " Max invalid: largest share of replies without a valid answer over the three tasks."
    lab = {"easy": "tab:sensitivity", "medium": "tab:sensitivity-medium", "hard": "tab:sensitivity-hard"}[task]
    return longtable("@{}llrrrr" + ("r" if task == "hard" else "") + "@{}", cap, [lab], hdr, groups,
                     7 if task == "hard" else 6, needspace=12)


def si01_rows():
    """the designated lines of data/si01_both_readings.tsv, one row per company and line, periods collapsed"""
    lines = [ln.split("\t") for ln in (DATA / "si01_both_readings.tsv").read_text(encoding="utf-8").splitlines()
             if ln and not ln.startswith("#")][1:]
    show = {"Honda": "Honda (AHFC)"}
    groups = {}
    for title, row, item in lines:
        company, period = title.split(" — ", 1)
        groups.setdefault((company, row, item), []).append(period)
    body = []
    for (company, row, item), periods in groups.items():
        years = sorted(int(y) for p in periods for y in re.findall(r"(?:19|20)\d\d", p))
        fy = "FY" if any(re.search(r"(?i)years?\s+ended\s+march", p) for p in periods) else ""
        body.append([show.get(company, company), f"{fy}{years[0]}--{years[-1]}", row, tex(item)])
    return longtable("@{}P{.20\\linewidth}P{.13\\linewidth}P{.055\\linewidth}P{.55\\linewidth}@{}",
                     "SI-01 broad-reading lines on 27 base statements. Row identifiers refer to the listed base statements. "
                     "Acceptance on an injected copy requires a finding tied to a designated line in the displayed table, "
                     "as defined in Appendix~\\ref{app:tasks}.", ["tab:si01-rows", "tab:si01"],
                     "Company & Periods & Row & Designated line", [body], 4, keep=False)


def statement(task):
    sc = [r for r in rows(RC.OUT / "scores_run1.csv") if r["parse"] == "strict"]
    d = {(r["model"], r["task"], r["protocol"], r["statement"]): r for r in sc}
    k, name = TASKMET[task]
    g = model_groups(lambda m: [[SHORT[m], PROTO[p]] + [f3(float(d[(m, task, p, s)][k])) for s in P.STMTS] for p in MAIN])
    cap = f"{name} by statement type, run 1."
    if task == "medium":
        cap += " Macro-F1 is computed within each statement's label set."
    lab = {"easy": ["tab:by-statement-easy"], "medium": ["tab:by-statement-medium"],
           "hard": ["tab:by-statement-hard", "tab:by-statement"]}[task]
    return longtable("@{}llrrrr@{}", cap, lab, "Model & Protocol & BS & CF & SE & SI", g, 6, needspace=23)


def structure():
    injected = Counter()
    for r in injection_log():
        injected[r["rule"][:2]] += int(r["injected"])
    g = []
    for s in P.STMTS:
        tabs = V.parse_md_tables(DATA / "single_rule_violation" / f"{s}_data" / f"{s}-00.md")
        nrow = [len(r) - 1 for _, r in tabs]
        ncol = [len(r[0]) for _, r in tabs if r]
        g.append([f"{STMT[s]} ({s})", str(len(tabs)), f"{st.mean(nrow):.1f}", str(min(nrow)), str(max(nrow)),
                  f"{st.mean(ncol):.1f} ({min(ncol)}--{max(ncol)})", f"{injected[s]:,}"])
    hdr = ("Statement & Tables & \\shortstack{Mean\\\\rows} & Min & Max & \\shortstack{Columns\\\\(range)} & "
           "\\shortstack{Single-violation\\\\tables}")
    return longtable("@{}llrrrrr@{}",
                     "Base tables and accepted single-violation tables by statement. BS and CF tables have four long-form "
                     "fields (section, subsection, line item, value); SI tables have three, with no subsection; SE tables "
                     "have one column per equity component. Single-violation tables: all accepted injections before the "
                     "evaluation sets are drawn (Table~\\ref{tab:injectors}).", ["tab:structure"], hdr, [g], 7,
                     needspace=11, keep=False)


def cost():
    groups, out_rows = [], []
    for m in MODELS:
        rec = S.load(m, 1)
        g = []
        for p in MAIN:
            rs = [r for (t, s_, pp, k), r in rec.items()
                  if t in ("easy", "medium", "hard") and pp == p and r.get("status") in RC.FINAL]
            inp = st.mean((r.get("usage") or {}).get("input") or 0 for r in rs)
            out = st.mean((r.get("usage") or {}).get("output") or 0 for r in rs)
            usd = sum(r.get("cost_usd") or 0 for r in rs)
            out_rows.append(dict(model=m, protocol=p, calls=len(rs), mean_input=inp, mean_output=out,
                                 usd_per_1k_calls=1000 * usd / len(rs), usd=usd))
            g.append([SHORT[m], PROTO[p], f"{len(rs):,}", f"{inp:,.0f}", f"{out:,.0f}", f"{1000 * usd / len(rs):.2f}",
                      f"{usd:.2f}"])
        groups.append(g)
    with open(AN / "usage_cost_run1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    return longtable("@{}llrrrrr@{}",
                     "Provider-reported usage and cost of the main runs, pooled over the three tasks. Calls: all 4,052 "
                     "items (1,870 Easy, 1,168 Medium, 1,014 Hard), including the 19 excluded from scoring. Output tokens "
                     "include thinking; cached input is billed at the cache price.", ["tab:cost"],
                     "Model & Protocol & Calls & Mean input & Mean output & \\$/1k calls & Total \\$", groups, 7)


def contamination_cutoff():
    rs = [r for r in rows(AN / "extra_contamination_run1.csv") if r.get("n_before")]
    g = [[r["task"].capitalize(), PROTO[r["protocol"]], f"{f3(float(r['before']))} ({r['n_before']})",
          f"{f3(float(r['after']))} ({r['n_after']})",
          sg(float(r["stratified_diff"])) + " " + ci_d(float(r["lo"]), float(r["hi"]))] for r in rs]
    return longtable("@{}llrrr@{}",
                     "Llama 3.3 70B (training cutoff December 2023): periods made public before vs.\\ after the cutoff, "
                     "run 1. Easy and Medium use accuracy; Hard uses joint exact. A period is taken to be public three "
                     "months after it ends; 2023 periods ending January--September are left out. The contrast is "
                     "stratified by statement type and by rule (Easy), answer (Medium) or number of violations (Hard), so "
                     "it need not equal the difference of the unadjusted means; intervals are company-clustered. These "
                     "comparisons cannot rule out contamination.", ["tab:contamination"],
                     "Task & Protocol & Before ($n$) & After ($n$) & Stratified after $-$ before [95\\% CI]", [g], 5,
                     needspace=12, keep=False)


def contamination_year():
    rs = [r for r in rows(AN / "extra_contamination_run1.csv") if not r.get("n_before")]
    groups = []
    for m in MODELS:
        groups.append([[SHORT[m], PROTO[r["protocol"]], f3(float(r["year <=2021"])), f3(float(r["year 2022"])),
                        f3(float(r["year >=2023"])), sg(float(r["raw_diff"])),
                        sg(float(r["stratified_diff"])) + " " + ci_d(float(r["lo"]), float(r["hi"]))]
                       for r in rs if r["model"] == m and r["protocol"] in ("zero_shot", "few_shot_cc")])
    return longtable("@{}llrrrrr@{}",
                     "Hard joint exact by fiscal year of the period, run 1. Raw: unadjusted difference between the newest "
                     "and oldest periods; Stratified: the same difference stratified by statement type and number of "
                     "violations, with a company-clustered 95\\% interval. Balance sheets cover only the two latest "
                     "fiscal years, so raw differences mostly reflect composition. These comparisons cannot rule out "
                     "contamination.", ["tab:contamination-year"],
                     "Model & Protocol & $\\le$2021 & 2022 & $\\ge$2023 & Raw $\\ge$2023 $-$ $\\le$2021 & Stratified [95\\% CI]",
                     groups, 7, needspace=12)


def cross_task():
    rs = rows(AN / "extra_cross_task_run1.csv")
    groups = []
    for t in ("easy", "medium"):
        for m in MODELS:
            groups.append([[t.capitalize(), SHORT[m], PROTO[r["protocol"]], r["n"], f3(float(r["agreement"])),
                            r["single_right_hard_wrong"], r["single_wrong_hard_right"]]
                           for r in rs if r["task"] == t and r["model"] == m])
    hdr = ("Task & Model & Protocol & $n$ & Agreement & \\shortstack{Task right,\\\\Hard wrong} & "
           "\\shortstack{Task wrong,\\\\Hard right}")
    return longtable("@{}llrrrrr@{}",
                     "Agreement between a model's Easy or Medium answer and its Hard answer on the identical table, run 1. "
                     "Easy: the Hard answer restricted to the queried rule; Medium: violated-rule sets compared, Hard "
                     "evidence rows ignored. Pairs: items whose table is row-for-row identical to a Hard table and both "
                     "answers are valid, so $n$ varies slightly. The last two columns count pairs where exactly one task "
                     "is right; they do not exhaust disagreements.", ["tab:cross-task"], hdr, groups, 7, space=False)


def models_table():
    days = sorted({r["time"][:10] for m in MODELS for k in (1, 2, 3) if S.has_records(m, k)
                   for r in S.load(m, k).values() if r["task"] in P.TASKS and r.get("time")})
    d0, d1 = days[0].split("-"), days[-1].split("-")
    month = {"12": "December"}.get(d1[1], d1[1])
    span = f"{int(d0[2])}--{int(d1[2])} {month} {d1[0]}"
    return r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llllll}
\toprule
Model & API identifier & Access (serving, precision) & Reasoning setting (main) & Sampling & Max output \\
\midrule
GPT-6.2 Sol & \texttt{gpt-6.2-sol} & OpenAI API & \texttt{reasoning\_effort} medium & provider default & 16,000 \\
Gemini 4 Hydrogen & \texttt{gemini-4-hydrogen} & Google Gemini API & \texttt{thinking\_level} medium & provider default & 16,000 \\
Claude Haiku 5.5 & \texttt{claude-haiku-5-5} & Anthropic API & adaptive thinking, effort medium & provider default & 16,000 \\
DeepSeek V4.1 Flash & \texttt{deepseek/deepseek-v4.1-flash-1017} & OpenRouter $\rightarrow$ DeepInfra, FP8, no fallback & reasoning effort high (default) & default; seed = run & 16,000 \\
Llama 3.3 70B & \texttt{meta-llama/llama-3.3-70b-instruct} & OpenRouter $\rightarrow$ Parasail, FP8, no fallback & -- & temperature 0; seed = run & 2,048 \\
\bottomrule
\end{tabular}
\caption{Models and inference settings. Main runs were executed """ + span + r"""; every released record carries its
timestamp, the provider-reported model version and the hash of its exact prompt. Effort-ablation settings are listed
in Table~\ref{tab:effort}.}
\label{tab:models}
\end{table*}
"""


DECOYS = [
    ("BS-03", "lexical", "``Cash and cash equivalents'' $\\rightarrow$ ``Cash, cash equivalents and restricted cash'' (tables "
     "without a separate restricted-cash line)", "Precise ASC 230 terminology for cash (ASC 230-10-45-4)."),
    ("BS-04", "presentation", "``Retained earnings'' $\\rightarrow$ ``Reinvested earnings''",
     "Still a separately captioned retained-earnings component (S-X 210.5-02.30); the caption used by The Coca-Cola Company."),
    ("CF-03", "lexical", "An investing purchase of securities or investments gains ``, including mutual funds''",
     "``Funds'' names an investment; the rule concerns how cash and its changes are described."),
    ("SI-03", "presentation", "Equal basic and diluted EPS merged into one ``basic and diluted'' line",
     "A single line is acceptable when the two amounts are equal (ASC 260-10-45-2)."),
    ("SI-05", "lexical", "An equity-method or discontinued-operations line below the tax line gains ``, net of tax''",
     "These items are presented net of tax (ASC 323-10-45-1, 205-20-45-3), as SI-05's applicability text states."),
    ("SI-06", "lexical", "``Goodwill impairment'' carved out of the largest general operating-expense line (2--8\\% of the "
     "balance-sheet goodwill; total unchanged)", "Goodwill is tested for impairment, not amortized; an impairment loss is a "
     "separate line (ASC 350-20-35-1, 350-20-45-2)."),
]


def decoys():
    n = Counter(it["decoy"]["mimics"] for s in ("BS", "CF", "SI") for it in P.items("nearmiss", s))
    body = "\n".join(f"{r} & {cue} & {edit} & {why} & {n[r]} \\\\" for r, cue, edit, why in DECOYS)
    return r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llp{5.2cm}p{5.6cm}r}
\toprule
Mimics & Cue & Compliant edit & Why it is compliant & Tables \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Decoys of the near-miss set, each applied to a compliant table of the main Hard set. Every decoy leaves all
validator statuses and footing checks of the original unchanged, so the gold answer remains ``no violation''.}
\label{tab:decoys}
\end{table*}
"""


def nearmiss():
    res = rows(AN / "nearmiss_run1.csv")
    grp = {(r["model"], r["protocol"], r["group"]): r for r in rows(AN / "nearmiss_groups_run1.csv")}
    gn = {r["group"]: r["n"] for r in grp.values()}
    f = lambda x: f"{float(x):.3f}".replace("0.", ".", 1) if abs(float(x)) < 1 else f"{float(x):.3f}"  # noqa: E731
    sgn = lambda x: ("+" if float(x) >= 0 else "-") + f(abs(float(x)))  # noqa: E731
    body, last = [], None
    for r in res:
        if last and last != r["model"]:
            body.append("\\midrule")
        name = SHORT[r["model"]] if last != r["model"] else ""
        last = r["model"]
        stars = "$^{*}$" if float(r["p_holm"]) < 0.05 else ""
        g = lambda k: (sgn(grp[(r["model"], r["protocol"], k)]["diff"]) if (r["model"], r["protocol"], k) in grp  # noqa: E731
                       else "--")
        body.append(f"{name} & {ABBR[r['protocol']]} & {f(r['correct_original'])} & {f(r['correct_decoy'])} & "
                    f"{sgn(r['diff'])}{stars}\\,{{\\tiny[{sgn(r['diff_lo'])}, {sgn(r['diff_hi'])}]}} & "
                    f"{f(r['named_mimic_decoy'])} & {g('lexical')} & {g('presentation')} & {g('all_but_BS-04')} \\\\")
    orig = max(float(r["named_mimic_original"]) for r in res)
    return r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccccccc}
\toprule
 & & \multicolumn{4}{c}{All """ + res[0]["n"] + r""" pairs (pre-specified)} & \multicolumn{3}{c}{$\Delta$ by kind of cue (post hoc)} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}
 & & & & & Names & Lexical & Presentation & Without BS-04 \\
Model & Prompt & Original & Decoy & $\Delta$ [95\% CI] & rule & ($n$=""" + gn["lexical"] + r""") & ($n$=""" + gn["presentation"] + \
        r""") & ($n$=""" + gn["all_but_BS-04"] + r""") \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{Near-miss tables (run 1): share of compliant tables answered correctly (no violation reported) on the unedited
original and on its decoy version, the paired difference with a company-clustered 95\% interval, and the share of decoy
answers naming the rule the decoy mimics (0--""" + f(orig) + r""" on the originals). $^{*}$: paired company-clustered permutation test,
Holm-adjusted over the 15 model--prompt tests, $p<.05$. Lexical decoys: BS-03, CF-03, SI-05, SI-06; presentation decoys:
BS-04, SI-03 (Table~\ref{tab:decoys}). The keyword baseline flags every CF-03 and SI-05 decoy.}
\label{tab:nearmiss}
\end{table*}
"""


def bs02():
    d = {(r["model"], r["protocol"]): r for r in rows(AN / "bs02_sensitivity_run1.csv")}
    body = []
    for m in MODELS:
        cells = []
        for pr in MAIN:
            cells += [f3(float(d[(m, pr)]["strict"])), f3(float(d[(m, pr)]["relaxed"]))]
        body.append(SHORT[m] + " & " + " & ".join(cells) + " \\\\")
    n = next(iter(d.values()))["n"]
    return r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{ZS} & \multicolumn{2}{c}{FS} & \multicolumn{2}{c}{CC} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Strict & Loose & Strict & Loose & Strict & Loose \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\caption{Hard joint exact (run 1, """ + f"{int(n):,}" + r""" tables) under two BS-02 evidence conventions. Strict (used
throughout): the gold rows are the rows the edit moved. Loose: an answer that lists every moved row plus further rows of
the same unclassified side (same section, no subsection) is also accepted. All other scoring is unchanged.}
\label{tab:bs02}
\end{table}
"""


PREAMBLE = r"""% Packages and macros used by the tables in this folder.
\usepackage{booktabs,longtable,array,needspace,xcolor}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\pairci}[2]{\begin{tabular}[c]{@{}c@{}}#1\\[-1pt]{\fontsize{8}{9}\selectfont #2}\end{tabular}}
\newcommand{\scoresize}{\fontsize{9}{11}\selectfont}
"""

BUILD = {
    # main text
    "data_stat": data_stat, "overall_perf": overall_perf, "cross_task_main": cross_task_main,
    "cc_components_main": cc_components_main,
    # appendix
    "structure": structure, "rules": rules_tab, "injectors": injectors, "si01_rows": si01_rows, "models": models_table,
    "decoys": decoys, "nearmiss": nearmiss, "main_ci_easy": lambda: main_ci("easy"),
    "main_ci_medium": lambda: main_ci("medium"), "main_ci_hard": lambda: main_ci("hard"), "by_k": by_k,
    "errors": errors, "cc_controls": cc_controls, "comparisons_easy": lambda: comparisons("easy"),
    "comparisons_medium": lambda: comparisons("medium"), "comparisons_hard": lambda: comparisons("hard"),
    "effort": effort, "statement_easy": lambda: statement("easy"), "statement_medium": lambda: statement("medium"),
    "statement_hard": lambda: statement("hard"), "per_rule_sol": lambda: per_rule("gpt-6.2-sol"),
    "per_rule_gemini": lambda: per_rule("gemini-4-hydrogen"), "per_rule_haiku": lambda: per_rule("claude-haiku-5-5"),
    "per_rule_deepseek": lambda: per_rule("deepseek-v4.1-flash"), "repeats": repeats,
    "sensitivity_easy": lambda: sensitivity("easy"), "sensitivity_medium": lambda: sensitivity("medium"),
    "sensitivity_hard": lambda: sensitivity("hard"), "bs02_sensitivity": bs02, "keyword_easy": keyword_easy,
    "keyword_hard": keyword_hard, "contamination_cutoff": contamination_cutoff,
    "contamination_year": contamination_year, "cross_task": cross_task, "cost": cost,
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preamble.tex").write_text(PREAMBLE, encoding="utf-8", newline="\n")
    for name, fn in BUILD.items():
        (OUT / f"{name}.tex").write_text(fn(), encoding="utf-8", newline="\n")
        print("wrote", OUT / f"{name}.tex")


if __name__ == "__main__":
    main()
