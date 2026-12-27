#!/usr/bin/env python3
"""
prompts.py -- prompts for the three FinRule-Bench tasks (Easy rule verification, Medium rule identification,
Hard joint rule diagnosis) under every prompting protocol.

Template (identical for every model; the protocols differ ONLY in the example block)
  system    one sentence, auditor role
  user      task instruction (paper Section 3 definitions) + rule(s) from the registry (text + applicability, registry
            order) + [examples] + the test table (as in the released file, plus a Row column R1..Rn) + output format
  Everything above the test table is a fixed prefix for a (task, statement[, rule], protocol) -> prompt caching.

Outputs requested
  Easy    {"label": "COMPLIANT" | "VIOLATED"}
  Medium  {"violated_rule": "<rule id>" | "NONE"}
  Hard    {"violation": "YES" | "NO", "violated_rules": {"<rule id>": ["R<n>", ...]}}   (Step 1, Step 2 + rows)

Protocols
  zero_shot                no examples
  few_shot                 example tables + correct answers
  few_shot_cc              + CAUSE and COUNTERFACTUAL lines (the paper's causal-counterfactual protocol)
  few_shot_cause           + CAUSE only                        (ablation)
  few_shot_counterfactual  + COUNTERFACTUAL only               (ablation)
  few_shot_length_control  + a NOTE of the same token length with no causal content (row labels in order)

Examples: real tables of the held-out issuers only (data/splits/heldout_issuers.tsv), full tables (the test input
format), validator-labelled. Easy: per rule a minimal pair (a held-out table and its own single-violation version).
Medium: per statement one single-violation table per rule + one compliant table. Hard: per statement a compliant, a
1-, a 2- and a 3-violation table (SE: 0 / 1 / 2) covering every rule. Shortest eligible tables, distinct company-periods,
issuers spread; order fixed by a seeded shuffle.

CAUSE lines are filled from the table (validator evidence rows). COUNTERFACTUAL lines are the exact difference between
the example and a real benchmark table that differs from it in that one rule only (violated example -> the table without
that violation; compliant example -> its single-violation version); the difference is re-applied to reproduce that
table and the validator confirms the stated outcome.

Outputs: data/prompts/<task>/<S>.templates.json  ({protocol: {key: {system, user}}}, key = rule for Easy, else "all";
         the test table replaces {{TABLE}}), data/prompts/exemplars.json, results/logs/prompt_stats.txt,
         results/logs/prompt_review.md.  API for the runner: items(task, stmt), prompt(task, stmt, protocol, item).
Check: python code/prompts.py --check
"""
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import companies as C  # noqa: E402
import inject as I  # noqa: E402
import validators as V  # noqa: E402
from validators import render  # noqa: E402
from compose_multi import instance_id  # noqa: E402
from rules import RULES, RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D2 = ROOT / "data"
SINGLE, MULTI, OUT = D2 / "single_rule_violation", D2 / "multi_rule_violation", D2 / "prompts"
HELDOUT = D2 / "splits" / "heldout_issuers.tsv"
SEED = "finrule-v2-prompts"
STMTS = ("BS", "CF", "SE", "SI")
TASKS = ("easy", "medium", "hard")
PROTOCOLS = {"zero_shot": None, "few_shot": (), "few_shot_cc": ("cause", "counterfactual"),
             "few_shot_cause": ("cause",), "few_shot_counterfactual": ("counterfactual",),
             "few_shot_length_control": ("note",)}
MAIN = ("zero_shot", "few_shot", "few_shot_cc")
STMT_NAME = {"BS": "balance sheet", "CF": "cash flow statement", "SE": "statement of stockholders' equity",
             "SI": "income statement"}
FORBIDDEN = re.compile(r"inject|perturb|synthetic|corrupt|tamper|ground.truth|validator|benchmark|modified", re.I)

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("o200k_base")
    ntok = lambda s: len(_ENC.encode(s))  # noqa: E731
except Exception:  # pragma: no cover
    ntok = lambda s: max(1, len(s) // 4)  # noqa: E731

# ------------------------------------------------------------------ fixed text
SYSTEM = "You are a financial auditor. You check financial statement tables against accounting rules."
NA_LINE = "A rule whose applicability condition is not met is not violated."
ROW_LINE = "Each table row has an identifier (R1, R2, ...) in the first column."
TASK_TEXT = {
    "easy": "Rule verification. Decide whether the {name} table below complies with the accounting rule.",
    "medium": ("Rule identification. The {name} table below violates at most one of the accounting rules listed. "
               "Identify the violated rule, or answer NONE if the table complies with all of them."),
    "hard": ("Joint rule diagnosis. Check the {name} table below against all of the accounting rules listed.\n"
             "Step 1: decide whether the table violates any of the rules.\n"
             "Step 2: if it does, identify every violated rule and, for each one, the rows that show the violation: "
             "the line item(s) that break the rule; for an arithmetic relationship that does not hold, the rows that "
             "make up that relationship; for a required line item that is missing, an empty list."),
}
OUTPUT_TEXT = {
    "easy": 'Answer with a JSON object only, either {"label": "COMPLIANT"} or {"label": "VIOLATED"}.',
    "medium": ('Answer with a JSON object only: {"violated_rule": "<rule id>"}, or {"violated_rule": "NONE"} if no rule '
               'is violated.'),
    "hard": ('Answer with a JSON object only: {"violation": "YES", "violated_rules": {"<rule id>": ["R<n>", ...], ...}} '
             'if any rule is violated, or {"violation": "NO", "violated_rules": {}} if none is.'),
}
EX_HEAD = "Examples (tables of other companies, with their correct answers):"
NA_TEXT = {"BS-02": "the balance sheet is not classified into current and non-current items",
           "BS-05": "the table reports no treasury stock",
           "CF-01": "the table reports no net change in cash",
           "CF-04": "the table reports no capital expenditures, dividends paid or debt repayments",
           "CF-05": "the table reports no depreciation or amortization add-back under the indirect method",
           "SE-03": "the AOCI balance does not change during the period",
           "SI-02": "the table presents no separate depreciation line",
           "SI-03": "the entity presents a single EPS figure or no EPS"}


# ------------------------------------------------------------------ data
def heldout():
    return {l.split("\t")[0] for l in HELDOUT.read_text(encoding="utf-8").splitlines()[1:] if l.strip()}


class Data:
    def __init__(self):
        T = I.load_00()
        self.order = {s: [t.title for t in T[s]] for s in STMTS}
        self.T00 = {s: {t.title: t.rows for t in T[s]} for s in STMTS}
        self.M = C.table_company()
        self.H = heldout()
        self.single, self.pool = {}, {}
        for s in STMTS:
            for r in RULES_BY_STMT[s]:
                man = {e["table"]: e for e in json.loads((SINGLE / f"{s}_data" / f"{r}.manifest.json").read_text(encoding="utf-8"))}
                self.single[(s, r)] = {h: (rows, man[h]) for h, rows in V.parse_md_tables(SINGLE / f"{s}_data" / f"{r}.md")}
            man = {e["header"]: e for e in json.loads((MULTI / s / f"{s}-MULTI.manifest.json").read_text(encoding="utf-8"))}
            for h, rows in V.parse_md_tables(MULTI / s / f"{s}-MULTI.md"):
                e = man[h]
                self.pool[(s, e["table"], frozenset(e["rules"]))] = (rows, e)

    def issuer(self, s, title):
        return C.issuer(self.M[(s, title)])

    def heldout_titles(self, s):
        return [t for t in self.order[s] if self.issuer(s, t) in self.H]

    def version(self, s, title, rules):
        """(rows, {rule: evidence_rows}) of the table with exactly `rules` violated, or None."""
        rules = frozenset(rules)
        if not rules:
            return self.T00[s][title], {}
        if len(rules) == 1:
            (r,) = rules
            x = self.single[(s, r)].get(title)
            return (x[0], {r: x[1]["evidence_rows"]}) if x else None
        x = self.pool.get((s, title, rules))
        return (x[0], {r: x[1]["per_rule"][r]["evidence_rows"] for r in rules}) if x else None


@lru_cache(None)
def _status(s, key):
    rows = json.loads(key)
    return {r: V.VALIDATORS[r](rows) for r in RULES_BY_STMT[s]}


def status(s, rows):
    return _status(s, json.dumps(rows))


def fails(s, rows):
    return frozenset(r for r, v in status(s, rows).items() if v.status == "FAIL")


# ------------------------------------------------------------------ table helpers
def item_col(rows):
    for name in ("Item", "Line Item"):
        if name in rows[0]:
            return rows[0].index(name)
    return 0


def val_col(rows):
    return rows[0].index("Value") if "Value" in rows[0] else None


def show(s, header, rows):
    rr = [["Row"] + rows[0]] + [[f"R{i}"] + r for i, r in enumerate(rows[1:], 1)]
    return render(s, header, rr).rstrip("\n")


def join_and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def ranges(ids):
    ids, out, k = sorted(ids), [], 0
    while k < len(ids):
        j = k
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(f"R{ids[k]}" if j == k else f"R{ids[k]}-R{ids[j]}")
        k = j + 1
    return join_and(out)


def ref(rows, i, value=False):
    s = f"R{i} '{rows[i][item_col(rows)]}'"
    vc = val_col(rows)
    if value and vc is not None and rows[i][vc]:
        s += f" ({rows[i][vc]})"
    return s


def refs(rows, ids, value=False, cap=4):
    ids = sorted(ids)
    if len(ids) > cap:
        return ranges(ids)
    return join_and(ref(rows, i, value) for i in ids)


def be(ids):
    return "is" if len(ids) == 1 else "are"


def q(x):
    return x if V.num(x) is not None else (f"'{x}'" if x else "blank")


# ------------------------------------------------------------------ difference between two versions of a table
def diff(a, b):
    """Operations turning table a into table b (data-row indices of a, 1-based)."""
    A, B = [tuple(r) for r in a[1:]], [tuple(r) for r in b[1:]]
    ic = item_col(a)
    ops, adds = [], []
    SM = lambda x, y: difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()  # noqa: E731
    for tag, i1, i2, j1, j2 in SM(A, B):
        if tag == "equal":
            continue
        # inside a changed block, align rows by line-item label so value edits stay in place
        for t2, a1, a2, b1, b2 in SM([x[ic].lower() for x in A[i1:i2]], [x[ic].lower() for x in B[j1:j2]]):
            if a2 - a1 == b2 - b1:
                for k in range(a2 - a1):
                    ia, jb = i1 + a1 + k, j1 + b1 + k
                    if A[ia] != B[jb]:
                        ops.append(("change", ia + 1, A[ia], B[jb], None, jb))
                continue
            ops += [("remove", i1 + a1 + k + 1, A[i1 + a1 + k], None, None, None) for k in range(a2 - a1)]
            adds += [("add", None, None, B[j1 + b1 + k], i1 + a1, j1 + b1 + k) for k in range(b2 - b1)]
    out, used = [], set()
    for o in ops:
        if o[0] == "remove":
            m = next((k for k, x in enumerate(adds) if k not in used and x[3][ic].lower() == o[2][ic].lower()), None)
            if m is not None:
                used.add(m)
                out.append(("move", o[1], o[2], adds[m][3], adds[m][4], adds[m][5]))
                continue
        out.append(o)
    return out + [x for k, x in enumerate(adds) if k not in used]


def apply(a, ops):
    A = [list(r) for r in a[1:]]
    drop = {o[1] for o in ops if o[0] in ("remove", "move")}
    repl = {o[1]: list(o[3]) for o in ops if o[0] == "change"}
    after = defaultdict(list)
    for o in ops:
        if o[0] in ("add", "move"):
            after[o[4]].append((o[5], list(o[3])))
    out = [r for _, r in sorted(after[0])]
    for i, r in enumerate(A, 1):
        if i not in drop:
            out.append(repl.get(i, r))
        out += [x for _, x in sorted(after[i])]
    return [list(a[0])] + out


def describe(a, ops):
    """Conditional clauses ('R5 ... had Value 4060 instead of 3457') for the ops on the shown table a."""
    H, ic = a[0], item_col(a)
    groups, clauses = defaultdict(list), []
    for o in ops:
        kind, i, old, new = o[0], o[1], o[2], o[3]
        if kind == "change":
            cols = [j for j in range(len(H)) if j < len(old) and j < len(new) and old[j] != new[j]]
            if len(cols) == 1 and cols[0] != ic:
                j = cols[0]
                groups[(H[j], old[j], new[j])].append(i)
                continue
            parts = []
            for j in cols:
                parts.append(f"read '{new[j]}' instead of '{old[j]}'" if j == ic else f"had {H[j]} {q(new[j])} instead of {q(old[j])}")
            clauses.append(f"R{i} '{old[ic]}' " + join_and(parts))
        elif kind == "remove":
            groups[("__remove__",)].append(i)
        elif kind == "add":
            where = f"after R{o[4]}" if o[4] else "at the top"
            clauses.append(f"the line '{' | '.join(new)}' were reported {where}")
        elif kind == "move":
            where = f"after R{o[4]}" if o[4] else "at the top"
            clauses.append(f"R{i} '{old[ic]}' were reported as '{' | '.join(new)}' {where} instead")
    for key, ids in groups.items():
        if key == ("__remove__",):
            clauses.append(f"{refs(a, ids)} were not reported")
            continue
        col, old, new = key
        if len(ids) == 1:
            clauses.append(f"{ref(a, ids[0])} had {col} {q(new)} instead of {q(old)}")
        else:
            clauses.append(f"{refs(a, ids)} had {col} {q(new)} instead of {q(old)}")
    return join_and(clauses)


def touched(ops):
    return sorted({o[1] for o in ops if o[0] in ("change", "remove", "move")})


# ------------------------------------------------------------------ CAUSE sentences (after "because")
def _f(rows, ids, rx):
    return [i for i in ids if re.search(rx, rows[i][item_col(rows)], re.I)]


def cause_violated(s, r, rows, ev):
    R = lambda ids, v=False: refs(rows, ids, v)  # noqa: E731
    ic = item_col(rows)
    if r in ("BS-03", "CF-03") and ev:
        return f"{R(ev)} {'describes' if len(ev) == 1 else 'describe'} cash with an ambiguous term"
    if r == "BS-03":
        return "no asset line is described as cash"
    if r == "BS-01":
        return f"the balance-sheet identity does not hold across {R(ev, True)}"
    if r == "BS-02":
        return f"{R(ev)} {be(ev)} not classified into current and non-current categories"
    if r == "BS-04":
        return ("no line in equity is captioned as retained earnings or accumulated deficit"
                + (f" (see {R(ev, True)})" if ev else ""))
    if r == "BS-05":
        where = "among assets" if all(rows[i][0].lower().startswith("asset") for i in ev) else "as a positive amount in equity"
        return f"treasury stock {R(ev, True)} is reported {where} instead of as a deduction within equity"
    if r == "CF-01":
        return ("net cash from operating, investing and financing activities plus the exchange-rate effect does not "
                f"equal the net change in cash: {refs(rows, ev, True, 6)}")
    if r == "CF-02":
        return f"{R(ev)} {'reports' if len(ev) == 1 else 'report'} an amount of cash flow per share"
    if r == "CF-04":
        parts = []
        for i in ev:
            exp = "investing" if V.R_CAPEX.search(rows[i][ic]) else "financing"
            parts.append(f"{ref(rows, i)} is classified under '{rows[i][0]}' although it belongs to {exp} activities")
        return join_and(parts)
    if r == "CF-05":
        return f"{R(ev, True)} {be(ev)} deducted from net income instead of being added back"
    if r == "SE-01":
        return f"in {R(ev)} the component columns do not add up to the total column"
    if r == "SE-02":
        return "no row shows net income (loss) for the period as a change to retained earnings"
    if r == "SE-03":
        return "the AOCI balance changes during the period, but no row shows other comprehensive income (loss)"
    if r == "SI-01":
        return f"{R(ev)} {'is a non-operating item' if len(ev) == 1 else 'are non-operating items'} included in operating expenses"
    if r == "SI-02":
        return f"depreciation ({R(ev)}) is presented as a non-operating item"
    if r == "SI-03":
        basic = _f(rows, range(1, len(rows)), r"basic")
        return f"basic EPS is presented ({R(basic)}) but diluted EPS is not" if basic else "diluted EPS is not presented"
    if r == "SI-04":
        return f"{R(ev)} {'reports' if len(ev) == 1 else 'report'} income under a miscellaneous caption instead of a descriptive line item"
    if r == "SI-05":
        return f"{R(ev)} {be(ev)} presented net of income taxes within income from continuing operations"
    if r == "SI-06":
        return f"{R(ev)} {'reports' if len(ev) == 1 else 'report'} goodwill amortization"
    raise KeyError(r)


GENERIC_HOLDS = {
    "BS-01": "total assets equal total liabilities plus equity", "BS-02": "assets and liabilities are classified into current and non-current categories",
    "BS-03": "cash is described with a precise term", "BS-04": "retained earnings are a separately captioned component of equity",
    "BS-05": "treasury stock is deducted within equity", "CF-01": "the activity totals and the exchange-rate effect add up to the net change in cash",
    "CF-02": "no line reports an amount of cash flow per share", "CF-03": "cash is described with precise terms",
    "CF-04": "capital expenditures, dividends paid and debt repayments are in the correct activities",
    "CF-05": "depreciation and amortization are added back to net income", "SE-01": "every row's components add up to its total column",
    "SE-02": "net income for the period is shown as a change to retained earnings",
    "SE-03": "other comprehensive income is shown as a change to AOCI", "SI-01": "no non-operating item is included in operating expenses",
    "SI-02": "depreciation is included in operating expenses", "SI-03": "basic and diluted EPS are presented",
    "SI-04": "other income is stated in descriptively labelled line items", "SI-05": "no item is presented net of income taxes",
    "SI-06": "no goodwill amortization expense is reported"}


def cause_holds(s, r, rows, rel):
    """rel: rows of the shown (compliant) table that the counterfactual for r touches (may be empty)."""
    R = lambda ids, v=False: refs(rows, ids, v)  # noqa: E731
    ic = item_col(rows)
    filt = {"BS-03": r"cash", "BS-04": V.R_RE.pattern, "BS-05": V.R_TS.pattern, "CF-03": r"cash",
            "CF-04": "|".join(x.pattern for x in (V.R_CAPEX, V.R_DIVPAID, V.R_DEBTREP)), "CF-05": V.R_DA.pattern,
            "SI-02": r"depreciation", "SI-05": r"."}
    if r in filt:
        rel = _f(rows, rel, filt[r]) or rel
    if r == "SI-01":
        rel = [i for i in rel if rows[i][0].lower() != "operating expenses" and V.R_NONOP.search(rows[i][ic])] or rel
    if r == "SI-03":
        rel = _f(rows, range(1, len(rows)), r"basic|dilut")
    if r in ("CF-02", "SI-06") or not rel:
        return GENERIC_HOLDS[r]
    if r == "BS-01":
        return f"the balance-sheet identity holds across {R(rel, True)}"
    if r == "BS-02":
        return f"assets and liabilities are classified into current and non-current categories (e.g. {R(rel[:3])})"
    if r in ("BS-03", "CF-03"):
        return f"{R(rel[:2])} {'describes' if len(rel[:2]) == 1 else 'describe'} cash with a precise term"
    if r == "BS-04":
        return f"{R(rel[:1])} presents retained earnings as a separately captioned component of equity"
    if r == "BS-05":
        return f"treasury stock {R(rel[:1], True)} is deducted within stockholders' equity"
    if r == "CF-01":
        return ("net cash from operating, investing and financing activities plus the exchange-rate effect equals the "
                f"net change in cash: {refs(rows, rel, True, 6)}")
    if r == "CF-04":
        return join_and(f"{ref(rows, i)} is classified under '{rows[i][0]}'" for i in rel[:2])
    if r == "CF-05":
        return f"{R(rel[:2], True)} {be(rel[:2])} added back to net income"
    if r == "SE-01":
        return f"every row's component columns add up to its total column (e.g. {R(rel[:2])})"
    if r == "SE-02":
        return f"{R(rel[:1])} shows net income (loss) for the period as a change to retained earnings"
    if r == "SE-03":
        return f"{R(rel[:2])} {'shows' if len(rel[:2]) == 1 else 'show'} other comprehensive income (loss) as a change to AOCI"
    if r == "SI-01":
        return f"{R(rel[:2])} {be(rel[:2])} reported outside operating expenses, under '{rows[rel[0]][0]}'"
    if r == "SI-02":
        return f"depreciation ({R(rel[:1])}) is included in '{rows[rel[0]][0]}'"
    if r == "SI-03":
        return f"basic and diluted EPS are presented ({R(rel)})"
    if r == "SI-04":
        return f"other income is stated in descriptively labelled line items (e.g. {R(rel[:2])})"
    if r == "SI-05":
        return f"{R(rel[:1])} is reported as a separate component before income taxes"
    raise KeyError(r)


# ------------------------------------------------------------------ counterfactuals (validator-checked)
def counterfactual(d, s, title, S, r):
    """Counterpart that differs in rule r only: S - {r} if r in S else S | {r}. Returns (ops, other_rows, other_ev) or None."""
    S = frozenset(S)
    T = S - {r} if r in S else S | {r}
    a, b = d.version(s, title, S), d.version(s, title, T)
    if a is None or b is None:
        return None
    ops = diff(a[0], b[0])
    if not ops or apply(a[0], ops) != [list(x) for x in b[0]] or fails(s, b[0]) != T or fails(s, a[0]) != S:
        return None
    others = {i for q_, ev in a[1].items() if q_ != r for i in ev}
    if others & set(touched(ops)):          # must not touch the evidence of the other violations
        return None
    return ops, b[0], b[1].get(r, [])


def outcome(task, S, r):
    """Text after 'If <ops>, ' for an example with violated set S and the counterfactual on rule r."""
    if r in S:
        rest = [x for x in RULES if x in S and x != r]
        if task == "easy":
            return f"the table would comply with {r}"
        if task == "medium":
            return f"{r} would be satisfied and the answer would be NONE"
        return (f"{r} would be satisfied and {join_and(rest)} would remain violated" if rest
                else f"{r} would be satisfied and the table would comply with all rules (Step 1: NO)")
    if task == "easy":
        return f"the table would violate {r}"
    if task == "medium":
        return f"the table would violate {r} and the answer would be {r}"
    return f"the table would violate {r} (Step 1: YES)"


def annotate(d, task, s, title, S, focus):
    """CAUSE and COUNTERFACTUAL lines for an example with violated set S; focus = rules explained."""
    rows, ev = d.version(s, title, S)
    st = status(s, rows)
    cause, cf = [], []
    for r in focus:
        if r in S:
            cause.append(f"CAUSE: {r} is violated because {cause_violated(s, r, rows, ev[r])}.")
        elif st[r].status == "NA":
            cause.append(f"CAUSE: {r} does not apply because {NA_TEXT.get(r, st[r].detail)}.")
        else:
            c = counterfactual(d, s, title, S, r)
            rel = []
            if c:
                ops, _, oev = c
                rel = oev if RULES[r]["localization"] == "identity" and all(o[0] == "change" for o in ops) else touched(ops)
            cause.append(f"CAUSE: {r} is satisfied because {cause_holds(s, r, rows, rel)}.")
    cf_rules = [r for r in focus if r in S] or [best_cf_rule(d, s, title, S, focus)]
    for r in cf_rules:
        c = counterfactual(d, s, title, S, r)
        if c is None:
            raise ValueError(f"no checked counterfactual for {s} {title} {sorted(S)} {r}")
        cf.append(f"COUNTERFACTUAL: If {describe(rows, c[0])}, {outcome(task, S, r)}.")
    return cause, cf


def best_cf_rule(d, s, title, S, focus):
    """Compliant example: the rule whose counterfactual (single-violation version) needs the fewest changes."""
    best = None
    for r in focus:
        if r in S or status(s, d.version(s, title, S)[0])[r].status != "PASS":
            continue
        c = counterfactual(d, s, title, S, r)
        if c and (best is None or len(c[0]) < best[0]):
            best = (len(c[0]), r)
    if best is None:
        raise ValueError(f"no counterfactual rule for {s} {title}")
    return best[1]


def length_note(rows, target):
    """Neutral note (row labels in order, then values) of about `target` tokens; no rule or causal content."""
    ic, vc = item_col(rows), val_col(rows)
    text = f"NOTE: The table has {len(rows) - 1} rows and the columns {join_and(rows[0])}. Rows in order:"
    entries = [f" R{i} '{r[ic]}'," for i, r in enumerate(rows[1:], 1)]
    entries += [f" R{i} value {r[vc] if vc is not None else r[-1]}," for i, r in enumerate(rows[1:], 1)]
    k, prev = 0, text
    while ntok(text) < target and k < len(entries) * 4:
        prev, text = text, text + entries[k % len(entries)]
        k += 1
    if abs(ntok(prev) - target) < abs(ntok(text) - target):
        text = prev
    return text.rstrip(",") + "."


# ------------------------------------------------------------------ exemplar selection
def answer(task, S, ev, rule=None):
    if task == "easy":
        return {"label": "VIOLATED" if rule in S else "COMPLIANT"}
    if task == "medium":
        return {"violated_rule": next(iter(S)) if S else "NONE"}
    return {"violation": "YES" if S else "NO",
            "violated_rules": {r: [f"R{i}" for i in sorted(ev[r])] for r in RULES if r in S}}


def make_example(d, task, s, title, S, focus, rule=None):
    rows, ev = d.version(s, title, S)
    S = frozenset(S)
    cause, cf = annotate(d, task, s, title, S, focus)
    header = f"{title} — {instance_id(title, tuple(S))}"
    ex = dict(task=task, statement=s, rule=rule, header=header, table=title, issuer=d.issuer(s, title),
              violated=sorted(S), source=(f"{s}-00" if not S else next(iter(S)) if len(S) == 1 else f"{s}-MULTI:{instance_id(title, tuple(S))}"),
              answer=answer(task, S, ev, rule), cause=cause, counterfactual=cf)
    ex["note"] = length_note(rows, ntok("\n".join(cause + cf)))
    ex["tokens"] = dict(table=ntok(show(s, header, rows)), cc=ntok("\n".join(cause + cf)), note=ntok(ex["note"]))
    return ex


_TL = {}


def tlen(d, s, title, S):
    k = (s, title, frozenset(S))
    if k not in _TL:
        v = d.version(s, title, S)
        _TL[k] = ntok(show(s, title, v[0])) if v else 10 ** 9
    return _TL[k]


def clean_ok(d, s, title):
    return not fails(s, d.T00[s][title])


def pick_easy(d, s, r, rng):
    cands = []
    for t in d.heldout_titles(s):
        if (t in d.single[(s, r)] and status(s, d.T00[s][t])[r].status == "PASS"
                and counterfactual(d, s, t, (), r) and counterfactual(d, s, t, (r,), r)):
            cands.append((tlen(d, s, t, ()) + tlen(d, s, t, (r,)), rng.random(), t))
    if not cands:
        raise ValueError(f"no Easy exemplar for {r}")
    t = min(cands)[2]
    pair = [make_example(d, "easy", s, t, (r,), [r], r), make_example(d, "easy", s, t, (), [r], r)]
    rng.shuffle(pair)
    return pair


def pick_medium(d, s, rng):
    rules = sorted(RULES_BY_STMT[s], key=lambda r: (sum(t in d.single[(s, r)] for t in d.heldout_titles(s)), r))
    used_u, used_i, chosen = set(), Counter(), []
    for r in rules + ["NONE"]:
        cands = []
        for t in d.heldout_titles(s):
            u = C.unit(s, t)
            if u in used_u:
                continue
            if r == "NONE":
                if not clean_ok(d, s, t):
                    continue
                try:
                    best_cf_rule(d, s, t, frozenset(), RULES_BY_STMT[s])
                except ValueError:
                    continue
                miss = sum(status(s, d.T00[s][t])[x].status == "PASS" and not counterfactual(d, s, t, (), x)
                           for x in RULES_BY_STMT[s])
                cands.append((used_i[d.issuer(s, t)], miss, tlen(d, s, t, ()), rng.random(), t))
            elif t in d.single[(s, r)] and counterfactual(d, s, t, (r,), r):
                cands.append((used_i[d.issuer(s, t)], 0, tlen(d, s, t, (r,)), rng.random(), t))
        if not cands:
            raise ValueError(f"no Medium exemplar for {s} {r}")
        t = min(cands)[-1]
        used_u.add(C.unit(s, t))
        used_i[d.issuer(s, t)] += 1
        S = () if r == "NONE" else (r,)
        chosen.append(make_example(d, "medium", s, t, S, [r] if S else RULES_BY_STMT[s]))
    rng.shuffle(chosen)
    return chosen


def cf01_fallback(d, s, t, S):
    """True when the validator checks CF-01 on this table version through its line-item fallback (no complete set of
    section subtotals). A violation is then localized as [FX, net change] instead of the identity rows (subtotals, FX,
    net change) that 85 of 86 Hard test golds use, and the cause text cites the same two rows. A Hard exemplar built on
    such a table teaches the wrong localization (models copy the two-row answer), so these
    tables are not used as Hard exemplars, violated or clean. Easy and Medium answers carry no rows: not applied there."""
    return s == "CF" and status(s, d.version(s, t, S)[0])["CF-01"].detail.startswith("line items")


def pick_hard(d, s, rng):
    allr = frozenset(RULES_BY_STMT[s])
    ks = (1, 2, 3) if s != "SE" else (1, 2)
    ok = lambda t, S: all(counterfactual(d, s, t, S, r) for r in S) and not cf01_fallback(d, s, t, S)  # noqa: E731
    by_k = defaultdict(list)
    for t in d.heldout_titles(s):
        for r in allr:
            if t in d.single[(s, r)] and ok(t, frozenset([r])):
                by_k[1].append((t, frozenset([r])))
    for (s_, t, S) in d.pool:
        if s_ == s and d.issuer(s, t) in d.H and ok(t, S):
            by_k[len(S)].append((t, S))
    cleans = [t for t in d.heldout_titles(s) if clean_ok(d, s, t) and not cf01_fallback(d, s, t, ())]
    best = None
    # multi-violation slots first (k >= 2), then the single that completes the rule coverage
    multi = [[]]
    for k in ks[1:]:
        multi = [m + [x] for m in multi for x in by_k[k]]
    singles = defaultdict(list)
    for t, S in by_k[1]:
        singles[next(iter(S))].append((t, S))
    for m in multi:
        cov = frozenset().union(*[S for _, S in m])
        miss = allr - cov
        if len(miss) > 1:
            continue
        opts = singles[next(iter(miss))] if miss else by_k[1]
        for x in opts:
            combo = [x] + m
            units = [C.unit(s, t) for t, _ in combo]
            if len(set(units)) < len(units):
                continue
            cost = sum(tlen(d, s, t, S) for t, S in combo)
            for c in cleans:
                if C.unit(s, c) in units:
                    continue
                iss = {d.issuer(s, t) for t, _ in combo} | {d.issuer(s, c)}
                key = (-len(iss), cost + tlen(d, s, c, ()), c, tuple(sorted((t, tuple(sorted(S))) for t, S in combo)))
                if best is None or key < best[0]:
                    best = (key, c, combo)
    if best is None:
        raise ValueError(f"no Hard exemplar set for {s}")
    _, c, combo = best
    chosen = [make_example(d, "hard", s, c, (), RULES_BY_STMT[s])]
    chosen += [make_example(d, "hard", s, t, S, [r for r in RULES if r in S]) for t, S in combo]
    rng.shuffle(chosen)
    return chosen


# ------------------------------------------------------------------ prompt assembly
def rule_block(rules):
    return "\n".join(f"- {r}: {RULES[r]['text']}\n  Applicability: {RULES[r]['applies']}" for r in rules)


def example_block(s, exs, parts):
    out = [EX_HEAD]
    for k, ex in enumerate(exs, 1):
        out.append(f"\nExample {k}\n{ex['_table']}\nAnswer: {json.dumps(ex['answer'])}")
        if "cause" in parts:
            out += ex["cause"]
        if "counterfactual" in parts:
            out += ex["counterfactual"]
        if "note" in parts:
            out.append(ex["note"])
    return "\n".join(out)


def template(task, s, protocol, exs, rule=None):
    rules = [rule] if task == "easy" else RULES_BY_STMT[s]
    head = TASK_TEXT[task].format(name=STMT_NAME[s])
    user = [f"{head}\n{NA_LINE}\n{ROW_LINE}", ("Rule:\n" if task == "easy" else "Rules:\n") + rule_block(rules)]
    parts = PROTOCOLS[protocol]
    if parts is not None:
        user.append(example_block(s, exs, parts))
    user.append("Table to evaluate:\n{{TABLE}}")
    user.append(OUTPUT_TEXT[task])
    return dict(system=SYSTEM, user="\n\n".join(user))


def build():
    d = Data()
    exemplars = {}
    for s in STMTS:
        rng = random.Random(f"{SEED}|{s}")
        exemplars[("easy", s)] = {r: pick_easy(d, s, r, rng) for r in RULES_BY_STMT[s]}
        exemplars[("medium", s)] = {"all": pick_medium(d, s, rng)}
        exemplars[("hard", s)] = {"all": pick_hard(d, s, rng)}
    for (task, s), byk in exemplars.items():
        for exs in byk.values():
            for ex in exs:
                ex["_table"] = show(s, ex["header"], d.version(s, ex["table"], ex["violated"])[0])
        templ = {p: {k: template(task, s, p, exs, k if task == "easy" else None) for k, exs in byk.items()}
                 for p in PROTOCOLS}
        (OUT / task).mkdir(parents=True, exist_ok=True)
        (OUT / task / f"{s}.templates.json").write_text(json.dumps(templ, indent=1, ensure_ascii=False), encoding="utf-8")
    dump = [dict({k: v for k, v in ex.items() if k != "_table"}, key=k_) for (task, s), byk in exemplars.items()
            for k_, exs in byk.items() for ex in exs]
    (OUT / "exemplars.json").write_text(json.dumps(dict(
        metadata=dict(version="v2", seed=SEED, heldout_issuers=sorted(d.H), protocols=list(PROTOCOLS),
                      main_protocols=list(MAIN), tokenizer="o200k_base",
                      counterfactual="exact difference to a benchmark table that differs in that one rule only; "
                                     "re-applied and validator-checked"),
        exemplars=dump), indent=1, ensure_ascii=False), encoding="utf-8")
    return d, exemplars


# ------------------------------------------------------------------ runner API
TASK_FILE = {"easy": ("easy", "EASY", "questions"), "medium": ("medium", "MEDIUM", "instances"),
             "hard": ("hard", "HARD", "instances"),
             "nearmiss": ("nearmiss", "NEARMISS", "instances")}  # near-miss set (code/build_nearmiss.py)
TEMPLATE_OF = {"nearmiss": "hard"}   # answered with the unchanged Hard prompts; not in TASKS


@lru_cache(None)
def _task_data(task, s):
    folder, tag, key = TASK_FILE[task]
    p = D2 / folder / s / f"{s}-{tag}"
    if task in TEMPLATE_OF and not p.with_suffix(".md").exists():    # e.g. no SE file in the extra Hard sets
        return {}, []
    tables = dict(V.parse_md_tables(p.with_suffix(".md")))
    truth = json.loads(p.with_suffix(".truth.json").read_text(encoding="utf-8"))
    return tables, truth[key]


@lru_cache(None)
def _templates(task, s):
    task = TEMPLATE_OF.get(task, task)
    return json.loads((OUT / task / f"{s}.templates.json").read_text(encoding="utf-8"))


def items(task, s):
    return _task_data(task, s)[1]


def prompt(task, s, protocol, item):
    tables, _ = _task_data(task, s)
    t = _templates(task, s)[protocol][item["rule"] if task == "easy" else "all"]
    return dict(system=t["system"], user=t["user"].replace("{{TABLE}}", show(s, item["header"], tables[item["header"]])))


# ------------------------------------------------------------------ checks, stats, review
def check():
    d = Data()
    ex = json.loads((OUT / "exemplars.json").read_text(encoding="utf-8"))["exemplars"]
    probs = []
    test_bodies = set()
    for task in TASKS:
        for s in STMTS:
            for h, rows in _task_data(task, s)[0].items():
                test_bodies.add(json.dumps(rows))
                if re.search(r"\b(BS|CF|SE|SI)-0\d\b", h):
                    probs.append(f"rule id in test header {h}")
    for e in ex:
        s, t, S = e["statement"], e["table"], frozenset(e["violated"])
        rows, ev = d.version(s, t, S)
        if e["issuer"] not in d.H or d.issuer(s, t) not in d.H:
            probs.append(f"exemplar not held-out: {e['header']}")
        if json.dumps(rows) in test_bodies:
            probs.append(f"exemplar table also a test table: {e['header']}")
        if fails(s, rows) != S:
            probs.append(f"exemplar label mismatch {e['header']}")
        if e["answer"] != answer(e["task"], S, ev, e["rule"]):
            probs.append(f"answer mismatch {e['header']}")
        for line in e["cause"] + e["counterfactual"] + [e["note"]]:
            if FORBIDDEN.search(line):
                probs.append(f"forbidden word in annotation {e['header']}: {line[:80]}")
        focus = [r for r in RULES if r in S] or [best_cf_rule(d, s, t, S, [e["rule"]] if e["rule"] else RULES_BY_STMT[s])]
        if any(counterfactual(d, s, t, S, r) is None for r in focus):
            probs.append(f"counterfactual not reproducible {e['header']}")
        if abs(e["tokens"]["note"] - e["tokens"]["cc"]) > max(10, 0.05 * e["tokens"]["cc"]):
            probs.append(f"length control off {e['header']}: {e['tokens']}")
    for task in TASKS:
        for s in STMTS:
            T = _templates(task, s)
            for k in T["few_shot"]:
                strip = lambda u: re.sub(r"\n(CAUSE|COUNTERFACTUAL|NOTE): [^\n]*", "", u)  # noqa: E731
                base = T["few_shot"][k]["user"]
                for p in PROTOCOLS:
                    u = T[p][k]["user"]
                    if p != "zero_shot" and strip(u) != base:
                        probs.append(f"{task} {s} {k} {p}: differs from few_shot outside the annotations")
                    head = u.split(EX_HEAD)[0] if EX_HEAD in u else u.split("Table to evaluate:")[0]
                    if FORBIDDEN.search(head):
                        probs.append(f"{task} {s} {k} {p}: forbidden word in instruction")
                    for r in ([k] if task == "easy" else RULES_BY_STMT[s]):
                        if RULES[r]["text"] not in u or RULES[r]["applies"] not in u:
                            probs.append(f"{task} {s} {k} {p}: registry text of {r} missing")
                z = T["zero_shot"][k]["user"]
                if re.sub(r"\n\n" + re.escape(EX_HEAD) + r".*?(?=\n\nTable to evaluate:)", "", base, flags=re.S) != z:
                    probs.append(f"{task} {s} {k}: zero_shot != few_shot minus examples")
            for it in items(task, s)[:3]:
                p = prompt(task, s, "few_shot_cc", it)
                if "{{TABLE}}" in p["user"]:
                    probs.append("placeholder left")
    print("\n".join(probs) if probs else f"prompts: {len(ex)} exemplars, {len(TASKS) * len(STMTS)} template files -- ALL OK")
    return not probs


def stats_and_review(exemplars):
    log, rev = [], ["# FinRule-Bench v2 -- prompt review", "",
                    "Generated by `code/prompts.py`. Every protocol uses the same example tables and answers; "
                    "only the CAUSE / COUNTERFACTUAL / NOTE lines differ.", ""]
    total = Counter()
    log.append(f"{'task':7}{'stmt':5}{'n':>6}  {'avg table':>9}  " + "  ".join(f"{p:>24}" for p in PROTOCOLS))
    for task in TASKS:
        for s in STMTS:
            T = _templates(task, s)
            its = items(task, s)
            tables, _ = _task_data(task, s)
            tt = {h: ntok(show(s, h, r)) for h, r in tables.items()}
            avg_t = sum(tt[it["header"]] for it in its) / len(its)
            row = []
            for p in PROTOCOLS:
                pre = {k: ntok(v["system"]) + ntok(v["user"]) for k, v in T[p].items()}
                tot = sum(pre[it["rule"] if task == "easy" else "all"] + tt[it["header"]] for it in its)
                total[p] += tot
                row.append(f"{tot / len(its):>10.0f}/call {tot / 1e6:>6.2f}M")
            log.append(f"{task:7}{s:5}{len(its):>6}  {avg_t:>9.0f}  " + "  ".join(f"{x:>24}" for x in row))
    log.append("total input tokens per model (before caching): " + ", ".join(f"{p} {v / 1e6:.1f}M" for p, v in total.items()))
    log.append(f"main grid (3 protocols): {sum(total[p] for p in MAIN) / 1e6:.1f}M input tokens per model, "
               f"{3 * sum(len(items(t, s)) for t in TASKS for s in STMTS)} calls")
    # review document
    for task in TASKS:
        rev.append(f"## {task.capitalize()}")
        for s in STMTS:
            for k, exs in exemplars[(task, s)].items():
                rev.append(f"### {s}{' ' + k if k != 'all' else ''}")
                for i, ex in enumerate(exs, 1):
                    rev.append(f"**Example {i}** `{ex['header']}` ({ex['source']}, {ex['tokens']['table']} tokens) -> "
                               f"`{json.dumps(ex['answer'])}`")
                    rev += [f"- {x}" for x in ex["cause"] + ex["counterfactual"]]
                    rev.append("")
        s0 = "BS"
        k0 = "BS-01" if task == "easy" else "all"
        T = _templates(task, s0)
        for p in ("zero_shot", "few_shot_cc", "few_shot_length_control"):
            it = next(x for x in items(task, s0) if task != "easy" or x["rule"] == k0)
            pr = prompt(task, s0, p, it)
            rev += [f"### Full prompt: {task} / {s0}{' / ' + k0 if task == 'easy' else ''} / {p}", "```text",
                    "[system] " + pr["system"], "", "[user]", pr["user"], "```", ""]
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs" / "prompt_stats.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    (ROOT / "results" / "logs" / "prompt_review.md").write_text("\n".join(rev) + "\n", encoding="utf-8")
    print("\n".join(log))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    d, ex = build()
    _templates.cache_clear()
    stats_and_review(ex)


if __name__ == "__main__":
    main()
