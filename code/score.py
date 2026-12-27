#!/usr/bin/env python3
"""
score.py -- score the model records (results/answers and results/raw) against the gold answers in data/.

  python code/score.py                                 # every model, run 1, all its protocols
  python code/score.py --models gpt-6.2-sol --by-statement
  python code/score.py --run 2 --csv results/scores_run2.csv

Metrics (strict parse; a reply that is unparsed, truncated, refused or over the context counts as wrong):
  Easy    acc, balanced accuracy, MCC, F1 and false-alarm rate (positive class = VIOLATED)
  Medium  accuracy, macro-F1 over the gold labels (rule ids + NONE)
  Hard    Step 1: violation YES/NO accuracy and balanced accuracy
          Step 2: exact rule set, rule micro-F1, row micro-F1 over (rule, row) pairs, joint exact (rules and rows)
  inv     share of items without a valid strict answer
Items with no record are reported as 'missing' and left out of the metrics.

Scoring conventions:
  * items listed in data/eval_exclusions.tsv are not scored (the injected edit does not create the stated
    violation; Easy minimal-pair partners go with them). --no-exclusions scores everything.
  * BS-04 (retained earnings not a separate caption): the prompt says a missing required line item gets an empty row
    list, while the gold lists the line that absorbed retained earnings; both answers count as correct localization.
  * SI-01: on income statements that show a broadly non-operating line (interest expense, non-service pension
    cost, derivative / FX / disposal gains, ...) inside the 'Operating Expenses' group, naming SI-01 is accepted
    (Hard: when a cited row is such a line). See task_answer(); --strict-gold turns it off.
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
import run_core as RC  # noqa: E402


def answers_file(model, run):
    return RC.OUT / "answers" / model / f"run{run}.jsonl.gz"


def has_records(model, run):
    return answers_file(model, run).exists() or (RC.OUT / "raw" / model / f"run{run}").exists()


def load(model, run):
    """final record per item: the released answers (results/answers) and any new calls (results/raw), the later
    record per item winning. The answer is parsed from the reply text."""
    last = {}
    lines = []
    if answers_file(model, run).exists():
        with gzip.open(answers_file(model, run), "rt", encoding="utf-8") as fh:
            lines += fh.read().splitlines()
    for p in sorted((RC.OUT / "raw" / model / f"run{run}").glob("*/*/*.jsonl")):
        lines += p.read_text(encoding="utf-8").splitlines()
    for line in lines:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        last[(r["task"], r["statement"], r["protocol"], r["item"])] = r
    for r in last.values():
        if "parse" not in r:
            r["parse"] = RC.parse(r["task"], r["statement"], r.get("text")) if r.get("status") == "ok" else {}
    return last


PARSE = "strict"   # --lenient: the last schema-valid JSON object in the reply (sensitivity analysis)
EXCLUSIONS = P.ROOT / "data" / "eval_exclusions.tsv"
EMPTY_OK = {"BS-04"}   # rules whose localization may also be answered with an empty list (see docstring)


def load_exclusions():
    out = set()
    if EXCLUSIONS.exists():
        rows = [ln.split("\t") for ln in EXCLUSIONS.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        out = {(t, s, i) for t, s, i, *_ in rows[1:]}
    return out


def answer(r):
    """raw parsed answer (strict or lenient), None = invalid. Scoring uses task_answer(), which applies the
    acceptance rules; use answer() only to count invalid replies."""
    return (r or {}).get("parse", {}).get(PARSE) if (r or {}).get("status") == "ok" else None


# ---------------------------------------------------------------- acceptance rules
# SI-01 both readings: single-step income statements put items such as interest expense, non-service pension cost or
# gains on derivatives / disposals in "Costs and expenses", which the transcription groups as "Operating Expenses".
# The rule text ("non-operating gains and losses must not be included in operating expenses") can be read as violated
# by such a line, the validator (narrower list of non-operating items) does not flag it. On a table that shows such a
# line, naming SI-01 is accepted (Hard: when at least one cited row is such a line). Defined on the table content only.
ACCEPT_SI01 = True      # --strict-gold turns it off (sensitivity)
SI01_BROAD = re.compile(
    r"(?<!non-)(?<!non)\binterest\s+(expense|and\s+debt)|non-?service\s+pension|other\s+components\s+of\s+net\s+periodic|"
    r"(pension|postretirement)[^|]{0,40}remeasurement|"
    r"(gains?|loss(es)?)\b.{0,30}(derivative|foreign\s+currency|disposition|divest|sale\s+of|transaction)|"
    r"gains?\s+(on|from)\s+(sale|disposition|divest)|investment\s+income|interest\s+income", re.I)


def _stmt(it):
    s = (it.get("source") or "")[:2]
    assert s in P.STMTS, it.get("source")
    return s


@lru_cache(None)
def _tables(task, s):
    return P._task_data(task, s)[0]


def si01_alt_rows(task, it):
    """rows (1-based, as shown to the model) of an income statement that a broad reading of SI-01 counts as violations
    although the gold does not; empty set when the rule does not apply"""
    if not ACCEPT_SI01 or _stmt(it) != "SI":
        return frozenset()
    rows = _tables(task, "SI")[it["header"]]
    return frozenset(i for i, r in enumerate(rows[1:], 1)
                     if len(r) >= 3 and r[0].strip().lower() == "operating expenses" and SI01_BROAD.search(r[1]))


def export_si01(path):
    """the base income statements and lines on which SI-01 is accepted under both readings (for the release)"""
    import validators as V
    src = P.ROOT / "data" / "single_rule_violation" / "SI_data" / "SI-00.md"
    lines = ["# SI-01 both readings: base income statements with a broadly non-operating line inside 'Operating Expenses'.",
             "# Naming SI-01 on tables built from these statements is accepted (see score.task_answer). Generated.",
             "table\trow\tline_item"]
    n = 0
    for title, rows in V.parse_md_tables(src):
        hit = [(i, r[1]) for i, r in enumerate(rows[1:], 1)
               if len(r) >= 3 and r[0].strip().lower() == "operating expenses" and SI01_BROAD.search(r[1])]
        n += bool(hit)
        lines += [f"{title}\tR{i}\t{lab}" for i, lab in hit]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return n


def gold_sets(it):
    return {k: set(v["evidence_rows"]) for k, v in (it.get("per_rule") or {}).items()}


def task_answer(task, it, r):
    """parsed answer after the acceptance rules, None = invalid.
    easy {"label"} / medium {"violated_rule"} / hard {"violation": YES|NO, "violated_rules": {rule: set(rows)}}"""
    a = answer(r)
    if a is None:
        return None
    if task == "easy":
        if it["rule"] == "SI-01" and it["label"] == "COMPLIANT" and a["label"] == "VIOLATED" and si01_alt_rows(task, it):
            return {"label": "COMPLIANT"}
        return a
    if task == "medium":
        if a["violated_rule"] == "SI-01" and it["answer"] != "SI-01" and si01_alt_rows(task, it):
            return {"violated_rule": it["answer"]}
        return a
    gold = gold_sets(it)
    pred = {k: set(v) for k, v in a["violated_rules"].items()} if a["violation"] == "YES" else {}
    for k in EMPTY_OK & gold.keys() & pred.keys():
        if not pred[k]:                           # BS-04: empty list accepted as the gold localization
            pred[k] = set(gold[k])
    violation = a["violation"]
    if "SI-01" in pred and "SI-01" not in gold and pred["SI-01"] & si01_alt_rows(task, it):
        del pred["SI-01"]                         # SI-01 both readings
        if not pred and not gold:
            violation = "NO"
    return {"violation": violation, "violated_rules": pred}


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def binary(gold, pred):
    """gold/pred booleans (True = positive); pred None = invalid, counted as the wrong answer"""
    tp = fp = fn = tn = 0
    for g, p in zip(gold, pred):
        p = (not g) if p is None else p
        tp += g and p
        fn += g and not p
        fp += (not g) and p
        tn += (not g) and not p
    n = tp + fp + fn + tn
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(acc=(tp + tn) / n, bacc=(tpr + tnr) / 2, mcc=(tp * tn - fp * fn) / den if den else 0.0,
                f1=f1(tp, fp, fn), far=fp / (fp + tn) if fp + tn else float("nan"))


def score_easy(pairs):
    gold = [it["label"] == "VIOLATED" for it, _ in pairs]
    ans = [task_answer("easy", it, r) for it, r in pairs]
    pred = [None if a is None else a["label"] == "VIOLATED" for a in ans]
    return binary(gold, pred)


def score_medium(pairs):
    gold = [it["answer"] for it, _ in pairs]
    pred = [(task_answer("medium", it, r) or {}).get("violated_rule", "INVALID") for it, r in pairs]
    labels = sorted(set(gold))
    per = [f1(sum(g == L and p == L for g, p in zip(gold, pred)),
              sum(g != L and p == L for g, p in zip(gold, pred)),
              sum(g == L and p != L for g, p in zip(gold, pred))) for L in labels]
    return dict(acc=sum(g == p for g, p in zip(gold, pred)) / len(gold), macro_f1=sum(per) / len(per),
                none_f1=per[labels.index("NONE")] if "NONE" in labels else float("nan"))


def score_hard(pairs):
    g1, p1 = [], []
    rtp = rfp = rfn = wtp = wfp = wfn = exact = joint = 0
    for it, r in pairs:
        gold = gold_sets(it)
        a = task_answer("hard", it, r)
        g1.append(bool(gold))
        p1.append(None if a is None else a["violation"] == "YES")
        pred = {} if a is None else a["violated_rules"]
        rtp += len(gold.keys() & pred.keys())
        rfp += len(pred.keys() - gold.keys())
        rfn += len(gold.keys() - pred.keys())
        gp = {(k, x) for k, v in gold.items() for x in v}
        pp = {(k, x) for k, v in pred.items() for x in v}
        wtp, wfp, wfn = wtp + len(gp & pp), wfp + len(pp - gp), wfn + len(gp - pp)
        ok = a is not None and set(gold) == set(pred)
        exact += ok
        joint += ok and all(gold[k] == pred[k] for k in gold)
    b = binary(g1, p1)
    n = len(pairs)
    return dict(step1_acc=b["acc"], step1_bacc=b["bacc"], rules_exact=exact / n, rule_f1=f1(rtp, rfp, rfn),
                row_f1=f1(wtp, wfp, wfn), joint_exact=joint / n)


SCORE = {"easy": score_easy, "medium": score_medium, "hard": score_hard}
COLS = {"easy": ["acc", "bacc", "mcc", "f1", "far"], "medium": ["acc", "macro_f1", "none_f1"],
        "hard": ["step1_acc", "step1_bacc", "rules_exact", "rule_f1", "row_f1", "joint_exact"]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--models", help="comma-separated (default: every model with recorded calls)")
    ap.add_argument("--by-statement", action="store_true", help="also one row per statement (BS, CF, SE, SI)")
    ap.add_argument("--csv", help="write every row to this CSV file")
    ap.add_argument("--lenient", action="store_true", help="score the lenient parse (sensitivity analysis)")
    ap.add_argument("--no-exclusions", action="store_true", help="also score the items in data/eval_exclusions.tsv")
    ap.add_argument("--strict-gold", action="store_true", help="no SI-01 both-readings acceptance (sensitivity)")
    a = ap.parse_args()
    global PARSE, ACCEPT_SI01
    ACCEPT_SI01 = not a.strict_gold
    if not a.strict_gold:
        n = export_si01(P.ROOT / "data" / "si01_both_readings.tsv")
        print(f"SI-01 both readings: {n} base income statements (data/si01_both_readings.tsv)")
    PARSE = "lenient" if a.lenient else "strict"
    excl = set() if a.no_exclusions else load_exclusions()
    print(f"excluded items: {len(excl)} ({EXCLUSIONS.name})" if excl else "excluded items: none")
    cfg = {m["name"]: m for m in RC.load_models(include_disabled=True)}
    names = a.models.split(",") if a.models else [n for n in cfg if has_records(n, a.run)]
    rows = []
    for name in names:
        rec = load(name, a.run)
        protos = [p for p in P.PROTOCOLS if p in RC.model_protocols(cfg[name])]
        for task in P.TASKS:
            for proto in protos:
                groups = defaultdict(list)
                miss = Counter()
                for s in P.STMTS:
                    for it in P.items(task, s):
                        key = it["qid"] if task == "easy" else it["id"]
                        if (task, s, key) in excl:
                            continue
                        r = rec.get((task, s, proto, key))
                        if r is None or r.get("status") not in RC.FINAL:
                            miss[s] += 1
                            continue
                        groups["all"].append((it, r))
                        if a.by_statement:
                            groups[s].append((it, r))
                for g, pairs in groups.items():
                    if not pairs:
                        continue
                    inv = sum(answer(r) is None for _, r in pairs) / len(pairs)
                    rows.append(dict(model=name, run=a.run, parse=PARSE, task=task, protocol=proto, statement=g, n=len(pairs),
                                     missing=sum(miss.values()) if g == "all" else miss[g], inv=inv, **SCORE[task](pairs)))
    if not rows:
        sys.exit("nothing to score")
    for task in P.TASKS:
        tr = [r for r in rows if r["task"] == task]
        if not tr:
            continue
        cols = COLS[task]
        print(f"\n== {task.upper()} (run {a.run}, {PARSE} parse)")
        print(f"{'model':22} {'protocol':24} {'stmt':4} {'n':>5} {'miss':>5} {'inv':>5}  " + " ".join(f"{c:>11}" for c in cols))
        for r in tr:
            print(f"{r['model']:22} {r['protocol']:24} {r['statement']:4} {r['n']:5} {r['missing']:5} {r['inv']:5.1%}  "
                  + " ".join(f"{r[c]:11.3f}" for c in cols))
    if a.csv:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
