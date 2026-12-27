#!/usr/bin/env python3
"""
build_eval.py -- the Easy (rule verification) and Medium (rule identification) evaluation files.

Common to both
  * held-out exemplar issuers (data/splits/heldout_issuers.tsv) excluded; units = (statement, issuer, period)
    (code/companies.py), so RMB / US$ presentations and the two Dell filers count as one company-period
  * N_PER_RULE violating tables per rule (all eligible when fewer: SI-02), drawn greedily with a seeded tie-break,
    preferring in order: an issuer not yet used for this rule, the least-used edit variant of the rule (e.g. BS-02
    assets vs liabilities, SI-06 relabel vs carve-out), a (table, rule) that also occurs in the Hard file (for the
    cross-task comparison), the least-used unit, the least-used fiscal year
  * tables copied byte-for-byte from XX-00 / XX-0k; header "<00 title> — H<8 hex>" (same id as the identical table
    anywhere in the benchmark: hash of title + violated rules)
Easy   question = (table, rule). For every drawn violating table the SAME table's compliant 00 version is asked about the
       same rule (minimal pair: the two differ only by the violation). Tables are stored once per file; the truth file
       lists the questions. A company-period occurs at most once per (rule, label).
Medium question = table; answer = the violated rule or NONE. Violating tables as above; compliant 00 tables make up
       CLEAN_SHARE of each statement's file. No (company-period, answer) repeats; units are reused across rules only when
       the statement has fewer units than questions (BS, SI), spread evenly.
Outputs: data/easy/<S>/<S>-EASY.{md,truth.json}, data/medium/<S>/<S>-MEDIUM.{md,truth.json},
         results/logs/eval_stats.txt.   Check: python code/verify_injections.py --easy / --medium
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import companies as C  # noqa: E402
import inject as I  # noqa: E402
import validators as V  # noqa: E402
from validators import render  # noqa: E402
from compose_multi import instance_id  # noqa: E402
from rules import RULES, RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "data" / "single_rule_violation"
HARD = ROOT / "data" / "hard"
HELDOUT = ROOT / "data" / "splits" / "heldout_issuers.tsv"
N_PER_RULE = 50
CLEAN_SHARE = 0.20
SEED = "finrule-v2-eval"


def variant(rule, note):
    n = note or ""
    if rule == "BS-02":
        return n.split()[0] if n else ""
    if rule in ("BS-03", "CF-03"):
        m = re.search(r"-> '(.*)'", n)                    # injector terms: "funds" / "liquid funds"
        return "liquid funds" if m and "liquid funds" in m.group(1).lower() else "funds"
    if rule == "BS-04":
        return "relabel" if "relabelled" in n else "fold"
    if rule == "CF-04":
        m = re.search(r"moved from (\w+) \w+ to (\w+)", n)
        return f"{m.group(1)}->{m.group(2)}" if m else ""
    if rule == "SI-04":
        return "merge" if "merged" in n else "relabel"
    if rule == "SI-06":
        return "carve-out" if "carved" in n else "relabel"
    return ""


def heldout():
    return {l.split("\t")[0] for l in HELDOUT.read_text(encoding="utf-8").splitlines()[1:] if l.strip()}


def hard_pairs(stmt):
    tr = json.loads((HARD / stmt / f"{stmt}-HARD.truth.json").read_text(encoding="utf-8"))
    return {(x["table"], r) for x in tr["instances"] for r in x["rules"]}


def draw(rule, cands, n, rng, unit_use, prefer_reuse_last):
    """cands: list of (unit, title, entry). Greedy draw of n with the preference order of the module docstring."""
    iss, var, yr = Counter(), Counter(), Counter()
    pool = cands[:]
    rng.shuffle(pool)
    tie = {id(c): k for k, c in enumerate(pool)}
    out = []
    while pool and len(out) < n:
        def key(c):
            u, title = c[0], c[1]
            k_iss, k_var, k_hard = iss[u[1]], var[c[3]], 0 if c[4] else 1
            k_use, k_yr = unit_use[u], yr[I.year(title)]
            if prefer_reuse_last:                      # Medium: spreading units first
                return (k_use, k_iss, k_var, k_hard, k_yr, tie[id(c)])
            return (k_iss, k_var, k_hard, k_use, k_yr, tie[id(c)])
        best = min(pool, key=key)
        pool.remove(best)
        out.append(best)
        iss[best[0][1]] += 1
        var[best[3]] += 1
        yr[I.year(best[1])] += 1
        unit_use[best[0]] += 1
    return out


def candidates(stmt, rule, T00, H, M, single, hp):
    """One table per unit (the first in 00 order when a unit has two presentations)."""
    seen, out = set(), []
    for t in T00[stmt]:
        u = C.unit(stmt, t.title)
        if C.issuer(M[(stmt, t.title)]) in H or u in seen or t.title not in single[rule]:
            continue
        seen.add(u)
        e = single[rule][t.title]
        out.append((u, t.title, e, variant(rule, e.get("note")), (t.title, rule) in hp))
    return out


def evidence(rule, e):
    return dict(localization=RULES[rule]["localization"], evidence_rows=e["evidence_rows"],
                evidence_labels=e["evidence_labels"], edits=e["edits"], note=e.get("note", ""))


def write(kind, stmt, blocks, truth):
    d = ROOT / "data" / kind.lower() / stmt
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stmt}-{kind}.md").write_text("\n".join(blocks), encoding="utf-8")
    (d / f"{stmt}-{kind}.truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")


def build(stmt, T00, H, log):
    M = C.table_company()
    src = {t.title: t for t in T00[stmt]}
    single = {}
    rows1 = {}
    for r in RULES_BY_STMT[stmt]:
        single[r] = {e["table"]: e for e in json.loads((SINGLE / f"{stmt}_data" / f"{r}.manifest.json").read_text(encoding="utf-8"))}
        for h, rows in V.parse_md_tables(SINGLE / f"{stmt}_data" / f"{r}.md"):
            rows1[(h, r)] = rows
    hp = hard_pairs(stmt)
    order = sorted(RULES_BY_STMT[stmt], key=lambda r: (len(single[r]), r))     # rarest rule first
    meta = dict(statement=stmt, version="v2", seed=SEED, n_per_rule=N_PER_RULE, heldout_issuers=sorted(H),
                row_indexing="evidence_rows index the table's data rows 1..n_rows (column-header row excluded)")

    # ---------------- Easy ----------------
    rng = random.Random(f"{SEED}|EASY|{stmt}")
    use = Counter()
    tables, qs = {}, []
    for r in order:
        for u, title, e, var, inhard in draw(r, candidates(stmt, r, T00, H, M, single, hp), N_PER_RULE, rng, use, False):
            t0 = src[title]
            for label in ("VIOLATED", "COMPLIANT"):
                rs = (r,) if label == "VIOLATED" else ()
                tid = instance_id(title, rs)
                rows = rows1[(title, r)] if rs else t0.rows
                tables.setdefault(tid, (f"{title} — {tid}", rows))
                q = dict(qid=f"{tid}:{r}", header=f"{title} — {tid}", table=title, rule=r, label=label,
                         pair=f"{instance_id(title, ())}:{r}", issuer=u[1], period=u[2],
                         source=r if rs else f"{stmt}-00", source_sha=t0.sha, n_rows=len(rows) - 1,
                         variant=var, in_hard=inhard)
                if rs:
                    q.update(evidence(r, e))
                qs.append(q)
    rng.shuffle(qs)
    tid_order = []
    for q in qs:
        tid = q["header"].rsplit(" — ", 1)[1]
        if tid not in tid_order:
            tid_order.append(tid)
    write("EASY", stmt, [render(stmt, *tables[t]) for t in tid_order],
          dict(metadata=dict(task="easy_rule_verification", n_questions=len(qs), n_tables=len(tid_order),
                             design="minimal pairs: each violating table and its own compliant 00 version, same rule",
                             **meta), questions=qs))
    per = Counter(q["rule"] for q in qs if q["label"] == "VIOLATED")
    log.append(f"== {stmt}-EASY: {len(qs)} questions ({len(qs) // 2} minimal pairs) on {len(tid_order)} distinct tables, "
               f"{len({q['issuer'] for q in qs})} issuers")
    for r in RULES_BY_STMT[stmt]:
        rq = [q for q in qs if q["rule"] == r and q["label"] == "VIOLATED"]
        log.append(f"     {r}: {per[r]} pairs, {len({q['issuer'] for q in rq})} issuers, in Hard {sum(q['in_hard'] for q in rq)}, "
                   f"variants {dict(Counter(q['variant'] for q in rq)) if any(q['variant'] for q in rq) else '-'}")

    # ---------------- Medium ----------------
    rng = random.Random(f"{SEED}|MEDIUM|{stmt}")
    use = Counter()
    inst = []
    for r in order:
        for u, title, e, var, inhard in draw(r, candidates(stmt, r, T00, H, M, single, hp), N_PER_RULE, rng, use, True):
            tid = instance_id(title, (r,))
            inst.append(dict(id=tid, header=f"{title} — {tid}", table=title, answer=r, issuer=u[1], period=u[2],
                             source=r, source_sha=src[title].sha, n_rows=len(rows1[(title, r)]) - 1, variant=var,
                             in_hard=inhard, **evidence(r, e), _rows=rows1[(title, r)]))
    n_clean = round(len(inst) * CLEAN_SHARE / (1 - CLEAN_SHARE))
    seen, clean_c = set(), []
    for t in T00[stmt]:
        u = C.unit(stmt, t.title)
        if C.issuer(M[(stmt, t.title)]) not in H and u not in seen:
            seen.add(u)
            clean_c.append((u, t.title, None, "", False))
    for u, title, _, _, _ in draw("NONE", clean_c, n_clean, rng, use, True):
        t0 = src[title]
        tid = instance_id(title, ())
        inst.append(dict(id=tid, header=f"{title} — {tid}", table=title, answer="NONE", issuer=u[1], period=u[2],
                         source=f"{stmt}-00", source_sha=t0.sha, n_rows=len(t0.rows) - 1, variant="", in_hard=False,
                         _rows=t0.rows))
    rng.shuffle(inst)
    write("MEDIUM", stmt, [render(stmt, x["header"], x["_rows"]) for x in inst],
          dict(metadata=dict(task="medium_rule_identification", n_instances=len(inst), clean_share=CLEAN_SHARE,
                             answers=dict(Counter(x["answer"] for x in inst)), **meta),
               instances=[{k: v for k, v in x.items() if k != "_rows"} for x in inst]))
    uu = Counter(C.unit(stmt, x["table"]) for x in inst)
    log.append(f"== {stmt}-MEDIUM: {len(inst)} tables ({n_clean} NONE = {n_clean / len(inst):.0%}), "
               f"{len(uu)} company-periods (max uses {max(uu.values())}), {len({x['issuer'] for x in inst})} issuers; "
               f"answers {dict(sorted(Counter(x['answer'] for x in inst).items()))}")
    return len(qs), len(inst)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T00 = I.load_00()
    H = heldout()
    log = []
    ne = nm = 0
    for s in sys.argv[1:] or ["BS", "CF", "SE", "SI"]:
        a, b = build(s, T00, H, log)
        ne, nm = ne + a, nm + b
    log.append(f"total: Easy {ne} questions, Medium {nm} tables")
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs" / "eval_stats.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
