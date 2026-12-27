#!/usr/bin/env python3
"""
verify_injections.py -- independent re-check of the written XX-0k files (reads only files on disk).

For every rule file XX-0k.md and its manifest:
  * every table title exists in the frozen XX-00.md, appears once, in 00 order; source hash matches FROZEN_00.tsv
  * validator k = FAIL; every other rule of the statement has the same status as on the 00 table
  * footing / SI-chain: no identity broken beyond those rule k may break
  * every numeric cell round-trips through the statement's house format
  * the rows that differ from the 00 table are exactly the rows the manifest says were edited / inserted / deleted
  * evidence rows exist and carry the manifest's labels
  * injected + skipped = all 00 tables
Usage: python code/verify_injections.py [--rule BS-05]     # single-violation files
       python code/verify_injections.py --multi | --hard | --easy | --medium
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject as I  # noqa: E402
import validators as V  # noqa: E402
from rules import RULES, RULES_BY_STMT  # noqa: E402

D = I.D


def check_rule(rule, T00, frozen):
    stmt = rule[:2]
    d = D / f"{stmt}_data"
    tabs = V.parse_md_tables(d / f"{rule}.md")
    man = json.loads((d / f"{rule}.manifest.json").read_text(encoding="utf-8"))
    skipped = [l.split("\t")[0] for l in (d / f"{rule}.skipped.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    src = {t.title: t for t in T00[stmt]}
    order = [t.title for t in T00[stmt]]
    errs = []
    titles = [h for h, _ in tabs]
    if len(set(titles)) != len(titles):
        errs.append("duplicate titles")
    if [o for o in order if o in titles] != titles:
        errs.append("tables not in 00 order")
    if sorted(titles + skipped) != sorted(order):
        errs.append(f"injected {len(titles)} + skipped {len(skipped)} != 00 {len(order)}")
    if [m["table"] for m in man] != titles:
        errs.append("manifest order / titles differ from the file")
    for (h, rows), m in zip(tabs, man):
        t0 = src.get(h)
        if t0 is None:
            errs.append(f"{h}: not in 00")
            continue
        e = []
        if frozen.get((stmt, h)) != m["source_sha"] or t0.sha != m["source_sha"]:
            e.append("source hash mismatch")
        if V.VALIDATORS[rule](rows).status != "FAIL":
            e.append(f"{rule} not FAIL")
        for k in RULES_BY_STMT[stmt]:
            if k != rule and V.VALIDATORS[k](rows).status != V.VALIDATORS[k](t0.rows).status:
                e.append(f"side effect on {k}")
        new = I.issues(stmt, rows) - I.issues(stmt, t0.rows)
        allowed = I.ALLOWED_BREAKS.get(rule)
        bad = [x for x in new if not (allowed and re.match(allowed, x))]
        if bad:
            e.append(f"footing: {bad[0][:70]}")
        for r in rows[1:]:
            cells = r[1:] if stmt == "SE" else r[I.VI[stmt]:]
            if not all(I.roundtrip_ok(stmt, c) for c in cells):
                e.append(f"format: {r}")
                break
        # differing rows vs manifest
        sm = difflib.SequenceMatcher(a=[tuple(x) for x in t0.rows], b=[tuple(x) for x in rows], autojunk=False)
        changed_new, changed_old = set(), set()
        for op, a1, a2, b1, b2 in sm.get_opcodes():
            if op != "equal":
                changed_old.update(range(a1, a2))
                changed_new.update(range(b1, b2))
        m_new = {x["row"] for x in m["edits"] if x["row"] is not None}
        m_old = {x["src_row"] for x in m["edits"] if x.get("src_row") is not None}
        n_del = sum(1 for x in m["edits"] if x["op"] == "delete")
        n_ins = sum(1 for x in m["edits"] if x["op"] in ("insert", "move"))
        if len(rows) != len(t0.rows) - n_del + n_ins:
            e.append(f"row count {len(rows)} != 00 {len(t0.rows)} - {n_del} deleted + {n_ins} inserted")
        if not changed_new and not changed_old:
            e.append("identical to 00")
        if not changed_new <= m_new:
            e.append(f"unlogged changed rows {sorted(changed_new - m_new)[:5]}")
        if any(rows[i] == t0.rows[i] for i in m_new if i < len(rows) and i < len(t0.rows)
               and all(x["op"] in ("set", "relabel") for x in m["edits"] if x["row"] == i)):
            e.append("manifest edit with no effect")
        lab = (lambda r: r[0]) if stmt == "SE" else (lambda r: r[1] if stmt == "SI" else r[2])
        for i, l in zip(m["evidence_rows"], m["evidence_labels"]):
            if not (0 < i < len(rows)) or lab(rows[i]) != l:
                e.append(f"evidence row {i} mismatch")
        if RULES[rule]["localization"] != "omission" and not m["evidence_rows"]:
            e.append("no evidence rows")
        if e:
            errs.append(f"{h}: {'; '.join(e)}")
    return len(tabs), len(skipped), errs


def check_multi(stmt, T00, frozen):
    """Multi-violation pool: exact violated set, footing, format, manifest rows / evidence, unique opaque headers."""
    d = D.parent / "multi_rule_violation" / stmt
    tabs = V.parse_md_tables(d / f"{stmt}-MULTI.md")
    man = json.loads((d / f"{stmt}-MULTI.manifest.json").read_text(encoding="utf-8"))
    src = {t.title: t for t in T00[stmt]}
    errs = []
    if [m["header"] for m in man] != [h for h, _ in tabs]:
        errs.append("manifest headers differ from the file")
    if len({h for h, _ in tabs}) != len(tabs):
        errs.append("duplicate headers")
    lab = (lambda r: r[0]) if stmt == "SE" else (lambda r: r[1] if stmt == "SI" else r[2])
    for (h, rows), m in zip(tabs, man):
        t0 = src.get(m["table"])
        e = []
        if t0 is None or frozen.get((stmt, m["table"])) != m["source_sha"]:
            errs.append(f"{h}: source missing / hash mismatch")
            continue
        if any(r in h for r in RULES):
            e.append("rule id leaked into header")
        got = {k for k in RULES_BY_STMT[stmt] if V.VALIDATORS[k](rows).status == "FAIL"}
        if got != set(m["rules"]):
            e.append(f"violated {sorted(got)} != {m['rules']}")
        for k in RULES_BY_STMT[stmt]:
            if k not in m["rules"] and V.VALIDATORS[k](rows).status != V.VALIDATORS[k](t0.rows).status:
                e.append(f"side effect on {k}")
        new = I.issues(stmt, rows) - I.issues(stmt, t0.rows)
        bad = [x for x in new if not any(r in I.ALLOWED_BREAKS and re.match(I.ALLOWED_BREAKS[r], x) for r in m["rules"])]
        if bad:
            e.append(f"footing: {bad[0][:70]}")
        for r in rows[1:]:
            cells = r[1:] if stmt == "SE" else r[I.VI[stmt]:]
            if not all(I.roundtrip_ok(stmt, c) for c in cells):
                e.append(f"format: {r}")
                break
        sm = difflib.SequenceMatcher(a=[tuple(x) for x in t0.rows], b=[tuple(x) for x in rows], autojunk=False)
        changed_new = set()
        for op, a1, a2, b1, b2 in sm.get_opcodes():
            if op != "equal":
                changed_new.update(range(b1, b2))
        m_new = {x["row"] for p in m["per_rule"].values() for x in p["edits"] if x["row"] is not None}
        if not changed_new <= m_new:
            e.append(f"unlogged changed rows {sorted(changed_new - m_new)[:5]}")
        n_del = sum(1 for p in m["per_rule"].values() for x in p["edits"] if x["op"] == "delete")
        n_ins = sum(1 for p in m["per_rule"].values() for x in p["edits"] if x["op"] in ("insert", "move"))
        if len(rows) != len(t0.rows) - n_del + n_ins:
            e.append("row count does not reconcile with manifest")
        for rule, p in m["per_rule"].items():
            for i, l in zip(p["evidence_rows"], p["evidence_labels"]):
                if not (0 < i < len(rows)) or lab(rows[i]) != l:
                    e.append(f"{rule} evidence row {i} mismatch")
            if RULES[rule]["localization"] != "omission" and not p["evidence_rows"]:
                e.append(f"{rule} no evidence rows")
        if e:
            errs.append(f"{h}: {'; '.join(e)}")
    return len(tabs), errs


def check_hard(stmt, T00, frozen):
    """Hard evaluation file: provenance (body = source table byte-for-byte), exact violated set, held-out issuers absent,
    one instance per (issuer, period), opaque headers, evidence rows, mix as declared."""
    import companies as C
    from collections import Counter
    from compose_multi import instance_id
    d = D.parent / "hard" / stmt
    tabs = V.parse_md_tables(d / f"{stmt}-HARD.md")
    truth = json.loads((d / f"{stmt}-HARD.truth.json").read_text(encoding="utf-8"))
    meta, inst = truth["metadata"], truth["instances"]
    src = {t.title: t for t in T00[stmt]}
    H = {l.split("\t")[0] for l in (D.parent / "splits" / "heldout_issuers.tsv").read_text(encoding="utf-8").splitlines()[1:]}
    M = C.table_company()
    single = {}
    for r in RULES_BY_STMT[stmt]:
        for h, rows in V.parse_md_tables(D / f"{stmt}_data" / f"{r}.md"):
            single[(h, r)] = rows
    pool = dict(V.parse_md_tables(D.parent / "multi_rule_violation" / stmt / f"{stmt}-MULTI.md"))
    pman = {m["id"]: m for m in json.loads((D.parent / "multi_rule_violation" / stmt / f"{stmt}-MULTI.manifest.json")
                                          .read_text(encoding="utf-8"))}
    lab = (lambda r: r[0]) if stmt == "SE" else (lambda r: r[1] if stmt == "SI" else r[2])
    errs = []
    if [x["header"] for x in inst] != [h for h, _ in tabs]:
        errs.append("truth headers differ from the file")
    if len({h for h, _ in tabs}) != len(tabs):
        errs.append("duplicate headers")
    units = Counter(C.unit(stmt, x["table"]) for x in inst)
    if any(v > 1 for v in units.values()):
        errs.append(f"unit used twice: {[u for u, v in units.items() if v > 1][:3]}")
    mix = Counter(len(x["rules"]) for x in inst)
    if {str(k): v for k, v in mix.items()} != meta["mix"]:
        errs.append(f"mix {dict(mix)} != declared {meta['mix']}")
    for (h, rows), x in zip(tabs, inst):
        e = []
        t0 = src.get(x["table"])
        if t0 is None or frozen.get((stmt, x["table"])) != x["source_sha"] or t0.sha != x["source_sha"]:
            errs.append(f"{h}: source missing / hash mismatch")
            continue
        if C.issuer(M[(stmt, x["table"])]) in H:
            e.append("held-out issuer")
        if h != f"{x['table']} — {instance_id(x['table'], x['rules'])}" or any(r in h for r in RULES):
            e.append("header not opaque / id mismatch")
        k = len(x["rules"])
        ref = (t0.rows if k == 0 else single.get((x["table"], x["rules"][0])) if k == 1
               else pool.get(pman[x["source"].split(":")[1]]["header"]))
        if ref != rows:
            e.append("body differs from its source table")
        got = {r for r in RULES_BY_STMT[stmt] if V.VALIDATORS[r](rows).status == "FAIL"}
        if got != set(x["rules"]):
            e.append(f"violated {sorted(got)} != {x['rules']}")
        for r in RULES_BY_STMT[stmt]:
            if r not in x["rules"] and V.VALIDATORS[r](rows).status != V.VALIDATORS[r](t0.rows).status:
                e.append(f"side effect on {r}")
        new = I.issues(stmt, rows) - I.issues(stmt, t0.rows)
        if [y for y in new if not any(r in I.ALLOWED_BREAKS and re.match(I.ALLOWED_BREAKS[r], y) for r in x["rules"])]:
            e.append("footing")
        if set(x["per_rule"]) != set(x["rules"]) or x["n_rows"] != len(rows) - 1:
            e.append("truth fields inconsistent")
        for r, p in x["per_rule"].items():
            if any(not (0 < i < len(rows)) or lab(rows[i]) != l for i, l in zip(p["evidence_rows"], p["evidence_labels"])):
                e.append(f"{r} evidence mismatch")
            if RULES[r]["localization"] != "omission" and not p["evidence_rows"]:
                e.append(f"{r} no evidence rows")
        if e:
            errs.append(f"{h}: {'; '.join(e)}")
    return len(tabs), errs


def check_eval(kind, stmt, T00, frozen):
    """Easy / Medium evaluation files: provenance (body = 00 / XX-0k table byte-for-byte), label re-derived by the
    validators, opaque ids, held-out issuers absent, no repeated (company-period, rule, label), minimal pairs (Easy),
    per-rule counts, clean share (Medium), evidence rows."""
    import companies as C
    from collections import Counter
    from compose_multi import instance_id
    d = D.parent / kind.lower() / stmt
    tabs = V.parse_md_tables(d / f"{stmt}-{kind.upper()}.md")
    truth = json.loads((d / f"{stmt}-{kind.upper()}.truth.json").read_text(encoding="utf-8"))
    meta = truth["metadata"]
    qs = truth["questions"] if kind == "Easy" else truth["instances"]
    src = {t.title: t for t in T00[stmt]}
    H = {l.split("\t")[0] for l in (D.parent / "splits" / "heldout_issuers.tsv").read_text(encoding="utf-8").splitlines()[1:]}
    M = C.table_company()
    single, n_elig = {}, Counter()
    for r in RULES_BY_STMT[stmt]:
        for h, rows in V.parse_md_tables(D / f"{stmt}_data" / f"{r}.md"):
            single[(h, r)] = rows
            if C.issuer(M[(stmt, h)]) not in H:
                n_elig[r] += 1
    lab = (lambda r: r[0]) if stmt == "SE" else (lambda r: r[1] if stmt == "SI" else r[2])
    body = dict(tabs)
    errs = []
    if len(body) != len(tabs):
        errs.append("duplicate table headers")
    used = {q["header"] for q in qs}
    if set(body) != used:
        errs.append(f"tables without questions or questions without tables: {len(set(body) ^ used)}")
    if kind == "Medium" and [q["header"] for q in qs] != [h for h, _ in tabs]:
        errs.append("truth order differs from the file")
    stat = {}
    for h, rows in tabs:
        stat[h] = {k: V.VALIDATORS[k](rows).status for k in RULES_BY_STMT[stmt]}
    key = Counter()
    for q in qs:
        e = []
        h, title = q["header"], q["table"]
        t0 = src.get(title)
        if t0 is None or frozen.get((stmt, title)) != q["source_sha"] or t0.sha != q["source_sha"]:
            errs.append(f"{h}: source missing / hash mismatch")
            continue
        rows = body.get(h)
        if rows is None:
            continue
        rule = q["rule"] if kind == "Easy" else (None if q["answer"] == "NONE" else q["answer"])
        violated = rule if (kind == "Medium" or q["label"] == "VIOLATED") else None
        rs = (violated,) if violated else ()
        if h != f"{title} — {instance_id(title, rs)}" or any(r in h for r in RULES):
            e.append("header not opaque / id mismatch")
        if rows != (single.get((title, violated)) if violated else t0.rows):
            e.append("body differs from its source table")
        s0 = {k: V.VALIDATORS[k](t0.rows).status for k in RULES_BY_STMT[stmt]}
        for k in RULES_BY_STMT[stmt]:
            want = "FAIL" if k == violated else s0[k]
            if stat[h][k] != want:
                e.append(f"{k} {stat[h][k]} != expected {want}")
        if kind == "Easy" and s0[q["rule"]] != "PASS":
            e.append(f"rule {q['rule']} not applicable on the 00 table")
        if C.issuer(M[(stmt, title)]) in H:
            e.append("held-out issuer")
        key[(C.unit(stmt, title), q.get("rule", q.get("answer")), q.get("label", ""))] += 1
        if violated:
            for i, l in zip(q["evidence_rows"], q["evidence_labels"]):
                if not (0 < i < len(rows)) or lab(rows[i]) != l:
                    e.append("evidence mismatch")
            if RULES[violated]["localization"] != "omission" and not q["evidence_rows"]:
                e.append("no evidence rows")
        if q["n_rows"] != len(rows) - 1:
            e.append("n_rows")
        if e:
            errs.append(f"{q.get('qid', h)}: {'; '.join(e)}")
    if any(v > 1 for v in key.values()):
        errs.append(f"repeated (company-period, rule, label): {[k for k, v in key.items() if v > 1][:3]}")
    for r in RULES_BY_STMT[stmt]:
        if kind == "Easy":
            n = Counter(q["label"] for q in qs if q["rule"] == r)
            pairs = Counter(q["pair"] for q in qs if q["rule"] == r)
            if n["VIOLATED"] != n["COMPLIANT"] or any(v != 2 for v in pairs.values()):
                errs.append(f"{r}: minimal pairs incomplete")
            nv = n["VIOLATED"]
        else:
            nv = sum(1 for q in qs if q["answer"] == r)
        if nv != min(meta["n_per_rule"], n_elig[r]):
            errs.append(f"{r}: {nv} violating, expected {min(meta['n_per_rule'], n_elig[r])}")
    if kind == "Medium":
        share = sum(1 for q in qs if q["answer"] == "NONE") / len(qs)
        if abs(share - meta["clean_share"]) > 0.01:
            errs.append(f"clean share {share:.3f}")
    return len(qs), errs


def _easy(stmt):
    return check_eval("Easy", stmt, I.load_00(), _frozen())


def _medium(stmt):
    return check_eval("Medium", stmt, I.load_00(), _frozen())


def _hard(stmt):
    return check_hard(stmt, I.load_00(), _frozen())


def _multi(stmt):
    return check_multi(stmt, I.load_00(), _frozen())


def _frozen():
    frozen = {}
    for l in (D.parent / "FROZEN_00.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        kind, stmt, idx, title, sha = l.split("\t")
        if kind == "TABLE":
            frozen[(stmt, title)] = sha
    return frozen


def _one(rule):
    return check_rule(rule, I.load_00(), _frozen())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", nargs="*")
    ap.add_argument("--multi", nargs="*", help="check the multi-violation pools of these statements instead")
    ap.add_argument("--hard", nargs="*", help="check the Hard evaluation files of these statements instead")
    ap.add_argument("--easy", nargs="*", help="check the Easy evaluation files")
    ap.add_argument("--medium", nargs="*", help="check the Medium evaluation files")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    mode = next(((k, f, v) for k, f, v in (("HARD", _hard, a.hard), ("MULTI", _multi, a.multi),
                                          ("EASY", _easy, a.easy), ("MEDIUM", _medium, a.medium)) if v is not None), None)
    if mode:
        kind, fn, sel = mode
        stmts = sel or ["BS", "CF", "SE", "SI"]
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            res = dict(zip(stmts, ex.map(fn, stmts)))
        tot = 0
        for s in stmts:
            n, errs = res[s]
            tot += len(errs)
            print(f"{s}-{kind}: {n} tables, {len(errs)} problems")
            for x in errs[:8]:
                print("    ", x)
        print("ALL OK" if not tot else f"{tot} problems")
        return 1 if tot else 0
    rules = a.rule or list(I.INJECTORS)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        results = dict(zip(rules, ex.map(_one, rules)))
    total_err = 0
    for rule in rules:
        n, s, errs = results[rule]
        total_err += len(errs)
        print(f"{rule}: {n} injected, {s} skipped, {len(errs)} problems")
        for x in errs[:8]:
            print("    ", x)
    print("ALL OK" if not total_err else f"{total_err} problems")
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main())
