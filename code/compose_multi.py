#!/usr/bin/env python3
"""
compose_multi.py -- multi-violation tables (the Hard pool) from the base (00) tables.

For every 00 table and every set of 2 rules (BS / CF / SI also 3 rules; SE at most 2) whose single-rule injection
exists for that table, the single-rule injectors (code/inject.py) are applied one after another to the same
table, each with the seed of its single-rule injection (so an edit equals its XX-0k edit whenever possible). After
each step the table must violate exactly the rules applied so far. A combination is accepted when:
  * every rule of the set FAILS and every other rule keeps its 00 status (exact violated set)
  * no footing / SI-chain identity breaks beyond those the rules of the set may break
  * every numeric cell round-trips through the statement's house format
If the canonical order fails, the other orders are tried; combinations that fail in every order are logged
(conflicting edits, e.g. two rules needing the same line).

Outputs: data/multi_rule_violation/<S>/<S>-MULTI.md, .manifest.json, .skipped.tsv
Table headers: "<00 title> — H<8 hex>" (opaque instance id; the rule set is only in the manifest).
The Hard evaluation files (mix of 0-3 violations) are assembled later from 00, XX-0k and these pools.

Usage: python code/compose_multi.py [--stmt BS] [--limit N]
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject as I  # noqa: E402
import validators as V  # noqa: E402
from validators import render  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "data" / "single_rule_violation"
OUT = ROOT / "data" / "multi_rule_violation"
MAX_K = {"BS": 3, "CF": 3, "SE": 2, "SI": 3}


def accept_multi(rules, t0, t):
    stmt = t.stmt
    if t.rows == t0.rows:
        raise I.Skip("no change")
    for k in RULES_BY_STMT[stmt]:
        s0, s1 = V.VALIDATORS[k](t0.rows).status, V.VALIDATORS[k](t.rows).status
        if k in rules:
            if s1 != "FAIL":
                raise I.Skip(f"{k} not violated ({s1})")
        elif s0 != s1:
            raise I.Skip(f"side effect {k}: {s0} -> {s1}")
    new = I.issues(stmt, t.rows) - I.issues(stmt, t0.rows)
    bad = [x for x in new if not any(r in I.ALLOWED_BREAKS and re.match(I.ALLOWED_BREAKS[r], x) for r in rules)]
    if bad:
        raise I.Skip(f"footing broken: {sorted(bad)[0][:80]}")
    for r in t.rows[1:]:
        cells = r[1:] if stmt == "SE" else r[I.VI[stmt]:]
        if not all(I.roundtrip_ok(stmt, c) for c in cells):
            raise I.Skip(f"format cue in {r}")


def compose(t0, order, ctx):
    """Apply the injectors of `order` in sequence. Returns (table, steps) or raises Skip."""
    cur = t0
    base = {id(r): k for k, r in enumerate(t0.rows)}       # row object -> row index in the 00 table
    steps = []                                              # per rule: edits / evidence with row objects of `cur`
    for i, rule in enumerate(order):
        rng = I.seed_rng(rule, t0.title, t0.sha)            # same seed as the single-rule injection
        chosen, last = None, "no candidate edit"
        try:
            for t in I.INJECTORS[rule](cur, ctx, rng):
                try:
                    accept_multi(order[:i + 1], t0, t)
                except I.Skip as e:
                    last = str(e)
                    continue
                chosen = t
                break
        except I.Skip as e:
            last = str(e)
        if chosen is None:
            raise I.Skip(f"{rule} after {'+'.join(order[:i]) or '00'}: {last}")
        t = chosen
        inv = {}                                            # index in cur -> row object in t
        for r in t.rows:
            if id(r) in t.orig:
                inv[t.orig[id(r)]] = r
        remap = lambda r: inv.get(cur.pos(r)) if r is not None and any(r is x for x in cur.rows) else None  # noqa: E731
        for s in steps:
            s["evidence"] = [x for x in (remap(r) for r in s["evidence"]) if x is not None]
            for e in s["edits"]:
                e["row"] = remap(e["row"])
        new_base = {}
        for r in t.rows:
            if id(r) in t.orig:
                new_base[id(r)] = base.get(id(cur.rows[t.orig[id(r)]]))
        edits = []
        for e in t.edits:
            e = dict(e)
            if e["op"] == "delete" and e.get("src_pos") is not None:
                e["src_pos"] = base.get(id(cur.rows[e["src_pos"]]))
            edits.append(e)
        steps.append(dict(rule=rule, edits=edits, evidence=list(t.evidence), derived=t.derived, note=t.note))
        base, cur = new_base, t
    return cur, steps


def instance_id(title, rules):
    return "H" + hashlib.sha256(f"{title}|{'+'.join(sorted(rules))}".encode()).hexdigest()[:8]


def entry(t0, t, rules, order, steps, iid):
    def where(r):
        return next((k for k, x in enumerate(t.rows) if x is r), None)
    lab = (lambda r: r[0]) if t.stmt == "SE" else t.item
    per = {}
    for s in steps:
        ev = sorted({where(r) for r in s["evidence"] if where(r) is not None})
        per[s["rule"]] = dict(
            edits=[dict(op=e["op"], row=where(e["row"]) if e["row"] is not None else None, src_row=e.get("src_pos"),
                        column=e["col"], old=e["old"], new=e["new"]) for e in s["edits"]],
            evidence_rows=ev, evidence_labels=[lab(t.rows[i]) for i in ev], derived=s["derived"], note=s["note"])
    return dict(id=iid, table=t0.title, header=f"{t0.title} — {iid}", rules=sorted(rules), order=list(order),
                source_index=t0.index, source_sha=t0.sha, per_rule=per)


def run_chunk(args):
    stmt, lo, hi = args
    T = I.load_00()
    ctx = I.build_ctx(T)
    have = {}
    for r in RULES_BY_STMT[stmt]:
        for e in json.loads((SINGLE / f"{stmt}_data" / f"{r}.manifest.json").read_text(encoding="utf-8")):
            have.setdefault(e["table"], set()).add(r)
    out, man, skipped = [], [], []
    for t0 in T[stmt][lo:hi]:
        rs = sorted(have.get(t0.title, ()))
        for k in range(2, MAX_K[stmt] + 1):
            for combo in itertools.combinations(rs, k):
                iid = instance_id(t0.title, combo)
                res, why = None, None
                for order in itertools.permutations(combo):
                    try:
                        res = (order,) + compose(t0, order, ctx)
                        break
                    except I.Skip as e:
                        why = why or str(e)
                if res is None:
                    skipped.append((t0.title, "+".join(combo), why))
                    continue
                order, t, steps = res
                hdr = f"{t0.title} — {iid}"
                out.append(render(stmt, hdr, t.rows))
                man.append(entry(t0, t, combo, order, steps, iid))
    return out, man, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stmt", nargs="*")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    stmts = a.stmt or ["BS", "CF", "SE", "SI"]
    T = I.load_00()
    jobs = []
    for stmt in stmts:
        n = min(len(T[stmt]), a.limit or 10 ** 9)
        jobs += [(stmt, lo, min(lo + 6, n)) for lo in range(0, n, 6)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(run_chunk, jobs))
    for stmt in stmts:
        out, man, skipped = [], [], []
        for (s, lo, hi), (o, m, k) in zip(jobs, parts):
            if s == stmt:
                out += o
                man += m
                skipped += k
        d = OUT / stmt
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{stmt}-MULTI.md").write_text("\n".join(out), encoding="utf-8")
        (d / f"{stmt}-MULTI.manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / f"{stmt}-MULTI.skipped.tsv").write_text("table\trules\treason\n" + "".join(f"{x}\t{y}\t{z}\n" for x, y, z in skipped),
                                                      encoding="utf-8")
        by_k = {}
        for m in man:
            by_k[len(m["rules"])] = by_k.get(len(m["rules"]), 0) + 1
        print(f"{stmt}: {len(man)} multi-violation tables {dict(sorted(by_k.items()))}; {len(skipped)} combinations skipped")


if __name__ == "__main__":
    main()
