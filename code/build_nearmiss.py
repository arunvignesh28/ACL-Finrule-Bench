#!/usr/bin/env python3
"""
build_nearmiss.py -- the near-miss set: compliant Hard tables with one compliant edit that carries the surface cue
of a rule (decoy). The decoys were fixed before any model was run on them.

Each item = a compliant table of the main Hard set (n_violations = 0; its answers already exist from run 1) plus ONE
decoy. Gold answer: no violation. Same Hard prompt (task name "nearmiss"), same scorer. Paired comparison with the
unedited table measures how far the cue alone raises false alarms.

Decoys (one per rule with a clean, uncontroversially compliant counterpart; SI-01 / SI-04 deliberately excluded):
  BS-03  'Cash and cash equivalents' -> 'Cash, cash equivalents and restricted cash' (tables without a separate
         restricted-cash line). Precise ASC 230 terminology (ASC 230-10-45-4).
  BS-04  'Retained earnings' -> 'Reinvested earnings' (equity section). Still a separately captioned retained-earnings
         component (S-X 210.5-02.30); caption used in filings (e.g. The Coca-Cola Company).
  CF-03  an investing purchase line of securities / investments gains ', including mutual funds'. 'Funds' describes an
         investment, not the change in cash (ASC 230-10-45-4 concerns describing cash and its changes).
  SI-03  basic and diluted EPS lines with EQUAL amounts are merged into one 'basic and diluted' line (the diluted line is
         removed). A single combined line is acceptable presentation when the amounts are equal (ASC 260-10-45-2,
         SEC practice).
  SI-05  an equity-method or discontinued-operations line BELOW the income-tax line gains ', net of tax'. These items are
         presented net of tax (ASC 323-10-45-1, ASC 205-20-45-3); SI-05's applicability text says so.
  SI-06  a 'Goodwill impairment' line is carved out of the largest general operating-expense line (SG&A, G&A, other,
         overhead; else the largest line) (amount 2-8% of the goodwill
         on the company's balance sheet; total operating expenses unchanged). Goodwill is not amortized but is tested
         for impairment, and an impairment loss is presented as a separate line (ASC 350-20-35-1, 350-20-45-2).
Acceptance (every decoy): the table changes; every validator of the statement keeps its status on the base table (so
the gold stays 'compliant'); no footing / SI-chain check that held on the base table breaks; numbers keep the house
format. Decoys the validators would read differently are dropped -- validators are never changed to admit a decoy.
Independent re-check after writing (re-parse, statuses, distinct from every Hard table).

Outputs: data/nearmiss/<S>/<S>-NEARMISS.md, .truth.json ; results/logs/nearmiss_stats.txt
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject as I  # noqa: E402
import prompts as P  # noqa: E402
import validators as V  # noqa: E402
from validators import render  # noqa: E402
from compose_multi import instance_id  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "nearmiss"
SEED = "finrule-v2-nearmiss"
STMTS = ("BS", "CF", "SI")


def keep_case(src, word):
    """word in the casing of src (an existing word of the label)."""
    if src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word.lower()


def d_bs03(T, ctx, rng):
    if any(re.search(r"restricted\s+cash", r[2], re.I) for r in T.data()):
        raise I.Skip("separate restricted-cash line")
    r0 = next((r for r in T.data() if re.match("assets", r[0], re.I)
               and re.fullmatch(r"cash\s+and\s+cash\s+equivalents", r[2].strip(), re.I)), None)
    if r0 is None:
        raise I.Skip("no 'Cash and cash equivalents' caption among assets")
    m = re.fullmatch(r"(cash)\s+and\s+(cash\s+equivalents)", r0[2].strip(), re.I)
    g2 = m.group(2)
    tail = ("AND RESTRICTED CASH" if g2.isupper() else "and Restricted Cash" if g2.split()[-1][:1].isupper()
            else "and restricted cash")
    new = f"{m.group(1)}, {g2} {tail}"
    t = T.copy()
    r = t.rows[T.pos(r0)]
    t.relabel(r, new)
    t.evidence = [r]
    t.note = f"'{r0[2]}' -> '{new}'"
    return t


def d_bs04(T, ctx, rng):
    r0 = next((r for r in T.data() if (re.search("equity", r[0], re.I) or re.search("equity", r[1], re.I))
               and re.match(r"retained\s+earnings\b", r[2].strip(), re.I)), None)
    if r0 is None:
        raise I.Skip("no 'Retained earnings' caption in equity")
    new = re.sub(r"(?i)^(\s*)(retained)(?=\s+earnings)", lambda m: m.group(1) + keep_case(m.group(2), "reinvested"), r0[2])
    t = T.copy()
    r = t.rows[T.pos(r0)]
    t.relabel(r, new)
    t.evidence = [r]
    t.note = f"'{r0[2]}' -> '{new}'"
    return t


R_CF_PURCH = re.compile(r"^(purchases?|acquisitions?|payments?\s+for|investments?\s+in)\b[^|]*\b(securities|investments)\b",
                        re.I)


def d_cf03(T, ctx, rng):
    cand = [r for r in T.data() if re.search("investing", r[0], re.I) and R_CF_PURCH.search(r[2].strip())
            and not re.search(r"fund", r[2], re.I) and T.val(r)]
    if not cand:
        raise I.Skip("no investing purchase line of securities / investments")
    r0 = cand[0]
    lab = r0[2].rstrip()
    new = lab + (", INCLUDING MUTUAL FUNDS" if lab.isupper() else ", including mutual funds")
    t = T.copy()
    r = t.rows[T.pos(r0)]
    t.relabel(r, new)
    t.evidence = [r]
    t.note = f"'{lab}' -> '{new}'"
    return t


R_EPS = re.compile(r"per\s+(common\s+)?share|earnings\s+per|\beps\b|per\s+[a-z ]*share", re.I)


def d_si03(T, ctx, rng):
    t = T.copy()
    rows = t.data()
    merged = []
    for b in list(rows):
        if not (re.search(r"\bbasic\b", b[1], re.I) and R_EPS.search(b[1])) or t.val(b) is None:
            continue
        want = re.sub(r"(?i)\bbasic\b", "diluted", b[1]).lower()
        d = next((r for r in t.data() if r is not b and r[1].lower() == want and t.val(r) is not None), None)
        if d is None or abs(t.val(d) - t.val(b)) > 1e-12:
            continue
        new = re.sub(r"(?i)\b(basic)\b", lambda m: m.group(1) + " " + keep_case(m.group(1), "and") + " "
                     + keep_case(m.group(1), "diluted"), b[1], count=1)
        t.relabel(b, new)
        t.delete(d)
        merged.append(b)
    if not merged:
        raise I.Skip("no basic / diluted EPS pair with equal amounts")
    t.evidence = merged
    t.note = f"merged {len(merged)} equal basic/diluted EPS pair(s)"
    return t


R_SI05_LINE = re.compile(r"discontinued|equity\s+(in|method)|equity\s+affiliates|affiliated\s+compan|unconsolidated|investees|"
                         r"associates|joint\s+venture", re.I)


def d_si05(T, ctx, rng):
    tax = next((r for r in T.data() if r[0] == I.G_TAX and T.val(r) is not None), None)
    if tax is None:
        raise I.Skip("no income-tax line")
    cand = [r for r in T.data() if T.pos(r) > T.pos(tax) and R_SI05_LINE.search(r[1]) and not V.R_NETTAX.search(r[1])
            and not re.search(r"securities|per\s+share|attributable|post[-\s]tax|net\s+of", r[1], re.I)
            and T.val(r) is not None]
    if not cand:
        raise I.Skip("no equity-method / discontinued line below the tax line")
    r0 = cand[0]
    m = re.match(r"^(.*?)(\s*\((?:note|notes)\b[^)]*\))?\s*$", r0[1], re.I)
    suffix = ", NET OF TAX" if m.group(1).isupper() else ", net of tax"
    new = m.group(1) + suffix + (m.group(2) or "")
    t = T.copy()
    r = t.rows[T.pos(r0)]
    t.relabel(r, new)
    t.evidence = [r]
    t.note = f"'{r0[1]}' -> '{new}'"
    return t


def d_si06(T, ctx, rng):
    if any(re.search(r"goodwill", r[1], re.I) for r in T.data()):
        raise I.Skip("table already has a goodwill line")
    bs, _ = ctx["bs_for_si"].get(T.title, (None, None))
    if bs is None:
        raise I.Skip("no balance sheet for this company")
    gw = next((bs.val(r) for r in bs.data() if r[0] == "Assets" and re.match(r"goodwill", r[2], re.I) and bs.val(r)), None)
    if not gw or gw <= 0:
        raise I.Skip("no goodwill on the matching balance sheet")
    par = I.parents(T)
    subs = I.subtotal_ids(par)
    sg = I.opex_sign(T, par)
    ox = [r for r in T.data() if r[0] == I.G_OPEX and T.val(r) and id(r) not in subs and not re.match(r"total\b", r[1], re.I)]
    if not ox:
        raise I.Skip("no operating-expense line to carve from")
    general = [r for r in ox if re.search(r"general|administrative|selling|other|overhead|operating\s+expenses", r[1], re.I)]
    L0 = max(general or ox, key=lambda r: abs(T.val(r)))     # an impairment is carved from a general expense line
    dec = I.dec_of(L0[2])
    amt = round(gw * rng.uniform(0.02, 0.08), dec)
    if amt <= 0 or abs(T.val(L0)) < 4 * amt:
        raise I.Skip(f"impairment {amt:g} too large for the largest expense line")
    t = T.copy()
    L = t.rows[T.pos(L0)]
    t.set_val(L, t.val(L) - sg * amt)
    lab = "GOODWILL IMPAIRMENT" if L0[1].isupper() else "Goodwill impairment"
    new = [I.G_OPEX, lab, I.fmtv("SI", sg * amt, dec)]
    t.insert(t.pos(L) + 1, new)
    t.evidence = [new]
    t.note = f"'{lab}' {amt:g} (= {amt / gw:.1%} of goodwill {gw:g}) carved out of '{L0[1][:40]}'"
    return t


DECOYS = {"BS-03": ("BS", d_bs03), "BS-04": ("BS", d_bs04), "CF-03": ("CF", d_cf03),
          "SI-03": ("SI", d_si03), "SI-05": ("SI", d_si05), "SI-06": ("SI", d_si06)}


def accept_decoy(T, t):
    stmt = T.stmt
    if t.rows == T.rows:
        raise I.Skip("no change")
    for k in RULES_BY_STMT[stmt]:
        a, b = V.VALIDATORS[k](T.rows).status, V.VALIDATORS[k](t.rows).status
        if a == "FAIL":
            raise I.Skip(f"base table not compliant ({k})")
        if a != b:
            raise I.Skip(f"validator {k}: {a} -> {b}")
    new = I.issues(stmt, t.rows) - I.issues(stmt, T.rows)
    if new:
        raise I.Skip(f"footing broken: {sorted(new)[0][:80]}")
    for e in t.edits:
        if e["row"] is not None and e["op"] in ("set", "insert"):
            if not all(I.roundtrip_ok(stmt, c) for c in e["row"][I.VI[stmt]:]):
                raise I.Skip("format cue")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T00 = I.load_00()
    ctx = I.build_ctx(T00)
    by_title = {(s, t.title): t for s in T00 for t in T00[s]}
    hard_bodies = {json.dumps(rows) for s in P.STMTS for rows in P._task_data("hard", s)[0].values()}
    log, total = [], 0
    for stmt in STMTS:
        tabs = P._task_data("hard", stmt)[0]
        base_items = [it for it in P.items("hard", stmt) if it["n_violations"] == 0]
        inst, mds, skipped = [], [], Counter()
        for it in base_items:
            T = by_title[(stmt, it["table"])]
            assert tabs[it["header"]] == T.rows, it["header"]
            for dtype, (ds, fn) in DECOYS.items():
                if ds != stmt:
                    continue
                rng = random.Random(f"{SEED}|{dtype}|{T.title}")
                try:
                    t = fn(T, ctx, rng)
                    accept_decoy(T, t)
                except I.Skip as e:
                    skipped[(dtype, str(e).split(":")[0][:60])] += 1
                    continue
                iid = instance_id(T.title, (f"NM:{dtype}",))
                header = f"{T.title} — {iid}"

                def where(r):
                    return next((k for k, x in enumerate(t.rows) if x is r), None)
                ev = sorted(where(r) for r in t.evidence if where(r) is not None)
                inst.append(dict(id=iid, header=header, table=T.title, issuer=it["issuer"], company_folder=it["company_folder"],
                                 period=it["period"], n_violations=0, rules=[], source=f"{stmt}-NEARMISS:{dtype}",
                                 source_sha=T.sha, n_rows=len(t.rows) - 1, per_rule={},
                                 decoy=dict(type=dtype, mimics=dtype, rows=ev,
                                            labels=[(t.rows[i][1] if stmt == "SI" else t.rows[i][2]) for i in ev],
                                            edits=[dict(op=e["op"], row=where(e["row"]) if e["row"] is not None else None,
                                                        column=e["col"], old=e["old"], new=e["new"]) for e in t.edits],
                                            note=t.note),
                                 base_id=it["id"], base_header=it["header"]))
                mds.append(render(stmt, header, t.rows))
        rng = random.Random(f"{SEED}|{stmt}|order")
        order = list(range(len(inst)))
        rng.shuffle(order)
        inst, mds = [inst[i] for i in order], [mds[i] for i in order]
        d = OUT / stmt
        d.mkdir(parents=True, exist_ok=True)
        md = d / f"{stmt}-NEARMISS.md"
        md.write_text("\n".join(mds), encoding="utf-8", newline="\n")
        # independent re-check of the written file
        parsed = dict(V.parse_md_tables(md))
        assert len(parsed) == len(inst), "duplicate headers"
        for x in inst:
            rows = parsed[x["header"]]
            base = by_title[(stmt, x["table"])].rows
            assert rows != base and json.dumps(rows) not in hard_bodies, x["header"]
            for k in RULES_BY_STMT[stmt]:
                s0, s1 = V.VALIDATORS[k](base).status, V.VALIDATORS[k](rows).status
                assert s1 == s0 and s1 != "FAIL", (x["header"], k, s0, s1)
            lab = (lambda r: r[1]) if stmt == "SI" else (lambda r: r[2])
            assert [lab(rows[i]) for i in x["decoy"]["rows"]] == x["decoy"]["labels"], x["header"]
        truth = dict(metadata=dict(task="hard_joint_diagnosis_nearmiss", statement=stmt, version="v2-nearmiss",
                                   n_instances=len(inst), seed=SEED, decoys=sorted(k for k, v in DECOYS.items() if v[0] == stmt),
                                   gold="every table is compliant (no violation); decoy rows carry a rule's surface cue",
                                   prompt="identical to the Hard task (data/prompts/hard/<S>.templates.json)",
                                   pairing="base_id = the unedited compliant table in the main Hard set"),
                     instances=inst)
        (d / f"{stmt}-NEARMISS.truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8",
                                                       newline="\n")
        c = Counter(x["decoy"]["type"] for x in inst)
        log.append(f"== {stmt}-NEARMISS: {len(inst)} tables from {len(base_items)} compliant Hard tables; "
                   f"{len({x['issuer'] for x in inst})} issuers; by decoy " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
        for (dt, why), n in sorted(skipped.items()):
            log.append(f"   skipped {dt}: {n} x {why}")
        total += len(inst)
    log.append(f"total {total} near-miss tables")
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs" / "nearmiss_stats.txt").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
