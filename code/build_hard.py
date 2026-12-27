#!/usr/bin/env python3
"""
build_hard.py -- the Hard (joint rule diagnosis) evaluation file per statement.

Units: one instance per (statement, issuer, reporting period) -- RMB / US$ convenience translations and Dell's two
overlapping 10-Ks are the same unit -- excluding the held-out exemplar issuers (data/splits/heldout_issuers.tsv).

Each unit gets exactly one option: 0 violations (the 00 table), 1 (the XX-0k table), 2 or 3 (the multi-violation pool;
SE at most 2). Mix of violation counts: BS/CF/SI 20% / 25% / 35% / 20% for 0/1/2/3; SE 20% / 40% / 40%.
Within that mix the options are chosen by seeded simulated annealing to balance
  * how often each rule is violated (all instances),
  * each rule among the 1-violation instances,
  * each feasible rule pair among the 2-violation instances,
  * each feasible rule triple among the 3-violation instances.
Tables are copied byte-for-byte from their source file (00, XX-0k or <S>-MULTI); only the header changes to the opaque
form "<00 title> — H<8 hex>" for every instance, so the header never reveals the number of violations.

Outputs: data/hard/<S>/<S>-HARD.md, <S>-HARD.truth.json ; results/logs/hard_stats.txt
Check:   python code/verify_injections.py --hard
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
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
POOL = ROOT / "data" / "multi_rule_violation"
OUT = ROOT / "data" / "hard"
HELDOUT = ROOT / "data" / "splits" / "heldout_issuers.tsv"
MIX = {"BS": [.20, .25, .35, .20], "CF": [.20, .25, .35, .20], "SI": [.20, .25, .35, .20], "SE": [.20, .40, .40]}
SEED = "finrule-v2-hard"
ITERS = 400_000
# Weights of the squared deviations. Triples weighted 3: with (4,1,1,1) SI left 3 of 20 feasible triples uncovered
# (the rare SI-02 -- 35 eligible tables -- was spent on SI-04/SI-05 triples); (1,1,1,3) covers all 20.
W = {"marg": 1.0, "k1": 1.0, "k2": 1.0, "k3": 3.0}


def heldout():
    return {l.split("\t")[0] for l in HELDOUT.read_text(encoding="utf-8").splitlines()[1:] if l.strip()}


def quotas(n, mix):
    raw = [n * p for p in mix]
    q = [math.floor(x) for x in raw]
    for i in sorted(range(len(mix)), key=lambda i: raw[i] - q[i], reverse=True)[:n - sum(q)]:
        q[i] += 1
    return q


def load_sources(stmt):
    """single[title] = {rule: manifest entry}; pool[title] = {rules tuple: manifest entry}."""
    single = defaultdict(dict)
    for r in RULES_BY_STMT[stmt]:
        for e in json.loads((SINGLE / f"{stmt}_data" / f"{r}.manifest.json").read_text(encoding="utf-8")):
            single[e["table"]][r] = e
    pool = defaultdict(dict)
    for e in json.loads((POOL / stmt / f"{stmt}-MULTI.manifest.json").read_text(encoding="utf-8")):
        pool[e["table"]][tuple(e["rules"])] = e
    return single, pool


def keys_of(rules):
    """Objective terms an option contributes to."""
    k = len(rules)
    out = [("marg", r) for r in rules]
    if k == 1:
        out.append(("k1", rules[0]))
    elif k == 2:
        out.append(("k2", rules))
    elif k == 3:
        out.append(("k3", rules))
    return out


def optimise(units, opts, q, rng):
    """units: list of unit keys; opts[u][k] = list of (title, rules). Returns {u: (title, rules)}."""
    # feasible objective keys and their (fixed) means
    feas = defaultdict(set)
    for u in units:
        for k, lst in opts[u].items():
            for _, rules in lst:
                for term, key in keys_of(rules):
                    feas[term].add(key)
    total = {"marg": sum(k * q[k] for k in range(len(q))), "k1": q[1] if len(q) > 1 else 0,
             "k2": q[2] if len(q) > 2 else 0, "k3": q[3] if len(q) > 3 else 0}
    mean = {t: total[t] / len(feas[t]) for t in feas if feas[t]}

    # initial k levels: units with fewest available levels first
    levels = [k for k in range(len(q)) for _ in range(q[k])]
    order = sorted(units, key=lambda u: (len(opts[u]), rng.random()))
    left = Counter(levels)
    kk = {}
    for u in order:
        cand = [k for k in sorted(left, key=lambda k: -left[k]) if left[k] and k in opts[u]]
        if not cand:
            raise SystemExit(f"cannot place {u}")
        kk[u] = cand[0]
        left[cand[0]] -= 1
    assign = {u: rng.choice(opts[u][kk[u]]) for u in units}

    cnt = Counter()
    for u in units:
        for tk in keys_of(assign[u][1]):
            cnt[tk] += 1

    def delta(old, new):
        d = Counter()
        for tk in keys_of(old):
            d[tk] -= 1
        for tk in keys_of(new):
            d[tk] += 1
        s = 0.0
        for (term, key), dv in d.items():
            if dv:
                c = cnt[(term, key)]
                s += W[term] * ((c + dv - mean[term]) ** 2 - (c - mean[term]) ** 2)
        return s, d

    def score():
        return sum(W[t] * (cnt[(t, k)] - mean[t]) ** 2 for t in feas for k in feas[t])

    T0, T1 = 20.0, 0.01
    for it in range(ITERS):
        temp = T0 * (T1 / T0) ** (it / ITERS)
        if rng.random() < 0.6:
            u = rng.choice(units)
            lst = opts[u][kk[u]]
            if len(lst) < 2:
                continue
            new = rng.choice(lst)
            if new == assign[u]:
                continue
            ds, d = delta(assign[u][1], new[1])
            if ds <= 0 or rng.random() < math.exp(-ds / temp):
                cnt.update(d)
                assign[u] = new
        else:
            u, v = rng.sample(units, 2)
            ku, kv = kk[u], kk[v]
            if ku == kv or kv not in opts[u] or ku not in opts[v]:
                continue
            nu, nv = rng.choice(opts[u][kv]), rng.choice(opts[v][ku])
            ds1, d1 = delta(assign[u][1], nu[1])
            cnt.update(d1)
            ds2, d2 = delta(assign[v][1], nv[1])
            cnt.update(d2)
            ds = ds1 + ds2
            if ds <= 0 or rng.random() < math.exp(-ds / temp):
                assign[u], assign[v], kk[u], kk[v] = nu, nv, kv, ku
            else:
                cnt.subtract(d2)
                cnt.subtract(d1)
    return assign, score(), feas


def build(stmt, T00, H, log):
    rng = random.Random(f"{SEED}|{stmt}")
    M = C.table_company()
    single, pool = load_sources(stmt)
    units = defaultdict(list)
    for t in T00[stmt]:
        if C.issuer(M[(stmt, t.title)]) not in H:
            units[C.unit(stmt, t.title)].append(t)
    opts = {}
    for u, ts in units.items():
        o = defaultdict(list)
        for t in ts:
            o[0].append((t.title, ()))
            for r in sorted(single.get(t.title, {})):
                o[1].append((t.title, (r,)))
            for rs in sorted(pool.get(t.title, {})):
                o[len(rs)].append((t.title, rs))
        opts[u] = dict(o)
    ulist = sorted(units)
    q = quotas(len(ulist), MIX[stmt])
    assign, sc, feas = optimise(ulist, opts, q, rng)

    # materialise: bodies copied from the source files
    src00 = {t.title: t for t in T00[stmt]}
    k1_rows = {}
    for r in RULES_BY_STMT[stmt]:
        for h, rows in V.parse_md_tables(SINGLE / f"{stmt}_data" / f"{r}.md"):
            k1_rows[(h, r)] = rows
    need = {pool[t][rs]["header"] for t, rs in assign.values() if len(rs) >= 2}
    pool_rows = {h: rows for h, rows in V.parse_md_tables(POOL / stmt / f"{stmt}-MULTI.md") if h in need}
    lab = (lambda r: r[0]) if stmt == "SE" else (lambda r: r[1] if stmt == "SI" else r[2])

    inst = []
    for u in ulist:
        title, rs = assign[u]
        iid = instance_id(title, rs)
        t0 = src00[title]
        if not rs:
            rows, source, per = t0.rows, f"{stmt}-00", {}
        elif len(rs) == 1:
            e = single[title][rs[0]]
            rows, source = k1_rows[(title, rs[0])], rs[0]
            per = {rs[0]: dict(edits=e["edits"], evidence_rows=e["evidence_rows"],
                               evidence_labels=e["evidence_labels"], note=e.get("note", ""))}
        else:
            e = pool[title][rs]
            rows, source = pool_rows[e["header"]], f"{stmt}-MULTI:{e['id']}"
            per = {r: dict(edits=p["edits"], evidence_rows=p["evidence_rows"], evidence_labels=p["evidence_labels"],
                           note=p.get("note", "")) for r, p in e["per_rule"].items()}
        for r, p in per.items():
            p["localization"] = RULES[r]["localization"]
            assert all(lab(rows[i]) == l for i, l in zip(p["evidence_rows"], p["evidence_labels"]))
        inst.append(dict(id=iid, header=f"{title} — {iid}", table=title, issuer=u[1],
                         company_folder=M[(stmt, title)], period=u[2], n_violations=len(rs), rules=list(rs),
                         source=source, source_sha=t0.sha, n_rows=len(rows) - 1, per_rule=per, _rows=rows))
    rng.shuffle(inst)
    d = OUT / stmt
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stmt}-HARD.md").write_text("\n".join(render(stmt, x["header"], x["_rows"]) for x in inst), encoding="utf-8")
    truth = dict(
        metadata=dict(task="hard_joint_diagnosis", statement=stmt, version="v2", n_instances=len(inst),
                      mix={str(k): q[k] for k in range(len(q))}, seed=SEED, objective=round(sc, 2),
                      heldout_issuers=sorted(H),
                      row_indexing="evidence_rows index the table's data rows 1..n_rows (column-header row excluded)",
                      sources="00 = compliant table; XX-0k = single-violation file; <S>-MULTI = multi-violation pool"),
        instances=[{k: v for k, v in x.items() if k != "_rows"} for x in inst])
    (d / f"{stmt}-HARD.truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")

    # statistics
    marg, k1, k2, k3, ks, iss, per_comp = Counter(), Counter(), Counter(), Counter(), Counter(), set(), Counter()
    for x in inst:
        rs = tuple(x["rules"])
        ks[len(rs)] += 1
        iss.add(x["issuer"])
        per_comp[x["issuer"]] += 1
        marg.update(rs)
        {1: k1, 2: k2, 3: k3}.get(len(rs), Counter()).update([rs if len(rs) > 1 else rs[0]] if rs else [])
    log.append(f"== {stmt}-HARD: {len(inst)} instances, {len(iss)} issuers "
               f"(units available {len(ulist)}; excluded held-out issuers {sorted(H)})")
    log.append(f"   violations per table: " + ", ".join(f"{k}: {ks[k]} ({ks[k] / len(inst):.0%})" for k in sorted(ks)))
    log.append(f"   source tables: 00 {sum(1 for x in inst if not x['rules'])}, XX-0k {k1.total()}, pool {k2.total() + k3.total()}")
    log.append("   rule violated in (all instances / as the single violation):")
    for r in RULES_BY_STMT[stmt]:
        log.append(f"     {r}: {marg[r]:4d} / {k1[r]:3d}   [{RULES[r]['localization']}]")
    for name, c, k in (("pairs (2-violation)", k2, 2), ("triples (3-violation)", k3, 3)):
        fk = sorted(feas.get(f"k{k}", ()))
        if fk:
            log.append(f"   {name}: {len(fk)} feasible, {sum(1 for x in fk if c[x])} covered; "
                       f"min {min(c[x] for x in fk)}, max {max(c[x] for x in fk)}")
            log.append("     " + "  ".join(f"{'+'.join(x)}:{c[x]}" for x in fk))
    log.append(f"   instances per issuer: max {max(per_comp.values())}, median "
               f"{sorted(per_comp.values())[len(per_comp) // 2]}; table rows median "
               f"{sorted(x['n_rows'] for x in inst)[len(inst) // 2]}")
    return len(inst)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T00 = I.load_00()
    H = heldout()
    log = []
    stmts = sys.argv[1:] or ["BS", "CF", "SE", "SI"]
    n = sum(build(s, T00, H, log) for s in stmts)
    log.append(f"total {n} Hard instances")
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs" / "hard_stats.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
