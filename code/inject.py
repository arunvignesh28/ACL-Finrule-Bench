#!/usr/bin/env python3
"""
inject.py -- single-violation files XX-0k from the base (00) tables.

For every 00 table and every rule k of its statement, an injector proposes candidate edits (deterministic, seeded by
rule + table hash); the first candidate that passes every acceptance check is kept:
  1. validator k FAIL                  2. every other rule keeps its 00 status
  3. no footing / SI-chain identity breaks beyond the ones rule k is allowed to break
  4. edited cells round-trip through the statement's house number format     5. table differs from 00
Outputs per rule: XX_data/XX-0k.md, XX-0k.manifest.json, XX-0k.skipped.tsv; after a run over all rules also
data/injection_summary.tsv (the injection log)

Usage: python code/inject.py [--rule BS-05] [--limit N] [--show N]
"""
import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import footing as CC  # noqa: E402
import validators as V  # noqa: E402
import footing as VF  # noqa: E402
from validators import render  # noqa: E402
from freeze_00 import table_hash  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "single_rule_violation"
num = V.num
rx = V.rx
VI = {"BS": 3, "CF": 3, "SI": 2}


class Skip(Exception):
    pass


# ================================================================== table model
class Table:
    def __init__(self, stmt, title, rows, sha=None, index=None):
        self.stmt, self.title, self.rows, self.sha, self.index = stmt, title, rows, sha, index
        self.edits, self.evidence, self.derived, self.note = [], [], {}, ""

    def copy(self):
        t = Table(self.stmt, self.title, [list(r) for r in self.rows], self.sha, self.index)
        t.orig = {id(r): k for k, r in enumerate(t.rows)}   # row position in the 00 table
        return t

    # long / SI accessors (row = list of cells)
    def item(self, r):
        return r[1] if self.stmt == "SI" else r[2]

    def val(self, r):
        return num(r[VI[self.stmt]])

    def pos(self, r):
        return next(i for i, x in enumerate(self.rows) if x is r)

    def data(self):
        return self.rows[1:]

    # ---- edits (logged)
    def set_cell(self, r, j, new, op="set"):
        old = r[j]
        if old == new:
            return
        r[j] = new
        self.edits.append(dict(op=op, row=r, col=self.rows[0][j], old=old, new=new))

    def set_val(self, r, v, dec=None, j=None):
        j = VI[self.stmt] if j is None else j
        d = dec_of(r[j]) if dec is None else dec
        self.set_cell(r, j, fmtv(self.stmt, v, d))

    def relabel(self, r, new):
        self.set_cell(r, 1 if self.stmt == "SI" else 2, new, op="relabel")

    def delete(self, r):
        self.edits.append(dict(op="delete", row=None, col="", old=" | ".join(r), new="",
                               src_pos=getattr(self, "orig", {}).get(id(r))))
        del self.rows[self.pos(r)]

    def insert(self, k, r, op="insert"):
        self.rows.insert(k, r)
        self.edits.append(dict(op=op, row=r, col="", old="", new=" | ".join(r)))


def dec_of(cell):
    s = (cell or "").replace(",", "").replace("(", "").replace(")", "").replace("-", "").strip()
    return len(s.split(".")[1]) if re.fullmatch(r"\d+\.\d+", s) else 0


def fmtv(stmt, v, dec):
    v = round(v, dec)
    if v == 0:
        v = 0.0
    body = f"{abs(v):,.{dec}f}" if stmt in ("CF", "SE") else f"{abs(v):.{dec}f}"
    if v < 0:
        return f"({body})" if stmt == "SE" else f"-{body}"
    return body


def roundtrip_ok(stmt, cell):
    if num(cell) is None:
        return cell in ("", "—")
    return fmtv(stmt, num(cell), dec_of(cell)) == cell


def seed_rng(rule, title, sha):
    return random.Random(int(hashlib.sha256(f"{rule}|{title}|{sha}".encode()).hexdigest()[:12], 16))


def bump(v, rng, minabs, dec):
    """v shifted by 3-15% (sign kept), at least minabs away, rounded to dec places."""
    for _ in range(60):
        p = rng.uniform(0.03, 0.15) * rng.choice((-1, 1))
        nv = round(v * (1 + p), dec)
        if abs(nv - v) >= minabs and nv != 0 and (nv > 0) == (v > 0) and nv != v:
            return nv
    raise Skip(f"line too small to shift beyond tolerance ({v:g}, need {minabs:g})")


def tol(x):
    return max(V.TOL_ABS, V.TOL_REL * abs(x))


# ================================================================== structure helpers
def parents(t):
    """Emulate footing.footing_generic: map id(row) -> subtotal row that absorbs it (BS / SI)."""
    par, run = {}, {}
    for r in t.data():
        v = t.val(r)
        if v is None or r[0].lower().startswith("total liabilities and"):
            continue
        cur = run.setdefault(r[0], [])
        s, hit = 0.0, None
        for k in range(len(cur) - 1, -1, -1):
            s += t.val(cur[k])
            if V.close(s, v) and (len(cur) - k >= 2 or VF.R_SUBTOTAL_LIKE.search(t.item(r))):
                hit = k
                break
        if hit is not None:
            for x in cur[hit:]:
                par[id(x)] = r
            del cur[hit:]
        cur.append(r)
    return par


def ancestors(par, r):
    out = []
    while id(r) in par:
        r = par[id(r)]
        out.append(r)
    return out


def subtotal_ids(par):
    return {id(p) for p in par.values()}


def add(t, rows, delta):
    for r in rows:
        v = t.val(r)
        if v is None:
            raise Skip("propagation target is blank")
        t.set_val(r, v + delta)


_ISSUE_CACHE = {}


def issues(stmt, rows):
    key = (stmt, tuple(tuple(r) for r in rows))
    if key not in _ISSUE_CACHE:
        _ISSUE_CACHE[key] = _issues(stmt, rows)
    return _ISSUE_CACHE[key]


def _issues(stmt, rows):
    out = VF.footing(stmt, rows)
    if stmt == "SI":
        out += [f"SI-chain | {f[2].split(' | ', 1)[1]}" for f in CC.check_si_chain("x", {"SI": {"tables": {"t": rows}}})]
    return {re.sub(r"-?\d[\d,]*(\.\d+)?(e[+-]?\d+)?", "#", s) for s in out}


ALLOWED_BREAKS = {"CF-01": r"^subtotals\+FX", "CF-05": r"^operating: items", "SE-02": r"^column '", "SE-03": r"^column '"}


def accept(rule, t0, t):
    stmt = t.stmt
    if t.rows == t0.rows:
        raise Skip("no change")
    res = V.VALIDATORS[rule](t.rows)
    if res.status != "FAIL":
        raise Skip(f"validator {rule} {res.status}: {res.detail[:80]}")
    for k in RULES_BY_STMT[stmt]:
        if k != rule:
            a, b = V.VALIDATORS[k](t0.rows).status, V.VALIDATORS[k](t.rows).status
            if a != b:
                raise Skip(f"side effect {k}: {a} -> {b}")
    new = issues(stmt, t.rows) - issues(stmt, t0.rows)
    bad = [x for x in new if not (rule in ALLOWED_BREAKS and re.match(ALLOWED_BREAKS[rule], x))]
    if bad:
        raise Skip(f"footing broken: {sorted(bad)[0][:90]}")
    for e in t.edits:
        if e["row"] is not None and e["op"] in ("set", "insert", "move"):
            cells = e["row"][VI[stmt]:] if stmt != "SE" else e["row"][1:]
            if not all(roundtrip_ok(stmt, c) for c in cells):
                raise Skip(f"format cue in {cells}")
    return res


# ================================================================== cross-statement context
def company(title):
    return title.split("—")[0].strip()


def year(title):
    ys = re.findall(r"(?:19|20)\d\d", title)
    return int(ys[-1]) if ys else None


def currency(title):
    m = re.search(r"\b(RMB|USD|US\$)", title)
    return {"US$": "USD"}.get(m.group(1), m.group(1)) if m else None


def same_currency(t, cand):
    if len(cand) > 1:
        cand = [c for c in cand if currency(c.title) == currency(t.title)]
    return cand


def build_ctx(T):
    """Pair CF <-> SI (net income) and CF <-> BS (ending cash) per company-year; year offsets by vote."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for s, tabs in T.items():
        for t in tabs:
            by[company(t.title)][s].append(t)

    def cf_ni(t):
        r = next((r for r in t.data() if r[0].lower().startswith("operating") and t.val(r) is not None), None)
        return t.val(r) if r else None

    def cf_end(t):
        r = next((r for r in t.data() if r[0] == "Cash Reconciliation" and re.search(r"end\s+of|ending|at\s+end", r[2], re.I)
                  and t.val(r) is not None), None)
        return t.val(r) if r else None

    si_for_cf, bs_for_si = {}, {}
    for comp, d in by.items():
        votes_si, votes_bs, direct = collections.Counter(), collections.Counter(), {}
        for cf in d.get("CF", []):
            ni, end = cf_ni(cf), cf_end(cf)
            for si in d.get("SI", []):
                if ni is not None and any(t_v is not None and abs(t_v - ni) <= tol(ni) and abs(ni) > 0
                                          for t_v in (si.val(r) for r in si.data())):
                    votes_si[year(si.title) - year(cf.title)] += 1
                    direct.setdefault(cf.title, []).append(si)
            for bs in d.get("BS", []):
                if end is not None and any(re.search("cash", bs.item(r), re.I) and bs.val(r) is not None
                                           and abs(bs.val(r) - end) <= tol(end) for r in bs.data()):
                    votes_bs[year(bs.title) - year(cf.title)] += 1
        off_si = votes_si.most_common(1)[0][0] if votes_si else 0
        off_bs = votes_bs.most_common(1)[0][0] if votes_bs else 0
        for cf in d.get("CF", []):
            cand = [s for s in direct.get(cf.title, []) if year(s.title) - year(cf.title) == off_si] or \
                   [s for s in d.get("SI", []) if year(s.title) == year(cf.title) + off_si]
            cand = same_currency(cf, cand)
            if len(cand) == 1:
                si_for_cf[cf.title] = cand[0]
        for si in d.get("SI", []):
            want = year(si.title) - off_si + off_bs
            bss = same_currency(si, d.get("BS", []))
            cand = [b for b in bss if year(b.title) == want]
            if len(cand) == 1:
                bs_for_si[si.title] = (cand[0], 0)
            elif not cand and bss:   # filings show two balance-sheet years against three income-statement years
                near = min(bss, key=lambda b: (abs(year(b.title) - want), year(b.title)))
                bs_for_si[si.title] = (near, year(near.title) - want)
    return dict(si_for_cf=si_for_cf, bs_for_si=bs_for_si)


# ================================================================== BALANCE SHEET
def bs_find(t, R, pred):
    return next((r for r in t.data() if pred(r)), None)


def bs_identity_rows(t):
    R = t.data()
    out = []
    for pred in (lambda r: V.R_TA.search(r[2]), lambda r: V.R_TL.search(r[2]),
                 lambda r: V.R_TE.search(r[2]) and re.search("equity", r[0], re.I),
                 lambda r: r[0].lower().startswith("total liabilities and") or V.R_TLE.search(r[2])):
        r = next((r for r in R if pred(r) and t.val(r) is not None), None)
        if r is not None:
            out.append(r)
    return out


def inj_bs01(T, ctx, rng):
    par = parents(T)
    ta = next((r for r in T.data() if V.R_TA.search(r[2]) and T.val(r) is not None), None)
    if ta is None:
        raise Skip("no Total Assets")
    subs = subtotal_ids(par)
    cands = [k for k, r in enumerate(T.rows) if k and r[0] == "Assets" and T.val(r) and id(r) not in subs
             and not re.search(r"\bcash\b", r[2], re.I) and ta in ancestors(par, r)]
    rng.shuffle(cands)
    cands.sort(key=lambda k: abs(T.val(T.rows[k])) < 0.02 * abs(T.val(ta)))  # material lines (>= 2% of assets) first
    for k in cands:
        t = T.copy()
        r = t.rows[k]
        v = t.val(r)
        try:
            nv = bump(v, rng, 3 * tol(T.val(ta)), dec_of(r[3]))
        except Skip:
            continue
        anc = ancestors(parents(t), r)
        t.set_val(r, nv)
        add(t, anc, nv - v)
        t.evidence = bs_identity_rows(t)
        t.note = f"'{r[2][:50]}' {v:g} -> {nv:g}, carried to {len(anc)} subtotal(s) incl. Total Assets"
        yield t


def inj_bs02(T, ctx, rng):
    sides = ["Assets", "Liabilities"]
    if rng.random() < 0.5:
        sides.reverse()
    for side in sides:
        t = T.copy()
        allowed = V.ASSET_SUBS if side == "Assets" else V.LIAB_SUBS
        tagged = [r for r in t.data() if r[0] == side and r[1].lower() in allowed]
        if not tagged:
            continue
        for r in list(t.data()):
            if r[0] == side and re.match(r"total\s+(current|non-?current|long-?term|noncurrent)\b", r[2], re.I):
                t.delete(r)
        for r in t.data():
            if r[0] == side and r[1].lower() in allowed:
                t.set_cell(r, 1, "", op="relabel")
        t.evidence = [r for r in t.data() if r[0] == side and not re.match(r"total\b", r[2], re.I)]
        t.note = f"{side.lower()} no longer classified into current / non-current (subtotal removed)"
        yield t


def case_like(src, term):
    """term written in the casing of src (UPPER / Title / lower)."""
    letters = [c for c in src if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return term.upper()
    words = [w for w in re.findall(r"[A-Za-z]+", src) if w.lower() not in ("and", "of", "in")]
    if len(words) > 1 and all(w[0].isupper() for w in words):
        return term.title()
    if src[:1].isupper():
        return term[:1].upper() + term[1:]
    return term.lower()


def cashify(label, term):
    s = re.sub(r"(?i)\bcash\s+(equivalents)\b", lambda m: m.group(1), label)
    s = re.sub(r"\bcash\b", term.lower(), s)
    s = re.sub(r"\bCash\b", term, s)
    s = re.sub(r"\bCASH\b", term.upper(), s)
    return s


def inj_bs03(T, ctx, rng):
    r0 = next((r for r in T.data() if re.match("assets", r[0], re.I) and re.match(r"cash\b", r[2], re.I)), None)
    if r0 is None:
        raise Skip("no cash caption among assets")
    terms = ["Funds", "Liquid funds"]
    rng.shuffle(terms)
    for term in terms:
        t = T.copy()
        r = t.rows[T.pos(r0)]
        t.relabel(r, cashify(r[2], term))
        t.evidence = [r]
        t.note = f"'{r0[2][:50]}' -> '{r[2][:50]}'"
        yield t


R_APIC = rx(r"paid[-\s]*in|capital\s+surplus|capital\s+in\s+excess|share\s+premium|additional\s+capital")


def inj_bs04(T, ctx, rng):
    eq = [r for r in T.data() if re.search("equity", r[0], re.I) or r[1].lower() == "stockholders_equity"]
    re_rows = [r for r in eq if V.R_RE.search(r[2])]
    if not re_rows:
        raise Skip("no retained earnings caption")
    # (a) caption already combined with APIC (J&J): keep only the APIC part
    if len(re_rows) == 1 and R_APIC.search(re_rows[0][2]):
        t = T.copy()
        r = t.rows[T.pos(re_rows[0])]
        new = re.sub(r"(?i)^(retained\s+earnings|accumulated\s+deficit)\s+and\s+", "", r[2])
        new = new[0].upper() + new[1:]
        t.relabel(r, new)
        t.evidence = [r]
        t.note = f"'{re_rows[0][2]}' -> '{new}' (retained earnings no longer captioned)"
        yield t
        return
    # (b) merge retained earnings into the APIC line, under APIC's own caption
    apic = [r for r in eq if R_APIC.search(r[2]) and not V.R_RE.search(r[2]) and T.val(r) is not None
            and not re.match(r"total\b", r[2], re.I)]
    if apic:
        t = T.copy()
        a = t.rows[T.pos(apic[0])]
        rs = [t.rows[T.pos(x)] for x in re_rows]
        tot = t.val(a) + sum(t.val(x) or 0 for x in rs)
        t.set_val(a, tot, dec=max(dec_of(a[3]), *(dec_of(x[3]) for x in rs)))
        for x in rs:
            t.delete(x)
        t.evidence = [a]
        t.note = f"retained earnings ({', '.join(x[2][:30] for x in re_rows)}) folded into '{a[2][:40]}'"
        yield t
    # (c) fallback: relabel the retained-earnings line to a generic caption
    t = T.copy()
    for x in re_rows:
        t.relabel(t.rows[T.pos(x)], "Other equity")
    t.evidence = [t.rows[T.pos(x)] for x in re_rows]
    t.note = "retained earnings relabelled 'Other equity'"
    yield t


def inj_bs05(T, ctx, rng):
    ts = [r for r in T.data() if V.R_TS.search(r[2]) and re.search("equity", r[0], re.I) and T.val(r)]
    if not ts:
        raise Skip("treasury stock nil this year")
    t = T.copy()
    par = parents(t)
    r = t.rows[T.pos(max(ts, key=lambda x: abs(T.val(x))))]
    v = t.val(r)
    if v > 0:
        raise Skip("treasury stock not shown as a deduction")
    ta = next((x for x in t.data() if V.R_TA.search(x[2]) and t.val(x) is not None), None)
    if ta is None:
        raise Skip("no Total Assets")
    eq_anc = ancestors(par, r)
    tle = [x for x in t.data() if (x[0].lower().startswith("total liabilities and") or V.R_TLE.search(x[2]))
           and t.val(x) is not None and x not in eq_anc]
    # new asset row: after the last non-current (or last) asset leaf whose ancestors reach Total Assets
    subs = subtotal_ids(par)
    leaves = [x for x in t.data() if x[0] == "Assets" and id(x) not in subs and t.val(x) is not None and ta in ancestors(par, x)]
    nc = [x for x in leaves if x[1].lower() == "non_current_assets"] or leaves
    sib = nc[-1]
    as_anc = ancestors(par, sib)
    mag = abs(v)
    add(t, eq_anc, mag)
    add(t, tle, mag)
    add(t, as_anc, mag)
    moved = ["Assets", sib[1], r[2], fmtv("BS", mag, dec_of(r[3]))]
    t.delete(r)
    t.insert(t.pos(sib) + 1, moved, op="move")
    t.evidence = [moved]
    t.note = f"treasury stock {v:g} moved to assets as {mag:g}; equity, total assets and total L&E +{mag:g}"
    yield t


# ================================================================== CASH FLOW
def cf_subtots(t, sec):
    return [r for r in t.data() if r[0] == sec and V.R_SUBTOT.search(r[2]) and t.val(r) is not None]


def cf_targets(t, sec, k, strict=True):
    """Subtotals of a CF section that include a line at position k, emulating footing.footing_cf:
    the section's last subtotal plus intermediate subtotals equal to the items above them.
    None if an unlabelled-for-footing 'Total ...' row (not checked by footing) lies after k (it would go stale)."""
    items = [r for r in t.data() if r[0] == sec and r[1] != "Memo"]
    st = [r for r in items if V.R_SUBTOT.search(r[2])]
    if not st or t.val(st[-1]) is None:
        return None
    last, s, inter = st[-1], 0.0, []
    for r in items:
        if r is last:
            continue
        if re.match(r"total\b", r[2], re.I):
            if strict and t.pos(r) > k:
                return None
            continue
        v = t.val(r)
        if r in st and v is not None and (V.close(s, v) or re.search(r"continuing\s+operations$", r[2], re.I)):
            inter.append(r)
            s = v
            continue
        s += v or 0
    out = [r for r in inter if t.pos(r) > k] + ([last] if t.pos(last) > k else [])
    return out or None


def inj_cf01(T, ctx, rng):
    net = next((r for r in T.data() if r[0] == "Cash Reconciliation" and V.R_NET.search(r[2]) and T.val(r) is not None), None)
    ref = abs(T.val(net)) if net else 0
    cands = []
    for sec in ("Investing Activities", "Financing Activities"):
        rows = [r for r in T.data() if r[0] == sec]
        st = [r for r in rows if V.R_SUBTOT.search(r[2])]
        cands += [T.pos(r) for r in rows if T.val(r) and r not in st[-1:] and r[1] != "Memo"
                  and not (r in st and re.search(r"continuing\s+operations$", r[2], re.I))]
    rng.shuffle(cands)
    for k in cands:
        t = T.copy()
        r = t.rows[k]
        v = t.val(r)
        st = cf_targets(t, r[0], k)
        if not st:
            continue
        big = max(ref, *(abs(t.val(x)) for x in st))
        try:
            nv = bump(v, rng, 3 * tol(big) + 1, dec_of(r[3]))
        except Skip:
            continue
        t.set_val(r, nv)
        add(t, st, nv - v)
        res = V.cf01(t.rows)
        t.evidence = [t.rows[i] for i in res.rows] + [x for x in t.data() if V.R_FX.search(x[2]) and t.val(x) is not None]
        t.note = f"'{r[2][:50]}' {v:g} -> {nv:g}, carried to the {r[0].split()[0].lower()} subtotal"
        yield t


R_DIL = rx(r"dilut")


def si_shares_eps(si):
    rows = si.data()
    """-> (factor, info): cash flow per share = operating cash flow x factor.
    Preferred: a printed share count whose scale reproduces the reported EPS (factor = 10^k / shares).
    Fallback (no share count printed): implied shares = net income / EPS (factor = EPS / net income)."""
    eps = [r for r in rows if CC.R_EPS.search(r[1]) and not CC.R_SHARE_COUNT.search(r[1]) and si.val(r) is not None]
    sh = [r for r in rows if CC.R_SHARE_COUNT.search(r[1]) and si.val(r) and si.val(r) > 0]
    ni_rows = [r for r in rows if (r[0].startswith("Net Income") or CC.R_NI.search(r[1])) and si.val(r)
               and not re.search(r"non-?controlling|minority|participating", r[1], re.I)]
    picks = (lambda r: R_DIL.search(r[1]), lambda r: re.search(r"basic", r[1], re.I), lambda r: True)
    for pick in picks:
        e = next((r for r in eps if pick(r)), None)
        s = next((r for r in sh if pick(r)), None)
        if e is None or s is None or not si.val(e):
            continue
        for k in range(-9, 10):
            for r in ni_rows:
                if abs(si.val(r) * 10 ** k / si.val(s) - si.val(e)) <= max(0.015, 0.01 * abs(si.val(e))):
                    return 10 ** k / si.val(s), dict(method="share count", share_row=s[1], shares=si.val(s), scale_10k=k,
                                                    eps_row=e[1], ni_row=r[1])
    for pick in picks:
        e = next((r for r in eps if pick(r)), None)
        if e is None or abs(si.val(e) or 0) < 0.05:
            continue
        common = [r for r in ni_rows if re.search(r"attributable|common|available", r[1], re.I)]
        r = (common or ni_rows or [None])[0]
        if r is not None and (si.val(r) > 0) == (si.val(e) > 0):
            return si.val(e) / si.val(r), dict(method="implied shares = net income / EPS", eps_row=e[1], eps=si.val(e),
                                               ni_row=r[1], net_income=si.val(r))
    return None


def inj_cf02(T, ctx, rng):
    si = ctx["si_for_cf"].get(T.title)
    if si is None:
        raise Skip("no matching SI table for this company-year")
    m = si_shares_eps(si)
    if m is None:
        raise Skip("no EPS in the matching SI table")
    factor, info = m
    op = cf_subtots(T, "Operating Activities")
    if not op:
        raise Skip("no operating subtotal")
    ocf = T.val(op[-1])
    cfps = round(ocf * factor, 2)
    labels = ["Cash flow from operations per share", "Operating cash flow per share — diluted",
              "Net cash from operating activities per common share"]
    rng.shuffle(labels)
    rec = [r for r in T.data() if r[0] == "Cash Reconciliation"]
    if not rec:
        raise Skip("no cash reconciliation block")
    for lab in labels:
        t = T.copy()
        new = ["Supplemental Information", "", lab, fmtv("CF", cfps, 2)]
        t.insert(t.pos(t.rows[T.pos(rec[-1])]) + 1, new)
        t.evidence = [new]
        t.derived = dict(operating_cash_flow=ocf, si_table=si.title, cash_flow_per_share=cfps, **info)
        t.note = f"inserted '{lab}' = {cfps} (operating cash flow {ocf:g}; {info['method']})"
        yield t


R_CASHPHRASE = re.compile(r"(?i)\b(total\s+)?cash(\s*(,|&|and)\s*(cash\s+)?equivalents|\s+equivalents)?"
                          r"(\s*,?\s*(and\s+)?restricted\s+cash(\s*,?\s*and\s+restricted\s+cash\s+equivalents|"
                          r"\s+and\s+(cash\s+)?equivalents(?!\s+held)|\s+equivalents)?)?"
                          r"(\s*,?\s*and\s+(cash\s+)?equivalents(?!\s+held))?")


def inj_cf03(T, ctx, rng):
    net = next((r for r in T.data() if r[0] == "Cash Reconciliation" and V.R_NET.search(r[2]) and re.search(r"\bcash\b", r[2], re.I)), None)
    tgt = net or next((r for r in T.data() if r[0] == "Cash Reconciliation" and re.search(r"\bcash\b", r[2], re.I)
                       and re.search(r"end\s+of|beginning", r[2], re.I)), None)
    if tgt is None:
        raise Skip("no cash caption in the reconciliation")
    terms = ["funds", "liquid funds"]
    rng.shuffle(terms)
    for term in terms:
        t = T.copy()
        r = t.rows[T.pos(tgt)]
        new = R_CASHPHRASE.sub(lambda m: case_like(m.group(0), term), r[2], count=1)
        if new[0].islower():
            new = new[0].upper() + new[1:]
        t.relabel(r, new)
        t.evidence = [r]
        t.note = f"'{tgt[2][:60]}' -> '{new[:60]}'"
        yield t


def inj_cf04(T, ctx, rng):
    acts = [r for r in T.data() if V._cf_activity(dict(sec=r[0])) and not V.R_SUPP.search(r[1]) and T.val(r)]
    cands = []
    for r in acts:
        if V.R_CAPEX.search(r[2]) and r[0].startswith("Investing"):
            cands += [(r, "Operating Activities"), (r, "Financing Activities")]
        elif V.R_DIVPAID.search(r[2]) and r[0].startswith("Financing"):
            cands += [(r, "Investing Activities")]
        elif V.R_DEBTREP.search(r[2]) and r[0].startswith("Financing"):
            cands += [(r, "Operating Activities"), (r, "Investing Activities")]
    if not cands:
        raise Skip("no capex / dividends paid / debt repayment row with a value")
    rng.shuffle(cands)
    for r0, tgt in cands:
        t = T.copy()
        r = t.rows[T.pos(r0)]
        v = t.val(r)
        src_st = cf_targets(t, r[0], t.pos(r))
        tgt_st = cf_targets(t, tgt, -1, strict=False)
        if not src_st or not tgt_st:
            continue
        add(t, src_st, -v)
        add(t, tgt_st, v)
        moved = [tgt, "", r[2], r[3]]
        t.delete(r)
        t.insert(t.pos(tgt_st[0]), moved, op="move")
        t.evidence = [moved]
        t.note = f"'{r0[2][:50]}' ({v:g}) moved from {r0[0]} to {tgt}; both subtotals adjusted"
        yield t


def inj_cf05(T, ctx, rng):
    da = [r for r in T.data() if r[0].lower().startswith("operating") and V.R_DA.search(r[2]) and T.val(r) and T.val(r) > 0]
    if not da:
        raise Skip("no positive D&A add-back")
    t = T.copy()
    r = t.rows[T.pos(max(da, key=lambda x: T.val(x)))]
    v = t.val(r)
    t.set_val(r, -v)
    t.evidence = [r]
    t.note = f"'{r[2][:50]}' {v:g} -> {-v:g} (operating subtotal left as filed)"
    yield t


# ================================================================== STATEMENT OF EQUITY
def inj_se01(T, ctx, rng):
    header = T.rows[0]
    ti, comps = V.se_columns(header)
    if ti is None or not comps:
        raise Skip("no total column")
    body = T.rows[1:]
    close_row = body[-1]
    cells = [(T.pos(r), j) for r in body[1:-1] if not V.R_BALROW.search(r[0]) and len(r) == len(header)
             for j in comps if num(r[j]) and num(r[ti]) is not None]
    rng.shuffle(cells)
    for k, j in cells:
        t = T.copy()
        r, c = t.rows[k], t.rows[-1]
        v = num(r[j])
        big = max(abs(num(r[ti]) or 0), abs(num(c[ti]) or 0))
        try:
            nv = bump(v, rng, 3 * tol(big) + 1, dec_of(r[j]))
        except Skip:
            continue
        t.set_val(r, nv, j=j)
        t.set_val(c, (num(c[j]) or 0) + nv - v, dec=dec_of(c[j]) if num(c[j]) is not None else dec_of(r[j]), j=j)
        t.evidence = [r, c]
        t.note = f"'{r[0][:40]}' / '{header[j][:30]}' {v:g} -> {nv:g}, carried to the closing balance; total column unchanged"
        yield t


R_PURE_CI = rx(r"^(total\s+)?comprehensive\s+(income|loss)")


def inj_se02(T, ctx, rng):
    body = T.rows[1:]
    ni = [r for r in body[1:-1] if V.R_NI.search(r[0]) and not R_PURE_CI.search(r[0]) and not V.R_BALROW.search(r[0])]
    if not ni:
        raise Skip("no separate net income row")
    t = T.copy()
    for r in [t.rows[T.pos(x)] for x in ni]:
        t.delete(r)
    t.note = "deleted: " + "; ".join(r[0][:50] for r in ni) + " (balances left as filed)"
    yield t


def inj_se03(T, ctx, rng):
    h = [c.lower() for c in T.rows[0]]
    aoci = [i for i, c in enumerate(h) if re.search(r"accum(ulated|\.)?\s+other\s+comp|accumulated\s+comprehensive|\baoci\b|"
                                                     r"other\s+components\s+of\s+equity", c)]
    if not aoci:
        raise Skip("no AOCI column")
    j = aoci[0]
    body = T.rows[1:]
    oci = [r for r in body[1:-1] if V.R_OCI.search(r[0]) and len(r) > j and num(r[j]) not in (None, 0) and not V.R_BALROW.search(r[0])]
    if not oci:
        raise Skip("no OCI row with an AOCI amount")
    t = T.copy()
    for r in [t.rows[T.pos(x)] for x in oci]:
        t.delete(r)
    t.note = "deleted: " + "; ".join(r[0][:50] for r in oci) + " (balances left as filed)"
    yield t


# ================================================================== INCOME STATEMENT
G_OPEX, G_OPINC, G_IBT, G_TAX = "Operating Expenses", "Operating Income", "Income Before Tax", "Income Tax Expense"


def is_nonop(r):
    return r[0].lower().startswith("non-operating")


def opex_sign(t, par):
    ox = [r for r in t.data() if r[0] == G_OPEX and t.val(r) is not None]
    if not ox:
        return 1
    tops = [r for r in ox if id(r) not in par and id(r) in subtotal_ids(par)]
    if tops:
        return 1 if t.val(tops[-1]) > 0 else -1
    return 1 if sum(t.val(r) for r in ox) > 0 else -1


def op_income_row(t):
    rows = [r for r in t.data() if r[0] == G_OPINC and t.val(r) is not None]
    return rows[0] if len(rows) == 1 else None


def ibt_row(t):
    """The pre-tax income line directly above the tax line (Berkshire prints a first 'before taxes and equity
    method earnings' line, then 'before income taxes')."""
    rows = [r for r in t.data() if r[0] == G_IBT and t.val(r) is not None]
    tax = next((r for r in t.data() if r[0] == G_TAX and t.val(r) is not None), None)
    if tax is not None:
        above = [r for r in rows if t.pos(r) < t.pos(tax)]
        if above:
            return above[-1]
    return next((r for r in rows if re.search(r"before", r[1], re.I)), rows[0] if len(rows) == 1 else None)


def tax_sign(t, ibt, tax):
    """+1 if the tax line is printed as an expense (net income = pre-tax - tax), -1 if signed; solved over any
    after-tax lines (equity-method income, ...) between the tax line and net income. None if not unique."""
    after = [r for r in t.rows[t.pos(tax) + 1:] if t.val(r) is not None]
    ni = next((r for r in after if r[0] == "Net Income"), None)
    if ni is None:
        return None
    mid = [t.val(r) for r in after[:after.index(ni)] if t.val(r)]
    if len(mid) > 8:
        return None
    ok = set()
    for s in (1, -1):
        base = t.val(ibt) - s * t.val(tax)
        for mask in range(2 ** len(mid)):
            if abs(base + sum((1 if mask >> i & 1 else -1) * v for i, v in enumerate(mid)) - t.val(ni)) <= 2 * tol(t.val(ni)):
                ok.add(s)
                break
    return ok.pop() if len(ok) == 1 else None


def nonop_coeffs(t, par):
    """{id(row): c}, c in {+1, -1}, such that operating income + sum(c x printed value) = pre-tax income over the
    lines between the two (members of a subtotal inside the block inherit its coefficient). Filings print
    non-operating expenses either negative (c = +1) or positive-and-subtracted (c = -1).
    None when operating income / pre-tax income is missing or the assignment is not unique."""
    oi, ibt = op_income_row(t), ibt_row(t)
    if oi is None or ibt is None or t.pos(oi) > t.pos(ibt):
        return None
    mid = [r for r in t.rows[t.pos(oi) + 1:t.pos(ibt)] if t.val(r) is not None]
    top = [r for r in mid if not (id(r) in par and par[id(r)] in mid) and t.val(r) != 0]
    if len(top) > 14:
        return None
    target, tl = t.val(ibt) - t.val(oi), 2 * tol(t.val(ibt))
    sols = []
    for mask in range(2 ** len(top)):
        s = sum((1 if mask >> i & 1 else -1) * t.val(r) for i, r in enumerate(top))
        if abs(s - target) <= tl:
            sols.append(mask)
            if len(sols) > 1:
                return None
    if not sols:
        return None
    c = {id(r): (1 if sols[0] >> i & 1 else -1) for i, r in enumerate(top)}
    for r in mid:
        a = r
        while id(a) not in c and id(a) in par:
            a = par[id(a)]
        c.setdefault(id(r), c.get(id(a), 1))
    return c


def expense_display(t, coeffs):
    """-1 if the non-operating block prints expenses as positive numbers (subtracted), else +1."""
    if not coeffs:
        return 1
    return -1 if any(coeffs.get(id(r)) == -1 and t.val(r) > 0 for r in t.data() if is_nonop(r) and t.val(r)) else 1


R_INCOME_FIRST = rx(r"^(net\s+)?(interest|investment|dividend|royalt|other)[^|]*income|^(net\s+)?gains?\b|^gains?\s*\(losses?\)|"
                    r"^(equity\s+and\s+other\s+)?investment\s+(income|gains)|^income\s+from\s+(investments|interest)")
R_EXPENSE_FIRST = rx(r"expense\s*\(income\)|^other\s+\(income\)|^\(gains?\)|^interest\s+(and\s+other\s+)?expense|^losses?\s+\(gains?\)")


def inj_si01(T, ctx, rng):
    par = parents(T)
    subs = subtotal_ids(par)
    coeffs = nonop_coeffs(T, par)
    if coeffs is None and op_income_row(T) is not None:
        raise Skip("non-operating sign convention not determinable")
    known = (lambda r: id(r) in coeffs) if coeffs is not None else \
        (lambda r: R_INCOME_FIRST.search(r[1]) and not R_EXPENSE_FIRST.search(r[1]))   # no operating-income line
    cands = [r for r in T.data() if is_nonop(r) and T.val(r) and id(r) not in subs and V.R_NONOP.search(r[1]) and known(r)
             and not re.search(r"discontinued|equity\s+in|non-?controlling|^total", r[1], re.I)]
    if not cands:
        raise Skip("no non-operating gain / income line to move")
    rng.shuffle(cands)
    sg = opex_sign(T, par)
    for r0 in cands:
        t = T.copy()
        p = parents(t)
        r = t.rows[T.pos(r0)]
        v = t.val(r)
        e = v * (coeffs[id(r0)] if coeffs is not None else 1)     # effect on pre-tax income
        ox = [x for x in t.data() if x[0] == G_OPEX]
        if not ox:
            raise Skip("no operating-expense group")
        top = [x for x in ox if id(x) in subtotal_ids(p) and re.match(r"total\b", x[1], re.I)]
        anchor = top[-1] if top else ox[-1]
        anc_opex = [anchor] + ancestors(p, anchor) if top else ancestors(p, ox[-1])
        d = -e * sg
        add(t, ancestors(p, r), -v)
        add(t, anc_opex, d)
        oi = op_income_row(t)
        if oi is not None:
            add(t, [oi], e)
        moved = [G_OPEX, r[1], fmtv("SI", d, dec_of(r[2]))]
        t.delete(r)
        t.insert(t.pos(anchor) if top else t.pos(ox[-1]) + 1, moved, op="move")
        t.evidence = [moved]
        t.note = f"'{r0[1][:50]}' ({v:g}, income effect {e:g}) moved into operating expenses as {d:g}; operating totals adjusted, pre-tax income unchanged"
        yield t


def inj_si02(T, ctx, rng):
    par = parents(T)
    subs = subtotal_ids(par)
    dep = [r for r in T.data() if r[0] == G_OPEX and re.search(r"depreciation", r[1], re.I) and T.val(r) and id(r) not in subs]
    if not dep:
        raise Skip("no separate depreciation line in operating expenses")
    oi = op_income_row(T)
    if oi is None:
        raise Skip("no operating income subtotal")
    coeffs = nonop_coeffs(T, par)
    if coeffs is None:
        raise Skip("non-operating sign convention not determinable")
    sg = opex_sign(T, par)
    t = T.copy()
    p = parents(t)
    r = t.rows[T.pos(dep[0])]
    dv = t.val(r)
    eff = -dv * sg                      # effect on income (negative for an expense)
    shown = eff * expense_display(T, coeffs)   # printed in the block's own convention
    add(t, ancestors(p, r), -dv)
    add(t, [t.rows[T.pos(oi)]], -eff)
    nonop = [x for x in t.data() if is_nonop(x)]
    moved = ["Non-Operating Income (Expense)", r[1], fmtv("SI", shown, dec_of(r[2]))]
    oi_row = t.rows[T.pos(oi)]
    if nonop:
        add(t, ancestors(p, nonop[0]), shown)
    t.delete(r)
    t.insert(t.pos(nonop[0]) if nonop else t.pos(oi_row) + 1, moved, op="move")
    t.evidence = [moved]
    t.note = f"'{dep[0][1][:50]}' ({dv:g}) moved to non-operating as {shown:g}; operating totals adjusted, pre-tax income unchanged"
    yield t


def inj_si03(T, ctx, rng):
    t = T.copy()
    for r in list(t.data()):
        if re.search(r"basic\s+and\s+diluted", r[1], re.I):
            t.relabel(r, re.sub(r"(?i)(basic)\s+and\s+diluted", r"\1", r[1]))
            t.evidence.append(r)
    dil = [r for r in t.data() if R_DIL.search(r[1])]
    if not dil and not t.evidence:
        raise Skip("no diluted EPS line")
    for r in dil:
        t.delete(r)
    t.evidence = [r for r in t.evidence if any(r is x for x in t.rows)]
    t.note = f"deleted {len(dil)} diluted row(s); relabelled {len(t.evidence)} 'basic and diluted' row(s)"
    yield t


R_DESC_INCOME = rx(r"interest\s+(and\s+dividend\s+)?income|investment\s+(income|gains?)|dividend\s+income|royalt|gains?\b|"
                   r"income\s+from\s+(investments|interest)|interest\s+and\s+investment\s+income|^interest\s+and\s+other\b|"
                   r"^interest\s+income\s+and\s+other|pension\s+and\s+other\s+postretirement\s+(benefit\s+)?income|"
                   r"(retirement|pension)[^|]*\bincome")
R_OTHER_INC = rx(r"^other\s+(income|\(income\)|non-?operating|expense)|^other,\s+net$|^other\s+income\s*\(expense\)|^other\s+\(expense\)")


def inj_si04(T, ctx, rng):
    par = parents(T)
    subs = subtotal_ids(par)
    coeffs = nonop_coeffs(T, par)
    if coeffs is None:
        if op_income_row(T) is not None:
            raise Skip("non-operating sign convention not determinable")
        coeffs = {}
    co = lambda r: coeffs.get(id(r), 1)  # noqa: E731
    leaves = [r for r in T.data() if is_nonop(r) and T.val(r) is not None and id(r) not in subs]
    desc = [r for r in leaves if T.val(r) * co(r) > 0 and R_DESC_INCOME.search(r[1]) and not R_OTHER_INC.search(r[1])
            and not re.search(r"miscellaneous|expense|loss|charges?|costs?", r[1], re.I)
            and not any(re.search(r"interest", a[1], re.I) for a in ancestors(par, r))]  # e.g. a component of 'Interest, net'
    if not desc:
        raise Skip("no descriptively labelled non-operating income line")
    d0 = max(desc, key=lambda r: T.val(r) * co(r))
    other = [r for r in leaves if R_OTHER_INC.search(r[1]) and r is not d0 and par.get(id(r)) is par.get(id(d0))]
    t = T.copy()
    d = t.rows[T.pos(d0)]
    if other:
        o = t.rows[T.pos(other[0])]
        s = t.val(d) + co(d0) * co(other[0]) * t.val(o)     # printed in d's convention
        t.set_val(d, s, dec=max(dec_of(d[2]), dec_of(o[2])))
        inc = s * co(d0)
        t.relabel(d, ("Miscellaneous income, net" if inc >= 0 else "Miscellaneous income (expense), net") if co(d0) > 0
                  else "Miscellaneous (income) expense, net")
        t.delete(o)
        t.note = f"'{d0[1][:40]}' ({T.val(d0):g}) and '{other[0][1][:40]}' ({T.val(other[0]):g}) merged into '{d[1]}'"
    else:
        t.relabel(d, "Miscellaneous income")
        t.note = f"'{d0[1][:50]}' ({T.val(d0):g}) relabelled 'Miscellaneous income'"
    t.evidence = [d]
    yield t


R_UNUSUAL = rx(r"restructur|impairment|(gain|loss)[^|]*\b(sale|disposal|divest|extinguish|sold)|litigation|legal\s+settlement|"
               r"settlement\s+(charge|of|gain|loss)|acquisition[-\s]related|severance|write-?(off|down)|merger[-\s]related|"
               r"divestiture|separation\s+costs|special\s+charges?|^other\s+special")


# recurring cost lines that merely mention an impairment / write-down in passing (e.g. 'Depreciation and depletion
# (includes impairments)') are not unusual items
R_RECURRING = rx(r"^(depreciation|amortization|cost\s+of|costs?\s+and|selling|research|general|marketing|operating\s+expenses)|includes")


def inj_si05(T, ctx, rng):
    par = parents(T)
    subs = subtotal_ids(par)
    ibt = ibt_row(T)
    tax = next((r for r in T.data() if r[0] == G_TAX and T.val(r) is not None), None)
    if ibt is None or tax is None:
        raise Skip("no income-before-tax / tax line")
    if T.pos(tax) < T.pos(ibt):
        raise Skip("tax line above pre-tax income")
    s_tax = tax_sign(T, ibt, tax)
    if s_tax is None:
        raise Skip("tax sign convention not determinable")
    coeffs = nonop_coeffs(T, par) or {}
    sg = opex_sign(T, par)
    cands = [r for r in T.data() if T.pos(r) < T.pos(ibt) and T.val(r) and id(r) not in subs and R_UNUSUAL.search(r[1])
             and not R_RECURRING.search(r[1])
             and (r[0] == G_OPEX or (is_nonop(r) and id(r) in coeffs))]
    if not cands:
        raise Skip("no unusual / infrequent pre-tax item")
    # the rule concerns MATERIAL items: largest first, at least 1% of pre-tax income
    cands = [r for r in sorted(cands, key=lambda r: -abs(T.val(r))) if abs(T.val(r)) >= 0.01 * abs(T.val(ibt))]
    if not cands:
        raise Skip("unusual items present but immaterial (< 1% of pre-tax income)")
    for r0 in cands:
        t = T.copy()
        p = parents(t)
        r = t.rows[T.pos(r0)]
        v = t.val(r)
        e = -v * sg if r[0] == G_OPEX else v * coeffs[id(r0)]           # effect on pre-tax income
        dec = dec_of(r[2])
        add(t, ancestors(p, r), -v)
        between = [x for x in t.rows[t.pos(r) + 1:t.pos(t.rows[T.pos(ibt)])]
                   if x[0] in (G_OPINC, G_IBT) and t.val(x) is not None and CC.R_ANCHOR.search(x[1])]
        add(t, between + [t.rows[T.pos(ibt)]], -e)
        ib, tx = T.val(ibt), s_tax * T.val(tax)
        rate = tx / ib if ib > 0 and 0.05 <= tx / ib <= 0.45 else 0.21
        tax_delta = round(-rate * e, dec)
        trow = t.rows[T.pos(tax)]
        t.set_val(trow, s_tax * (tx + tax_delta))
        A = e + tax_delta
        lab = re.sub(r",\s*net$", "", r[1]) + ", net of tax"
        new = ["Other", lab, fmtv("SI", A, dec)]
        t.delete(r)
        t.insert(t.pos(trow) + 1, new, op="move")
        t.evidence = [new]
        t.derived = dict(pre_tax_effect=e, tax_rate=round(rate, 4), tax_rate_source="effective" if rate != 0.21 else "statutory 21%",
                         tax_delta=tax_delta, after_tax=A)
        t.note = f"'{r0[1][:45]}' ({v:g}) moved below tax as {A:g} net of tax at {rate:.1%}; tax line adjusted, net income unchanged"
        yield t


R_INTANG_AMORT = rx(r"amortization\s+of\s+(acquired\s+|purchased\s+|acquisition[-\s]related\s+|other\s+|identifiable\s+)?"
                    r"(intangible|acquired\s+intangible|purchased\s+intangible)")


def inj_si06(T, ctx, rng):
    am = [r for r in T.data() if R_INTANG_AMORT.search(r[1])]
    if am:
        t = T.copy()
        r = t.rows[T.pos(am[0])]
        new = re.sub(r"(?i)(amortization\s+of\s+)", r"\1goodwill and ", r[1], count=1)
        t.relabel(r, new)
        t.evidence = [r]
        t.note = f"'{am[0][1][:50]}' -> '{new[:60]}'"
        yield t
    bs, bs_off = ctx["bs_for_si"].get(T.title, (None, None))
    if bs is None:
        raise Skip("no intangible-amortization line and no balance sheet for this company")
    gw = next((bs.val(r) for r in bs.data() if r[0] == "Assets" and re.match(r"goodwill", r[2], re.I) and bs.val(r)), None)
    if not gw or gw <= 0:
        raise Skip("no goodwill on the matching balance sheet")
    par = parents(T)
    subs = subtotal_ids(par)
    sg = opex_sign(T, par)
    ox = [r for r in T.data() if r[0] == G_OPEX and T.val(r) and id(r) not in subs and not re.match(r"total\b", r[1], re.I)]
    if not ox:
        raise Skip("no operating-expense line to carve from")
    L0 = max(ox, key=lambda r: abs(T.val(r)))
    dec = dec_of(L0[2])
    amt = round(gw / 40, dec)
    if amt <= 0 or abs(T.val(L0)) < 4 * amt:
        raise Skip(f"goodwill / 40 = {amt:g} too large for the largest expense line")
    t = T.copy()
    L = t.rows[T.pos(L0)]
    t.set_val(L, t.val(L) - sg * amt)
    new = [G_OPEX, "Amortization of goodwill", fmtv("SI", sg * amt, dec)]
    t.insert(t.pos(L) + 1, new)
    t.evidence = [new]
    t.derived = dict(goodwill=gw, years=40, amount=amt, carved_from=L0[1], bs_table=bs.title,
                     bs_year_offset=bs_off, note="nearest balance sheet (none for this year)" if bs_off else "same fiscal year")
    t.note = f"'Amortization of goodwill' {amt:g} (= goodwill {gw:g} / 40) carved out of '{L0[1][:40]}'"
    yield t


INJECTORS = {"BS-01": inj_bs01, "BS-02": inj_bs02, "BS-03": inj_bs03, "BS-04": inj_bs04, "BS-05": inj_bs05,
             "CF-01": inj_cf01, "CF-02": inj_cf02, "CF-03": inj_cf03, "CF-04": inj_cf04, "CF-05": inj_cf05,
             "SE-01": inj_se01, "SE-02": inj_se02, "SE-03": inj_se03,
             "SI-01": inj_si01, "SI-02": inj_si02, "SI-03": inj_si03, "SI-04": inj_si04, "SI-05": inj_si05, "SI-06": inj_si06}


# ================================================================== driver
def load_00():
    T = {}
    for s in ("BS", "CF", "SE", "SI"):
        p = D / f"{s}_data" / f"{s}-00.md"
        raw = {}
        cur, buf = None, []
        for line in p.read_text(encoding="utf-8").split("\n"):
            if line.startswith("#"):
                if cur is not None:
                    raw[cur] = "\n".join(buf).strip()
                cur, buf = line.lstrip("#").strip(), []
            elif cur is not None:
                buf.append(line)
        if cur is not None:
            raw[cur] = "\n".join(buf).strip()
        T[s] = [Table(s, title, rows, table_hash(title, raw[title]), k)
                for k, (title, rows) in enumerate(V.parse_md_tables(p), 1)]
    return T


def manifest_entry(rule, t0, t, res):
    def where(r):
        k = next((i for i, x in enumerate(t.rows) if x is r), None)
        return k
    edits = []
    for e in t.edits:
        edits.append(dict(op=e["op"], row=where(e["row"]) if e["row"] is not None else None,
                          src_row=e.get("src_pos"), column=e["col"], old=e["old"], new=e["new"]))
    ev = sorted({where(r) for r in t.evidence if where(r) is not None})
    lab = (lambda r: r[0]) if t.stmt == "SE" else t.item
    return dict(rule=rule, table=t.title, source_index=t0.index, source_sha=t0.sha, edits=edits,
                evidence_rows=ev, evidence_labels=[lab(t.rows[i]) for i in ev],
                validator=dict(detail=res.detail, rows=res.rows), derived=t.derived, note=t.note)


def run_rule(rule, T, ctx, limit=None):
    stmt = rule[:2]
    out, man, skipped = [], [], []
    for t0 in T[stmt][:limit]:
        if V.VALIDATORS[rule](t0.rows).status == "NA":
            skipped.append((t0.title, "rule not applicable (validator NA on 00)"))
            continue
        rng = seed_rng(rule, t0.title, t0.sha)
        last = "no candidate edit"
        done = False
        try:
            for t in INJECTORS[rule](t0, ctx, rng):
                try:
                    res = accept(rule, t0, t)
                except Skip as e:
                    last = str(e)
                    continue
                out.append(render(stmt if stmt != "SE" else "SE", t.title, t.rows))
                man.append(manifest_entry(rule, t0, t, res))
                done = True
                break
        except Skip as e:
            last = str(e)
        if not done:
            skipped.append((t0.title, last))
    return out, man, skipped


def _run_one(args):
    rule, limit = args
    T = load_00()
    return run_rule(rule, T, build_ctx(T), limit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry", action="store_true", help="do not write files")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    T = load_00()
    rules = [a.rule] if a.rule else list(INJECTORS)
    summary = []
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        results = dict(zip(rules, ex.map(_run_one, [(r, a.limit) for r in rules])))
    for rule in rules:
        stmt = rule[:2]
        out, man, skipped = results[rule]
        n00 = len(T[stmt][:a.limit])
        na = sum(1 for _, w in skipped if w.startswith("rule not applicable"))
        summary.append(f"{rule}: {len(out)} injected / {n00} tables ({na} not applicable, {len(skipped) - na} no clean edit)")
        if a.dry:
            for title, why in skipped:
                if not why.startswith("rule not applicable"):
                    summary.append(f"    skip {title}: {why}")
            continue
        d = D / f"{stmt}_data"
        (d / f"{rule}.md").write_text("\n".join(out), encoding="utf-8")
        (d / f"{rule}.manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / f"{rule}.skipped.tsv").write_text("table\treason\n" + "".join(f"{x}\t{y}\n" for x, y in skipped), encoding="utf-8")
    print("\n".join(summary))
    if not (a.rule or a.limit or a.dry):
        write_summary(T)


def write_summary(T, pool=None, out=None):
    """Injection log over all rules: base tables, injected tables, not applicable, no accepted edit and the reasons
    (digits masked so that equal reasons group), read from the per-rule outputs of a full run."""
    pool = pool or D
    out = out or ROOT / "data" / "injection_summary.tsv"
    lines = ["rule\t00_tables\tinjected\tnot_applicable\tno_clean_edit\tskip_reasons"]
    for rule in INJECTORS:
        stmt = rule[:2]
        d = pool / f"{stmt}_data"
        injected = len(V.parse_md_tables(d / f"{rule}.md"))
        skipped = [ln.split("\t", 1)[1] for ln in (d / f"{rule}.skipped.tsv").read_text(encoding="utf-8").splitlines()[1:] if ln]
        na = sum(1 for w in skipped if w.startswith("rule not applicable"))
        reasons = collections.Counter(re.sub(r"\d+", "#", w) for w in skipped if not w.startswith("rule not applicable"))
        assert injected + len(skipped) == len(T[stmt]), rule
        lines.append(f"{rule}\t{len(T[stmt])}\t{injected}\t{na}\t{len(skipped) - na}\t"
                     + "; ".join(f"{n} {w}" for w, n in reasons.most_common()))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
