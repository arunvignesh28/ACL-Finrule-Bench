"""
footing.py -- arithmetic checks shared by the injectors: footing of a statement (subtotals and totals equal the rows
they sum; cash-flow sections reconcile to the net change in cash; equity columns roll forward) and the income-statement
subtotal chain (every subtotal is reachable from the one above it through the rows in between).
"""
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validators import R_SUBTOT, close, long_rows, num  # noqa: E402

TOL_UNITS = 2


def rx(p):
    return re.compile(p, re.I)

R_NI = rx(r"^(consolidated\s+)?net\s+(income|earnings|loss|\(loss\)|profit)|^net\s+\(?(loss|income|earnings)\)?|"
          r"^profit\s+(for|attributable)|^(loss|income|earnings)\s+for\s+the\s+(year|period)|^net\s+(income|earnings|loss)\s*\(")
R_EPS = rx(r"per\s+(common\s+|ordinary\s+|basic\s+|diluted\s+)?(share|ads)|\beps\b|earnings\s+per|loss\s+per|income\s+per")

R_SHARE_COUNT = rx(r"number\s+of|shares\s+(outstanding|used)|used\s+(for|in)\s+(computing|basic|diluted)|share\s+equivalents|"
                   r"dilutive\s+(effect|securities|common)|stock\s+options|weighted|^net\s+(income|earnings)\s+for\s+(basic|diluted)")


def unit_of(rows):
    decs = collections.Counter()
    for r in rows[1:]:
        for c in r:
            s = c.replace(",", "").replace("(", "").replace(")", "").replace("-", "").strip()
            if re.fullmatch(r"\d+(\.\d+)?", s):
                decs[len(s.split(".")[1]) if "." in s else 0] += 1
    d = decs.most_common(1)[0][0] if decs else 0
    return 10 ** (-d)


def footing_cf(rows):
    R = long_rows(rows)
    issues, sub = [], {}
    for sec in ("operating", "investing", "financing"):
        items = [r for r in R if r["sec"].lower().startswith(sec) and r["sub"] != "Memo"]
        st = [r for r in items if R_SUBTOT.search(r["item"])]
        if not st:
            issues.append(f"{sec}: no subtotal")
            continue
        s = 0.0
        for r in items:
            if r is st[-1] or re.match(r"total\b", r["item"], re.I):
                continue
            if r in st and r["val"] is not None and (close(s, r["val"]) or re.search(r"continuing\s+operations$", r["item"], re.I)):
                s = r["val"]
                continue  # intermediate subtotal (e.g. "... - continuing operations") equal to the items above it
            s += r["val"] or 0
        sub[sec] = st[-1]["val"] or 0
        if not close(s, sub[sec]):
            issues.append(f"{sec}: items {s:g} != subtotal {sub[sec]:g} (diff {sub[sec] - s:g})")
    recrows = [r for r in R if r["sec"] == "Cash Reconciliation"]
    rec = {k: next((r["val"] for r in recrows if re.search(p, r["item"], re.I)), None)
           for k, p in [("fx", r"effects?\s+of|currency\s+effect|exchange\s+rate"), ("net", r"^(net\s+)?\(?(increase|decrease|change)"),
                        ("beg", r"beginning"), ("end", r"end\s+of")]}
    HFS = r"reclassifi(cation|ed).*held\s+for\s+sale"
    nets = [r["val"] for r in recrows if re.search(r"^(net\s+)?\(?(increase|decrease|change)", r["item"], re.I) and not re.search(HFS, r["item"], re.I)]
    disc_rows = [r for r in R if r["sec"].lower().startswith("discontinued") and r["val"] is not None]
    net_item = next((r["item"] for r in recrows if re.search(r"^(net\s+)?\(?(increase|decrease|change)", r["item"], re.I)), "")
    disc = disc_rows[-1]["val"] if disc_rows and not re.search(r"continuing", net_item, re.I) else 0
    # net change reported before the FX effect (FX row after the net-change row): FX belongs to beginning->ending
    net_pos = next((k for k, r in enumerate(recrows) if r["item"] == net_item), None)
    fx_pos = next((k for k, r in enumerate(recrows) if re.search(r"effects?\s+of|currency\s+effect|exchange\s+rate", r["item"], re.I)), None)
    fx_after = 0
    if net_pos is not None and fx_pos is not None and fx_pos > net_pos:
        fx_after, rec["fx"] = rec["fx"] or 0, 0
    hfs_before = sum(r["val"] for k, r in enumerate(recrows) if net_pos is not None and k < net_pos and r["val"] is not None
                     and re.search(r"(classified|reclassifi(cation|ed)).*held\s+for\s+sale", r["item"], re.I))
    rec["fx"] = (rec["fx"] or 0) + hfs_before
    if len(sub) == 3 and rec["net"] is not None and not close(sum(sub.values()) + disc + (rec["fx"] or 0), rec["net"]):
        issues.append(f"subtotals+FX {sum(sub.values()) + (rec['fx'] or 0):g} != net change {rec['net']:g}")
    begs = [r["val"] for r in recrows if re.search(r"beginning", r["item"], re.I) and r["val"] is not None]
    if begs:
        rec["beg"] = sum(begs)
    # cash reclassified from/to assets held for sale is shown between the beginning and ending balances
    rec_hfs = [r["val"] for r in recrows if re.search(HFS, r["item"], re.I) and r["val"] is not None]
    if rec["beg"] is not None and rec_hfs:
        rec["beg"] += sum(rec_hfs)
    if None not in (rec["beg"], rec["end"]) and nets and nets[-1] is not None and not close(rec["beg"] + nets[-1] + fx_after, rec["end"]):
        issues.append(f"beginning {rec['beg']:g} + net {nets[-1]:g} != ending {rec['end']:g}")
    return issues


R_TOTAL = re.compile(r"^(total|net\s+(income|earnings|loss|revenue|sales)|gross\s+(profit|margin)|operating\s+(income|loss|profit)|"
                     r"income\s+(before|from\s+operations)|(loss|earnings)\s+before|income\s*\(loss\)\s+(before|from))", re.I)


R_SUBTOTAL_LIKE = re.compile(r"^total\b|(stockholders|shareholders|shareowners)['’]?\s+equity(\s*\(deficit\))?$", re.I)


def footing_generic(stmt, rows):
    """Within each section, every 'Total ...' (or '<X> stockholders' equity') row equals the rows since
    the previous total of that section, optionally plus earlier totals of that section.
    Totals that span sections (e.g. Total liabilities and equity) are left to the BS-01 validator."""
    if stmt == "SI":
        R = [dict(i=i, sec=r[0], item=r[1], val=num(r[2])) for i, r in enumerate(rows[1:], 1) if len(r) >= 3]
    else:
        R = long_rows(rows)
    # A row that equals the sum of a contiguous suffix (>= 2 rows) of the running list is a subtotal:
    # the suffix is replaced by it, so nested subtotals (inventories inside current assets, PP&E net
    # inside total assets) are handled.  A 'Total ...' row that matches no suffix is reported.
    issues, run = [], {}
    for r in R:
        if r["val"] is None or r["sec"].lower().startswith("total liabilities and"):
            continue
        cur = run.setdefault(r["sec"], [])
        hit = None
        s = 0.0
        for k in range(len(cur) - 1, -1, -1):
            s += cur[k]["val"]
            if len(cur) - k >= 1 and close(s, r["val"]) and (len(cur) - k >= 2 or R_SUBTOTAL_LIKE.search(r["item"])):
                hit = k
                break
        if hit is not None:
            del cur[hit:]
        elif R_SUBTOTAL_LIKE.search(r["item"]) and cur:
            issues.append(f"[{r['sec']}] '{r['item'][:45]}' {r['val']:g} != sum of rows above {sum(x['val'] for x in cur):g}")
        cur.append(r)
    return issues


def footing_se(rows):
    header, body = rows[0], rows[1:]
    if len(body) < 2:
        return ["fewer than two rows"]
    issues = []
    for j in range(1, len(header)):
        o, c = num(body[0][j]) if len(body[0]) > j else None, num(body[-1][j]) if len(body[-1]) > j else None
        acts = [num(r[j]) for r in body[1:-1] if len(r) > j and not re.match(r"balance", r[0], re.I)]
        if o is None and c is None:
            continue
        s = (o or 0) + sum(a for a in acts if a is not None)
        if not close(s, c or 0):
            issues.append(f"column '{header[j][:30]}': opening {o} + activity -> {s:g} != closing {c}")
    return issues


def footing(stmt, rows):
    if stmt == "CF":
        return footing_cf(rows)
    if stmt == "SE":
        return footing_se(rows)
    return footing_generic(stmt, rows)


# ------------------------------------------------------------------ income-statement subtotal chain
R_ANCHOR = rx(r"^gross\s+(profit|margin|income)|^(total\s+)?operating\s+(income|loss|profit|\(loss\)|earnings)|"
              r"^(income|loss|earnings|profit)\s*(\((loss|income)\))?\s+from\s+operations|"
              r"before\s+(interest\s+and\s+)?(provision\s+for\s+)?(\(?benefit\s+from\)?\s+)?(income\s+)?tax|"
              r"^net\s+\(?(income|earnings|loss|profit)|^(income|earnings|loss)\s*(\(loss\))?\s+from\s+continuing\s+operations")
R_NOT_ANCHOR = rx(r"non-?controlling|minority|participating|^less|per\s+share|per\s+ads|discontinued|\s—\s")
R_SUBLIKE = rx(r"^total\b|^net\s+(interest|revenue|sales|investment)|subtotal|^operating\s+expenses$|"
               r"^(total\s+)?other\s+(income|expense)s?\s*(\((expense|income)\))?,?\s*(—\s*)?net$|^interest(\s+and\s+other)?,?\s+net$|"
               r"before\s+interest")


def reachable(start, rows, target, tol):
    """Can start + sum(c_i * v_i) hit target, c_i in {-1,+1} (or {-1,0,+1} for subtotal-like rows)?"""
    sums = {round(start, 4)}
    for lab, v in rows:
        bare = re.sub(r"^\([^)]*\)\s*", "", lab)
        cs = (-1, 0, 1) if (R_SUBLIKE.search(bare) or R_ANCHOR.search(bare)) else (-1, 1)
        sums = {round(s + c * v, 4) for s in sums for c in cs}
        if len(sums) > 400000:
            return True  # too many combinations to be informative
    return any(abs(s - target) <= tol for s in sums)


def check_si_chain(comp, data):
    flags = []
    if "SI" not in data:
        return flags
    for hdr, rows in data["SI"]["tables"].items():
        u = unit_of(rows)
        R = []
        for r in rows[1:]:
            if len(r) < 3:
                continue
            if r[0] == "Earnings Per Share" or R_EPS.search(r[1]):
                break
            v = num(r[2])
            if v is not None:
                R.append((r[0], r[1], v))
        def bare(lab):
            return re.sub(r"^\([^)]*\)\s*", "", lab)  # '(Loss) income from operations' -> 'income from operations'
        anchors = [k for k, (g, lab, v) in enumerate(R) if R_ANCHOR.search(bare(lab)) and not R_NOT_ANCHOR.search(lab)]
        for n, k in enumerate(anchors):
            g, lab, v = R[k]
            ok = False
            # reachable from any earlier anchor (or from 0 at the top), through the rows in between
            for p in [None] + anchors[:n]:
                start = 0.0 if p is None else R[p][2]
                between = [(x[1], x[2]) for x in R[(0 if p is None else p + 1):k]]
                if reachable(start, between, v, TOL_UNITS * u + 1e-9):
                    ok = True
                    break
            if not ok:
                flags.append(("SI-chain", comp, f"{hdr} | {lab[:50]}", f"{v:g} not reachable from earlier subtotals +/- rows between"))
    return flags
