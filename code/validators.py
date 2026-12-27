"""
validators.py -- deterministic validators for the 19 rules in rules.py.

Every validator takes the parsed table (header row + data rows, as cell lists) and returns
    Result(status, detail, rows)
status : "PASS" | "FAIL" | "NA"   (NA = rule not applicable to this table)
detail : human-readable reason (used for triage)
rows   : 1-based data-row indices that witness a FAIL (evidence for localization)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

TOL_ABS, TOL_REL = 1.0, 1e-4
_SEP = re.compile(r"^\|?\s*:?-{2,}")


@dataclass
class Result:
    status: str
    detail: str = ""
    rows: list = field(default_factory=list)


PASS = lambda d="": Result("PASS", d)                    # noqa: E731
NA = lambda d="": Result("NA", d)                        # noqa: E731
FAIL = lambda d, rows=(): Result("FAIL", d, list(rows))  # noqa: E731


# ---------------------------------------------------------------- parsing
def parse_md_tables(path):
    out, cur, rows = [], None, []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.startswith("#"):
            if cur is not None:
                out.append((cur, rows))
            cur, rows = line.lstrip("#").strip(), []
        elif line.strip().startswith("|") and cur is not None:
            s = line.strip()
            if _SEP.match(s):
                continue
            rows.append([c.strip() for c in s.strip("|").split("|")])
    if cur is not None:
        out.append((cur, rows))
    return out


def num(cell):
    if cell is None:
        return None
    s = cell.strip().replace("$", "").replace(",", "").replace(" ", "").replace("−", "-")
    if s in ("", "—", "–", "-", "--", "N/A", "n/a", "nan"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def close(a, b):
    return abs(a - b) <= max(TOL_ABS, TOL_REL * max(abs(a), abs(b)))


def long_rows(rows):
    """Section | Subsection | Item | Value  -> list of dicts with 1-based index i."""
    out = []
    for i, r in enumerate(rows[1:], start=1):
        if len(r) < 4 or r[0] == "Section":
            continue
        out.append(dict(i=i, sec=r[0], sub=r[1], item=r[2], raw=r[-1], val=num(r[-1])))
    return out


def si_rows(rows):
    out = []
    for i, r in enumerate(rows[1:], start=1):
        if len(r) < 3 or r[0] == "Group":
            continue
        out.append(dict(i=i, grp=r[0], item=r[1], raw=r[2], val=num(r[2])))
    return out


def rx(p):
    return re.compile(p, re.I)


# ================================================================ BALANCE SHEET
R_TA = rx(r"^total\s+assets$")
R_TL = rx(r"^total\s+liabilities$")
R_TE = rx(r"^total\s+(stockholders|shareholders|share-?owners|shareholder|stockholder)?['’]?s?['’]?\s*(equity|deficit|investment)"
          r"|^total\s+equity")
R_TLE = rx(r"^total\s+liabilities\s*(,|and)")


def _first(R, pred):
    for r in R:
        if pred(r) and r["val"] is not None:
            return r
    return None


def bs01(rows):
    R = long_rows(rows)
    ta = _first(R, lambda r: bool(R_TA.search(r["item"])))
    if ta is None:
        return NA("no Total Assets row")
    tle = _first(R, lambda r: r["sec"].lower().startswith("total liabilities and") or bool(R_TLE.search(r["item"])))
    if tle is not None and not close(ta["val"], tle["val"]):
        return FAIL(f"Total Assets {ta['val']:g} != Total Liabilities and Equity {tle['val']:g}", [ta["i"], tle["i"]])
    tl = _first(R, lambda r: bool(R_TL.search(r["item"])))
    te = _first(R, lambda r: bool(R_TE.search(r["item"])) and re.search("equity", r["sec"], re.I) is not None)
    if tl is not None and te is not None:
        mezz = sum(r["val"] for r in R if re.search("mezzanine", r["sec"], re.I) and r["val"] is not None
                   and not re.search("total", r["item"], re.I))
        nci = sum(r["val"] for r in R if r["val"] is not None and re.search(r"non-?controlling|noncontrolling", r["item"], re.I)
                  and not re.search("total", r["item"], re.I) and not re.search("mezzanine", r["sec"], re.I))
        if not any(close(ta["val"], tl["val"] + te["val"] + m) for m in {0, mezz, nci, mezz + nci}):
            return FAIL(f"Total Assets {ta['val']:g} != Liabilities {tl['val']:g} + Equity {te['val']:g} "
                        f"(+mezzanine {mezz:g}, +NCI {nci:g})", [ta["i"], tl["i"], te["i"]])
        return PASS()
    return PASS("checked against liabilities-and-equity total only") if tle is not None else NA("no totals to compare")


ASSET_SUBS = {"current_assets", "non_current_assets"}
LIAB_SUBS = {"current_liabilities", "non_current_liabilities"}


def bs02(rows):
    R = long_rows(rows)
    subs = {r["sub"].lower() for r in R if r["sub"]}
    if not subs & {"current_assets", "current_liabilities"}:
        if any(re.match(r"(assets|liabilities)$", r["sec"], re.I) and r["sub"] for r in R):
            bad = [r for r in R if re.match(r"(assets|liabilities)$", r["sec"], re.I) and r["sub"]]
            return FAIL(f"asset/liability subsections present but none is Current: {sorted({r['sub'] for r in bad})[:4]}",
                        [r["i"] for r in bad])
        return NA("unclassified balance sheet")
    # one side classified, the other side not classified at all
    sides = {}
    for side, allowed in (("assets", ASSET_SUBS), ("liabilities", LIAB_SUBS)):
        items = [r for r in R if r["sec"].lower() == side and not re.match(r"total\b", r["item"], re.I)]
        sides[side] = (items, [r for r in items if r["sub"].lower() in allowed])
    for side, other in (("assets", "liabilities"), ("liabilities", "assets")):
        if sides[side][0] and not sides[side][1] and sides[other][1]:
            return FAIL(f"{side} not classified into current / non-current while {other} are",
                        [r["i"] for r in sides[side][0]])
    bad = [r for r in R if (r["sec"].lower() == "assets" and r["sub"] and r["sub"].lower() not in ASSET_SUBS)
           or (r["sec"].lower() == "liabilities" and r["sub"] and r["sub"].lower() not in LIAB_SUBS)]
    if bad:
        return FAIL("misclassified subsection(s): " + "; ".join(f"{r['sec']}/{r['sub']}: {r['item'][:40]}" for r in bad[:4]),
                    [r["i"] for r in bad])
    return PASS()


AMBIG = r"(funds?|resources?|working\s+capital|capital|financial\s+position|treasury\s+position|net\s+capital|net\s+assets|liquid\s+assets)"
R_CASH_SUBST = rx(rf"^{AMBIG}\s+and\s+(cash\s+)?equivalents|^restricted\s+{AMBIG}\b|\b{AMBIG}\s+and\s+{AMBIG}\s+equivalents|"
                  r"^(liquid\s+)?(funds|resources)(\s*$|\s*,|\s+and\b|\s*\()")


def bs03(rows):
    R = long_rows(rows)
    bad = [r for r in R if re.match("assets", r["sec"], re.I) and R_CASH_SUBST.search(r["item"])]
    if bad:
        return FAIL("ambiguous term used for cash: " + "; ".join(r["item"][:50] for r in bad), [r["i"] for r in bad])
    if not any(re.match("assets", r["sec"], re.I) and re.search(r"\bcash\b", r["item"], re.I) for r in R):
        return FAIL("no cash line among assets")
    return PASS()


R_RE = rx(r"retained\s+(earnings|deficit|income)|earnings\s+reinvested|accumulated\s+(deficit|losses|earnings)|^accumulated\s+income$|reinvested\s+earnings|"
          r"earnings\s+(retained|reinvested)|employed\s+in\s+the\s+business|retained\s+\(deficit\)|accumulated\s+\(deficit\)")


def bs04(rows):
    R = long_rows(rows)
    eq = [r for r in R if re.search("equity", r["sec"], re.I) or r["sub"].lower() == "stockholders_equity"]
    if not eq:
        return NA("no equity section")
    if any(R_RE.search(r["item"]) for r in eq):
        return PASS()
    return FAIL("no retained earnings / accumulated deficit caption in equity")


R_TS = rx(r"treasury\s+(stock|shares)|shares?\s+(held\s+)?in\s+treasury|common\s+stock\s+in\s+treasury|held\s+in\s+treasury|"
          r"treasury\s+common\s+stock|^(less:\s*)?(cost\s+of\s+)?repurchased\s+(common\s+)?stock")


def bs05(rows):
    R = long_rows(rows)
    ts = [r for r in R if R_TS.search(r["item"])]
    if not ts:
        return NA("no treasury stock")
    bad = [r for r in ts if re.match("assets", r["sec"], re.I)]
    if bad:
        return FAIL("treasury stock reported in assets", [r["i"] for r in bad])
    pos = [r for r in ts if re.search("equity", r["sec"], re.I) and r["val"] is not None and r["val"] > 0]
    if pos:
        return FAIL("treasury stock shown as a positive amount in equity", [r["i"] for r in pos])
    return PASS()


# ================================================================ CASH FLOW
R_NET = rx(r"net\s+(\(?increase\)?|\(?decrease\)?|change)[^|]*?(cash|equivalents|funds)|^(increase|decrease|change)[^|]*?in\s+(cash|funds|liquid\s+funds)"
           r"|^net\s+\(?(decrease|increase)\)?"
           r"|^\((increase|decrease)\)\s*/?\s*(increase|decrease)[^|]*?(cash|equivalents|funds)"
           r"|^(cash|(liquid\s+)?funds)[^|]*?(increase|decrease)\s*\((increase|decrease)\)\s*$")
R_FX = rx(r"effects?\s+of\s+(foreign\s+)?(currency\s+)?exchange|exchange\s+rate\s+(changes|effect)|(foreign\s+)?currency\s+effect|impact\s+of\s+(foreign\s+)?exchange|effects?\s+of\s+changes\s+in\s+(foreign\s+)?exchange\s+rates")
R_HFS = rx(r"(classified|reclassifi(cation|ed)).*held\s+for\s+sale")
R_RECON = rx(r"beginning|end\s+of\s+(the\s+)?(period|year)|at\s+end|at\s+beginning|balance,|, end|, beginning")
R_SUPP = rx(r"supplement|cash\s+paid|paid\s+during|non-?cash|noncash\s+investing|reconciliation|cash\s+received\s+during")
R_SUBTOT = rx(r"^total\s+(operating|investing|financing)\s+activities$|^cash\s+flows?\s+\(?used\s+for\)?\s+(from\s+)?(operating|investing|financing)|^cash\s+required\s+for\s+(operating|investing|financing)\s+activities|^cash\s+(provided|used)\s+(by|in|for)\s+operations|^cash\s+provided\s+\(used\)\s+by\s+(operations|operating|investing|financing)|^change\s+in\s+cash\s+(from|provided|used)[^|]*?(operating|investing|financing)|^total\s+cash\s+(provided|used|generated)[^|]*?(operating|investing|financing)|^net\s+cash\s+(provided|used|from|\(used|generated|\(provided|inflow|outflow)|^net\s+cash\s+flows?\s+\(?(from|provided|used)|"
               r"^cash\s+flows?\s+(from|provided\s+by|used\s+in)\s+(operating|operations|investing|financing)|^cash\s+from\s+\(used\s+(for|in)\)\s+(operating|investing|financing)|^cash\s+(generated|provided|used)[^|]*?(operating|investing|financing)\s+activities|^net\s+cash\s+\(used\s+in\)")


def _cf_activity(r):
    return re.match(r"(operating|investing|financing)", r["sec"], re.I)


def cf01(rows):
    R = long_rows(rows)
    net = _first(R, lambda r: r["sec"] == "Cash Reconciliation" and bool(R_NET.search(r["item"]))
                 and re.search(r"cash|funds", r["item"], re.I) is not None and not R_SUBTOT.search(r["item"]))
    if net is None:
        net = _first(R, lambda r: bool(R_NET.search(r["item"])) and re.search(r"cash", r["item"], re.I) is not None
                     and not R_SUBTOT.search(r["item"]))
    if net is None:
        dash = next((r for r in R if r["sec"] == "Cash Reconciliation" and R_NET.search(r["item"])
                     and re.search(r"cash|funds", r["item"], re.I) and r["raw"].strip() in ("—", "–", "-")), None)
        if dash is not None:
            net = dict(dash, val=0.0)  # '—' printed on the net-change line = no change
    if net is None:
        return NA("no net-change line")
    fxrows = [r for r in R if R_FX.search(r["item"]) and r["val"] is not None]
    fx = sum(r["val"] for r in fxrows if not _cf_activity(r)) if any(not _cf_activity(r) for r in fxrows)         else sum(r["val"] for r in fxrows)
    # layouts that report the net change BEFORE the FX effect (net + FX + beginning = ending): FX rows that come
    # after the net-change row in the reconciliation are not part of the net change
    fx -= sum(r["val"] for r in fxrows if not _cf_activity(r) and r["i"] > net["i"] and r["sec"] == net["sec"])
    # cash reclassified to/from held for sale reported in the reconciliation BEFORE the net-change line is part of it
    fx += sum(r["val"] for r in R if r["sec"] == "Cash Reconciliation" and r["val"] is not None and r["i"] < net["i"]
              and R_HFS.search(r["item"]))
    subs = {}
    for r in R:
        if R_SUBTOT.search(r["item"]) and r["val"] is not None and r["sub"] != "Memo" and _cf_activity(r):
            m = re.search(r"(operating|investing|financing)", r["sec"], re.I) or                 re.search(r"(operating|investing|financing)", r["item"], re.I)
            if m:
                subs[m.group(1).lower()] = r  # last subtotal of the section wins
    disc_rows = [r for r in R if r["sec"].lower().startswith("discontinued") and r["val"] is not None]
    disc = disc_rows[-1]["val"] if disc_rows and not re.search(r"continuing", net["item"], re.I) else 0
    if len(subs) == 3:
        s = sum(r["val"] for r in subs.values()) + disc
        if close(s + fx, net["val"]):
            return PASS("section subtotals reconcile")
        return FAIL(f"subtotals {s:g} + FX {fx:g} != net change {net['val']:g}",
                    [r["i"] for r in subs.values()] + [net["i"]])
    items = [r for r in R if _cf_activity(r) and r["val"] is not None and r is not net and r["sub"] != "Memo"
             and not R_NET.search(r["item"]) and not R_FX.search(r["item"]) and not R_RECON.search(r["item"])
             and not R_SUPP.search(r["sub"] + " " + r["item"]) and not re.match(r"total\b", r["item"], re.I)
             and not R_SUBTOT.search(r["item"]) and not re.search(r"per\s+share", r["item"], re.I)]
    s = sum(r["val"] for r in items)
    if close(s + fx, net["val"]):
        return PASS("line items reconcile (no subtotals)")
    return FAIL(f"line items {s:g} + FX {fx:g} != net change {net['val']:g} (diff {net['val'] - s - fx:g}; "
                f"subtotals present: {sorted(subs)})", [net["i"]])


def cf02(rows):
    bad = [r for r in long_rows(rows) if re.search(r"per\s+(common\s+)?share", r["item"], re.I)]
    return FAIL("cash flow per share reported", [r["i"] for r in bad]) if bad else PASS()


R_CF_AMBIG = rx(rf"net\s+of\s+{AMBIG}\s+acquired|^{AMBIG}\s+(proceeds|paid|received)|"
                rf"{AMBIG}\s*,?\s*(and\s+\w+\s+)?(cash\s+)?equivalents|{AMBIG}\s*,?\s*(at\s+)?(beginning|end)\s+of|"
                rf"(increase|decrease|change)\)?\s+in\s+(liquid\s+)?{AMBIG}\b|restricted\s+{AMBIG}\b|"
                rf"^(liquid\s+)?{AMBIG}\b[^|]*?(increase|decrease)")


def cf03(rows):
    bad = [r for r in long_rows(rows) if R_CF_AMBIG.search(re.sub(r"(?i),?\s*(and\s+)?customer\s+funds", "", r["item"]))]
    return FAIL("ambiguous term used for cash: " + "; ".join(r["item"][:60] for r in bad[:3]),
                [r["i"] for r in bad]) if bad else PASS()


R_CAPEX = rx(r"capital\s+expenditures?|(purchases?|additions?|acquisitions?|payments?)\s+(of|for|to)\s+(acquire\s+)?(property|plant|"
             r"equipment|premises|fixed\s+assets)|^property,?\s+plant\s+and\s+equipment\s+additions|"
             r"^investments?\s+in\s+[^|]*\bproperty\b")
R_DIVPAID = rx(r"^(cash\s+)?dividends\s+(paid|to)|^payments?\s+of\s+(cash\s+)?dividends|^dividends\s+paid|"
               r"^(common|preferred)\s+(stock\s+)?dividends\s+paid|^cash\s+dividends$")
R_DEBTREP = rx(r"repayments?\s+of\s+(long-term\s+|short-term\s+)?(debt|borrowings|notes|term\s+loan)|principal\s+payments\s+on\s+"
               r"(debt|long-term)|retirement\s+of\s+(long-term\s+)?debt|payments?\s+(of|on)\s+(long-term\s+)?debt|"
               r"^debt\s+repayments?$|^reduction\s+of\s+borrowings")


def cf04(rows):
    R = [r for r in long_rows(rows) if _cf_activity(r) and not R_SUPP.search(r["sub"])]
    cand = [(r, "investing") for r in R if R_CAPEX.search(r["item"])] + \
           [(r, "financing") for r in R if R_DIVPAID.search(r["item"]) or R_DEBTREP.search(r["item"])]
    if not cand:
        return NA("no capex / dividends paid / debt repayment rows")
    bad = [(r, want) for r, want in cand if not r["sec"].lower().startswith(want)]
    if bad:
        return FAIL("misclassified: " + "; ".join(f"{r['item'][:45]} in {r['sec']} (expected {want})" for r, want in bad[:3]),
                    [r["i"] for r, _ in bad])
    return PASS()


R_DA = rx(r"^depreciation|^amortization\s+(and\s+depreciation|of\s+(intangible|property))|^depreciation,?\s+(depletion\s+)?and\s+amortization")
# starting line of an indirect-method reconciliation: 'Net income', 'Net (loss) income', 'Net (loss)/income',
# 'Income (loss) from continuing operations', 'Profit of consolidated and affiliated companies'
R_CF_NI = rx(r"net\s+(income|earnings|loss)|^net\s+\(?(loss|income|earnings|profit)\)?|"
             r"^(income|earnings|loss)\s*(\((loss|income)\))?\s+from\s+continuing\s+operations|^profit\b")


def cf05(rows):
    R = long_rows(rows)
    da = [r for r in R if r["sec"].lower().startswith("operating") and R_DA.search(r["item"]) and r["val"] is not None]
    if not da:
        return NA("no depreciation / amortization add-back")
    if not any(R_CF_NI.search(r["item"]) for r in R if r["sec"].lower().startswith("operating")):
        return NA("not indirect method (no net income line)")
    bad = [r for r in da if r["val"] < 0]
    return FAIL("depreciation/amortization deducted instead of added back", [r["i"] for r in bad]) if bad else PASS()


# ================================================================ STATEMENT OF EQUITY
R_SHARECOL = rx(r"\(shares\)|number\s+of|\bunits\b|shares\s+(outstanding|issued)|^shares$|\(in\s+shares\)|share\s+count")
R_SUBTOTCOL = rx(r"(stockholders|shareholders|shareowners|owners)['’]?\s*equity|share\s+of\s+equity|equity\s+attributable\s+to\s+(share|stock)|total")
R_BALROW = rx(r"^balance|beginning|ending|end\s+of\s+(year|period)|^total\s+(shareholders|stockholders)")


def se_columns(header):
    h = [c.lower() for c in header]
    total = None
    for i in range(len(h) - 1, 0, -1):
        if re.search(r"total", h[i]) and not R_SHARECOL.search(h[i]):
            total = i
            break
    if total is None and R_SUBTOTCOL.search(h[-1]) and not R_SHARECOL.search(h[-1]):
        total = len(h) - 1  # e.g. "GE Shareholders' Equity" as the last (total) column
    if total is None:
        return None, []
    comps = [i for i in range(1, len(h)) if i != total and not R_SHARECOL.search(h[i]) and not
             (R_SUBTOTCOL.search(h[i]) and not re.search(r"non-?controlling|noncontrolling", h[i]))]
    return total, comps


def se01(rows):
    header, body = rows[0], rows[1:]
    ti, comps = se_columns(header)
    if ti is None or not comps:
        return NA("no total column")
    checked, bad = 0, []
    for i, r in enumerate(body, start=1):
        if len(r) != len(header):
            continue
        tot = num(r[ti])
        vals = [num(r[j]) for j in comps]
        if tot is None or all(v is None for v in vals):
            continue
        checked += 1
        s = sum(v for v in vals if v is not None)
        if not close(s, tot):
            bad.append((i, s, tot, r[0]))
    if bad:
        i, s, tot, lab = bad[0]
        return FAIL(f"{len(bad)} row(s) where components != total, e.g. '{lab[:40]}': {s:g} vs {tot:g}", [b[0] for b in bad])
    return PASS(f"{checked} rows checked") if checked else NA("no row with total and components")


R_NI = rx(r"^profit\s*(\(loss\))?\s+(of|for|attributable)|net\s+(income|earnings|loss|\(loss\)|profit)|net\s+(income|earnings)\s*\(loss\)|^profit\s+for\s+the|^(total\s+)?comprehensive\s+income(\s*\(loss\))?$")


def se02(rows):
    return PASS() if any(R_NI.search(r[0]) for r in rows[1:]) else FAIL("no net income row")


R_OCI = rx(r"other\s+comprehensive|\boci\b|comprehensive\s+(income|loss)|currency\s+translation|cash\s+flow\s+hedg|"
           r"benefit\s+plans?|pension|unrealized\s+(gain|loss)|translation\s+adjust")


def se03(rows):
    header = [c.lower() for c in rows[0]]
    aoci = [i for i, c in enumerate(header) if re.search(r"accum(ulated|\.)?\s+other\s+comp|accumulated\s+comprehensive|\baoci\b|other\s+components\s+of\s+equity", c)]
    if not aoci:
        return NA("no AOCI column")
    j = aoci[0]
    has = any(R_OCI.search(r[0]) and len(r) > j and num(r[j]) not in (None, 0) for r in rows[1:])
    if has:
        return PASS()
    bal = [num(r[j]) or 0 for r in rows[1:] if R_BALROW.search(r[0]) and len(r) > j]  # '—' balance = 0
    if len(bal) >= 2 and close(bal[0], bal[-1]):
        return NA("AOCI unchanged during the period")
    return FAIL("AOCI changes but no other comprehensive income row")


# ================================================================ INCOME STATEMENT
R_NONOP = rx(r"(gains?|losses?)\s*(\(losses?\)|\(gains?\))?\s*(,\s*net\s*)?on\s+(equity\s+)?(investments?|securities)|"
             r"investment\s+(income|gains?)|interest\s+(and\s+other\s+)?income|^other\s+income|other\s+\(?income\)?\s*\(?expense\)?|"
             r"non-?operating|equity\s+in\s+(earnings|income|losses)|discontinued\s+operations|"
             r"(gains?|losses?)[^|]*?\bon\s+[^|]*?(investments?|securities)|^interest\s+and\s+other\b|other\s+\(?expense\)?\s*\(?income\)?|"
             r"^net\s+other\s+(income|expense)|foreign\s+(currency\s+)?exchange\s+(\(?gains?|\(?loss)|^net\s+foreign\s+exchange|"
             r"other\s+\(income\)\s*/?\s*(and\s+)?(deductions|expense)")


def si01(rows):
    R = si_rows(rows)
    if not R:
        return NA("empty table")
    bad = [r for r in R if r["grp"].lower() == "operating expenses" and R_NONOP.search(r["item"])]
    return FAIL("non-operating item inside operating expenses: " + "; ".join(r["item"][:45] for r in bad[:3]),
                [r["i"] for r in bad]) if bad else PASS()


def si02(rows):
    R = si_rows(rows)
    if not R:
        return NA("empty table")
    bad = [r for r in R if re.search(r"depreciation", r["item"], re.I) and re.search(r"non-?operating", r["grp"], re.I)]
    return FAIL("depreciation presented as non-operating", [r["i"] for r in bad]) if bad else PASS()


def si03(rows):
    R = si_rows(rows)
    if not R:
        return NA("empty table")
    if any(re.search(r"dilut", r["item"], re.I) for r in R):
        return PASS()
    if any(re.search(r"basic\s+and\s+diluted", r["item"], re.I) for r in R):
        return PASS()
    if any(re.search(r"basic", r["item"], re.I) for r in R):
        return FAIL("basic EPS shown but no diluted EPS")
    if any(re.search(r"per\s+(average\s+)?(equivalent\s+)?(class\s+\w\s+)?(common\s+)?share|eps", r["item"], re.I) for r in R):
        return NA("single EPS without basic/diluted split (simple capital structure, ASC 260-10-45-2)")
    if not any(re.search(r"\bshares?\b|per\s+share|\beps\b", r["item"], re.I) for r in R):
        return NA("no EPS or share data at all (entity without publicly traded common stock, ASC 260-10-15-2)")
    return FAIL("no earnings per share presented")


def si04(rows):
    bad = [r for r in si_rows(rows) if re.search(r"miscellaneous", r["item"], re.I) and re.search(r"income|gain", r["item"], re.I)]
    return FAIL("material income aggregated as miscellaneous", [r["i"] for r in bad]) if bad else PASS()


R_NETTAX = rx(r"net\s+of\s+(income\s+)?tax(es)?|after[-\s]tax")
R_NETTAX_OK = rx(r"discontinued|non-?controlling|equity[-\s]+(method|in)|unconsolidated|continuing\s+operations|comprehensive|translation|"
                 r"unrealized|hedg|pension|benefit\s+plan|available-for-sale|associates|joint\s+venture|investees")


def si05(rows):
    R = si_rows(rows)
    if not R:
        return NA("empty table")
    bad = [r for r in R if R_NETTAX.search(r["item"]) and not R_NETTAX_OK.search(r["item"])
           and r["grp"].lower() != "other comprehensive income"]
    return FAIL("item presented net of tax: " + "; ".join(r["item"][:50] for r in bad[:3]),
                [r["i"] for r in bad]) if bad else PASS()


def si06(rows):
    bad = [r for r in si_rows(rows) if re.search(r"amortization\s+of\s+goodwill|goodwill\s+amortization", r["item"], re.I)]
    return FAIL("goodwill amortization reported", [r["i"] for r in bad]) if bad else PASS()


VALIDATORS = {
    "BS-01": bs01, "BS-02": bs02, "BS-03": bs03, "BS-04": bs04, "BS-05": bs05,
    "CF-01": cf01, "CF-02": cf02, "CF-03": cf03, "CF-04": cf04, "CF-05": cf05,
    "SE-01": se01, "SE-02": se02, "SE-03": se03,
    "SI-01": si01, "SI-02": si02, "SI-03": si03, "SI-04": si04, "SI-05": si05, "SI-06": si06,
}


# ------------------------------------------------------------------ Markdown output
HDR_LEVEL = {"BS": "##", "CF": "###", "SE": "##", "SI": "###"}


def render(stmt, header, rows):
    out = [f"{HDR_LEVEL[stmt]} {header}", "", "| " + " | ".join(rows[0]) + " |",
           "|" + "|".join("---" for _ in rows[0]) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out) + "\n"
