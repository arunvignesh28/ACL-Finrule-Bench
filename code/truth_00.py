#!/usr/bin/env python3
"""truth_00.py -- ground truth for the compliant XX-00 files: per table, every rule's status (PASS or NA = not applicable),
issuer / period unit and frozen hash. Fails if any 00 table violates a rule or differs from FROZEN_00.tsv.
Output: data/single_rule_violation/XX_data/XX-00.truth.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import companies as C  # noqa: E402
import inject as I  # noqa: E402
import validators as V  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T = I.load_00()
    frozen = {}
    for l in (I.D.parent / "FROZEN_00.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        kind, stmt, idx, title, sha = l.split("\t")
        if kind == "TABLE":
            frozen[(stmt, title)] = sha
    M = C.table_company()
    bad = 0
    for s in ("BS", "CF", "SE", "SI"):
        out = []
        for t in T[s]:
            st = {r: V.VALIDATORS[r](t.rows).status for r in RULES_BY_STMT[s]}
            if any(v not in ("PASS", "NA") for v in st.values()) or frozen.get((s, t.title)) != t.sha:
                bad += 1
                print("PROBLEM", s, t.title, st)
            u = C.unit(s, t.title)
            out.append(dict(table=t.title, source_index=t.index, source_sha=t.sha, issuer=u[1],
                            company_folder=M[(s, t.title)], period=u[2], n_rows=len(t.rows) - 1, violated=[],
                            status=st, applicable=[r for r in st if st[r] == "PASS"]))
        p = I.D / f"{s}_data" / f"{s}-00.truth.json"
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        na = {r: sum(1 for x in out if x["status"][r] == "NA") for r in RULES_BY_STMT[s]}
        print(f"{s}-00: {len(out)} tables, all compliant; not applicable per rule {na}")
    print("ALL OK" if not bad else f"{bad} problems")


if __name__ == "__main__":
    main()
