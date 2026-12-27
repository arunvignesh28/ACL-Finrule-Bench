#!/usr/bin/env python3
"""split_heldout.py -- company-level held-out pool for prompt exemplars (few-shot / causal-counterfactual).

No held-out issuer appears in any evaluation file (Easy, Medium, Hard). Selection is random but must cover every rule:
issuers are drawn in a seeded random order and kept only if they add coverage, until every rule has single-violation
tables from >= MIN_ISSUERS different held-out issuers; then any issuer whose removal keeps coverage is dropped.
Output: data/splits/heldout_issuers.tsv
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import companies as C  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "data" / "single_rule_violation"
OUT = ROOT / "data" / "splits" / "heldout_issuers.tsv"
MIN_ISSUERS = 2
SEED = "finrule-v2-heldout"


def main():
    M = C.table_company()
    cover = {}                                   # rule -> set of issuers with an injected table
    for stmt, rules in RULES_BY_STMT.items():
        for r in rules:
            for e in json.loads((SINGLE / f"{stmt}_data" / f"{r}.manifest.json").read_text(encoding="utf-8")):
                cover.setdefault(r, set()).add(C.issuer(M[(stmt, e["table"])]))
    issuers = sorted({C.issuer(c) for c in M.values()})
    order = issuers[:]
    random.Random(SEED).shuffle(order)

    def ok(H):
        return all(len(cover[r] & H) >= MIN_ISSUERS for r in cover)

    def gain(H, i):
        return sum(1 for r in cover if i in cover[r] and len(cover[r] & H) < MIN_ISSUERS)

    H = set()
    for i in order:
        if ok(H):
            break
        if gain(H, i):
            H.add(i)
    for i in [x for x in reversed(order) if x in H]:
        if ok(H - {i}):
            H.discard(i)
    assert ok(H)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    folders = {}
    for c in set(M.values()):
        folders.setdefault(C.issuer(c), []).append(c)
    lines = ["issuer\tfolders\tn_tables"]
    for i in sorted(H):
        n = sum(1 for c in M.values() if C.issuer(c) == i)
        lines.append(f"{i}\t{'; '.join(sorted(folders[i]))}\t{n}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(H)} held-out issuers of {len(issuers)}: {sorted(H)}")
    for r in sorted(cover):
        print(f"  {r}: {len(cover[r] & H)} held-out issuers ({len(cover[r])} total)")


if __name__ == "__main__":
    main()
