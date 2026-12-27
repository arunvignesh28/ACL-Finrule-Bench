#!/usr/bin/env python3
"""
companies.py -- company and issuer of every base table (data/table_company.tsv), and the de-duplication unit.

The issuer groups filers that are the same reporting entity (Dell Technologies and Dell filed overlapping annual
reports). Held-out splits and de-duplication use the issuer, never the table title.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "data" / "table_company.tsv"
ISSUER = {"Dell Technologies": "Dell"}


@lru_cache(None)
def table_company():
    """(statement, table title) -> company"""
    with open(MAP, encoding="utf-8") as f:
        return {(r["statement"], r["table"]): r["company"] for r in csv.DictReader(f, delimiter="\t")}


def issuer(company):
    return ISSUER.get(company, company)


def period(title):
    """Reporting period of a table, independent of currency / presentation (RMB vs US$ convenience translation)."""
    p = title.split("—", 1)[-1]
    p = re.sub(r"\b(RMB|USD|US\$)|Note\s*\S+", " ", p)
    p = re.sub(r"(?i)\b(balances?|as\s+of|at|year\s+ended|fiscal\s+year\s+ended|for\s+the)\b", " ", p)
    return re.sub(r"[^0-9a-z]+", " ", p.lower()).strip()


def unit(stmt, title):
    """De-duplication unit: (statement, issuer, period)."""
    return stmt, issuer(table_company()[(stmt, title)]), period(title)
