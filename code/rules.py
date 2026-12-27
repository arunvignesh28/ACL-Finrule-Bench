"""
rules.py -- the FinRule-Bench rule registry (19 rules).

Validators, prompts and the rule table of the paper are generated from RULES.

localization (the gold evidence rows of a violation):
  edited_row  -> the row(s) changed by the injection
  identity    -> all rows of the violated arithmetic identity
  multi_row   -> all rows changed
  omission    -> no row exists; scored at the rule level only
"""

RULES = {
    # ---------------- Balance sheet ----------------
    "BS-01": dict(stmt="BS", category="Arithmetic", localization="identity",
                  text="Total Assets must equal Total Liabilities plus total ownership interests (parent equity, "
                       "non-controlling interests and any mezzanine / temporary equity); equivalently Total Assets "
                       "equals Total Liabilities and Equity.",
                  citation="FASB Concepts Statement No. 6",
                  applies="Always (requires Total Assets and a liabilities-and-equity total)."),
    "BS-02": dict(stmt="BS", category="Structural", localization="multi_row",
                  text="In a classified balance sheet, assets and liabilities must be classified into current and "
                       "non-current categories.",
                  citation="ASC 210-10-45-5; ASC 210-10-05-4",
                  applies="Classified balance sheets only (not banks / insurers presenting unclassified statements)."),
    "BS-03": dict(stmt="BS", category="Structural", localization="edited_row",
                  text="Cash balances must be described with precise terms such as 'cash' or 'cash and cash "
                       "equivalents', not ambiguous terms.",
                  citation="ASC 305-10 (cash and cash equivalents); ASC 230-10-45-4",
                  applies="Always."),
    "BS-04": dict(stmt="BS", category="Structural", localization="edited_row",
                  text="Retained earnings (or accumulated deficit) must be presented as a separately captioned "
                       "component of stockholders' equity.",
                  citation="Regulation S-X 210.5-02.30; ASC 505-10-45-3",
                  applies="Always."),
    "BS-05": dict(stmt="BS", category="Conditional", localization="edited_row",
                  text="Treasury stock, if present, must be reported within stockholders' equity as a deduction, "
                       "not as an asset.",
                  citation="ASC 505-30-45-1",
                  applies="Tables that report treasury stock."),
    # ---------------- Cash flow ----------------
    "CF-01": dict(stmt="CF", category="Arithmetic", localization="identity",
                  text="Net cash from operating, investing and financing activities, plus the effect of exchange-rate "
                       "changes, must equal the net change in cash, cash equivalents and restricted cash.",
                  citation="ASC 230-10-45-24",
                  applies="Always (requires the net-change line)."),
    "CF-02": dict(stmt="CF", category="Conditional", localization="edited_row",
                  text="The statement must not report an amount of cash flow per share.",
                  citation="ASC 230-10-45-3", applies="Always."),
    "CF-03": dict(stmt="CF", category="Structural", localization="edited_row",
                  text="Changes in cash, cash equivalents and restricted cash must be described with precise terms, "
                       "not ambiguous terms such as 'funds'.",
                  citation="ASC 230-10-45-4", applies="Always."),
    "CF-04": dict(stmt="CF", category="Structural", localization="edited_row",
                  text="Cash receipts and payments must be classified in the correct activity: purchases of property, "
                       "plant and equipment are investing activities; dividends paid and repayments of borrowings "
                       "are financing activities.",
                  citation="ASC 230-10-45-10, 45-13, 45-15",
                  applies="Tables reporting capital expenditures, dividends paid or debt repayments."),
    "CF-05": dict(stmt="CF", category="Conditional", localization="edited_row",
                  text="Under the indirect method, non-cash charges such as depreciation and amortization must be "
                       "added back to net income in operating activities.",
                  citation="ASC 230-10-45-28",
                  applies="Indirect-method tables reporting depreciation / amortization."),
    # ---------------- Statement of equity ----------------
    "SE-01": dict(stmt="SE", category="Multi-record", localization="identity",
                  text="For every row, the total equity column must equal the sum of its component columns "
                       "(common stock and paid-in capital, retained earnings, AOCI, treasury stock, "
                       "non-controlling interests).",
                  citation="ASC 505-10-50-2; Regulation S-X 210.3-04",
                  applies="Rows that report a total."),
    "SE-02": dict(stmt="SE", category="Multi-record", localization="omission",
                  text="Net income (loss) for the period must be shown as a change to retained earnings.",
                  citation="ASC 215-10-50-1; ASC 505-10-50-2", applies="Always."),
    "SE-03": dict(stmt="SE", category="Multi-record", localization="omission",
                  text="Other comprehensive income (loss) for the period must be shown as a change to accumulated "
                       "other comprehensive income.",
                  citation="ASC 220-10-45-14",
                  applies="Tables with an AOCI component whose balance changes during the period."),
    # ---------------- Income statement ----------------
    "SI-01": dict(stmt="SI", category="Structural", localization="edited_row",
                  text="Results of operating activities must be reported separately from non-operating items; "
                       "non-operating gains and losses must not be included in operating expenses.",
                  citation="Regulation S-X 210.5-03", applies="Always."),
    "SI-02": dict(stmt="SI", category="Conditional", localization="edited_row",
                  text="Depreciation expense must be included in operating expenses, not presented as a "
                       "non-operating item.",
                  citation="ASC 360-10-35-4",
                  applies="Tables presenting a separate depreciation line."),
    "SI-03": dict(stmt="SI", category="Conditional", localization="omission",
                  text="Basic and diluted earnings per share must be presented on the face of the income statement.",
                  citation="ASC 260-10-45-2",
                  applies="Entities with publicly traded common stock. An entity with a simple capital structure may "
                          "present a single EPS figure without a basic / diluted split."),
    "SI-04": dict(stmt="SI", category="Conditional", localization="edited_row",
                  text="Material other income must be stated as a distinct, descriptively labeled line item rather "
                       "than as miscellaneous other income.",
                  citation="ASC 220-10-S99-2", applies="Always."),
    "SI-05": dict(stmt="SI", category="Conditional", localization="edited_row",
                  text="A material unusual or infrequent item must be reported as a separate component of income "
                       "from continuing operations and must not be presented net of income taxes.",
                  citation="ASC 220-20-45-1",
                  applies="Always (discontinued operations and equity-method results are legitimately net of tax)."),
    "SI-06": dict(stmt="SI", category="Conditional", localization="edited_row",
                  text="Goodwill must not be amortized; no goodwill amortization expense may be reported.",
                  citation="ASC 350-20-35-1", applies="Always (public entities)."),
}

RULES_BY_STMT = {s: [r for r, v in RULES.items() if v["stmt"] == s] for s in ("BS", "CF", "SE", "SI")}
