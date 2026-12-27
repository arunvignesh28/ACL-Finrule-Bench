# FinRule-Bench

FinRule-Bench is a benchmark for checking financial statement tables against explicit accounting rules. It contains
1,073 statements (balance sheets, cash-flow statements, income statements and statements of equity) from the annual
reports of 101 U.S.-listed companies, 19 rules with deterministic validators, and controlled, validator-checked
violations. Three tasks share the same tables:

| Task | Input | Output |
|---|---|---|
| Easy: rule verification | a table and one rule | `COMPLIANT` or `VIOLATED` |
| Medium: rule identification | a table and its statement's rules | the violated rule, or `NONE` |
| Hard: joint rule diagnosis | a table with up to three violations and its statement's rules | every violated rule and its evidence rows |

This repository contains the data, the code that builds and scores the benchmark, the model replies analysed in the
paper and the scripts that regenerate every table and figure of the paper from them.

## Contents

```
data/
  single_rule_violation/<S>_data/<S>-00.md          base tables (S = BS, CF, SE, SI), one Markdown table per period
  single_rule_violation/<S>_data/<S>-00.truth.json  status of every rule on every base table
  FROZEN_00.tsv                 checksum of every base table
  table_company.tsv             company of every base table
  easy/ medium/ hard/           evaluation sets: <S>/<S>-<TASK>.md (tables) and <S>-<TASK>.truth.json (gold answers)
  nearmiss/                     near-miss set: compliant Hard tables with one compliant decoy edit
  prompts/<task>/<S>.templates.json   prompt templates of every protocol; prompts/exemplars.json: in-context examples
  splits/heldout_issuers.tsv    the four companies that supply the in-context examples
  eval_exclusions.tsv           the 19 items excluded from scoring, with the reason
  si01_both_readings.tsv        income-statement lines on which SI-01 is scored under both readings
  injection_summary.tsv         injection log: per rule, base tables, injected tables and the reasons for skipped tables
code/                           Python scripts (see below)
results/
  answers/<model>/run<k>.jsonl.gz     every model reply analysed in the paper (one JSON record per call)
  scores_run<k>*.csv                  scores per model, task, protocol and statement
  analysis/*.csv                      intervals, tests, slices and additional analyses
  extra_run1.txt, nearmiss_run1.txt   printed summaries of analysis_extra.py and nearmiss.py
  tables/*.tex                        the tables of the paper; preamble.tex lists the LaTeX packages and macros they use
  figures/*.pdf                       the figures of the paper
```

The statement abbreviations are BS (balance sheet), CF (cash-flow statement), SE (statement of stockholders' equity)
and SI (income statement). The 19 rules, with their applicability conditions and sources, are in `code/rules.py` and
`results/tables/rules.tex`; the validators are in `code/validators.py`. Every table row carries an identifier
(R1, R2, ...) in the prompts, and evidence rows refer to these identifiers.

## Setup

Python 3.11 or later.

```
pip install -r requirements.txt
```

Scoring and statistics need `numpy`, the figures `matplotlib`, the prompt builder `tiktoken`; the API clients are needed
only to call models.

## Reproducing the results of the paper

All scores, tests, tables and figures are computed from the released replies in `results/answers`; no model is called.
From the repository root:

```
python code/score.py --by-statement --csv results/scores_run1.csv
python code/score.py --by-statement --lenient --csv results/scores_run1_lenient.csv
python code/score.py --by-statement --no-exclusions --csv results/scores_run1_noexcl.csv
python code/score.py --by-statement --strict-gold --csv results/scores_run1_strictgold.csv
python code/score.py --run 2 --by-statement --csv results/scores_run2.csv
python code/score.py --run 3 --by-statement --csv results/scores_run3.csv
python code/stats.py                  # bootstrap intervals, McNemar tests, baselines, repeat-run spread
python code/stats.py --strict-gold
python code/slices.py                 # results by number of violations and by rule
python code/analysis_extra.py         # SI-01 / SI-04 audit, keyword baseline, contamination checks, cross-task agreement
python code/effort.py                 # reasoning-effort study
python code/cluster_tests.py          # company-clustered permutation tests (100,000 permutations)
python code/nearmiss.py               # near-miss set
python code/bs02_sensitivity.py       # BS-02 evidence convention
python code/make_tables.py            # results/tables/*.tex
python code/make_figures.py           # results/figures/*.pdf
```

Bootstrap and permutation seeds are fixed, so every output is the same on each run. The whole sequence takes about ten
minutes on a laptop, most of it for the permutation tests.

## Scoring

A reply must contain exactly one schema-valid JSON object; anything else counts as wrong (`--lenient` scores the last
valid object instead). Easy is scored by balanced accuracy, Medium by macro-F1 over the rules and `NONE`, and Hard by
joint exact match (the exact set of violated rules and every evidence row), with rule F1 and row micro-F1 as partial
measures. Two conventions apply (`code/score.py`, `task_answer`):

* BS-04: an empty evidence list is accepted, because the prompt asks for an empty list when a required line is missing.
* SI-01: on the income statements listed in `data/si01_both_readings.tsv`, which show broadly non-operating lines
  inside operating expenses, naming SI-01 is accepted (in Hard only when a cited row is such a line). `--strict-gold`
  turns this off.

The items in `data/eval_exclusions.tsv` are not scored (`--no-exclusions` scores them).

## Running models

Each item is one API call. The model configurations are in `code/models.json`; each runner serves one provider:

```
python code/run_openai.py    --dry-run --models gpt-6.2-sol     # job counts and a token / cost estimate, no calls
python code/run_openai.py    --models gpt-6.2-sol --run 4
python code/run_google.py    --models gemini-4-hydrogen --run 4
python code/run_anthropic.py --models claude-haiku-5-5 --run 4
python code/run_open.py      --models deepseek-v4.1-flash,llama-3.3-70b --run 4
```

API keys are read from the environment (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`).
Replies are appended to `results/raw/<model>/run<k>/<task>/<S>/<protocol>.jsonl`. A call already recorded with a
final status, in `results/raw` or in the released answers, is not repeated, so an interrupted run resumes where it
stopped; use a new run number (as above) to collect a fresh set of replies. `code/score.py --run <k>` scores the
records of that run. `--tasks`, `--stmts`, `--protocols`, `--limit` and `--concurrency` select a subset of the calls.

## Building the benchmark

The evaluation sets are built from the base tables in this order (about 40 minutes in total):

```
python code/freeze_00.py --check   # the base tables match data/FROZEN_00.tsv
python code/truth_00.py            # status of every rule on every base table
python code/inject.py              # single-rule violations: data/single_rule_violation/<S>_data/<S>-0k.{md,manifest.json}
python code/compose_multi.py       # tables with two or three violations: data/multi_rule_violation
python code/split_heldout.py       # companies reserved for in-context examples
python code/build_hard.py          # Hard set
python code/build_eval.py          # Easy and Medium sets
python code/prompts.py             # prompt templates and exemplars
python code/build_nearmiss.py      # near-miss set
```

An injected table must fail its target validator, keep the status of every other validator and the footing of the
base table, and keep the number format of the statement; every edit is recorded in a manifest.
`python code/verify_injections.py` re-checks the single-violation tables against their manifests, and
`--multi`, `--hard`, `--easy` and `--medium` re-check the other files.

Run on the released base tables, these scripts reproduce the released injection log, single- and multi-violation
tables, held-out split, Hard set, prompts, exemplars and near-miss set byte for byte. The Easy and Medium balance-sheet
files differ in a few items (2 of 500 Easy and 12 of 312 Medium questions): twelve base balance sheets were corrected
after the evaluation sets had been drawn, and the affected items were updated in place and re-run rather than
redrawn. The released files are the ones the models answered.

## Record format

Each line of `results/answers/<model>/run<k>.jsonl.gz` is one call: `task`, `statement`, `protocol` and `item` identify
the question; `system_sha` and `user_sha` are hashes of the exact prompt; `text` is the reply; `status` is `ok`,
`truncated`, `refusal` or `context_exceeded`; `usage` and `cost_usd` give the provider-reported tokens and cost;
`model_version`, `provider` and `time` record the served model, the host and the time of the call. Model names with
`@low`, `@high`, `@xhigh` or `@max` are the reasoning-effort study.
