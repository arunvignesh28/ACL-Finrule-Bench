#!/usr/bin/env python3
"""
run_core.py -- shared core of the four runners (run_anthropic.py, run_openai.py, run_google.py,
run_open.py). Each runner only adds its provider's API call; everything else lives here, so all models see the same
prompts, the same job list, the same output format and the same parser.

  * jobs      model x run x task x statement x protocol x item, ordered so that calls sharing a cacheable prompt prefix
              (everything above the test table) run back to back
  * prompts   code/prompts.py (identical for every model); split into prefix (cacheable) + rest
  * output    results/raw/<model>/run<k>/<task>/<S>/<protocol>.jsonl, one record per call: ids, prompt sha256,
              reply text, reasoning summary when the provider returns one, stop reason, token usage, latency, the
              provider's reported model version, and the strict + lenient parse.  Append-only; the scorer keeps the
              last record per key.
  * resume    rerunning skips every key already recorded with a final status; only status "error" is retried
  * parallel  one thread pool per model (models.json 'concurrency'); all models of a runner run at the same time;
              the four runners are separate processes

Final statuses: ok, truncated (output limit hit), refusal, context_exceeded.  Retried on rerun: error, model_mismatch.
Safety: budget per model (max_usd), optional --max-usd per process, and a model stops when the provider answers with
a model that does not match its 'expect' pattern.
Usage of a runner:
  python code/run_<runner>.py --dry-run                 # job counts + token/cost estimate, no API calls
  python code/run_<runner>.py --check-models            # are the configured model ids served?
  python code/run_<runner>.py --limit 2 --concurrency 1 # first 2 items per task/statement/protocol
  python code/run_<runner>.py [--models a,b] [--tasks hard] [--stmts BS,CF] [--protocols zero_shot] [--run 2]
  python code/run_core.py --export-prompts              # writes every prompt once (results/prompts/*.jsonl.gz)
"""
import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts as P  # noqa: E402
from rules import RULES_BY_STMT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).resolve().parent / "models.json"
OUT = ROOT / "results"
FINAL = {"ok", "truncated", "refusal", "context_exceeded"}
MAX_ATTEMPTS = 6


# ------------------------------------------------------------------ config
def load_models(runner=None, names=None, include_disabled=False):
    ms = json.loads(CONFIG.read_text(encoding="utf-8"))["models"]
    out = [m for m in ms if (runner is None or m["runner"] == runner)
           and (include_disabled or m.get("enabled", True) or (names and m["name"] in names))]
    if names:
        unknown = set(names) - {m["name"] for m in out}
        if unknown:
            sys.exit(f"unknown model(s) for this runner: {sorted(unknown)}")
        out = [m for m in out if m["name"] in names]
    return out


def model_protocols(m):
    p = m.get("protocols", "main")
    return list(P.MAIN) if p == "main" else list(P.PROTOCOLS) if p == "all" else list(p)


# ------------------------------------------------------------------ jobs and prompts
def item_id(task, item):
    return item["qid"] if task == "easy" else item["id"]


def split_prompt(task, s, protocol, item):
    """(system, prefix, rest): prefix = the fixed text above the test table (identical for every item of the
    template, so providers can cache it); prefix + rest = the full user prompt of prompts.prompt()."""
    t = P._templates(task, s)[protocol][item["rule"] if task == "easy" else "all"]
    head, tail = t["user"].split("{{TABLE}}")
    full = P.prompt(task, s, protocol, item)
    assert full["user"].startswith(head) and full["user"].endswith(tail)
    return full["system"], head, full["user"][len(head):]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def jobs(models, tasks, stmts, protocols, run, limit):
    """Yields (model, task, s, protocol, item). Order: per template (task, s, protocol, Easy rule) so cached prefixes
    stay warm; items in file order."""
    for m in models:
        mp = [p for p in model_protocols(m) if not protocols or p in protocols]
        for task in tasks:
            for s in stmts:
                its = P.items(task, s)[: (limit or None)]
                for protocol in mp:
                    groups = defaultdict(list)
                    for it in its:
                        groups[it["rule"] if task == "easy" else "all"].append(it)
                    for k in (RULES_BY_STMT[s] if task == "easy" else ["all"]):
                        for it in groups.get(k, []):
                            yield m, task, s, protocol, it


def out_path(m, run, task, s, protocol):
    return OUT / "raw" / m["name"] / f"run{run}" / task / s / f"{protocol}.jsonl"


@lru_cache(None)
def released(model, run):
    """(task, statement, protocol, item) of every released record with a final status (results/answers)"""
    p = OUT / "answers" / model / f"run{run}.jsonl.gz"
    done = set()
    if p.exists():
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("status") in FINAL:
                    done.add((r["task"], r["statement"], r["protocol"], r["item"]))
    return frozenset(done)


def recorded(path):
    """keys with a final status in an existing output file or in the released answers of the same run"""
    model, run, task, s, protocol = path.parts[-5], int(path.parts[-4][3:]), path.parts[-3], path.parts[-2], path.stem
    done = {k for (t, st, pr, k) in released(model, run) if (t, st, pr) == (task, s, protocol)}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") in FINAL:
                done.add(r["item"])
    return done


# ------------------------------------------------------------------ strict parser
THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S | re.I)
ROW = re.compile(r"^R([1-9]\d*)$", re.I)


def _strip(text):
    t = THINK.sub("", text or "")
    if "</think>" in t.lower():                       # reasoning without an opening tag (chat-template prefill)
        t = t[t.lower().rindex("</think>") + len("</think>"):]
    t = t.strip()
    m = FENCE.match(t)
    return m.group(1).strip() if m else t


def _validate(task, s, obj):
    """normalised answer or raises ValueError. Only case and surrounding whitespace are normalised."""
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    rules = set(RULES_BY_STMT[s])
    norm = lambda v: v.strip().upper() if isinstance(v, str) else v  # noqa: E731
    if task == "easy":
        if set(obj) != {"label"} or norm(obj["label"]) not in ("COMPLIANT", "VIOLATED"):
            raise ValueError("expected {\"label\": COMPLIANT|VIOLATED}")
        return {"label": norm(obj["label"])}
    if task == "medium":
        v = norm(obj.get("violated_rule"))
        if set(obj) != {"violated_rule"} or not (v == "NONE" or v in rules):
            raise ValueError("expected {\"violated_rule\": <rule id of this statement>|NONE}")
        return {"violated_rule": v}
    if set(obj) != {"violation", "violated_rules"} or norm(obj["violation"]) not in ("YES", "NO") \
            or not isinstance(obj["violated_rules"], dict):
        raise ValueError("expected {\"violation\": YES|NO, \"violated_rules\": {...}}")
    vr = {}
    for k, rows in obj["violated_rules"].items():
        r = norm(k)
        if r not in rules:
            raise ValueError(f"unknown rule id {k!r}")
        if not isinstance(rows, list) or not all(isinstance(x, str) and ROW.match(x.strip()) for x in rows):
            raise ValueError(f"rows of {k} must be a list of \"R<n>\" strings")
        vr[r] = sorted({int(ROW.match(x.strip()).group(1)) for x in rows})
    return {"violation": norm(obj["violation"]), "violated_rules": vr}


def parse(task, s, text):
    """strict: the reply (after removing reasoning tags and one enclosing ```json fence) must be exactly one JSON object
    of the task's schema. lenient (sensitivity analysis only): the last schema-valid JSON object anywhere in the reply.
    Hard rows are returned as data-row numbers (R12 -> 12), the same indexing as evidence_rows."""
    res = dict(strict=None, strict_error=None, lenient=None)
    body = _strip(text)
    try:
        res["strict"] = _validate(task, s, json.loads(body))
    except (ValueError, json.JSONDecodeError) as e:
        res["strict_error"] = str(e)[:200]
    dec = json.JSONDecoder()
    t = THINK.sub("", text or "")
    for i in [m.start() for m in re.finditer(r"\{", t)][::-1]:
        try:
            obj, _ = dec.raw_decode(t[i:])
            res["lenient"] = _validate(task, s, obj)
            break
        except (ValueError, json.JSONDecodeError):
            continue
    return res


# ------------------------------------------------------------------ calling
class Reply(dict):
    """what a runner's call() returns: text, reasoning, stop (end|length|refusal|other), raw_stop,
    usage {input, cached_input, output, reasoning}, model_version"""


class ContextExceeded(Exception):
    pass


class Budget:
    """spend of one model = cost of its recorded usage (all runs); blocks new calls once a limit is reached"""
    total, total_cap, lock = 0.0, None, threading.Lock()

    def __init__(self, m):
        self.cap, self.spent, self.stopped = m.get("max_usd"), 0.0, None
        for p in (OUT / "raw" / m["name"]).glob("run*/*/*/*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    self.spent += json.loads(line).get("cost_usd") or 0.0
                except json.JSONDecodeError:
                    continue

    def add(self, usd):
        with Budget.lock:
            self.spent += usd
            Budget.total += usd

    def blocked(self):
        if self.stopped:
            return self.stopped
        if self.cap is not None and self.spent >= self.cap:
            return f"model budget ${self.cap} reached (${self.spent:.2f} spent)"
        if Budget.total_cap is not None and Budget.total >= Budget.total_cap:
            return f"--max-usd ${Budget.total_cap} reached"
        return None


def cost_usd(m, u):
    """provider-reported cost when available, else usage x price. Uncached input is billed at the cache-write price when
    one exists and the provider does not report cache writes (over- rather than under-estimates)."""
    u, pr = u or {}, m.get("price")
    if u.get("cost") is not None:
        return float(u["cost"])
    if not pr:
        return 0.0
    cached, total = u.get("cached_input") or 0, u.get("input") or 0
    w = u.get("cache_write")
    if w is None:
        w = total - cached if "cache_write" in pr else 0
    return ((total - cached - w) * pr["input"] + cached * pr["cached_input"] + w * pr.get("cache_write", pr["input"])
            + (u.get("output") or 0) * pr["output"]) / 1e6


def call_with_retry(backend, m, system, prefix, rest):
    delay = 5.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return backend.call(m, system, prefix, rest), attempt
        except ContextExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            if attempt == MAX_ATTEMPTS or not backend.retryable(e):
                raise
            time.sleep(delay + random.uniform(0, delay / 2))
            delay = min(delay * 2, 120)


def run_one(backend, m, run, task, s, protocol, it, lock, budget):
    why = budget.blocked()
    if why:
        return dict(status="blocked", error=why, task=task, statement=s, protocol=protocol, item=item_id(task, it))
    m = dict(m, seed=run)
    system, prefix, rest = split_prompt(task, s, protocol, it)
    rec = dict(item=item_id(task, it), model=m["name"], api_model=m["model"], run=run, task=task, statement=s,
               protocol=protocol, system_sha=sha(system), user_sha=sha(prefix + rest),
               time=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    t0 = time.time()
    try:
        r, attempts = call_with_retry(backend, m, system, prefix, rest)
        rec.update(status={"end": "ok", "length": "truncated", "refusal": "refusal"}.get(r["stop"], "error"),
                   attempts=attempts, **{k: r.get(k) for k in ("text", "reasoning", "stop", "raw_stop", "usage",
                                                               "model_version", "provider")})
        rec["cost_usd"] = round(cost_usd(m, r.get("usage")), 8)
        budget.add(rec["cost_usd"])
        if rec["status"] == "error":
            rec["error"] = f"unexpected stop reason {r.get('raw_stop')!r}"
        if m.get("expect") and not re.search(m["expect"], str(r.get("model_version") or "")):
            rec.update(status="model_mismatch", error=f"asked for {m['model']}, answered by {r.get('model_version')!r}")
            budget.stopped = rec["error"]
        rec["parse"] = parse(task, s, r.get("text"))
    except ContextExceeded as e:
        rec.update(status="context_exceeded", error=str(e)[:500], parse=parse(task, s, ""))
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:500]}")
    rec["latency_s"] = round(time.time() - t0, 2)
    path = out_path(m, run, task, s, protocol)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ------------------------------------------------------------------ dry run / estimates
_NT = {}
CACHE_MIN = {"anthropic": 512, "openai": 1024, "google": 4096}     # shortest prefix cached


def ntok(task, s, protocol, it):
    k = (task, s, protocol, item_id(task, it))
    if k not in _NT:
        system, prefix, rest = split_prompt(task, s, protocol, it)
        _NT[k] = (P.ntok(system) + P.ntok(prefix), P.ntok(rest))
    return _NT[k]


def dry_run(models, job_list, run):
    by = defaultdict(lambda: Counter())
    rec_cache = {}
    for m, task, s, protocol, it in job_list:
        pre, rest = ntok(task, s, protocol, it)
        c = by[m["name"]]
        f = m.get("est_token_factor", 1.0)            # provider tokenizer vs o200k (Haiku 5.5: ~1.3)
        c["calls"] += 1
        c["in"] += (pre + rest) * f
        c["prefix_ok"] += pre * f if pre >= CACHE_MIN.get(m["runner"], 1) else 0
        p = out_path(m, run, task, s, protocol)
        if p not in rec_cache:
            rec_cache[p] = recorded(p)
        done = rec_cache[p]
        c["done"] += item_id(task, it) in done
        c[f"proto:{protocol}"] += 1
        if m.get("max_context") and pre + rest + 64 > m["max_context"] * 0.75:   # o200k undercounts Llama/Qwen tokens
            c["near_ctx"] += 1
    print(f"{'model':22} {'calls':>7} {'done':>7} {'input Mtok':>10} {'est. USD':>9}  protocols  (run {run})")
    for m in models:
        c = by[m["name"]]
        pr = m.get("price") or {}
        est = "-"
        if pr:   # cacheable prefixes: 85% read, 15% written; everything else (incl. the test table) at the input price
            cached, written, plain = c["prefix_ok"] * 0.85, c["prefix_ok"] * 0.15, c["in"] - c["prefix_ok"]
            out_tok = c["calls"] * m.get("est_output_tokens", 1500)
            est = f"{(plain * pr['input'] + written * pr.get('cache_write', pr['input']) + cached * pr['cached_input'] + out_tok * pr['output']) / 1e6:9.2f}"
        protos = ", ".join(f"{k[6:]} {v}" for k, v in sorted(c.items()) if k.startswith("proto:"))
        print(f"{m['name']:22} {c['calls']:7d} {c['done']:7d} {c['in'] / 1e6:10.2f} {est:>9}  {protos}"
              + (f"  [{c['near_ctx']} prompts near the {m['max_context']}-token context]" if c["near_ctx"] else ""))
    print("Input: o200k_base tokens. Cost: 85% cache hits on cacheable prefixes, est_output_tokens per call "
          "(models.json). Reasoning length varies widely; measure it with --limit.")


# ------------------------------------------------------------------ main loop
def main(runner, backend_factory, check_models=None):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description=f"FinRule-Bench v2 runner: {runner}")
    ap.add_argument("--models", help="comma-separated model names from models.json (default: all enabled)")
    ap.add_argument("--tasks", default="easy,medium,hard")
    ap.add_argument("--stmts", default="BS,CF,SE,SI")
    ap.add_argument("--protocols", help="restrict to these protocols (default: each model's configured set)")
    ap.add_argument("--run", type=int, default=1, help="repetition index (repeat runs: 2, 3)")
    ap.add_argument("--limit", type=int, default=0, help="first N items per task/statement/protocol")
    ap.add_argument("--max-usd", type=float, help="stop this runner after spending this much in this process")
    ap.add_argument("--concurrency", type=int, help="override every model's concurrency (e.g. 1, so the second call "
                                                     "of a template can read the cached prefix)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-models", action="store_true")
    a = ap.parse_args()
    split = lambda x: [v.strip() for v in x.split(",") if v.strip()] if x else []  # noqa: E731
    models = load_models(runner, split(a.models) or None)
    if not models:
        sys.exit(f"no enabled models for runner {runner} in {CONFIG}")
    if a.check_models:
        return check_models(models)
    job_list = list(jobs(models, split(a.tasks), split(a.stmts), split(a.protocols), a.run, a.limit))
    if a.dry_run:
        return dry_run(models, job_list, a.run)

    unpriced = [m["name"] for m in models if not m.get("price") and not m.get("local")]
    if unpriced:
        sys.exit(f"no price set, refusing to run without a cost check: {unpriced}")
    Budget.total_cap = a.max_usd
    budgets = {m["name"]: Budget(m) for m in models}
    backends = {m["name"]: backend_factory(m) for m in models}
    locks = defaultdict(threading.Lock)
    todo = defaultdict(list)
    skipped = Counter()
    done_cache = {}
    for m, task, s, protocol, it in job_list:
        p = out_path(m, a.run, task, s, protocol)
        if p not in done_cache:
            done_cache[p] = recorded(p)
        if item_id(task, it) in done_cache[p]:
            skipped[m["name"]] += 1
        else:
            todo[m["name"]].append((task, s, protocol, it, p))
    for m in models:
        print(f"[{runner}] {m['name']} ({m['model']}): {len(todo[m['name']])} calls to make, "
              f"{skipped[m['name']]} already recorded")
    pools = {m["name"]: ThreadPoolExecutor(max_workers=a.concurrency or m.get("concurrency", 8)) for m in models}
    futs = {}
    for m in models:
        for task, s, protocol, it, p in todo[m["name"]]:
            f = pools[m["name"]].submit(run_one, backends[m["name"]], m, a.run, task, s, protocol, it, locks[p],
                                       budgets[m["name"]])
            futs[f] = m["name"]
    stats = defaultdict(Counter)
    total = Counter(futs.values())
    t0 = time.time()
    try:
        for f in as_completed(futs):
            name = futs[f]
            rec = f.result()
            c = stats[name]
            c["n"] += 1
            c[rec["status"]] += 1
            if rec["status"] == "ok" and rec["parse"]["strict"] is None:
                c["unparsed"] += 1
            u = rec.get("usage") or {}
            c["in"] += u.get("input") or 0
            c["cached"] += u.get("cached_input") or 0
            c["out"] += u.get("output") or 0
            c["bad"] += rec["status"] in ("error", "model_mismatch", "blocked")
            if rec["status"] in ("error", "model_mismatch", "blocked") and c[rec["status"]] <= 3:
                print(f"[{runner}] {name} {rec['status'].upper()} {rec['task']}/{rec['statement']}/{rec['protocol']}/{rec['item']}: "
                      f"{rec['error'][:300]}")
            if c["n"] % 100 == 0 or c["n"] == total[name]:
                print(f"[{runner}] {name}: {c['n']}/{total[name]}  ok {c['ok']}  unparsed {c['unparsed']}  "
                      f"trunc {c['truncated']}  refusal {c['refusal']}  ctx {c['context_exceeded']}  "
                      f"not done {c['bad']}  ${budgets[name].spent:.2f}  tokens in {c['in']:,} (cached {c['cached']:,}) out {c['out']:,}  "
                      f"{(time.time() - t0) / 60:.1f} min")
    except KeyboardInterrupt:
        print("interrupted; finished calls are saved, rerun the same command to resume")
        for p in pools.values():
            p.shutdown(wait=False, cancel_futures=True)
        raise
    for p in pools.values():
        p.shutdown()
    errs = sum(c["bad"] for c in stats.values())
    print(f"[{runner}] finished. {sum(c['n'] for c in stats.values())} jobs, {errs} not completed"
          + (" -- rerun the same command to retry them" if errs else ""))


# ------------------------------------------------------------------ prompt export (every prompt written once)
def export_prompts():
    n = 0
    for task in P.TASKS:
        for s in P.STMTS:
            for protocol in P.PROTOCOLS:
                path = OUT / "prompts" / task / s / f"{protocol}.jsonl.gz"
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wt", encoding="utf-8") as f:
                    for it in P.items(task, s):
                        system, prefix, rest = split_prompt(task, s, protocol, it)
                        f.write(json.dumps(dict(item=item_id(task, it), system=system, user=prefix + rest,
                                                system_sha=sha(system), user_sha=sha(prefix + rest)),
                                           ensure_ascii=False) + "\n")
                        n += 1
    print(f"{n} prompts written to {OUT / 'prompts'}")


def selftest():
    """parser cases + unique item ids + prefix split for every template"""
    S = "SE"
    cases = [("easy", '{"label": "VIOLATED"}', True), ("easy", '```json\n{"label":"compliant"}\n```', True),
             ("easy", 'The table is fine. {"label": "COMPLIANT"}', False), ("easy", '{"label": "MAYBE"}', False),
             ("medium", '{"violated_rule": "SE-02"}', True), ("medium", '{"violated_rule": "BS-01"}', False),
             ("medium", '<think>hmm {"violated_rule": "NONE"}</think>{"violated_rule": "NONE"}', True),
             ("hard", '{"violation": "YES", "violated_rules": {"SE-01": ["R3", "R4"], "SE-02": []}}', True),
             ("hard", '{"violation": "NO", "violated_rules": {}}', True),
             ("hard", '{"violation": "YES", "violated_rules": {"SE-01": [3, 4]}}', False),
             ("hard", '{"violation": "YES", "violated_rules": {"SE-01": ["R3"]}, "why": "x"}', False)]
    bad = [(t, x) for t, x, ok in cases if (parse(t, S, x)["strict"] is not None) != ok]
    assert parse("easy", S, 'The table is fine. {"label": "COMPLIANT"}')["lenient"] == {"label": "COMPLIANT"}
    assert parse("hard", S, cases[7][1])["strict"]["violated_rules"] == {"SE-01": [3, 4], "SE-02": []}
    for task in P.TASKS:
        for s in P.STMTS:
            its = P.items(task, s)
            ids = [item_id(task, it) for it in its]
            if len(ids) != len(set(ids)):
                bad.append((task, s, "duplicate item ids"))
            for protocol in P.PROTOCOLS:
                split_prompt(task, s, protocol, its[0])
    m = dict(price=dict(input=1.0, cached_input=0.1, output=10.0, cache_write=1.25))
    u = dict(input=1000, cached_input=400, output=100)
    assert abs(cost_usd(m, dict(u, cache_write=500)) - (100 + 40 + 625 + 1000) / 1e6) < 1e-12
    assert abs(cost_usd(m, u) - (40 + 750 + 1000) / 1e6) < 1e-12 and cost_usd(m, dict(cost=0.5)) == 0.5
    for x in load_models():
        assert x.get("local") or (x.get("price") and x.get("max_usd") and x.get("expect")), x["name"]
    print("run_core selftest:", "ALL OK" if not bad else bad)


if __name__ == "__main__":
    if "--export-prompts" in sys.argv:
        export_prompts()
    else:
        selftest()
