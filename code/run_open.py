#!/usr/bin/env python3
"""
run_open.py -- runner 4 of 4: open-weight models (models.json, runner "open") through an OpenAI-compatible
endpoint: DeepSeek V4.1 Flash and Llama 3.3 70B on a pinned OpenRouter host (key: OPENROUTER_API_KEY). A model with
"base_url_env" instead of "base_url" is served at the URL given in that environment variable (e.g. a local server).
Shared logic: run_core.py.  Requires: pip install -U openai

Models whose key or URL variable is not set are skipped with a message (recorded calls are never repeated).
Prompts longer than a model's context are recorded as context_exceeded, never truncated.
"""
import os
import sys
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_core as RC  # noqa: E402
from run_openai import chat_call, list_ids, retryable  # noqa: E402


def needs(m):
    """environment variable this model needs: an API key (hosted) or a server URL (local)"""
    return m["api_key_env"] if m.get("base_url") else m["base_url_env"]


def ready(m):
    return bool(os.environ.get(needs(m)))


def client_for(m):
    if not ready(m):
        return None
    url = m.get("base_url") or os.environ[m["base_url_env"]]
    return openai.OpenAI(base_url=url, api_key=os.environ.get(m.get("api_key_env", ""), "EMPTY"),
                         max_retries=0, timeout=1800)   # run_core retries


class Backend:
    def __init__(self, m):
        self.client = client_for(m)
        if self.client is None:
            raise SystemExit(f"{m['name']}: set {needs(m)} or leave it out with --models")

    def call(self, m, system, prefix, rest):
        return chat_call(self.client, m, system, prefix, rest, "max_tokens")

    retryable = staticmethod(retryable)


def key_status(c):
    """OpenRouter's model list is public, so listing models does not test the key; GET /key does (free)."""
    if "openrouter.ai" not in str(c.base_url):
        return ""
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request(str(c.base_url).rstrip("/") + "/key", headers={"Authorization": f"Bearer {c.api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r).get("data") or {}
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(f"{e.code}: key rejected (check OPENROUTER_API_KEY)") from None
        return f"  (key not checked: HTTP {e.code})"
    return (f"  key OK (limit {d.get('limit')}, used ${d.get('usage') or 0:.2f}"
            + (", FREE TIER: add credit" if d.get("is_free_tier") else "") + ")")


def check_models(models):
    for m in models:
        c = client_for(m)
        if c is None:
            print(f"SKIP {m['name']:22} {needs(m)} not set")
            continue
        try:
            ids = list_ids(c)
            ok = m["model"] in ids
            print(f"{'OK  ' if ok else 'FAIL'} {m['name']:22} {m['model']}  ({len(ids)} models served)"
                  + (key_status(c) if ok else ""))
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {m['name']:22} {m['model']}  {type(e).__name__}: {e}")


if __name__ == "__main__":
    # start only the models whose key / endpoint is configured, unless --models names them explicitly
    if "--models" not in sys.argv and not any(a in sys.argv for a in ("--dry-run", "--check-models")):
        have = [m["name"] for m in RC.load_models("open") if ready(m)]
        missing = [m["name"] for m in RC.load_models("open") if not ready(m)]
        if missing:
            print(f"[open] skipping (key or endpoint not set): {', '.join(missing)}")
        if not have:
            sys.exit("[open] no endpoint configured; see the docstring of run_open.py")
        sys.argv += ["--models", ",".join(have)]
    RC.main("open", Backend, check_models)
