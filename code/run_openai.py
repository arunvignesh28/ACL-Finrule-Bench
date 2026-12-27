#!/usr/bin/env python3
"""
run_openai.py -- runner 2 of 4: OpenAI models (models.json, runner "openai"). Shared logic: run_core.py.
Key: OPENAI_API_KEY.  Requires: pip install -U openai

Chat Completions with the system prompt as the system message and the full user prompt as one user message.
Caching (models with "cache_breakpoint"): the user prompt is sent as two text parts, the fixed prefix carrying an
explicit prompt_cache_breakpoint, with prompt_cache_options mode "explicit". OpenAI's implicit breakpoint would sit
after the unique test table, so no two requests would share a cache entry and every prompt would pay the 1.25x write.
usage.prompt_tokens_details.cached_tokens / cache_write_tokens report reads and writes.
The chat-completions call here is also used by run_open.py (OpenAI-compatible servers).
"""
import os
import sys
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_core as RC  # noqa: E402

STOP = {"stop": "end", "length": "length", "content_filter": "refusal"}
CTX_WORDS = ("context length", "context_length", "maximum context", "too long", "max_model_len", "exceeds the")


def _get(d, *path):
    for k in path:
        d = (d or {}).get(k) if isinstance(d, dict) else None
    return d


def _ctx(e):
    return isinstance(e, openai.BadRequestError) and any(w in str(e).lower() for w in CTX_WORDS)


def chat_call(client, m, system, prefix, rest, max_tokens_param):
    params = dict(m.get("params", {}))
    extra = params.pop("extra_body", None)
    kw = dict(model=m["model"], **params)
    kw[m.get("max_tokens_param", max_tokens_param)] = m["max_output_tokens"]
    if m.get("send_seed"):
        kw["seed"] = m["seed"]
    if extra:
        kw["extra_body"] = extra
    try:
        if m.get("endpoint") == "completions":            # base models without a chat template (completions endpoint)
            r = client.completions.create(prompt=m["prompt_format"].format(system=system, user=prefix + rest), **kw)
            d = r.model_dump()
            ch = d["choices"][0]
            text, reasoning, refusal = ch.get("text"), None, None
        else:
            user = prefix + rest
            if m.get("cache_breakpoint"):
                # GPT-5.6+ caching: the implicit breakpoint sits at the END of the user message (after the unique
                # table), so requests would never share a cached prefix. One explicit breakpoint after the fixed
                # prefix instead; the two text parts are the same user prompt.
                user = [{"type": "text", "text": prefix, "prompt_cache_breakpoint": {"mode": "explicit"}},
                        {"type": "text", "text": rest}]
                kw["extra_body"] = {**kw.get("extra_body", {}), "prompt_cache_options": {"mode": "explicit"}}
            r = client.chat.completions.create(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
            d = r.model_dump()
            ch = d["choices"][0]
            msg = ch.get("message") or {}
            text, refusal = msg.get("content"), msg.get("refusal")
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")      # vLLM / DeepSeek / OpenRouter
    except openai.BadRequestError as e:
        if _ctx(e):
            raise RC.ContextExceeded(str(e)) from e
        raise
    u = d.get("usage") or {}
    fr = ch.get("finish_reason")
    return RC.Reply(
        text=text or "", reasoning=reasoning or None,
        stop="refusal" if refusal else STOP.get(fr, "other"), raw_stop=fr if not refusal else f"refusal: {refusal[:200]}",
        usage=dict(input=u.get("prompt_tokens"), cached_input=_get(u, "prompt_tokens_details", "cached_tokens"),
                   output=u.get("completion_tokens"),
                   reasoning=_get(u, "completion_tokens_details", "reasoning_tokens"), cost=u.get("cost"),
                   **({"cache_write": _get(u, "prompt_tokens_details", "cache_write_tokens") or 0}
                      if m.get("cache_breakpoint") else {})),
        model_version=d.get("model"), provider=d.get("provider"))


def retryable(e):
    return isinstance(e, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                          openai.InternalServerError)) \
        or (isinstance(e, openai.APIStatusError) and (e.status_code >= 500 or e.status_code in (408, 409, 429)))


def list_ids(client):
    return {x.id for x in client.models.list()}


class Backend:
    def __init__(self, m):
        self.client = openai.OpenAI(max_retries=0, timeout=900)   # run_core retries

    def call(self, m, system, prefix, rest):
        return chat_call(self.client, m, system, prefix, rest, "max_completion_tokens")

    retryable = staticmethod(retryable)


def check_models(models):
    try:
        ids = list_ids(openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY")))
    except (openai.OpenAIError, openai.APIError) as e:
        for m in models:
            print(f"FAIL {m['name']:22} {m['model']}  {type(e).__name__}: {str(e)[:160]}")
        return
    for m in models:
        print(f"{'OK  ' if m['model'] in ids else 'FAIL'} {m['name']:22} {m['model']}")
    fam = sorted(i for i in ids if i.startswith(("gpt-", "o")) and "realtime" not in i and "audio" not in i)
    print("served ids (for pinning):", ", ".join(fam))


if __name__ == "__main__":
    RC.main("openai", Backend, check_models)
