#!/usr/bin/env python3
"""
run_google.py -- runner 3 of 4: Gemini models (models.json, runner "google"). Shared logic: run_core.py.
Key: GEMINI_API_KEY (or GOOGLE_API_KEY).  Requires: pip install -U google-genai

System prompt as system_instruction, the full user prompt as the content. Gemini caches repeated prefixes implicitly;
usage.cached_input reports the hits (Gemini 4: prompts of 4,096+ tokens). Thought text, when returned,
is stored as 'reasoning'. Temperature / top_p / top_k are not sent (Gemini 4: remove them).
"""
import sys
from pathlib import Path

try:
    from google import genai
    from google.genai import errors
except ImportError:  # --dry-run works without the SDK
    genai = None
    errors = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_core as RC  # noqa: E402

REFUSAL = ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY")


def _name(x):
    return getattr(x, "name", None) or (str(x) if x is not None else None)


class Backend:
    def __init__(self, m):
        if genai is None:
            raise SystemExit("pip install -U google-genai")
        self.client = genai.Client(http_options={"timeout": 900_000})   # ms; a hung request raises, run_core retries

    def call(self, m, system, prefix, rest):
        cfg = dict(system_instruction=system, max_output_tokens=m["max_output_tokens"], **m.get("params", {}))
        try:
            r = self.client.models.generate_content(model=m["model"], contents=prefix + rest, config=cfg)
        except errors.ClientError as e:
            if e.code == 400 and ("token" in str(e).lower() and ("exceed" in str(e).lower() or "limit" in str(e).lower())):
                raise RC.ContextExceeded(str(e)) from e
            raise
        u = r.usage_metadata
        usage = dict(input=getattr(u, "prompt_token_count", None), cached_input=getattr(u, "cached_content_token_count", None),
                     output=(getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0),
                     reasoning=getattr(u, "thoughts_token_count", None)) if u else {}
        if not r.candidates:
            br = _name(getattr(r.prompt_feedback, "block_reason", None))
            return RC.Reply(text="", reasoning=None, stop="refusal", raw_stop=f"prompt blocked: {br}", usage=usage,
                            model_version=getattr(r, "model_version", None))
        c = r.candidates[0]
        parts = (c.content.parts if c.content and c.content.parts else [])
        fr = _name(c.finish_reason)
        return RC.Reply(
            text="".join(p.text for p in parts if p.text and not p.thought),
            reasoning="\n".join(p.text for p in parts if p.text and p.thought) or None,
            stop="end" if fr == "STOP" else "length" if fr == "MAX_TOKENS" else "refusal" if fr in REFUSAL else "other",
            raw_stop=fr, usage=usage, model_version=getattr(r, "model_version", None))

    @staticmethod
    def retryable(e):
        return (isinstance(e, errors.APIError) and (e.code in (408, 429) or (e.code or 0) >= 500)) \
            or type(e).__name__ in ("ConnectError", "ReadTimeout", "RemoteProtocolError", "ConnectTimeout")


def check_models(models):
    try:
        client = genai.Client()
    except ValueError as e:   # no key set
        for m in models:
            print(f"FAIL {m['name']:22} {m['model']}  {e}")
        return
    for m in models:
        try:
            info = client.models.get(model=m["model"])
            print(f"OK   {m['name']:22} {m['model']}  -> {info.name} (version {getattr(info, 'version', '?')}, "
                  f"input limit {getattr(info, 'input_token_limit', '?')})")
        except errors.APIError as e:
            print(f"FAIL {m['name']:22} {m['model']}  {e.code} {e.message}")
            return
    print("served ids (for pinning):", ", ".join(sorted(x.name for x in client.models.list() if "gemini" in x.name)))


if __name__ == "__main__":
    RC.main("google", Backend, check_models)
