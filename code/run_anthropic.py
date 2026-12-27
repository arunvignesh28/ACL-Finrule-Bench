#!/usr/bin/env python3
"""
run_anthropic.py -- runner 1 of 4: Claude models (models.json, runner "anthropic"). Shared logic: run_core.py.
Key: ANTHROPIC_API_KEY (or an `ant auth login` profile).  Requires: pip install -U anthropic

The fixed prompt prefix (everything above the test table) is sent as its own text block with cache_control, so every
call after the first in a template reads it from the cache. The two blocks together are the same user prompt as for
every other model. No server-side refusal fallback: a declined request is recorded as status "refusal" for this
model, never answered by another model.
"""
import sys
from pathlib import Path

try:
    import anthropic
except ImportError:  # --dry-run works without the SDK
    anthropic = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_core as RC  # noqa: E402

STOP = {"end_turn": "end", "max_tokens": "length", "refusal": "refusal",
        "model_context_window_exceeded": "length"}


class Backend:
    def __init__(self, m):
        if anthropic is None:
            raise SystemExit("pip install -U anthropic")
        self.client = anthropic.Anthropic(max_retries=0, timeout=900)   # run_core retries

    def call(self, m, system, prefix, rest):
        try:
            r = self.client.messages.create(
                model=m["model"], max_tokens=m["max_output_tokens"], system=system,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": rest}]}],
                **m.get("params", {}))
        except anthropic.BadRequestError as e:
            if "too long" in str(e).lower() or "context" in str(e).lower() and "exceed" in str(e).lower():
                raise RC.ContextExceeded(str(e)) from e
            raise
        u = r.usage
        cached = u.cache_read_input_tokens or 0
        return RC.Reply(
            text="".join(b.text for b in r.content if b.type == "text"),
            reasoning="\n".join(b.thinking for b in r.content if b.type == "thinking" and b.thinking) or None,
            stop=STOP.get(r.stop_reason, "other"), raw_stop=r.stop_reason,
            usage=dict(input=u.input_tokens + (u.cache_creation_input_tokens or 0) + cached, cached_input=cached,
                       output=u.output_tokens, reasoning=None,
                       cache_write=u.cache_creation_input_tokens or 0),
            model_version=r.model)

    @staticmethod
    def retryable(e):
        return isinstance(e, (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)) \
            or (isinstance(e, anthropic.APIStatusError) and (e.status_code >= 500 or e.status_code in (408, 409, 429)))


def check_models(models):
    client = anthropic.Anthropic()
    for m in models:
        try:
            info = client.models.retrieve(m["model"])
            print(f"OK   {m['name']:22} {m['model']}  ({info.display_name}, context {getattr(info, 'max_input_tokens', '?')})")
        except anthropic.APIStatusError as e:
            print(f"FAIL {m['name']:22} {m['model']}  {e.status_code} {e.message}")


if __name__ == "__main__":
    RC.main("anthropic", Backend, check_models)
