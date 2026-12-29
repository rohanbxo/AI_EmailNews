"""Keep eval calls inside Groq's per-minute and per-day limits.

The daily email uses the same Groq account, so an eval run stops early rather
than use up the requests that the next email needs.
"""
from __future__ import annotations

import logging
import os
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

# https://console.groq.com/docs/rate-limits (checked 2026-12-28)
REQUESTS_PER_MINUTE = int(os.getenv("EVAL_REQUESTS_PER_MINUTE") or "10")
TOKENS_PER_MINUTE = int(os.getenv("EVAL_TOKENS_PER_MINUTE") or "8000")
# Requests per model that an eval run leaves for the daily email.
KEEP_FOR_DAILY_RUN = int(os.getenv("EVAL_KEEP_REQUESTS") or "40")


class DailyLimitNear(RuntimeError):
    """Going on would eat into the requests the daily email needs."""


class PacedClient:
    """Wraps an OpenAI client; use one instance for every agent in a run."""

    def __init__(
        self,
        client: Any,
        *,
        judge: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._client = client
        self._judge = judge  # the daily email doesn't use it, so nothing is kept back
        self._clock = clock
        self._sleep = sleep
        self._ready_at: Dict[str, float] = {}
        self.remaining: Dict[str, int] = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def check_enough_for(self, model: str, calls: int) -> None:
        """Stop now if `calls` more requests won't fit, instead of halfway through."""
        left = self.remaining.get(model)
        if left is not None and left - calls < KEEP_FOR_DAILY_RUN:
            raise DailyLimitNear(
                f"{calls} more requests to '{model}' are needed but only {left} are left "
                f"today, and {KEEP_FOR_DAILY_RUN} are kept for the daily email. Try again later."
            )

    def _create(self, *, model: str, **kwargs: Any) -> Any:
        left = self.remaining.get(model)
        if model != self._judge and left is not None and left <= KEEP_FOR_DAILY_RUN:
            raise DailyLimitNear(
                f"Only {left} requests to '{model}' are left today, and "
                f"{KEEP_FOR_DAILY_RUN} are kept for the daily email. Try again later."
            )
        self._sleep(max(0.0, self._ready_at.get(model, 0.0) - self._clock()))

        if model == self._judge:
            # Groq refuses a request that might write more than 1,000 tokens a minute.
            kwargs.setdefault("max_completion_tokens", 900)
        started = self._clock()
        self._ready_at[model] = started + 60 / REQUESTS_PER_MINUTE
        raw = self._client.chat.completions.with_raw_response.create(model=model, **kwargs)
        response = raw.parse()

        # Groq reports requests per day and tokens per minute in these headers.
        requests_left = _to_int(raw.headers.get("x-ratelimit-remaining-requests"))
        if requests_left is not None:
            self.remaining[model] = requests_left
        tokens = response.usage.total_tokens if response.usage else 0
        self._ready_at[model] = started + max(
            60 / REQUESTS_PER_MINUTE, 60 * tokens / TOKENS_PER_MINUTE
        )
        log.info(
            "%s: %d tokens, %s of %s requests left today (full again in %s)",
            model, tokens, requests_left, raw.headers.get("x-ratelimit-limit-requests"),
            raw.headers.get("x-ratelimit-reset-requests"),
        )
        return response


def _to_int(value: Optional[str]) -> Optional[int]:
    return int(value) if value and value.isdigit() else None
