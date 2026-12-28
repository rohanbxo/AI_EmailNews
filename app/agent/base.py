"""LLM client wrapper.

Uses the OpenAI Python SDK pointed at a provider-specific OpenAI-compatible
endpoint, so the rest of the codebase stays provider-agnostic.

Provider resolution order:
  1. GROQ_API_KEY  -> Groq (recommended, free, no billing)
  2. GEMINI_API_KEY -> Google AI Studio
  3. OPENAI_API_KEY -> OpenAI (paid)
You can also force a custom endpoint via LLM_BASE_URL.

Model resolution:
  Groq periodically decommissions models (returning 404 model_not_found, or
  400 model_decommissioned).
  We support a fallback chain: LLM_MODEL is tried first, then each entry in
  LLM_MODEL_FALLBACKS (comma-separated). The first model that works is
  cached for the rest of the run and logged loudly so ops can update the
  primary. A model that is over its daily limit is passed over the same way.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from openai import APIStatusError, BadRequestError, NotFoundError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..config import LLM_MODEL, LLM_MODEL_FALLBACKS


log = logging.getLogger(__name__)

T = TypeVar("T")


_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _resolve_client_config() -> Tuple[str, Optional[str]]:
    """Return (api_key, base_url) for the first configured provider."""
    explicit_base = os.getenv("LLM_BASE_URL")

    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key:
        return groq_key, explicit_base or _GROQ_BASE_URL
    if gemini_key:
        return gemini_key, explicit_base or _GEMINI_BASE_URL
    if openai_key:
        return openai_key, explicit_base  # None => OpenAI default
    raise RuntimeError(
        "No LLM key found. Set GROQ_API_KEY (recommended, free) — "
        "or GEMINI_API_KEY / OPENAI_API_KEY."
    )


# Process-wide cache: once a model works for this run, keep using it.
_active_model: Optional[str] = None


def _model_chain() -> List[str]:
    """Ordered list of models to try: primary first, then fallbacks."""
    chain = [LLM_MODEL]
    for m in LLM_MODEL_FALLBACKS:
        if m and m not in chain:
            chain.append(m)
    return chain


class ModelsExhausted(RuntimeError):
    """Every model in the chain has been retired."""


def _model_is_gone(e: APIStatusError) -> bool:
    """Groq answers 404 for an unknown model and 400 for a retired one."""
    return isinstance(e, NotFoundError) or e.code == "model_decommissioned"


def _parse_json_object(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
    return data


class BaseAgent:
    """LLM-backed agent.

    Subclasses set `system_prompt` and call `complete()` / `complete_json()`.
    """

    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.2
    # Set where a long think costs more than it helps. Only gpt-oss models take it.
    reasoning_effort: Optional[str] = None

    def __init__(self, client: Optional[OpenAI] = None, *, model: Optional[str] = None):
        self.pinned_model = model
        if client is not None:
            self.client = client
        else:
            api_key, base_url = _resolve_client_config()
            self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5)

    @property
    def model(self) -> str:
        return self.pinned_model or _active_model or LLM_MODEL

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=8),
        retry=retry_if_not_exception_type((ModelsExhausted, RateLimitError)),
        reraise=True,
    )
    def _chat(
        self,
        messages,
        *,
        response_format: Optional[dict] = None,
        parse: Callable[[str], T] = str,
    ) -> T:
        """Call the LLM and return `parse(reply)`.

        A blank reply, or one `parse` rejects with ValueError, is retried like
        any other failure. A retired model moves on to the next in the chain.
        """
        global _active_model
        chain = _model_chain()
        # Start from the model that worked last time, then try the others.
        candidates = [m for m in [_active_model] if m] + [m for m in chain if m != _active_model]
        if self.pinned_model:
            candidates = [self.pinned_model]
        last_exc: Optional[Exception] = None

        for model_name in candidates:
            kwargs: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": self.temperature,
            }
            if self.reasoning_effort and "gpt-oss" in model_name:
                kwargs["reasoning_effort"] = self.reasoning_effort
            if response_format is not None:
                kwargs["response_format"] = response_format
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except (NotFoundError, BadRequestError) as e:
                if not _model_is_gone(e):
                    raise
                log.warning("Model '%s' is not available (%s). Trying the next one.", model_name, e)
                last_exc = e
                continue
            except RateLimitError as e:
                # The client has already waited and retried, so this is the daily
                # limit. Each model has its own.
                log.warning("Model '%s' is over its limit. Trying the next one.", model_name)
                last_exc = e
                continue
            if not self.pinned_model:
                _active_model = model_name
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                raise ValueError(f"Model '{model_name}' returned a blank reply")
            return parse(text)

        if isinstance(last_exc, RateLimitError):
            raise last_exc
        raise ModelsExhausted(
            f"All models exhausted. Tried: {candidates}. "
            f"Update LLM_MODEL / LLM_MODEL_FALLBACKS (see https://console.groq.com/docs/models)."
        ) from last_exc

    def complete(self, user_prompt: str) -> str:
        return self._chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

    def complete_json(self, user_prompt: str) -> dict:
        """Like `complete`, but the reply must be a JSON object."""
        return self._chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            parse=_parse_json_object,
        )
