"""Static configuration: source lists and tunables.

Secrets live in the environment (see `app/example.env`).
"""
import os
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class YouTubeChannel:
    channel_id: str
    name: str


# Curated AI-focused channels. Add/remove as desired.
YOUTUBE_CHANNELS: List[YouTubeChannel] = [
    YouTubeChannel("UCXZCJLdBC09xxGZ6gcdrc6A", "OpenAI"),
    YouTubeChannel("UCrDwWp7EBBv4NwvScIpBDOA", "Anthropic"),
    YouTubeChannel("UCbfYPyITQ-7l4upoX8nvctg", "Two Minute Papers"),
    YouTubeChannel("UCNJ1Ymd5yFuUPtn21xtRbbw", "AI Explained"),
    YouTubeChannel("UCawZsQWqfGSbCI5yjkdVkTA", "Matthew Berman"),
]


# Tunables (env-overridable)
#
# How far back to scrape, and how long a new digest stays eligible for email.
# Wider than a day because GitHub often starts the daily run hours late and a
# run can fail; already-stored URLs are skipped, so the overlap costs nothing.
DIGEST_LOOKBACK_HOURS = int(os.getenv("DIGEST_LOOKBACK_HOURS") or "72")
# Never email a story published longer ago than this, however recently it was
# scraped (a backlog or a feed that republishes old posts).
EMAIL_MAX_AGE_DAYS = int(os.getenv("EMAIL_MAX_AGE_DAYS") or "7")
EMAIL_TOP_N = int(os.getenv("EMAIL_TOP_N", "10"))
# Stories scored below this (0-100, see CuratorAgent) are never summarized or sent.
MIN_SCORE = int(os.getenv("MIN_SCORE") or "50")
# At most this many stories from one source in an email.
MAX_PER_SOURCE = int(os.getenv("MAX_PER_SOURCE") or "3")

# Primary model.  Groq deprecates models every few months — if a run fails
# with 404 model_not_found, the agent falls through LLM_MODEL_FALLBACKS
# below (env-overridable, comma-separated).  Check the current list at
# https://console.groq.com/docs/models before pinning a new primary.
LLM_MODEL = os.getenv("LLM_MODEL") or "openai/gpt-oss-20b"

# All currently-live Groq chat models suitable for summarization
# (as of 2026-12-28). Kept ordered smallest -> largest so we upshift
# only when a smaller model is gone. Refresh from the live list with:
#   curl https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"
_DEFAULT_FALLBACKS = ",".join(
    [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]
)
# `or`, not a getenv default: the workflows pass an empty string when the repo
# variable is unset, and that should still mean "use the defaults".
LLM_MODEL_FALLBACKS: List[str] = [
    m.strip() for m in (os.getenv("LLM_MODEL_FALLBACKS") or _DEFAULT_FALLBACKS).split(",") if m.strip()
]
