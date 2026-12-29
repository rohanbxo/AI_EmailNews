"""Decide whether a video description says anything worth summarizing.

Most descriptions are links, sponsors and the same footer on every video. Given
only that and a title, a language model makes the story up.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set

# About two sentences. With less, there is nothing to say beyond the title.
# How sure a story is, for the email and the site. Most stories have no label.
STATUS_LABELS = {
    "announced": "Announced, not out yet",
    "unconfirmed": "Unconfirmed",
    "claim": "The maker's own claim",
    "released": "Out now",
}

MIN_WORDS = 25

_URL = re.compile(r"(https?://|www\.)\S+", re.I)
_CHAPTER = re.compile(r"^\W*\d{1,2}:\d{2}(:\d{2})?\b")
_HASHTAG = re.compile(r"#\w+")
_WORD = re.compile(r"[^\W\d_]{2,}")


def _lines(text: str) -> List[str]:
    return [" ".join(line.split()) for line in text.splitlines() if line.strip()]


def real_text(description: Optional[str], others: Iterable[str] = ()) -> str:
    """The description without links, chapter marks and channel boilerplate.

    `others` are descriptions of other videos from the same channel. A line that
    also appears in one of them is not about this video.
    """
    repeated: Set[str] = {line for other in others for line in _lines(other or "")}
    kept = []
    for line in _lines(description or ""):
        if line in repeated or _CHAPTER.match(line):
            continue
        without_links = _HASHTAG.sub("", _URL.sub("", line)).strip()
        words = len(_WORD.findall(without_links))
        # A short line with a link only labels it ("Join my newsletter: ...").
        if words and not (_URL.search(line) and words < 12):
            kept.append(without_links)
    return "\n".join(kept)


def has_enough_text(text: str) -> bool:
    return len(_WORD.findall(text)) >= MIN_WORDS
