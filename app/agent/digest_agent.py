import re
from dataclasses import dataclass
from typing import Optional

from .base import BaseAgent


class NotEnoughContent(ValueError):
    """The source doesn't say enough to summarize."""


_NO_CONTENT = "NO_CONTENT"

# Models don't always use the marker. These openings are never a summary.
_REFUSAL = re.compile(
    r"^\W*(i['’]?m sorry|i am sorry|sorry,|unfortunately,? (i|the)\b"
    r"|i (can['’]?t|cannot|am unable)|i['’]?m unable"
    r"|as an ai\b|(the|this) (provided |given |supplied )?(source|content|article|text|post|description|video description)"
    r" ((only|solely|just) (contains|provides|consists|includes|lists)|(contains|provides|consists of|includes|lists) (only|no|just|nothing))\b)",
    re.IGNORECASE,
)


@dataclass
class DigestResult:
    summary: str


# What a reader wants to know depends on the kind of story (see CuratorAgent).
_POINTS = {
    "news": "what happened, and what follows from it according to the content",
    "tool": "what it does, and its main limit or condition if the content gives one",
    "research": "what was studied, and the main result or takeaway",
}


# Keeps token usage bounded: Groq's free tier allows 8,000 tokens a minute.
_MAX_BODY = 12_000
_GAP = "\n\n[...]\n\n"


def _excerpt(body: str, limit: int = _MAX_BODY) -> str:
    """The start, middle and end of a long text, because results often come late."""
    if len(body) <= limit:
        return body
    room = limit - 2 * len(_GAP)
    start, part = room * 4 // 10, room * 3 // 10
    middle = (len(body) - part) // 2
    # Cut between words, so half a number is never read as a whole one.
    return _GAP.join(
        (
            re.sub(r"\S+\Z", "", body[:start]).rstrip(),
            re.sub(r"\A\S+|\S+\Z", "", body[middle : middle + part]).strip(),
            re.sub(r"\A\S+", "", body[-part:]).lstrip(),
        )
    )


def _plain_text(text: str) -> str:
    """The email and the site show summaries as they are, so drop markdown marks
    and the special spaces and hyphens that some models like."""
    text = re.sub(r"\[([^\]]+)\]\([^)\s]+\)", r"\1", text)
    text = re.sub(r"`+|\*\*|^#+ ", "", text, flags=re.MULTILINE)
    text = re.sub(r"[\u00a0\u2009\u202f]", " ", text)
    return " ".join(text.replace("\u2011", "-").split())


def _whole(text: str) -> str:
    """Replies sometimes stop mid-sentence. A ValueError makes the client ask again."""
    if _NO_CONTENT in text or _REFUSAL.match(text):
        return text  # there is no summary to check
    if not re.search(r"[.!?][\"'”’)*`]*\Z", text.strip()):
        raise ValueError(f"The summary stops mid-sentence: {text[-60:]!r}")
    return text


class DigestAgent(BaseAgent):
    system_prompt = (
        "You summarize AI/ML news for a technical reader who skims on a phone. "
        "Write 2 or 3 short sentences, at most 60 words in total, in plain text. "
        "Give the points asked for, as far as the content covers them. "
        "Include a number only when it is the point of the story, two at most, and "
        "say what it measures. Leave out setup details such as commands, settings, "
        "ports and system requirements. Never describe the page itself, such as its "
        "images or badges, and never mention what it lacks. "
        "[...] marks where part of a long text was left out. "
        "No marketing language. No bullet points or markdown. "
        "Use only facts stated in the content. Never add names, numbers or claims "
        "from memory, and never guess from the title. Don't add conclusions of your "
        "own, such as why something matters, who it suits or that it is faster, unless "
        "the content says so. Keep how certain things are: a plan, proposal, rumor or "
        "a company's own claim must still read as one. Name whoever is behind the news "
        "exactly as the source or content does. If the content has no facts "
        "to summarize, for example because it is only links or promotion, reply "
        f"with exactly {_NO_CONTENT} and nothing else."
    )
    temperature = 0.2

    def summarize(
        self, *, title: str, body: str, source: str, kind: Optional[str] = None
    ) -> DigestResult:
        """Raises NotEnoughContent when there is nothing to summarize."""
        prompt = (
            f"Source: {source}\nTitle: {title}\n\n"
            f"Content:\n{_excerpt(body)}\n\n"
            f"Write the summary. Points: {_POINTS.get(kind, _POINTS['news'])}."
        )
        summary = self.complete(prompt, parse=_whole)
        if _NO_CONTENT in summary or _REFUSAL.match(summary):
            raise NotEnoughContent(title)
        return DigestResult(summary=_plain_text(summary))
