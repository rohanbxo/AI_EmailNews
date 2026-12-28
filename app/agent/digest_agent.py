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
    "news": "what changed or was announced, who it affects, and why it matters",
    "tool": "what it does, how it works, and when you would use it",
    "research": "the problem, the approach, and the result or takeaway",
}


class DigestAgent(BaseAgent):
    system_prompt = (
        "You summarize AI/ML news content for a technical reader. "
        "Produce a tight 3-5 sentence summary with the points asked for, as far as "
        "the content covers them, and any concrete numbers, model names, or "
        "benchmarks. No marketing language. No bullet points. "
        "Use only facts stated in the content. Never add names, numbers or claims "
        "from memory, and never guess from the title. If the content is short, write "
        "a shorter summary. If it has no facts to summarize, for example because it "
        f"is only links or promotion, reply with exactly {_NO_CONTENT} and nothing else."
    )
    temperature = 0.2

    def summarize(
        self, *, title: str, body: str, source: str, kind: Optional[str] = None
    ) -> DigestResult:
        """Raises NotEnoughContent when there is nothing to summarize."""
        body = body[:12000]  # keep token usage bounded
        prompt = (
            f"Source: {source}\nTitle: {title}\n\n"
            f"Content:\n{body}\n\n"
            f"Write the summary. Points: {_POINTS.get(kind, _POINTS['news'])}."
        )
        summary = self.complete(prompt)
        if _NO_CONTENT in summary or _REFUSAL.match(summary):
            raise NotEnoughContent(title)
        return DigestResult(summary=summary)
