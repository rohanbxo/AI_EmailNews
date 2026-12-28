from dataclasses import dataclass
from typing import List

from .base import BaseAgent


DEFAULT_SUBJECT = "Your AI news digest"


@dataclass
class EmailContent:
    subject: str = DEFAULT_SUBJECT
    intro: str = ""


def _one_line(value) -> str:
    """Email headers can't contain line breaks. Non-text becomes empty."""
    return " ".join(value.split()) if isinstance(value, str) else ""


class EmailAgent(BaseAgent):
    system_prompt = (
        "You write the opening for a personalized daily AI news email. "
        "Output strict JSON: {\"subject\": \"...\", \"intro\": \"...\"}. "
        "Subject: <70 chars, specific, no clickbait. Intro: 2-3 sentences "
        "framing today's top themes, conversational but not breezy. Use only "
        "facts from the items listed. Never add claims, numbers or advice."
    )
    temperature = 0.4

    def compose(self, *, profile_prompt: str, items: List[dict]) -> EmailContent:
        bullets = "\n".join(
            f"- [{it['source_type']}] {it['title']}: {(it.get('summary') or '')[:240]}"
            for it in items
        )
        prompt = (
            f"Reader profile:\n{profile_prompt}\n\n"
            f"Today's items:\n{bullets}\n\n"
            "Return JSON."
        )
        data = self.complete_json(prompt)
        return EmailContent(
            subject=_one_line(data.get("subject"))[:200] or DEFAULT_SUBJECT,
            intro=_one_line(data.get("intro")),
        )
