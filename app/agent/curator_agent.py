import logging
from dataclasses import dataclass
from typing import List

from .base import BaseAgent


log = logging.getLogger(__name__)


@dataclass
class ScoredItem:
    id: int
    score: int  # 0-100


class CuratorAgent(BaseAgent):
    system_prompt = (
        "You rank AI/ML news items by relevance to a specific reader's "
        "profile. Output strict JSON: {\"scores\": [{\"id\": <int>, "
        "\"score\": <0-100 int>}]}. Higher = more relevant. "
        "Score each item on its own, not against the others: 80-100 = substantial news "
        "right in the reader's interests; 50-79 = useful and related; 20-49 = only loosely "
        "related or thin; 0-19 = off topic, promotion or hype without substance. "
        "The text is an excerpt and may start with page clutter; judge the story itself."
    )
    temperature = 0.0
    batch_size = 20  # keeps one prompt inside the free tier's tokens per minute

    def rank(self, *, profile_prompt: str, items: List[dict]) -> List[ScoredItem]:
        result: List[ScoredItem] = []
        for i in range(0, len(items), self.batch_size):
            result.extend(self._rank_batch(profile_prompt, items[i : i + self.batch_size]))
        return result

    def _rank_batch(self, profile_prompt: str, items: List[dict]) -> List[ScoredItem]:
        lines = []
        for it in items:
            summary = (it.get("summary") or "")[:600]
            lines.append(
                f"- id={it['id']} | source={it['source_type']} | "
                f"title={it['title']!r}\n  summary: {summary}"
            )
        prompt = (
            f"Reader profile:\n{profile_prompt}\n\n"
            f"Items to rank:\n" + "\n".join(lines) + "\n\n"
            "Return JSON of the form {\"scores\":[{\"id\":..,\"score\":..}]}."
        )
        data = self.complete_json(prompt)
        scores = data.get("scores")
        if not isinstance(scores, list):
            log.error("Curator reply had no list of scores; leaving %d items unranked", len(items))
            return []
        known = {it["id"] for it in items}
        result: List[ScoredItem] = []
        for s in scores:
            try:
                item = ScoredItem(id=int(s["id"]), score=max(0, min(100, int(s["score"]))))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if item.id in known:  # ignore ids the model made up
                result.append(item)
        return result
