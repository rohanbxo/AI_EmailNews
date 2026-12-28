import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .base import BaseAgent


log = logging.getLogger(__name__)


KINDS = ("news", "tool", "research")


@dataclass
class ScoredItem:
    id: int
    score: int  # 0-100
    kind: Optional[str] = None  # one of KINDS
    same_as: Optional[int] = None  # an item that comes before this one in the result
    already_sent: Optional[int] = None  # id of a sent story about the same thing
    follows: Optional[int] = None  # id of a sent story this one continues


class CuratorAgent(BaseAgent):
    """Judges new items in one request per batch: how relevant they are, what kind
    they are, and how they relate to each other and to stories already sent."""

    system_prompt = (
        "You prepare AI/ML news items for a specific reader. For each item give:\n"
        "- score: 0-100, relevance to the reader's profile. Score each item on its own, "
        "not against the others: 80-100 = substantial news right in the reader's "
        "interests; 50-79 = useful and related; 20-49 = only loosely related or thin; "
        "0-19 = off topic, promotion or hype without substance.\n"
        "- kind: \"tool\" for software, a library or a repository to use; \"research\" for "
        "a paper, experiment, benchmark or technical deep dive; \"news\" for anything else.\n"
        "- same_as: the id of an earlier item that reports the very same event "
        "or release, else null.\n"
        "- already_sent: the S-number of a sent story that reports the very same event or "
        "release, else null.\n"
        "- follows: the S-number of a sent story that this item directly continues, such as "
        "a result, reply, fix or new version of that exact thing, else null.\n"
        "Sharing a company, model family or topic is not enough for the last three. When in "
        "doubt, use null. The text of an item is an excerpt and may start with page clutter; "
        "judge the story itself.\n"
        "Output strict JSON: {\"items\": [{\"id\": <int>, \"score\": <int>, \"kind\": <str>, "
        "\"same_as\": <int or null>, \"already_sent\": <str or null>, "
        "\"follows\": <str or null>}]}."
    )
    temperature = 0.0
    # On long lists gpt-oss-20b left items out, or thought until it had no room to reply.
    reasoning_effort = "low"
    batch_size = 10

    def rank(
        self, *, profile_prompt: str, items: List[dict], sent: Sequence[dict] = ()
    ) -> List[ScoredItem]:
        """`sent` lists stories from recent emails, as {"id", "title"}."""
        result: List[ScoredItem] = []
        error: Optional[Exception] = None
        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]
            try:
                result += self._rank_with_retry(profile_prompt, batch, sent, items[:i])
            except Exception as e:  # noqa: BLE001
                log.exception("Could not rank %d items", len(batch))
                error = e
        if error and not result:
            raise error
        return result

    def _rank_with_retry(
        self, profile_prompt: str, items: List[dict], sent: Sequence[dict], earlier: List[dict]
    ) -> List[ScoredItem]:
        """Smaller models leave items out of a long list, so ask once more for those."""
        result = self._rank_batch(profile_prompt, items, sent, earlier)
        judged = {s.id for s in result}
        missing = [it for it in items if it["id"] not in judged]
        found = [it for it in items if it["id"] in judged]
        if missing:
            log.info("Asking again about %d of %d items", len(missing), len(items))
            try:
                result += self._rank_batch(profile_prompt, missing, sent, earlier + found)
            except Exception:  # noqa: BLE001
                log.exception("Could not ask again; leaving %d items unranked", len(missing))
        return result

    def _rank_batch(
        self, profile_prompt: str, items: List[dict], sent: Sequence[dict], earlier: List[dict]
    ) -> List[ScoredItem]:
        lines = []
        for it in items:
            summary = (it.get("summary") or "")[:500]
            lines.append(
                f"- id={it['id']} | source={it['source_type']} | "
                f"title={it['title']!r}\n  text: {summary}"
            )
        sent_lines = [f"S{n} {s['title'][:100]}" for n, s in enumerate(sent, 1)]
        prompt = (
            f"Reader profile:\n{profile_prompt}\n\n"
            "Stories already sent:\n" + ("\n".join(sent_lines) or "(none)") + "\n\n"
            "Earlier items, already scored:\n"
            + ("\n".join(f"- id={it['id']} {it['title'][:100]}" for it in earlier) or "(none)")
            + "\n\n"
            f"Items to score ({len(items)} in total, and each needs an entry, also the irrelevant ones):\n"
            + "\n".join(lines)
        )
        data = self.complete_json(prompt)
        replies = data.get("items")
        if not isinstance(replies, list):
            log.error("Curator reply had no list of items; leaving %d items unranked", len(items))
            return []

        sent_ids = {f"S{n}": s["id"] for n, s in enumerate(sent, 1)}
        known = [*earlier, *items]
        ids = {it["id"] for it in items}
        position = {it["id"]: n for n, it in enumerate(known)}
        result: Dict[int, ScoredItem] = {}
        for r in replies:
            try:
                item = ScoredItem(id=int(r["id"]), score=max(0, min(100, int(r["score"]))))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if item.id not in ids:  # ignore ids the model made up
                continue
            if r.get("kind") in KINDS:
                item.kind = r["kind"]
            same = r.get("same_as")
            # Only an earlier item, so two can't point at each other.
            if type(same) is int and position.get(same, len(known)) < position[item.id]:
                item.same_as = same
            item.already_sent = sent_ids.get(str(r.get("already_sent")))
            item.follows = sent_ids.get(str(r.get("follows")))
            result[item.id] = item
        return [result[it["id"]] for it in items if it["id"] in result]
