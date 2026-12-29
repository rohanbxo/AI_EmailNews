"""Rank content that has no digest yet, and summarize the best of it."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from ..agent import CuratorAgent, DigestAgent, NotEnoughContent
from ..config import EMAIL_TOP_N, MAX_PER_SOURCE, MIN_SCORE
from ..content import has_enough_text, real_text
from ..database import Repository
from ..profiles import USER_PROFILE
from ..scrapers.hackernews import top_comments
from ..selection import limit_per_source
from .base import ProcessService


log = logging.getLogger(__name__)


_BLOG_SOURCE_LABELS = {
    "huggingface": "Hugging Face blog",
    "importai": "Import AI newsletter",
    "latentspace": "Latent Space",
    "hackernews": "Web page shared on Hacker News",
    "github": "README of a trending GitHub repository",
}
# These link to any page at all, so check that there is something to read.
_COMMUNITY_SOURCES = ("hackernews", "github")
# Summarized beyond EMAIL_TOP_N, to make up for near-duplicates.
SPARE = 5
# How many sent stories new ones are compared with, about a week of emails.
SENT_STORIES = 60


@dataclass
class Job:
    body: str
    label: str  # tells the LLM what it is reading
    fields: dict  # digest columns
    model: type
    row_id: int
    score: Optional[int]
    kind: Optional[str]
    discussion_url: Optional[str] = None
    copies: List["Job"] = field(default_factory=list)  # the same story elsewhere


class ProcessDigest(ProcessService):
    """Each digest is committed on its own. An item that fails is logged and
    picked up again by the next run, without losing the others."""

    name = "process_digests"

    def __init__(self, new_since: Optional[datetime] = None):
        """Videos first seen after `new_since` that can't be summarized are
        collected in `skipped_videos`, so the email can still link to them."""
        self.agent = DigestAgent()
        self.new_since = new_since
        self.failed = 0
        self.skipped_videos: List[dict] = []

    def _run(self, repo: Repository) -> int:
        self.failed = 0
        self.skipped_videos = []
        jobs = self._pending(repo)
        jobs = self._rank(repo, jobs)
        n = 0
        for job in self._select(repo, jobs):
            fields = job.fields
            # A story from a blog can have its discussion on Hacker News.
            discussion_url = next(
                (j.discussion_url for j in (job, *job.copies) if j.discussion_url), None
            )
            try:
                result = self.agent.summarize(
                    title=fields["title"],
                    body=job.body,
                    source=job.label,
                    kind=job.kind,
                    comments=top_comments(discussion_url) if discussion_url else (),
                )
                digest = repo.create_digest(
                    summary=result.summary,
                    why=result.why,
                    status=result.status,
                    opinions=result.opinions,
                    discussion_url=discussion_url,
                    score=job.score,
                    **fields,
                )
                for copy in job.copies:
                    self._save_copy(repo, copy, digest.id)
                repo.session.commit()
                n += 1
            except NotEnoughContent:
                log.info("Nothing to summarize in %s (%s)", fields["url"], fields["title"][:60])
                # Or it would take a place from another story every day.
                repo.update_item(job.model, job.row_id, score=0)
                repo.session.commit()
            except Exception:  # noqa: BLE001
                repo.session.rollback()
                self.failed += 1
                log.exception("Could not summarize %s", fields["url"])
        return n

    @staticmethod
    def _save_copy(repo: Repository, job: Job, original_id: int) -> None:
        """A digest without a summary, so the site can say who else covered it."""
        repo.create_digest(summary="", dup_of_id=original_id, **job.fields)

    def _rank(self, repo: Repository, jobs: List[Job]) -> List[Job]:
        """Judge new items from their opening text: 10 per LLM request, where
        summarizing takes one request each. Returns the jobs without copies."""
        new = [job for job in jobs if job.score is None]
        if not new:
            return jobs
        items = [
            {
                "id": i,
                "source_type": job.fields["source_type"],
                "title": job.fields["title"],
                "summary": " ".join(job.body[:4000].split()),
            }
            for i, job in enumerate(new)
        ]
        sent = [{"id": d.id, "title": d.title} for d in repo.recently_sent(SENT_STORIES)]
        try:
            judged = CuratorAgent().rank(
                profile_prompt=USER_PROFILE.as_prompt(), items=items, sent=sent
            )
        except Exception:  # noqa: BLE001
            log.exception("Could not rank new items; summarizing the newest instead")
            return jobs

        for s in judged:
            job = new[s.id]
            job.score, job.kind = s.score, s.kind
            repo.update_item(
                job.model, job.row_id, score=s.score, kind=s.kind, follows_id=s.follows
            )

        copies = set()
        for s in judged:
            job = new[s.id]
            if s.already_sent is not None:
                log.info("Already sent: %s", job.fields["title"][:80])
                self._save_copy(repo, job, s.already_sent)
                copies.add(s.id)
        groups: Dict[int, List[int]] = {}  # first item of a story -> all of them
        first_of: Dict[int, int] = {}
        for s in judged:  # same_as is always an earlier one
            first_of[s.id] = first_of.get(s.same_as, s.id)
            if s.id not in copies:
                groups.setdefault(first_of[s.id], []).append(s.id)
        for group in groups.values():
            # The best one stands for the story: of equal scores, the longest text.
            lead = max(group, key=lambda i: (new[i].score, len(new[i].body)))
            for i in group:
                if i == lead:
                    continue
                job = new[i]
                log.info(
                    "Same story: %s = %s", job.fields["title"][:80], new[lead].fields["title"][:80]
                )
                copies.add(i)
                new[lead].copies.append(job)
                # Also on later days, if the story has to wait.
                repo.update_item(job.model, job.row_id, score=0)
        repo.session.commit()
        dropped = {id(new[i]) for i in copies}
        return [job for job in jobs if id(job) not in dropped]

    def _select(self, repo: Repository, jobs: List[Job]) -> List[Job]:
        """The best items that can still get into the next email. The others keep
        their score and compete again tomorrow, until they are too old."""
        good = [job for job in jobs if job.score is None or job.score >= MIN_SCORE]
        good.sort(key=lambda job: -1 if job.score is None else job.score, reverse=True)
        waiting = Counter(d.source_type for d in repo.unsent_digests())
        chosen = limit_per_source(
            good, lambda job: job.fields["source_type"], MAX_PER_SOURCE, waiting
        )[: EMAIL_TOP_N + SPARE]
        log.info(
            "%d new items: %d scored below %d, %d chosen to summarize",
            len(jobs),
            len(jobs) - len(good),
            MIN_SCORE,
            len(chosen),
        )
        return chosen

    def _pending(self, repo: Repository) -> List[Job]:
        """Everything without a digest that has some text.

        Read up front as plain values, so a rollback can't expire them.
        """
        jobs: List[Job] = []

        def add(row, body: str, label: str, source_type: str, fk: str) -> None:
            fields = {
                "source_type": source_type,
                "title": row.title,
                "url": row.url,
                "published_at": row.published_at,
                fk: row.id,
            }
            discussion_url = getattr(row, "discussion_url", None)
            jobs.append(
                Job(body, label, fields, type(row), row.id, row.score, row.kind, discussion_url)
            )

        for art in repo.anthropic_needing_digest():
            add(art, art.markdown or "", "Anthropic blog", "anthropic", "anthropic_article_id")
        for art in repo.openai_needing_digest():
            add(art, art.markdown or "", "OpenAI blog", "openai", "openai_article_id")
        for art in repo.blog_needing_digest():
            if art.source in _COMMUNITY_SOURCES and not has_enough_text(art.markdown or ""):
                continue
            label = _BLOG_SOURCE_LABELS.get(art.source, art.source)
            add(art, art.markdown or "", label, art.source, "blog_article_id")

        for vid in repo.youtube_needing_digest():
            label = f"YouTube — {vid.channel_title or vid.channel_id}"
            if vid.transcript_status == "ok" and vid.transcript:
                body = vid.transcript
            else:
                body = real_text(vid.description, repo.channel_descriptions(vid))
                if not has_enough_text(body):
                    # Given only links and a title, the model invents a summary.
                    log.info(
                        "Skipping video %s (%s): no transcript, and the description "
                        "has no real content",
                        vid.video_id,
                        vid.title[:60],
                    )
                    if self.new_since and vid.created_at >= self.new_since:
                        self.skipped_videos.append({"title": vid.title, "url": vid.url})
                    continue
                # Cue the LLM that this is description-only so it doesn't
                # invent details the transcript would have contained.
                label += " (video description only; transcript unavailable)"
            add(vid, body, label, "youtube", "youtube_video_id")

        return jobs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ProcessDigest().run()


if __name__ == "__main__":
    main()
