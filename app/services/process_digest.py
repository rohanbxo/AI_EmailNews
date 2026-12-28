"""Generate Digest rows for content that has been processed but not yet summarized."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional, Tuple

from ..agent import DigestAgent, NotEnoughContent
from ..content import has_enough_text, real_text
from ..database import Repository
from .base import ProcessService


log = logging.getLogger(__name__)


_BLOG_SOURCE_LABELS = {
    "huggingface": "Hugging Face blog",
    "importai": "Import AI newsletter",
    "latentspace": "Latent Space",
}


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
        n = 0
        for body, source, fields in self._pending(repo):
            try:
                result = self.agent.summarize(title=fields["title"], body=body, source=source)
                repo.create_digest(summary=result.summary, **fields)
                repo.session.commit()
                n += 1
            except NotEnoughContent:
                log.info("Nothing to summarize in %s (%s)", fields["url"], fields["title"][:60])
            except Exception:  # noqa: BLE001
                repo.session.rollback()
                self.failed += 1
                log.exception("Could not summarize %s", fields["url"])
        return n

    def _pending(self, repo: Repository) -> List[Tuple[str, str, dict]]:
        """(body, source label, digest columns) for everything without a digest.

        Read up front as plain values, so a rollback can't expire them.
        """
        jobs: List[Tuple[str, str, dict]] = []

        def add(row, body: str, label: str, source_type: str, fk: str) -> None:
            jobs.append(
                (
                    body,
                    label,
                    {
                        "source_type": source_type,
                        "title": row.title,
                        "url": row.url,
                        "published_at": row.published_at,
                        fk: row.id,
                    },
                )
            )

        for art in repo.anthropic_needing_digest():
            add(art, art.markdown or "", "Anthropic blog", "anthropic", "anthropic_article_id")
        for art in repo.openai_needing_digest():
            add(art, art.markdown or "", "OpenAI blog", "openai", "openai_article_id")
        for art in repo.blog_needing_digest():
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
