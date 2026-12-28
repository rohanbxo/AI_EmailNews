"""Generate Digest rows for content that has been processed but not yet summarized."""
from __future__ import annotations

import logging
from typing import List, Tuple

from ..agent import DigestAgent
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

    def __init__(self):
        self.agent = DigestAgent()
        self.failed = 0

    def _run(self, repo: Repository) -> int:
        self.failed = 0
        n = 0
        for body, source, fields in self._pending(repo):
            try:
                result = self.agent.summarize(title=fields["title"], body=body, source=source)
                repo.create_digest(summary=result.summary, **fields)
                repo.session.commit()
                n += 1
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
            body = vid.transcript or vid.description or ""
            if not body.strip():
                # Nothing at all to summarize — skip so we don't produce
                # a garbage LLM output from an empty prompt.
                log.info(
                    "Skipping video %s (%s): no transcript and no description",
                    vid.video_id,
                    vid.title[:60],
                )
                continue
            label = f"YouTube — {vid.channel_title or vid.channel_id}"
            if not (vid.transcript_status == "ok" and vid.transcript):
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
