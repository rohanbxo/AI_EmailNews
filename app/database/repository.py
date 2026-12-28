import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Set

from sqlalchemy import String, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..config import DIGEST_LOOKBACK_HOURS, EMAIL_MAX_AGE_DAYS, MIN_SCORE
from .models import AnthropicArticle, BlogArticle, Digest, OpenAIArticle, YouTubeVideo


log = logging.getLogger(__name__)


TRANSCRIPT_RETRY_DAYS = 3


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _digest_since() -> datetime:
    """Items with nothing to summarize never get a digest. Stop trying once they
    would be too old to email."""
    return _utcnow() - timedelta(days=EMAIL_MAX_AGE_DAYS)


class Repository:
    """Data access for scraped content and digests.

    Bulk-create methods use Postgres ON CONFLICT DO NOTHING so reruns are idempotent.
    """

    def __init__(self, session: Session):
        self.session = session

    # -- Bulk inserts ---------------------------------------------------------

    def _bulk_insert_ignore(self, model, rows: List[dict], conflict_cols: List[str]) -> int:
        """Insert row by row, so one bad row is skipped instead of losing the rest."""
        n = 0
        for row in rows:
            values = self._fit_columns(model, row)
            if values is None:
                continue
            stmt = pg_insert(model).values(values).on_conflict_do_nothing(
                index_elements=conflict_cols
            )
            try:
                with self.session.begin_nested():
                    n += self.session.execute(stmt).rowcount or 0
            except SQLAlchemyError as e:
                log.error("Skipped a row for %s (%s): %s", model.__tablename__, row.get("url"), e)
        return n

    @staticmethod
    def _fit_columns(model, row: dict) -> Optional[dict]:
        """Drop NUL bytes and shorten over-long text. None if the URL can't fit,
        because a shortened URL would be a wrong link."""
        out = {}
        for key, value in row.items():
            if isinstance(value, str):
                value = value.replace("\x00", "")
                col = model.__table__.c[key].type
                if isinstance(col, String) and col.length and len(value) > col.length:
                    if key == "url":
                        log.error("Skipped a row for %s: URL is too long", model.__tablename__)
                        return None
                    value = value[: col.length - 1] + "…"
            out[key] = value
        return out

    def bulk_create_anthropic_articles(self, rows: List[dict]) -> int:
        return self._bulk_insert_ignore(AnthropicArticle, rows, ["url"])

    def bulk_create_openai_articles(self, rows: List[dict]) -> int:
        return self._bulk_insert_ignore(OpenAIArticle, rows, ["url"])

    def bulk_create_youtube_videos(self, rows: List[dict]) -> int:
        return self._bulk_insert_ignore(YouTubeVideo, rows, ["video_id"])

    def bulk_create_blog_articles(self, rows: List[dict]) -> int:
        return self._bulk_insert_ignore(BlogArticle, rows, ["url"])

    def known_article_urls(self, urls: List[str]) -> Set[str]:
        """Which of these are already stored as Anthropic or OpenAI articles."""
        known: Set[str] = set()
        for model in (AnthropicArticle, OpenAIArticle):
            known.update(self.session.scalars(select(model.url).where(model.url.in_(urls))))
        return known

    # -- Fetchers for processors ---------------------------------------------

    def anthropic_needing_markdown(self, limit: int = 50) -> List[AnthropicArticle]:
        stmt = (
            select(AnthropicArticle)
            .where(AnthropicArticle.markdown.is_(None))
            .order_by(AnthropicArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def openai_needing_markdown(self, limit: int = 50) -> List[OpenAIArticle]:
        stmt = (
            select(OpenAIArticle)
            .where(OpenAIArticle.markdown.is_(None))
            .order_by(OpenAIArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def blog_needing_markdown(self, limit: int = 50) -> List[BlogArticle]:
        stmt = (
            select(BlogArticle)
            .where(BlogArticle.markdown.is_(None))
            .order_by(BlogArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def youtube_needing_transcript(self, limit: int = 50) -> List[YouTubeVideo]:
        """New videos, plus recent ones whose transcript could not be fetched.

        A block is often temporary. Videos that already have a digest, written
        from their description, are not retried.
        """
        retry_since = _utcnow() - timedelta(days=TRANSCRIPT_RETRY_DAYS)
        stmt = (
            select(YouTubeVideo)
            .outerjoin(Digest, Digest.youtube_video_id == YouTubeVideo.id)
            .where(Digest.id.is_(None))
            .where(
                or_(
                    YouTubeVideo.transcript_status == "pending",
                    (YouTubeVideo.transcript_status == "unavailable")
                    & (YouTubeVideo.created_at >= retry_since),
                )
            )
            .order_by(YouTubeVideo.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    # -- Digest building ------------------------------------------------------

    def anthropic_needing_digest(self, limit: int = 50) -> List[AnthropicArticle]:
        stmt = (
            select(AnthropicArticle)
            .outerjoin(Digest, Digest.anthropic_article_id == AnthropicArticle.id)
            .where(Digest.id.is_(None))
            .where(AnthropicArticle.markdown.is_not(None))
            .where(AnthropicArticle.created_at >= _digest_since())
            .order_by(AnthropicArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def openai_needing_digest(self, limit: int = 50) -> List[OpenAIArticle]:
        stmt = (
            select(OpenAIArticle)
            .outerjoin(Digest, Digest.openai_article_id == OpenAIArticle.id)
            .where(Digest.id.is_(None))
            .where(OpenAIArticle.markdown.is_not(None))
            .where(OpenAIArticle.created_at >= _digest_since())
            .order_by(OpenAIArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def blog_needing_digest(self, limit: int = 50) -> List[BlogArticle]:
        stmt = (
            select(BlogArticle)
            .outerjoin(Digest, Digest.blog_article_id == BlogArticle.id)
            .where(Digest.id.is_(None))
            .where(BlogArticle.markdown.is_not(None))
            .where(BlogArticle.created_at >= _digest_since())
            .order_by(BlogArticle.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def youtube_needing_digest(self, limit: int = 50) -> List[YouTubeVideo]:
        """Videos ready to summarize.

        Includes videos where the transcript is `unavailable`: process_digest.py
        uses their description if it says enough, and skips them if not.
        """
        stmt = (
            select(YouTubeVideo)
            .outerjoin(Digest, Digest.youtube_video_id == YouTubeVideo.id)
            .where(Digest.id.is_(None))
            .where(YouTubeVideo.transcript_status.in_(("ok", "unavailable")))
            .where(YouTubeVideo.created_at >= _digest_since())
            .order_by(YouTubeVideo.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def channel_descriptions(self, video: YouTubeVideo, limit: int = 20) -> List[str]:
        """Descriptions of other videos from the same channel, newest first."""
        stmt = (
            select(YouTubeVideo.description)
            .where(YouTubeVideo.channel_id == video.channel_id)
            .where(YouTubeVideo.id != video.id)
            .where(YouTubeVideo.description.is_not(None))
            .order_by(YouTubeVideo.published_at.desc().nullslast())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def update_item(self, model, row_id: int, **values) -> None:
        self.session.execute(update(model).where(model.id == row_id).values(**values))

    def recently_sent(self, limit: int) -> List[Digest]:
        stmt = (
            select(Digest)
            .where(Digest.sent_at.is_not(None))
            .where(Digest.dup_of_id.is_(None))
            .order_by(Digest.sent_at.desc(), Digest.id.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def earlier_story(self, digest: Digest) -> Optional[Digest]:
        """The sent digest that this one continues, if any."""
        item = (
            digest.blog_article
            or digest.anthropic_article
            or digest.openai_article
            or digest.youtube_video
        )
        if item is None or item.follows_id is None:
            return None
        return self.session.get(Digest, item.follows_id)

    def create_digest(self, **kwargs) -> Digest:
        digest = Digest(**kwargs)
        self.session.add(digest)
        self.session.flush()
        return digest

    # -- Curation / email ----------------------------------------------------

    def unsent_digests(
        self, hours: int = DIGEST_LOOKBACK_HOURS, max_age_days: int = EMAIL_MAX_AGE_DAYS
    ) -> List[Digest]:
        """Digests eligible for ranking + emailing today.

        The window is on `created_at`, when we summarized the story, so one that
        was picked up by a late run still gets its turn. `max_age_days` is the
        limit on the story's own age.

        Leaves out stories scored below MIN_SCORE. Unranked ones stay in, so a
        failed ranking doesn't empty the email.

        Excludes near-duplicates (dup_of_id IS NOT NULL) — those are handled
        by ProcessDedup and surfaced under their canonical on the website.
        """
        now = _utcnow()
        stmt = (
            select(Digest)
            .where(Digest.sent_at.is_(None))
            .where(Digest.dup_of_id.is_(None))
            .where(func.trim(Digest.summary) != "")
            .where(or_(Digest.score.is_(None), Digest.score >= MIN_SCORE))
            .where(Digest.created_at >= now - timedelta(hours=hours))
            .where(
                (Digest.published_at.is_(None))
                | (Digest.published_at >= now - timedelta(days=max_age_days))
            )
            .order_by(Digest.score.desc().nullslast(), Digest.published_at.desc().nullslast())
        )
        return list(self.session.scalars(stmt))

    def mark_digests_sent(self, digest_ids: Iterable[int]) -> None:
        ids = list(digest_ids)
        if not ids:
            return
        self.session.execute(
            update(Digest).where(Digest.id.in_(ids)).values(sent_at=_utcnow())
        )

    def mark_digests_unsent(self, digest_ids: Iterable[int]) -> None:
        """Undo `mark_digests_sent` after the email failed to go out."""
        self.session.execute(
            update(Digest).where(Digest.id.in_(list(digest_ids))).values(sent_at=None)
        )

    def update_digest_score(self, digest_id: int, score: int) -> None:
        d = self.session.get(Digest, digest_id)
        if d is not None:
            d.score = score
            self.session.flush()
