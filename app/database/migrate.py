"""Tiny idempotent migration runner.

`Base.metadata.create_all` only creates missing tables — it never alters
existing ones. This module applies the small set of schema deltas we've
needed since v0. Safe to run repeatedly; each statement uses `IF NOT EXISTS`.
`app.daily_runner` runs it at the start of every daily run.
"""
from __future__ import annotations

import logging

from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from .connection import ENVIRONMENT, Base, engine


log = logging.getLogger(__name__)


MIGRATIONS = [
    # 2026-06-10: link Digest -> BlogArticle for new generic blog sources.
    """
    ALTER TABLE digests
        ADD COLUMN IF NOT EXISTS blog_article_id INTEGER
        REFERENCES blog_articles(id)
    """,
    # 2026-08-19: semantic-dedup fields.
    """
    ALTER TABLE digests
        ADD COLUMN IF NOT EXISTS embedding BYTEA
    """,
    """
    ALTER TABLE digests
        ADD COLUMN IF NOT EXISTS dup_of_id INTEGER
        REFERENCES digests(id)
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_digest_dup_of ON digests(dup_of_id)
    """,
    # 2026-12-28: stories are ranked before they are summarized.
    *(
        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column}"
        for table in ("anthropic_articles", "openai_articles", "youtube_videos", "blog_articles")
        for column in ("score INTEGER", "kind VARCHAR(16)", "follows_id INTEGER")
    ),
    # 2026-12-29: more about each story than its summary.
    "ALTER TABLE blog_articles ADD COLUMN IF NOT EXISTS discussion_url VARCHAR(1024)",
    *(
        f"ALTER TABLE digests ADD COLUMN IF NOT EXISTS {column}"
        for column in (
            "why TEXT",
            "status VARCHAR(16)",
            "opinions TEXT",
            "discussion_url VARCHAR(1024)",
        )
    ),
]

# 2026-12-28: one digest per source row. (index name, digests column)
UNIQUE_INDEXES = [
    ("uq_digest_anthropic_article", "anthropic_article_id"),
    ("uq_digest_openai_article", "openai_article_id"),
    ("uq_digest_youtube_video", "youtube_video_id"),
    ("uq_digest_blog_article", "blog_article_id"),
]


def _add_unique_indexes() -> None:
    """Each in its own transaction. Existing duplicate digests block an index;
    that is logged and skipped, so the daily run goes on and no data is lost."""
    for name, column in UNIQUE_INDEXES:
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(f"CREATE UNIQUE INDEX IF NOT EXISTS {name} ON digests({column})")
                )
        except IntegrityError:
            log.warning("Index %s not added: some digests share the same %s", name, column)


def run_if_needed() -> None:
    """Migrate only if a column is missing. The site calls this when it starts,
    because a new version goes live before the next daily run."""
    existing = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not existing.has_table(table.name):
            continue
        if {c.name for c in table.c} - {c["name"] for c in existing.get_columns(table.name)}:
            main()
            return


def main() -> None:
    print(f"Running migrations against {ENVIRONMENT}...")
    with engine.begin() as conn:
        for stmt in MIGRATIONS:
            conn.execute(text(stmt))
    _add_unique_indexes()
    print(f"Applied {len(MIGRATIONS)} migration statement(s).")


if __name__ == "__main__":
    main()
