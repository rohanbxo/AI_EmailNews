from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import List
from urllib.parse import urlsplit

import requests

from ..topics import is_about_ai
from .base import Article, BaseScraper


log = logging.getLogger(__name__)


API_URL = "https://hn.algolia.com/api/v1/search_by_date"
MIN_POINTS = 100
# Videos and posts behind a login have no text to read.
_NO_TEXT_HOSTS = ("youtube.com", "youtu.be", "x.com", "twitter.com")


class HackerNewsScraper(BaseScraper):
    """Popular Hacker News stories about AI, with the text of the linked page.

    A story is only a title and a link, so one whose page can't be read is left
    out. It is tried again by the next run while it is in the window.
    """

    def get_articles(self, hours: int = 24) -> List[Article]:
        self.failures = []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        try:
            r = requests.get(
                API_URL,
                params={
                    "tags": "story",
                    "numericFilters": f"created_at_i>{int(cutoff.timestamp())},points>={MIN_POINTS}",
                    "hitsPerPage": 500,
                },
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
            )
            r.raise_for_status()
            hits = r.json()["hits"]
        except (requests.RequestException, KeyError, ValueError) as e:
            log.error("Hacker News failed: %s", e)
            self.failures.append(f"{API_URL}: {e}")
            return []

        out: List[Article] = []
        for hit in hits:
            title = hit.get("title") or ""
            if not is_about_ai(title):
                continue
            url = hit.get("url")
            text = hit.get("story_text")  # Ask HN and similar, as HTML
            html = None
            if url:
                parts = urlsplit(url)
                host = (parts.hostname or "").removeprefix("www.")
                if parts.scheme not in ("http", "https") or host in _NO_TEXT_HOSTS:
                    continue
                html = self._fetch_html(url)
            if not html and not text:
                continue
            out.append(
                Article(
                    url=url or f"https://news.ycombinator.com/item?id={hit['objectID']}",
                    title=title,
                    author=hit.get("author"),
                    published_at=datetime.fromtimestamp(hit["created_at_i"], tz=timezone.utc),
                    raw_html=html or text,
                )
            )
        log.info("Hacker News: %d of %d popular stories are about AI", len(out), len(hits))
        return out
