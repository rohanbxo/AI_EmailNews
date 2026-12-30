"""Base RSS scraper.

Subclasses declare `rss_urls` and inherit a working `get_articles(hours)`
that returns deduplicated, time-windowed Article items.
"""
from __future__ import annotations

import calendar
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import feedparser
import requests
from pydantic import BaseModel


log = logging.getLogger(__name__)


FEED_ATTEMPTS = 3


class SourceError(RuntimeError):
    """A source could not be read, as opposed to having nothing new."""


def fetch_feed(url: str, *, timeout: int = 20):
    """Download and parse a feed. Raises SourceError if it is missing or empty.

    feedparser swallows HTTP errors when given a URL, so a dead feed looks the
    same as a quiet one. Fetching it ourselves keeps the two apart. The headers
    are the ones feedparser sends, which these feeds are known to accept.
    """
    headers = {
        "User-Agent": feedparser.USER_AGENT,
        "Accept": feedparser.http.ACCEPT_HEADER,
    }
    for attempt in range(1, FEED_ATTEMPTS + 1):
        try:
            r = requests.get(url, timeout=timeout, headers=headers)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            # YouTube's feeds answer 503 now and then, so give it another go.
            if attempt == FEED_ATTEMPTS:
                raise SourceError(f"{url}: {e}") from e
            time.sleep(2 * attempt)
    parsed = feedparser.parse(r.content)
    if not parsed.entries:
        raise SourceError(f"{url}: no entries in the feed")
    return parsed


def parse_feed_time(value) -> datetime:
    """feedparser times are UTC struct_times."""
    return datetime.fromtimestamp(calendar.timegm(value), tz=timezone.utc)


class Article(BaseModel):
    url: str
    title: str
    author: Optional[str] = None
    published_at: Optional[datetime] = None
    summary: Optional[str] = None
    raw_html: Optional[str] = None
    discussion_url: Optional[str] = None  # where readers comment on it

    model_config = {"arbitrary_types_allowed": True}


class BaseScraper:
    """RSS scraper base. Override `rss_urls`.

    `failures` lists the feeds that could not be read in the last
    `get_articles` call.
    """

    def __init__(self) -> None:
        self.failures: List[str] = []

    timeout: int = 20
    user_agent: str = "ai-news-aggregator/0.1 (+https://example.com)"

    @property
    def rss_urls(self) -> List[str]:
        raise NotImplementedError

    @property
    def fetch_full_html(self) -> bool:
        """If True, scrapers fetch each article URL for raw_html.

        Most RSS feeds give partial content; full HTML lets the markdown
        processor produce a better article body.
        """
        return True

    def _parse_published(self, entry) -> Optional[datetime]:
        for key in ("published_parsed", "updated_parsed"):
            val = entry.get(key)
            if val:
                return parse_feed_time(val)
        return None

    def _fetch_html(self, url: str) -> Optional[str]:
        try:
            r = requests.get(
                url,
                timeout=self.timeout,
                headers={"User-Agent": self.user_agent},
            )
            r.raise_for_status()
            if "html" not in r.headers.get("Content-Type", "html"):  # a PDF, say
                log.warning("Not a web page: %s", url)
                return None
            return r.text
        except Exception as e:  # noqa: BLE001
            log.warning("Failed to fetch %s: %s", url, e)
            return None

    def get_articles(self, hours: int = 24) -> List[Article]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        seen: set[str] = set()
        out: List[Article] = []
        self.failures = []

        for feed_url in self.rss_urls:
            log.info("Fetching feed: %s", feed_url)
            try:
                parsed = fetch_feed(feed_url, timeout=self.timeout)
            except SourceError as e:
                log.error("Feed failed: %s", e)
                self.failures.append(str(e))
                continue
            for entry in parsed.entries:
                url = entry.get("link")
                if not url or url in seen:
                    continue
                published = self._parse_published(entry)
                if published and published < cutoff:
                    continue
                seen.add(url)

                summary = entry.get("summary") or entry.get("description")
                raw_html = None
                if self.fetch_full_html:
                    raw_html = self._fetch_html(url)

                out.append(
                    Article(
                        url=url,
                        title=entry.get("title", "(untitled)"),
                        author=entry.get("author"),
                        published_at=published,
                        summary=summary,
                        raw_html=raw_html,
                    )
                )
        log.info("Scraped %d articles from %s", len(out), type(self).__name__)
        return out
