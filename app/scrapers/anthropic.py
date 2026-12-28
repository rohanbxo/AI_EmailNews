"""Anthropic news scraper.

Anthropic has no RSS feed, so this reads the table on the news page. Each row
is an `<li data-listing-row>` with a link, an `<h3>` title and a `<time>`.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from .base import Article, BaseScraper


log = logging.getLogger(__name__)

NEWS_URL = "https://www.anthropic.com/news"


class AnthropicArticleItem(Article):
    pass


def _parse_date(text: str) -> Optional[datetime]:
    try:
        return datetime.strptime(text.strip(), "%b %d, %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_news_page(html: str) -> List[AnthropicArticleItem]:
    """Every dated row on the news page. Rows without a readable date are left
    out, because their age is unknown."""
    items: List[AnthropicArticleItem] = []
    seen: set[str] = set()
    for row in BeautifulSoup(html, "html.parser").select("li[data-listing-row]"):
        heading = row.find("h3")
        link = heading.find_parent("a", href=True) if heading else None
        time = row.find("time")
        published = _parse_date(time.get_text()) if time else None
        if link is None or published is None:
            continue
        url = urljoin(NEWS_URL, link["href"])
        if url in seen:
            continue
        seen.add(url)
        blurb = row.find("p")
        items.append(
            AnthropicArticleItem(
                url=url,
                title=heading.get_text(" ", strip=True),
                published_at=published,
                summary=blurb.get_text(" ", strip=True) if blurb else None,
            )
        )
    return items


class AnthropicScraper(BaseScraper):
    def get_articles(self, hours: int = 72) -> List[AnthropicArticleItem]:
        self.failures = []
        # The page gives a day, not a time, so compare whole days.
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).date()
        try:
            r = requests.get(
                NEWS_URL, timeout=self.timeout, headers={"User-Agent": self.user_agent}
            )
            r.raise_for_status()
            items = parse_news_page(r.text)
            if not items:
                raise ValueError("no dated posts found; the page layout may have changed")
        except (requests.RequestException, ValueError) as e:
            log.error("Anthropic news page failed: %s", e)
            self.failures.append(f"{NEWS_URL}: {e}")
            return []

        recent = [a for a in items if a.published_at.date() >= cutoff]
        for a in recent:
            a.raw_html = self._fetch_html(a.url)
        log.info("Scraped %d articles from %s", len(recent), type(self).__name__)
        return recent
