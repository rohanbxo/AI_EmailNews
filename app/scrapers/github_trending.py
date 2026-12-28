from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List

import requests
from bs4 import BeautifulSoup

from ..topics import is_about_ai
from .base import Article, BaseScraper


log = logging.getLogger(__name__)


TRENDING_URL = "https://github.com/trending?since=daily"


class GitHubTrendingScraper(BaseScraper):
    """AI repositories on GitHub's daily trending page, with their README.

    GitHub has no API for this list. A repository is stored once, so one that
    trends for a week is news only on its first day.
    """

    def get_articles(self, hours: int = 24) -> List[Article]:
        self.failures = []
        try:
            r = requests.get(
                TRENDING_URL, headers={"User-Agent": self.user_agent}, timeout=self.timeout
            )
            r.raise_for_status()
        except requests.RequestException as e:
            log.error("GitHub Trending failed: %s", e)
            self.failures.append(f"{TRENDING_URL}: {e}")
            return []

        rows = BeautifulSoup(r.text, "html.parser").select("article.Box-row")
        if not rows:  # the page changed, as opposed to nothing trending
            log.error("GitHub Trending: no repositories found on the page")
            self.failures.append(f"{TRENDING_URL}: no repositories found on the page")
            return []

        out: List[Article] = []
        for row in rows:
            link = row.select_one("h2 a[href]")
            if link is None:
                continue
            repo = link["href"].strip("/")
            about = row.select_one("p")
            description = about.get_text(" ", strip=True) if about else ""
            if not is_about_ai(f"{repo.replace('/', ' ')} {description}"):
                continue
            url = f"https://github.com/{repo}"
            out.append(
                Article(
                    url=url,
                    title=f"{repo}: {description}" if description else repo,
                    author=repo.split("/")[0],
                    published_at=datetime.now(timezone.utc),
                    summary=description or None,
                    raw_html=self._fetch_html(url),
                )
            )
        log.info("GitHub Trending: %d of %d repositories are about AI", len(out), len(rows))
        return out
