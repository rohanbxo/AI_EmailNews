from datetime import datetime, timedelta, timezone

import pytest
import requests

from app.config import YouTubeChannel
from app.scrapers import anthropic, base
from app.scrapers.anthropic import AnthropicScraper, parse_news_page
from app.scrapers.openai import OpenAIScraper
from app.scrapers.youtube import YouTubeScraper


def respond(monkeypatch, pages):
    """`pages` maps a piece of the URL to a body, or to a status code."""

    def get(url, **_):
        page = next(v for k, v in pages.items() if k in url)
        r = requests.Response()
        r.url = url
        r.status_code = page if isinstance(page, int) else 200
        r._content = b"" if isinstance(page, int) else page.encode()
        return r

    monkeypatch.setattr(requests, "get", get)


def rss(*published):
    items = "".join(
        f"<item><title>P{i}</title><link>https://x.test/{i}</link>"
        f"<pubDate>{p:%a, %d %b %Y %H:%M:%S} GMT</pubDate></item>"
        for i, p in enumerate(published)
    )
    return f'<rss version="2.0"><channel><title>c</title>{items}</channel></rss>'


NOW = datetime.now(timezone.utc).replace(microsecond=0)


def test_rss_window_and_utc_times(monkeypatch):
    respond(
        monkeypatch,
        {
            "rss.xml": rss(NOW - timedelta(hours=30), NOW - timedelta(days=9)),
            "x.test": "<p>body</p>",
        },
    )
    scraper = OpenAIScraper()
    (article,) = scraper.get_articles(hours=72)
    assert article.published_at == NOW - timedelta(hours=30)
    assert article.raw_html == "<p>body</p>"
    assert scraper.failures == []


@pytest.mark.parametrize("page", [404, "<html>moved</html>", rss()])
def test_dead_or_empty_feed_is_reported(monkeypatch, page):
    respond(monkeypatch, {"rss.xml": page})
    scraper = OpenAIScraper()
    assert scraper.get_articles() == []
    assert len(scraper.failures) == 1


def test_one_dead_youtube_channel_does_not_hide_the_others(monkeypatch):
    feed = (
        '<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" '
        'xmlns="http://www.w3.org/2005/Atom"><title>Good</title><entry>'
        "<yt:videoId>abc</yt:videoId><title>T</title>"
        f"<published>{NOW.isoformat()}</published></entry></feed>"
    )
    respond(monkeypatch, {"BAD": 404, "GOOD": feed})
    scraper = YouTubeScraper([YouTubeChannel("BAD", "Bad"), YouTubeChannel("GOOD", "Good")])
    assert [v.video_id for v in scraper.get_articles()] == ["abc"]
    assert len(scraper.failures) == 1 and scraper.failures[0].startswith("Bad: ")


def row(href, title, date):
    # Same structure as anthropic.com/news on 2026-12-28.
    return (
        f'<li class="r" data-listing-row="id"><div><a href="{href}"><span><h3>{title}</h3>'
        f'</span></a></div><div><a href="{href}"><p>Blurb</p></a></div>'
        f'<a href="/news/policy">Policy</a><time>{date}</time></li>'
    )


def test_anthropic_page(monkeypatch):
    old = NOW - timedelta(days=30)
    page = (
        "<ul>"
        + row("/news/new", "New post", f"{NOW:%b %d, %Y}")
        + row("/claude-x", "Outside /news", f"{NOW:%b %d, %Y}")
        + row("/news/old", "Old post", f"{old:%b %d, %Y}")
        + row("/news/undated", "No date", "soon")
        + "</ul>"
    )
    assert len(parse_news_page(page)) == 3
    respond(monkeypatch, {"anthropic.com/news/new": "body", "claude-x": 500, "/news": page})
    scraper = AnthropicScraper()
    items = scraper.get_articles(hours=72)
    assert [(a.url, a.title, a.summary, a.raw_html) for a in items] == [
        ("https://www.anthropic.com/news/new", "New post", "Blurb", "body"),
        ("https://www.anthropic.com/claude-x", "Outside /news", "Blurb", None),
    ]
    assert scraper.failures == []


@pytest.mark.parametrize("page", [404, "<html><h1>Redesigned</h1></html>"])
def test_anthropic_page_change_is_reported(monkeypatch, page):
    respond(monkeypatch, {"anthropic.com": page})
    scraper = AnthropicScraper()
    assert scraper.get_articles() == []
    assert len(scraper.failures) == 1
    assert anthropic.NEWS_URL in scraper.failures[0]


def test_feed_is_retried_after_a_brief_error(monkeypatch):
    pages = [503, rss(NOW)]

    def get(url, **_):
        respond(monkeypatch, {"": pages.pop(0)})
        r = requests.get(url)
        monkeypatch.setattr(requests, "get", get)
        return r

    monkeypatch.setattr(requests, "get", get)
    assert len(base.fetch_feed("https://x.test").entries) == 1


def test_connection_error_becomes_a_source_error(monkeypatch):
    def boom(*_, **__):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(base.SourceError):
        base.fetch_feed("https://x.test")
