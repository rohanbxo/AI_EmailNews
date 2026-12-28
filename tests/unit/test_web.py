from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.links import safe_url
from app.web import main as web
from tests.evals.judge import _check_forbidden, _check_required
from tests.unit.test_pipeline import add_digest

NOW = datetime.now(timezone.utc)


@pytest.fixture
def client():
    return TestClient(web.app, follow_redirects=False, raise_server_exceptions=False)


def test_pages_load_with_security_headers(client):
    digest = add_digest("story", sent_at=NOW)
    for path in ("/", "/archive", f"/digest/{digest}", "/evals", "/health"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "default-src 'none'" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff"
    assert "story" in client.get("/").text


def test_duplicate_link_goes_to_the_original(client):
    original = add_digest("original", sent_at=NOW)
    duplicate = add_digest("duplicate", dup_of_id=original)
    r = client.get(f"/digest/{duplicate}")
    assert (r.status_code, r.headers["location"]) == (307, f"/digest/{original}")


@pytest.mark.parametrize(
    "path",
    [
        "/nope",
        "/openapi.json",
        "/digest/999999",
        "/digest/99999999999999",
        "/digest/abc",
        "/archive?page=99999999999999999999",
        "/archive?page=0",
    ],
)
def test_bad_addresses_get_a_readable_404(client, path):
    r = client.get(path)
    assert r.status_code == 404
    assert "This page does not exist." in r.text


def test_unsent_stories_stay_private(client):
    hidden = add_digest("unsent")
    waiting = add_digest("unsent duplicate", dup_of_id=hidden)
    assert client.get(f"/digest/{hidden}").status_code == 404
    assert client.get(f"/digest/{waiting}").status_code == 404


def test_server_error_page(client, monkeypatch):
    def boom():
        raise RuntimeError("secret detail")

    monkeypatch.setattr(web, "_latest_digest_day", boom)
    r = client.get("/")
    assert r.status_code == 500
    assert "Something went wrong" in r.text and "secret detail" not in r.text
    assert "content-security-policy" in r.headers


def test_unsafe_links_and_blank_summaries(client):
    add_digest("story", sent_at=NOW, url="javascript:alert(1)", summary=" ")
    page = client.get("/").text
    assert "javascript:" not in page
    assert "No summary was saved" in page


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://x.test/a?b=1", "https://x.test/a?b=1"),
        (" JavaScript:alert(1)", "#"),
        ("data:text/html,x", "#"),
        ("https://", "#"),
        ("http://[bad", "#"),
        (None, "#"),
    ],
)
def test_safe_url(url, expected):
    assert safe_url(url) == expected


def test_eval_checks_ignore_special_hyphens_and_spaces():
    summary = "Scores 82.1\u202f% on SWE\u2011bench."
    assert _check_required(summary, ["SWE-bench", "82.1 % OR 82.1%"]) == 1.0
    assert _check_forbidden(summary, ["swe-bench", "hype"]) == ["swe-bench"]
