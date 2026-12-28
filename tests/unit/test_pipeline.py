from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy import select

from app import daily_runner, runner
from app.agent import embedding_agent
from app.agent.digest_agent import DigestResult
from app.agent.email_agent import DEFAULT_SUBJECT
from app.database import Digest, Repository, get_session
from app.database.models import BlogArticle, OpenAIArticle
from app.services import process_dedup, process_digest, process_email
from app.services.process_dedup import ProcessDedup
from app.services.process_digest import ProcessDigest

NOW = datetime.now(timezone.utc)


def add_digest(title, **kw):
    with get_session() as s:
        d = Digest(
            **{
                "source_type": "openai",
                "title": title,
                "url": f"https://x.test/{title}",
                "summary": "text",
                "published_at": NOW,
                **kw,
            }
        )
        s.add(d)
        s.flush()
        return d.id


def digests():
    with get_session() as s:
        return {d.title: d for d in s.scalars(select(Digest))}


# -- which digests get emailed ---------------------------------------------


def test_email_window_uses_created_at_and_caps_story_age(db):
    day = timedelta(days=1)
    add_digest("late run", published_at=NOW - 2 * day)
    add_digest("recovered after failures", published_at=NOW - 5 * day)
    add_digest("no date", published_at=None)
    add_digest("backlog", published_at=NOW - 30 * day)
    add_digest("had its turn", created_at=NOW - 4 * day)
    add_digest("sent", sent_at=NOW)
    add_digest("blank", summary=" ")
    titles = {d.title for d in Repository(db).unsent_digests()}
    assert titles == {"late run", "recovered after failures", "no date"}


# -- scraping ---------------------------------------------------------------


def article(n, **kw):
    return {"url": f"https://x.test/{n}", "title": f"T{n}", **kw}


class FakeScraper:
    def __init__(self, failures=()):
        self.failures = list(failures)


def test_failed_scraper_keeps_the_others(monkeypatch):
    def save_then_crash(_scraper, repo, _hours):
        repo.bulk_create_openai_articles([article("lost")])
        raise RuntimeError("boom")

    def save(n):
        return lambda _s, repo, _h: repo.bulk_create_openai_articles([article(n)])

    monkeypatch.setattr(
        runner,
        "SCRAPER_REGISTRY",
        [
            ("a", FakeScraper(), save(1)),
            ("b", FakeScraper(), save_then_crash),
            ("c", FakeScraper(["feed gone"]), save(2)),
        ],
    )
    assert runner.run_all_scrapers() == ["b: RuntimeError", "c: feed gone"]
    with get_session() as s:
        assert set(s.scalars(select(OpenAIArticle.title))) == {"T1", "T2"}


def test_bad_rows_are_fixed_or_skipped(db):
    rows = [
        article(1),
        article(2, title="x" * 900),
        article(3, title="nul\x00byte"),
        article(4, title=None),
        article("u" * 2000),
        article(1),
        article(5),
    ]
    assert Repository(db).bulk_create_openai_articles(rows) == 4
    titles = {a.url[-1]: a.title for a in db.scalars(select(OpenAIArticle))}
    assert set(titles) == {"1", "2", "3", "5"}
    assert len(titles["2"]) == 512
    assert titles["3"] == "nulbyte"


# -- summaries --------------------------------------------------------------


class FlakyAgent:
    def __init__(self, bad=()):
        self.bad = bad

    def summarize(self, *, title, body, source):
        if title in self.bad:
            raise ValueError("blank reply")
        return DigestResult(summary=f"about {title}")


def digest_service(monkeypatch, bad=()):
    monkeypatch.setattr(process_digest, "DigestAgent", lambda: FlakyAgent(bad))
    return ProcessDigest()


def add_articles(*names):
    with get_session() as s:
        for n in names:
            s.add(BlogArticle(source="huggingface", markdown="m", **article(n)))


def test_one_failed_summary_keeps_the_rest_and_is_retried(monkeypatch):
    add_articles(1, 2, 3)
    service = digest_service(monkeypatch, bad=("T2",))
    assert (service.run(), service.failed) == (2, 1)
    assert set(digests()) == {"T1", "T3"}
    assert digest_service(monkeypatch).run() == 1
    assert digests()["T2"].summary == "about T2"


# -- dedup ------------------------------------------------------------------


def vec(x, y):
    v = np.zeros(384, dtype=np.float32)
    v[:2] = (x, y)
    return embedding_agent.pack(v / np.linalg.norm(v))


SAME = dict(embedding=vec(1, 0))


def test_sent_digest_stays_the_original(monkeypatch):
    add_digest("unsent, older", created_at=NOW - timedelta(hours=5), **SAME)
    sent = add_digest("sent", sent_at=NOW, **SAME)
    add_digest("other story", embedding=vec(0, 1))
    for _ in range(2):  # a re-run changes nothing
        ProcessDedup().run()
        rows = digests()
        assert rows["sent"].dup_of_id is None
        assert rows["unsent, older"].dup_of_id == sent
        assert rows["other story"].dup_of_id is None


def test_ties_go_to_the_lowest_id():
    first = add_digest("first", created_at=NOW, **SAME)
    add_digest("second", created_at=NOW, **SAME)
    with get_session() as s:  # rewriting a row changes Postgres's natural order
        s.get(Digest, first).score = 1
    ProcessDedup().run()
    assert digests()["first"].dup_of_id is None
    assert digests()["second"].dup_of_id == first


def test_sent_digest_hidden_by_the_old_bug_comes_back():
    other = add_digest("other", **SAME)
    add_digest("sent", sent_at=NOW, dup_of_id=other, **SAME)
    ProcessDedup().run()
    assert digests()["sent"].dup_of_id is None


def test_duplicate_stays_marked_when_its_original_leaves_the_window():
    old = add_digest(
        "old", sent_at=NOW - timedelta(days=8), created_at=NOW - timedelta(days=8), **SAME
    )
    add_digest("dup", created_at=NOW - timedelta(days=2), dup_of_id=old, **SAME)
    add_digest("unrelated", embedding=vec(0, 1))
    ProcessDedup().run()
    assert digests()["dup"].dup_of_id == old


# -- the whole run ----------------------------------------------------------


@pytest.fixture
def outbox(monkeypatch):
    sent = []
    monkeypatch.setattr(process_email, "send_email", lambda **kw: sent.append(kw))
    return sent


def test_email_still_goes_out_when_the_llm_and_dedup_fail(monkeypatch, outbox):
    add_digest("story")
    monkeypatch.setattr(daily_runner, "run_all_scrapers", lambda: ["anthropic: https://a: 404"])

    def boom(*_, **__):
        raise RuntimeError("down")

    monkeypatch.setattr(process_dedup.embedding_agent, "embed", boom)
    monkeypatch.setattr("app.agent.base.BaseAgent._chat", boom)
    with pytest.raises(RuntimeError, match="dedup.*curator"):
        daily_runner.run_daily_pipeline()

    (mail,) = outbox
    assert mail["subject"] == DEFAULT_SUBJECT
    for part in (mail["html"], mail["text"]):
        assert "story" in part
        assert "error: anthropic" in part
        assert "https://a" not in part
    assert digests()["story"].sent_at is not None


def test_run_fails_when_no_item_could_be_summarized(monkeypatch, outbox):
    add_articles(1)
    monkeypatch.setattr(daily_runner, "run_all_scrapers", lambda: [])
    monkeypatch.setattr(process_digest, "DigestAgent", lambda: FlakyAgent(("T1",)))
    with pytest.raises(RuntimeError, match="digests"):
        daily_runner.run_daily_pipeline()
    assert outbox == []


def test_first_run_with_a_wide_window_sends_at_most_top_n(monkeypatch, outbox):
    for i in range(30):
        add_digest(f"story{i}", score=i, published_at=NOW - timedelta(hours=60))
    assert process_email.run() == process_email.EMAIL_TOP_N == 10
