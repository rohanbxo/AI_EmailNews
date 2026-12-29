from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app import daily_runner, runner
from app.agent import embedding_agent
from app.agent.curator_agent import ScoredItem
from app.agent.digest_agent import DigestResult, NotEnoughContent
from app.agent.email_agent import DEFAULT_SUBJECT
from app.content import STATUS_LABELS
from app.database import Digest, Repository, get_session
from app.database import engine
from app.database import migrate as migrations
from app.database.models import BlogArticle, OpenAIArticle, YouTubeVideo
from app.scrapers import Article
from app.services import process_dedup, process_digest, process_email
from app.services.process_anthropic import html_to_markdown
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

    def summarize(self, *, title, body, source, kind=None, comments=()):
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


FOOTER = "Join my newsletter 👇\nhttps://news.test\nMy links\n👉 X: https://x.test/me\nSponsorships ✅\nhttps://biz.test"
REAL = (
    "We compare three open models on a laptop with 16 GB of memory. The smallest one "
    "answers fastest, but the 12 billion parameter model makes half as many mistakes "
    "on our 40 coding questions."
)


def add_video(name, description, channel="c", **kw):
    with get_session() as s:
        v = YouTubeVideo(
            **{
                "video_id": name,
                "channel_id": channel,
                "url": f"https://y.test/{name}",
                "title": name,
                "description": description,
                "transcript_status": "unavailable",
                "published_at": NOW,
                **kw,
            }
        )
        s.add(v)


def test_videos_without_real_content_are_never_summarized(monkeypatch):
    add_video("links only", FOOTER)
    add_video("empty", None)
    add_video("seen before", FOOTER, created_at=NOW - timedelta(days=2))
    add_video("described", f"{REAL}\n\n{FOOTER}")
    add_video("transcribed", FOOTER, transcript="hello", transcript_status="ok")
    monkeypatch.setattr(process_digest, "DigestAgent", FlakyAgent)
    service = ProcessDigest(new_since=NOW - timedelta(minutes=5))
    assert service.run() == 2
    assert set(digests()) == {"described", "transcribed"}
    assert {v["title"] for v in service.skipped_videos} == {"links only", "empty"}


def test_text_repeated_across_a_channel_is_not_content(monkeypatch):
    # The same long paragraph under every video says nothing about any of them.
    add_video("a", REAL)
    add_video("b", REAL)
    add_video("c", REAL, channel="other")
    assert digest_service(monkeypatch).run() == 1
    assert set(digests()) == {"c"}


def test_item_the_model_cannot_summarize_is_skipped_not_failed(monkeypatch):
    class Declines(FlakyAgent):
        def summarize(self, *, title, **kw):
            if title == "T1":
                raise NotEnoughContent(title)
            return super().summarize(title=title, **kw)

    add_articles(1, 2)
    monkeypatch.setattr(process_digest, "DigestAgent", Declines)
    service = ProcessDigest()
    assert (service.run(), service.failed) == (1, 0)
    assert set(digests()) == {"T2"}


# -- ranking before summarizing ---------------------------------------------


@pytest.fixture
def ranker(monkeypatch):
    """Scores items by title from `ranker.scores`, and records what it was asked."""

    class Ranker:
        scores = {}
        asked = []

        extra = {}  # title -> other ScoredItem fields

        def rank(self, *, profile_prompt, items, sent=()):
            Ranker.asked.append([it["title"] for it in items])
            return [
                ScoredItem(
                    it["id"], Ranker.scores[it["title"]], **Ranker.extra.get(it["title"], {})
                )
                for it in items
            ]

    Ranker.asked, Ranker.extra = [], {}
    monkeypatch.setattr(process_digest, "CuratorAgent", Ranker)
    return Ranker


def test_only_the_best_items_of_each_source_are_summarized(monkeypatch, ranker):
    ranker.scores = {"T1": 95, "T2": 90, "T3": 85, "T4": 80, "T5": 30, "V": 60}
    add_articles(1, 2, 3, 4, 5)
    add_video("V", REAL)
    assert digest_service(monkeypatch).run() == 4
    assert {t: d.score for t, d in digests().items()} == {"T1": 95, "T2": 90, "T3": 85, "V": 60}

    # Unsent stories still hold their places, and nothing is ranked twice.
    assert digest_service(monkeypatch).run() == 0
    # After the email, the next best gets its turn. The weak one never does.
    with get_session() as s:
        Repository(s).mark_digests_sent([d.id for d in digests().values()])
    assert digest_service(monkeypatch).run() == 1
    assert "T4" in digests() and "T5" not in digests()
    assert len(ranker.asked) == 1


def test_ranking_failure_still_summarizes(monkeypatch):
    add_articles(1, 2, 3, 4)  # there is no ranker here, so ranking raises
    assert digest_service(monkeypatch).run() == 3
    assert {d.score for d in digests().values()} == {None}


def test_declined_item_gives_up_its_place(monkeypatch, ranker):
    class Declines(FlakyAgent):
        def summarize(self, *, title, **kw):
            if title in ("T1", "T2", "T3"):
                raise NotEnoughContent(title)
            return super().summarize(title=title, **kw)

    ranker.scores = {"T1": 99, "T2": 98, "T3": 97, "T4": 60}
    add_articles(1, 2, 3, 4)
    monkeypatch.setattr(process_digest, "DigestAgent", Declines)
    assert ProcessDigest().run() == 0
    assert ProcessDigest().run() == 1
    assert set(digests()) == {"T4"}


def test_copies_are_found_before_summarizing(monkeypatch, ranker):
    old = add_digest("old", sent_at=NOW)
    ranker.scores = {"T1": 60, "T2": 90, "T3": 70, "T4": 80}
    # They are listed newest first: T1 is item 0, T2 is item 1 and so on.
    ranker.extra = {
        "T2": {"same_as": 0},
        "T3": {"same_as": 1},
        "T4": {"already_sent": old},
    }
    with get_session() as s:
        for n in (1, 2, 3, 4):
            published = NOW - timedelta(hours=n)
            s.add(
                BlogArticle(
                    source="importai", markdown="m", published_at=published, **article(n)
                )
            )
    assert digest_service(monkeypatch).run() == 1
    found = digests()
    assert (found["T2"].summary, found["T2"].score) == ("about T2", 90)
    for name in ("T1", "T3"):
        assert (found[name].summary, found[name].dup_of_id) == ("", found["T2"].id)
    assert found["T4"].dup_of_id == old

    # The later check leaves copies alone, and nothing comes back tomorrow.
    monkeypatch.setattr(
        process_dedup.embedding_agent, "embed", lambda texts: np.eye(384, dtype=np.float32)[: len(texts)]
    )
    ProcessDedup().run()
    assert digests()["T1"].dup_of_id == found["T2"].id
    assert digest_service(monkeypatch).run() == 0


def test_kind_reaches_the_summarizer_even_a_day_later(monkeypatch, ranker):
    kinds = {}

    class Agent(FlakyAgent):
        def summarize(self, *, title, kind=None, **kw):
            kinds[title] = kind
            return super().summarize(title=title, **kw)

    monkeypatch.setattr(process_digest, "DigestAgent", Agent)
    ranker.scores = {f"T{n}": 100 - n for n in (1, 2, 3, 4)}
    ranker.extra = {"T4": {"kind": "tool"}}
    add_articles(1, 2, 3, 4)
    ProcessDigest().run()
    with get_session() as s:
        Repository(s).mark_digests_sent([d.id for d in digests().values()])
    ProcessDigest().run()
    assert kinds["T4"] == "tool" and kinds["T1"] is None


def test_details_reach_the_email(monkeypatch, ranker, outbox):
    asked = {}

    class Agent(FlakyAgent):
        def summarize(self, *, title, comments=(), **kw):
            asked[title] = list(comments)
            return DigestResult("Sum.", why="It is <cheaper>.", status="claim", opinions="Some doubt it.")

    monkeypatch.setattr(process_digest, "DigestAgent", Agent)
    monkeypatch.setattr(process_digest, "top_comments", lambda url: [f"about {url}"])
    talk = "https://news.ycombinator.com/item?id=7"
    ranker.scores = {"T1": 90, "T2": 70, "T3": 80}
    ranker.extra = {"T2": {"same_as": 0}}  # the discussion belongs to the copy
    with get_session() as s:
        s.add(BlogArticle(source="openai", markdown="m", published_at=NOW, **article(1)))
        s.add(BlogArticle(source="importai", markdown="m", discussion_url=talk,
                          published_at=NOW - timedelta(hours=1), **article(2)))
        s.add(BlogArticle(source="importai", markdown="m",
                          published_at=NOW - timedelta(hours=2), **article(3)))
    assert ProcessDigest().run() == 2
    assert asked == {"T1": [f"about {talk}"], "T3": []}

    process_email.run()
    html, plain = outbox[0]["html"], outbox[0]["text"]
    assert ">OpenAI</span>" in html and ">The maker&#x27;s own claim</span>" in html
    assert "It is &lt;cheaper&gt;." in html and f'href="{talk}"' in html
    assert "Why it matters: It is <cheaper>." in plain
    assert f"What people think: Some doubt it. {talk}" in plain


def test_first_story_gets_the_largest_title_and_each_has_a_link(outbox):
    add_digest("A", score=90)
    add_digest("B", score=70)
    process_email.run()
    html = outbox[0]["html"]
    assert html.index("font-size:24px") < html.index("font-size:19px")
    assert html.count("font-size:24px") == 1 and html.count("Read the article</a>") == 2


def test_every_status_has_a_colour():
    assert process_email._STATUS_COLOURS.keys() == STATUS_LABELS.keys()


def test_email_leaves_out_missing_details(outbox):
    add_digest("plain")
    process_email.run()
    for part in ("Why it matters", "What people think", "Read the comments", " · ", *STATUS_LABELS.values()):
        assert part not in outbox[0]["html"] + outbox[0]["text"]


def test_email_links_to_the_earlier_story(monkeypatch, ranker, outbox):
    old = add_digest("Old <news>", sent_at=NOW - timedelta(days=2))
    ranker.scores = {"T1": 90}
    ranker.extra = {"T1": {"follows": old}}
    add_articles(1)
    digest_service(monkeypatch).run()
    assert process_email.run() == 1
    assert "Old &lt;news&gt;</a>" in outbox[0]["html"]
    assert f"Earlier, {NOW - timedelta(days=2):%d %b}: Old <news> https://x.test/" in outbox[0]["text"]


def test_community_story_needs_real_text(monkeypatch):
    with get_session() as s:
        for name, body in (("bare", "Just a title"), ("full", REAL)):
            s.add(BlogArticle(source="hackernews", markdown=body, **article(name)))
    assert digest_service(monkeypatch).run() == 1
    assert set(digests()) == {"Tfull"}


def test_blog_scraper_skips_stories_another_source_has(db):
    repo = Repository(db)
    repo.bulk_create_openai_articles([article(1)])
    scraper = FakeScraper()
    scraper.get_articles = lambda hours: [Article(**article(1)), Article(**article(2))]
    assert runner._make_save_blog("hackernews")(scraper, repo, 72) == 1


def test_migration_adds_score_to_existing_tables():
    tables = ("anthropic_articles", "openai_articles", "youtube_videos", "blog_articles")
    with engine.begin() as conn:
        for t in tables:
            conn.execute(text(f"ALTER TABLE {t} DROP COLUMN score, DROP COLUMN kind"))
    migrations.main()
    with engine.begin() as conn:
        for t in tables:
            conn.execute(text(f"SELECT score, kind, follows_id FROM {t}"))


def test_site_migrates_only_when_a_column_is_missing(monkeypatch):
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE digests DROP COLUMN why"))
    migrations.run_if_needed()
    with engine.begin() as conn:
        conn.execute(text("SELECT why FROM digests"))
    monkeypatch.setattr(migrations, "main", lambda: pytest.fail("nothing to add"))
    migrations.run_if_needed()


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


def test_failed_feeds_are_grouped_by_source():
    failures = [
        "youtube: B: https://y.test/b: 503",
        "youtube: A: https://y.test/a: 503",
        "openai: https://o.test: 404",
        "github: KeyError",
    ]
    assert daily_runner._failed_names(failures) == ["github", "openai", "youtube (B, A)"]


def test_run_fails_when_no_item_could_be_summarized(monkeypatch, outbox):
    add_articles(1)
    monkeypatch.setattr(daily_runner, "run_all_scrapers", lambda: [])
    monkeypatch.setattr(process_digest, "DigestAgent", lambda: FlakyAgent(("T1",)))
    with pytest.raises(RuntimeError, match="digests"):
        daily_runner.run_daily_pipeline()
    assert outbox == []


def test_quiet_day_gets_a_short_honest_email(monkeypatch, outbox):
    def scrape():
        add_video("Clickbait <1>", FOOTER)
        return []

    monkeypatch.setattr(daily_runner, "run_all_scrapers", scrape)
    monkeypatch.setattr("app.services.process_youtube.fetch_transcript", lambda _: None)
    daily_runner.run_daily_pipeline()
    (mail,) = outbox
    assert mail["subject"] == "No new AI stories today"
    assert "Clickbait &lt;1&gt;" in mail["html"]
    assert "https://y.test/Clickbait" in mail["text"]
    assert digests() == {}


def test_first_run_with_a_wide_window_sends_at_most_top_n(monkeypatch, outbox):
    for i in range(30):
        add_digest(
            f"story{i}",
            source_type=f"source{i % 6}",
            score=60 + i,
            published_at=NOW - timedelta(hours=60),
        )
    assert process_email.run() == process_email.EMAIL_TOP_N == 10


def test_email_drops_weak_stories_and_limits_each_source(outbox):
    for i in range(5):
        add_digest(f"busy{i}", score=90 + i)
    add_digest("quiet", source_type="importai", score=55)
    add_digest("weak", source_type="github", score=49)
    add_digest("unranked", source_type="youtube")
    assert process_email.run() == 5
    sent = {t for t, d in digests().items() if d.sent_at}
    assert sent == {"busy4", "busy3", "busy2", "quiet", "unranked"}


def test_story_is_recorded_before_sending_and_restored_if_sending_fails(monkeypatch):
    add_digest("story")
    seen = []

    def fail(**_):
        seen.append(digests()["story"].sent_at)
        raise OSError("smtp down")

    monkeypatch.setattr(process_email, "send_email", fail)
    with pytest.raises(OSError):
        process_email.run()
    assert seen[0] is not None
    assert digests()["story"].sent_at is None


def test_email_drops_unsafe_links(outbox):
    add_digest("story", url="javascript:alert(1)")
    process_email.run()
    assert "javascript:" not in outbox[0]["html"] + outbox[0]["text"]


# -- transcripts ------------------------------------------------------------


def test_only_recent_videos_without_a_digest_are_retried(db):
    def video(name, status, age_days=0):
        v = YouTubeVideo(
            video_id=name,
            channel_id="c",
            url="https://y.test",
            title=name,
            transcript_status=status,
            created_at=NOW - timedelta(days=age_days),
        )
        db.add(v)
        db.flush()
        return v.id

    video("new", "pending")
    video("blocked", "unavailable", 1)
    video("given up", "unavailable", 5)
    video("done", "ok")
    summarized = video("summarized", "unavailable", 1)
    db.commit()
    add_digest("from description", youtube_video_id=summarized)
    found = {v.video_id for v in Repository(db).youtube_needing_transcript()}
    assert found == {"new", "blocked"}


# -- database ---------------------------------------------------------------


def test_one_digest_per_article():
    add_articles(1)
    with get_session() as s:
        article_id = s.scalar(select(BlogArticle.id))
    add_digest("a", blog_article_id=article_id)
    with pytest.raises(IntegrityError):
        add_digest("b", blog_article_id=article_id)


def test_migration_survives_existing_duplicates():
    index = "uq_digest_blog_article"

    def exists():
        with engine.begin() as c:
            return c.scalar(text("SELECT to_regclass(:n)"), {"n": index}) is not None

    with engine.begin() as c:
        c.execute(text(f"DROP INDEX {index}"))
    add_articles(1)
    with get_session() as s:
        article_id = s.scalar(select(BlogArticle.id))
    add_digest("a", blog_article_id=article_id)
    second = add_digest("b", blog_article_id=article_id)

    migrations.main()
    assert not exists()
    assert set(digests()) == {"a", "b"}

    with get_session() as s:
        s.delete(s.get(Digest, second))
    migrations.main()
    assert exists()


# -- outside monitor --------------------------------------------------------


def test_monitor_is_pinged_only_after_a_good_run(monkeypatch, outbox):
    pings = []

    class Ok:
        def raise_for_status(self):
            pass

    monkeypatch.setenv("HEALTHCHECK_URL", "https://hc.test/x")
    monkeypatch.setattr(
        daily_runner.requests, "get", lambda url, **_: pings.append(url) or Ok()
    )
    monkeypatch.setattr(daily_runner, "run_all_scrapers", lambda: [])
    daily_runner.run_daily_pipeline()
    assert pings == ["https://hc.test/x"]

    add_articles(1)
    monkeypatch.setattr(process_digest, "DigestAgent", lambda: FlakyAgent(("T1",)))
    with pytest.raises(RuntimeError):
        daily_runner.run_daily_pipeline()
    assert len(pings) == 1


def test_article_text_leaves_out_images():
    html = '<article><h1>Hi</h1><img alt="badge" src="x.svg"><p>Text</p></article>'
    assert html_to_markdown(html) == "# Hi\n\nText"
