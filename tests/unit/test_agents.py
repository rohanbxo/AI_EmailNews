import json
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError, NotFoundError, RateLimitError

from app.agent.base import ModelsExhausted
from app.agent.curator_agent import CuratorAgent
from app.agent.digest_agent import DigestAgent, NotEnoughContent, _excerpt
from app.agent.email_agent import DEFAULT_SUBJECT, EmailAgent
from app.config import LLM_MODEL, LLM_MODEL_FALLBACKS


class FakeClient:
    """Plays back replies; an exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.models = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, **_):
        self.models.append(model)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
        )


def api_error(cls, status, code):
    response = httpx.Response(status, request=httpx.Request("POST", "https://llm.test"))
    return cls("error", response=response, body={"code": code})


def summarize(client):
    return DigestAgent(client).summarize(title="t", body="b", source="s").summary


@pytest.mark.parametrize(
    "error",
    [
        api_error(NotFoundError, 404, "model_not_found"),
        api_error(BadRequestError, 400, "model_decommissioned"),
        api_error(RateLimitError, 429, "rate_limit_exceeded"),
    ],
)
def test_unavailable_model_falls_back(error):
    client = FakeClient(error, "Summary.")
    assert summarize(client) == "Summary."
    assert client.models == [LLM_MODEL, LLM_MODEL_FALLBACKS[1]]


def test_working_model_is_remembered_then_replaced_if_it_retires():
    gone = api_error(BadRequestError, 400, "model_decommissioned")
    client = FakeClient(gone, "One.", "Two.", gone, gone, "Three.")
    assert [summarize(client) for _ in range(3)] == ["One.", "Two.", "Three."]
    second, third = LLM_MODEL_FALLBACKS[1], LLM_MODEL_FALLBACKS[2]
    assert client.models == [LLM_MODEL, second, second, second, LLM_MODEL, third]


def test_all_models_retired_is_not_retried():
    gone = api_error(NotFoundError, 404, "model_not_found")
    client = FakeClient(*[gone] * 9)
    with pytest.raises(ModelsExhausted):
        summarize(client)
    assert len(client.models) == len(set(client.models))


def test_all_models_over_their_limit_is_not_retried():
    client = FakeClient(*[api_error(RateLimitError, 429, "rate_limit_exceeded")] * 9)
    with pytest.raises(RateLimitError):
        summarize(client)
    assert len(client.models) == len(set(client.models))


def test_other_bad_requests_do_not_switch_model():
    bad = api_error(BadRequestError, 400, "json_validate_failed")
    client = FakeClient(bad, "Ok.")
    assert summarize(client) == "Ok."
    assert client.models == [LLM_MODEL, LLM_MODEL]


def test_blank_reply_is_retried_then_rejected():
    assert summarize(FakeClient("  ", None, "Summary.")) == "Summary."
    with pytest.raises(ValueError):
        summarize(FakeClient("", "", ""))


@pytest.mark.parametrize(
    "reply",
    [
        "NO_CONTENT",
        "**NO_CONTENT**",
        "I\u2019m sorry, but the provided source contains only a video description with links.",
        "I cannot summarize this article.",
        "The provided description only lists the video's chapters.",
    ],
)
def test_refusals_are_not_summaries(reply):
    with pytest.raises(NotEnoughContent):
        summarize(FakeClient(reply))


@pytest.mark.parametrize(
    "reply",
    [
        "Unfortunately named but fast, Snail-2 answers in 40 ms.",
        "The source code is now public, and only the weights stay closed.",
        "The article provides a guide to batching.",
    ],
)
def test_real_summaries_are_kept(reply):
    assert summarize(FakeClient(reply)) == reply


def test_summary_is_plain_text():
    reply = "Use the `deep-research` skill,\n**now** 7\u202fmonths [old](https://x.test/a)."
    assert summarize(FakeClient(reply)) == "Use the deep-research skill, now 7 months old."


ITEMS = [{"id": 1, "source_type": "openai", "title": "t", "summary": "s"}]


def rank(*replies, items=ITEMS):
    scored = CuratorAgent(FakeClient(*replies)).rank(profile_prompt="p", items=items)
    return {s.id: s.score for s in scored}


def test_curator_retries_non_json():
    assert rank("sorry", "[1]", '{"items": [{"id": 1, "score": 150}]}') == {1: 100}


@pytest.mark.parametrize(
    "scores", [None, "high", {"1": 5}, ["x", None, {"id": 1}, {"id": 999, "score": 5}]]
)
def test_curator_ignores_wrong_shapes_and_unknown_ids(scores):
    reply = json.dumps({"items": scores})
    assert rank(reply, reply) == {}


def test_curator_asks_again_for_items_the_model_left_out():
    items = [{**ITEMS[0], "id": i} for i in range(3)]
    replies = [json.dumps({"items": [{"id": i, "score": 50 + i}]}) for i in (1, 2)]
    # Asked once more, not until everything has a score.
    assert rank(*replies, items=items) == {1: 51, 2: 52}


def test_failing_to_ask_again_keeps_the_first_scores():
    items = [{**ITEMS[0], "id": i} for i in range(2)]
    limit = api_error(RateLimitError, 429, "rate_limit_exceeded")
    replies = [json.dumps({"items": [{"id": 0, "score": 60}]})] + [limit] * 5
    assert rank(*replies, items=items) == {0: 60}


def test_a_summary_cut_off_mid_sentence_is_asked_again():
    client = FakeClient("Northlight released two models. Quill", "Northlight released two models.")
    got = DigestAgent(client).summarize(title="t", body="b", source="s")
    assert got.summary == "Northlight released two models."


ARTICLE = (
    "Quill now runs on one graphics card, so a small team can host it. The price is 2 dollars. "
    "Average waiting time fell from 11 minutes to 8 minutes."
)


def details(reply, comments=("a", "b", "c")):
    agent = DigestAgent(FakeClient(reply))
    return agent.summarize(title="t", body=ARTICLE, source="s", comments=comments)


def test_details_are_split_from_the_summary():
    got = details(
        "Quill is out.\n\nPROOF: \u201cso a small team can host it\u201d\n"
        "WHY: Small teams can host it themselves.\n**STATUS:** Released\n"
        "PEOPLE: Commenters like the price, but some doubt the speed."
    )
    assert got.summary == "Quill is out."
    assert got.why == "Small teams can host it themselves."
    assert got.status == "released"
    assert got.opinions == "Commenters like the price, but some doubt the speed."


@pytest.mark.parametrize(
    "proof", ["NONE", "", "host it", "so every small team can host it for free"]
)
def test_a_reason_without_a_real_quote_is_dropped(proof):
    got = details(f"Quill is out.\nPROOF: {proof}\nWHY: A small team can host it.\nSTATUS: none")
    assert (got.summary, got.why, got.status) == ("Quill is out.", None, None)


@pytest.mark.parametrize(
    "summary, why, kept",
    [
        ("Quill is out.", "A small team can host it.", True),
        ("Quill is out.", "It makes startups more competitive against big vendors.", False),
        ("Quill is out.", "Average waiting time fell by 3 minutes.", False),  # worked out
        ("Small teams can now host Quill.", "A small team can host it.", False),  # said already
    ],
)
def test_a_reason_must_come_from_the_article_and_be_new(summary, why, kept):
    got = details(f"{summary}\nPROOF: so a small team can host it\nWHY: {why}\nSTATUS: none")
    assert got.why == (why if kept else None)


def test_labelled_summary_can_come_last():
    got = details(
        "PROOF: so a small team can host it\nWHY: A small team can host it.\n"
        "STATUS: other\nPEOPLE: NONE\n**SUMMARY:** Quill is out.\nIt is small."
    )
    assert (got.summary, got.status, got.opinions) == ("Quill is out. It is small.", None, None)
    assert got.why == "A small team can host it."
    with pytest.raises(NotEnoughContent):
        details("PROOF: NONE\nWHY: NONE\nSTATUS: other\nSUMMARY: NO_CONTENT")


def test_empty_cut_off_or_unasked_details_are_dropped():
    proof = "PROOF: so a small team can host it"
    got = details(f"Quill is out.\nWHY: NONE.\n{proof}\nSTATUS: maybe\nPEOPLE: Commenters say that")
    assert (got.why, got.status, got.opinions) == (None, None, None)
    assert details("Quill is out.\nPEOPLE: Commenters like it.", comments=()).opinions is None
    assert details("Quill is out.\nPEOPLE: Commenters say go to https://x.test now.").opinions is None


def test_details_do_not_rescue_a_story_without_content():
    with pytest.raises(NotEnoughContent):
        details("NO_CONTENT\nWHY: NONE\nPROOF: NONE\nSTATUS: none")


def test_a_copy_is_found_in_a_later_batch():
    items = [{**ITEMS[0], "id": i} for i in range(11)]
    first = json.dumps({"items": [{"id": i, "score": 60} for i in range(10)]})
    second = json.dumps({"items": [{"id": 10, "score": 60, "same_as": 3}]})
    got = CuratorAgent(FakeClient(first, second)).rank(profile_prompt="p", items=items)
    assert got[-1].same_as == 3


def test_one_failed_batch_keeps_the_others():
    items = [{**ITEMS[0], "id": i} for i in range(12)]
    limit = api_error(RateLimitError, 429, "rate_limit_exceeded")
    second = json.dumps({"items": [{"id": i, "score": 60} for i in (10, 11)]})
    models = 1 + len(LLM_MODEL_FALLBACKS)
    assert rank(*[limit] * models, second, items=items) == {10: 60, 11: 60}
    with pytest.raises(RateLimitError):
        rank(*[limit] * models * 2, items=items)


def test_curator_splits_long_lists():
    items = [{**ITEMS[0], "id": i} for i in range(25)]
    replies = [
        json.dumps({"items": [{"id": i, "score": i} for i in ids]})
        for ids in (range(10), range(10, 20), range(20, 25))
    ]
    assert len(rank(*replies, items=items)) == 25


@pytest.mark.parametrize(
    "reply, subject, intro",
    [
        ({"subject": "Big\nnews\r\n today", "intro": "Hi"}, "Big news today", "Hi"),
        ({"subject": None, "intro": ["x"]}, DEFAULT_SUBJECT, ""),
        ({}, DEFAULT_SUBJECT, ""),
    ],
)
def test_email_subject_is_always_one_usable_line(reply, subject, intro):
    content = EmailAgent(FakeClient(json.dumps(reply))).compose(profile_prompt="p", items=ITEMS)
    assert (content.subject, content.intro) == (subject, intro)


def test_curator_reads_kinds_and_links_between_stories():
    items = [{**ITEMS[0], "id": i} for i in range(5)]
    reply = {
        "items": [
            {"id": 0, "score": 80, "kind": "tool", "same_as": 1},  # not an earlier item
            {"id": 1, "score": 70, "kind": "news", "same_as": 0, "follows": None},
            {"id": 2, "score": 60, "kind": "poem", "same_as": 2, "already_sent": "S9"},
            {"id": 3, "score": 50, "kind": "research", "already_sent": "S1", "follows": "S2"},
            {"id": 4, "score": 40, "same_as": 77, "follows": "nothing"},
        ]
    }
    client = FakeClient(json.dumps(reply))
    sent = [{"id": 501, "title": "a"}, {"id": 502, "title": "b"}]
    got = CuratorAgent(client).rank(profile_prompt="p", items=items, sent=sent)
    assert [(s.kind, s.same_as, s.already_sent, s.follows) for s in got] == [
        ("tool", None, None, None),
        ("news", 0, None, None),
        (None, None, None, None),
        ("research", None, 501, 502),
        (None, None, None, None),
    ]


def test_long_text_keeps_its_start_middle_and_end():
    words = [f"word{i}" for i in range(10_000)]
    body = " ".join(["First.", *words[:5_000], "Halfway.", *words[5_000:], "Last."])

    text = _excerpt(body, 12_000)

    assert len(text) <= 12_000
    start, middle, end = text.split("\n\n[...]\n\n")
    assert start.startswith("First.") and "Halfway." in middle and end.endswith("Last.")
    assert len(start) > len(middle) and len(start) > len(end)
    # No word is cut in half.
    assert set(text.split()) <= {*words, "First.", "Halfway.", "Last.", "[...]"}


def test_text_within_the_limit_is_left_alone():
    assert _excerpt("a b " * 3_000, 12_000) == "a b " * 3_000
