"""The eval harness, with fake models."""
import json
from types import SimpleNamespace

import pytest

from app.agent import base as agent_base
from app.agent.curator_agent import KINDS
from app.agent.digest_agent import DigestAgent
from app.content import STATUS_LABELS
from tests.evals import compare as compare_module
from tests.evals import run_evals as run_evals_module
from tests.evals.judge import JUDGE_MODEL, SummaryJudge, _check_forbidden, _check_required
from tests.evals.pacing import DailyLimitNear, PacedClient
from tests.evals.run_evals import _load_cases

GOOD = {"faithfulness": 5, "informativeness": 5, "concision": 5, "no_hype": 5}


class FakeGroq:
    """Answers with `reply(model, messages)` and reports `left` requests."""

    def __init__(self, reply, left=1000, tokens=100):
        self.calls = []
        self.left = left

        def create(*, model, messages, **_):
            self.calls.append(model)
            self.left -= 1
            message = SimpleNamespace(content=reply(model, messages))
            response = SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(total_tokens=tokens),
            )
            headers = {"x-ratelimit-remaining-requests": str(self.left)}
            return SimpleNamespace(parse=lambda: response, headers=headers)

        completions = SimpleNamespace(with_raw_response=SimpleNamespace(create=create))
        self.chat = SimpleNamespace(completions=completions)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def paced(fake):
    clock = Clock()
    return PacedClient(fake, clock=clock, sleep=clock.sleep), clock


def test_cases_are_well_formed():
    cases = _load_cases()
    assert len(cases) == 28
    assert len({c["id"] for c in cases}) == 28
    for case in cases:
        assert case.get("decline") in (None, "may", "must"), case["id"]
        assert case["kind"] in KINDS, case["id"]
        assert case.get("status", "none") in ("none", *STATUS_LABELS), case["id"]
        if case.get("decline") == "must":
            continue
        assert case["required_facts"], case["id"]
        # A fact the article doesn't contain could never be met fairly.
        article = f"{case['source']} {case['title']} {case['body']}"
        for fact in case["required_facts"]:
            assert _check_required(article, [fact]) == 1.0, (case["id"], fact)


def test_three_key_facts_earn_full_marks():
    facts = ["alpha", "beta", "gamma", "delta", "epsilon"]
    assert _check_required("alpha beta gamma", facts) == 1.0
    assert _check_required("alpha", facts) == pytest.approx(1 / 3)
    assert _check_required("alpha", facts[:2]) == 0.5


def test_judge_uses_its_own_model_and_leaves_the_app_model_alone():
    fake = FakeGroq(lambda *_: json.dumps(GOOD))
    client, _ = paced(fake)
    case = _load_cases()[0]
    SummaryJudge(client).judge(case=case, summary="x")
    assert fake.calls == [JUDGE_MODEL]
    assert agent_base._active_model is None


def test_judge_retries_a_reply_without_valid_scores():
    replies = iter(['{"faithfulness": 9}', json.dumps(GOOD)])
    client, _ = paced(FakeGroq(lambda *_: next(replies)))
    score = SummaryJudge(client).judge(case=_load_cases()[0], summary="x")
    assert score.faithfulness == 5


def test_pinned_model_has_no_fallback():
    fake = FakeGroq(lambda *_: "A summary.")
    client, _ = paced(fake)
    DigestAgent(client, model="some/model").complete("x")
    assert fake.calls == ["some/model"]


@pytest.mark.parametrize(
    "decline, reply, total",
    [
        ("must", "NO_CONTENT", 100),
        ("must", "It explains five prompt mistakes.", 0),
        ("may", "NO_CONTENT", 100),
        (None, "NO_CONTENT", 0),
    ],
)
def test_declining_is_scored_without_the_judge(decline, reply, total):
    fake = FakeGroq(lambda *_: reply)
    client, _ = paced(fake)
    case = {**_load_cases()[0], "decline": decline}
    agent = DigestAgent(client, model="m")
    assert run_evals_module.score_case(agent, SummaryJudge(client), case).total == total
    assert fake.calls == ["m"]


def test_forbidden_terms_match_whole_words():
    assert _check_forbidden("The document has a maximum.", ["um"]) == []
    assert _check_forbidden("So, um, yes.", ["um"]) == ["um"]


def test_required_facts_ignore_how_numbers_are_written():
    assert _check_required("a 34\u2011billion model, 40\u202f% cheaper, 1312 users",
                           ["34 billion", "40%", "1,312"]) == 1.0


def test_calls_wait_for_the_token_limit():
    client, clock = paced(FakeGroq(lambda *_: "ok", tokens=4000))
    for _ in range(3):
        client.chat.completions.create(model="m", messages=[])
    assert clock.now == pytest.approx(60)  # 4000 tokens = half a minute's worth


def test_requests_are_kept_for_the_daily_run():
    client, _ = paced(FakeGroq(lambda *_: "ok", left=42))
    client.chat.completions.create(model="m", messages=[])
    client.chat.completions.create(model="m", messages=[])
    with pytest.raises(DailyLimitNear):
        client.chat.completions.create(model="m", messages=[])


def test_a_run_that_will_not_fit_stops_after_one_article(monkeypatch):
    fake = FakeGroq(
        lambda model, _: json.dumps(GOOD) if model == JUDGE_MODEL else "A summary.", left=60
    )
    monkeypatch.setattr(run_evals_module, "paced_client", lambda: paced(fake)[0])
    with pytest.raises(DailyLimitNear):
        run_evals_module.run_evals()
    assert len(fake.calls) == 2


def _compare(monkeypatch, scores):
    def reply(model, messages):
        if model != JUDGE_MODEL:
            return f"Summary by {model}."
        candidate = "Summary by big." in messages[1]["content"]
        return json.dumps(scores["big" if candidate else "small"])

    monkeypatch.setattr(compare_module, "paced_client", lambda: paced(FakeGroq(reply))[0])
    return compare_module.compare("small", "big")


def test_compare_finds_a_clearly_better_model(monkeypatch):
    result = _compare(monkeypatch, {"small": {**GOOD, "faithfulness": 1}, "big": GOOD})
    assert result["n_cases"] == 28
    assert result["mean_difference"] == 16.2
    assert result["candidate_is_better"]


def test_compare_does_not_switch_on_a_tie(monkeypatch):
    result = _compare(monkeypatch, {"small": GOOD, "big": GOOD})
    assert result["ties"] == 28
    assert not result["candidate_is_better"]
