"""LLM-as-judge for digest summaries.

Scores a candidate summary on four axes, each 1-5:
  - faithfulness: no invented facts; every claim is supported by the source.
  - informativeness: gives the main point and the one or two figures that carry it.
  - concision: 2-3 short sentences, about 60 words, no padding.
  - no_hype: avoids marketing language ("revolutionary", "game-changing").

Plus two deterministic checks that don't need an LLM:
  - required_facts: fraction of expected key terms present (case-insensitive substring).
  - forbidden_terms: any forbidden term appearing costs the case.

The judge is a different model from the ones being tested (JUDGE_MODEL), because
models tend to favour their own writing (see Zheng et al. 2023, "Judging
LLM-as-a-Judge"). It is pinned: if it is retired, the evals stop instead of
quietly falling back to a model that is under test.
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.agent.base import BaseAgent, _parse_json_object


log = logging.getLogger(__name__)

# Not one of the models we would send emails with.
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL") or "qwen/qwen3.8-27b"

AXES = ("faithfulness", "informativeness", "concision", "no_hype")


_JUDGE_PROMPT = """You are grading a news-digest summary.

SOURCE ARTICLE:
---
Published by: {source}
Title: {title}

{body}
---

CANDIDATE SUMMARY:
---
{summary}
---

First list the problems: each claim the source does not support, each important
fact that is missing, and each sentence that adds nothing. Then score the
CANDIDATE SUMMARY on each axis (integer 1-5) and give one short sentence of
reasoning per axis.

On every axis, 5 = no problem found, 4 = one minor problem, 3 = one serious or
several minor problems, 2 = several serious problems, 1 = fails.

Axes:
- faithfulness: every claim in the summary is supported by the source, including its title and publisher. A wrong number, a wrong subject or a rumor told as fact is serious. So is a "Why it matters" or a label that the source does not back.
- informativeness: gives the main point of the source, why it matters, and the one or two figures or caveats that carry it. It is written to be short, so a missing detail is a problem only if a reader would be misled without it. If the source itself has little information, a summary that says so is a 5.
- concision: at most 3 short sentences and about 60 words. A "Why it matters" sentence may come on top if it adds something. No filler, setup details, lists of figures, or remarks on what the source lacks.
- no_hype: avoids marketing language ("revolutionary", "unprecedented", "game-changing").

Return strict JSON of the form:
{{"problems": ["..."], "faithfulness": <int>, "informativeness": <int>, "concision": <int>, "no_hype": <int>,
  "notes": {{"faithfulness": "...", "informativeness": "...", "concision": "...", "no_hype": "..."}}}}
"""


@dataclass
class CaseScore:
    case_id: str
    faithfulness: int
    informativeness: int
    concision: int
    no_hype: int
    required_facts_hit: float  # 0..1
    forbidden_terms_hit: List[str]
    notes: Dict[str, str] = field(default_factory=dict)
    summary_text: str = ""

    @classmethod
    def for_decision(cls, case_id: str, *, right: bool, summary: Optional[str]) -> "CaseScore":
        """Full or no marks for whether to summarize at all, without asking the judge."""
        n = 5 if right else 1
        return cls(case_id, n, n, n, n, float(right), [], summary_text=summary or "(declined)")

    @property
    def llm_avg(self) -> float:
        return (self.faithfulness + self.informativeness + self.concision + self.no_hype) / 4.0

    @property
    def total(self) -> float:
        """Composite 0-100: 70% LLM axes (avg 1-5 -> 0-70), 30% required-facts."""
        llm_component = ((self.llm_avg - 1) / 4) * 70  # 1->0, 5->70
        facts_component = self.required_facts_hit * 30
        penalty = 15 * len(self.forbidden_terms_hit)
        return max(0.0, llm_component + facts_component - penalty)


class SummaryJudge(BaseAgent):
    system_prompt = (
        "You are a strict, calibrated evaluator of news-digest summaries. "
        "You never invent scores; you ground every judgment in the source text."
    )
    temperature = 0.0

    def __init__(self, client: Any = None, *, model: Optional[str] = None):
        super().__init__(client, model=model or JUDGE_MODEL)

    def judge(self, *, case: dict, summary: str) -> CaseScore:
        prompt = _JUDGE_PROMPT.format(
            source=case["source"], title=case["title"], body=case["body"], summary=summary
        )
        data = self._chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            parse=_parse_scores,
        )
        notes = data.get("notes")
        return CaseScore(
            case_id=case["id"],
            **{axis: data[axis] for axis in AXES},
            required_facts_hit=_check_required(summary, case.get("required_facts", [])),
            forbidden_terms_hit=_check_forbidden(summary, case.get("forbidden_terms", [])),
            notes=notes if isinstance(notes, dict) else {},
            summary_text=summary,
        )


def _parse_scores(text: str) -> dict:
    """A reply without four whole scores from 1 to 5 is a ValueError, so it is retried."""
    data = _parse_json_object(text)
    for axis in AXES:
        value = data.get(axis)
        if type(value) is not int or not 1 <= value <= 5:
            raise ValueError(f"Judge gave no valid score for {axis}: {value!r}")
    return data


# A short summary can't hold every key fact, so this many earn full marks.
FACTS_NEEDED = 3

# Models like to write "SWE‑bench" and "82.1 %" with special hyphens and spaces.
_HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")


def _normalize(text: str) -> str:
    """Lower-case, with plain hyphens and single plain spaces."""
    text = unicodedata.normalize("NFKC", text.translate(_HYPHENS))
    return " ".join(text.lower().split())


def _squash(text: str) -> str:
    """Also drop spaces, hyphens and commas: "34-billion", "34 billion", "40 %", "1,312"."""
    return re.sub(r"[\s,-]", "", _normalize(text))


def _check_required(summary: str, expected: List[str]) -> float:
    if not expected:
        return 1.0
    s = _squash(summary)
    hits = 0
    for e in expected:
        # "A OR B" -> pass if either substring is present
        alternatives = [_squash(a) for a in e.split(" OR ")]
        if any(a in s for a in alternatives):
            hits += 1
    return min(1.0, hits / min(len(expected), FACTS_NEEDED))


def _check_forbidden(summary: str, forbidden: List[str]) -> List[str]:
    s = _normalize(summary)
    # Whole words only: "um" is not in "document".
    return [f for f in forbidden if re.search(rf"(?<!\w){re.escape(_normalize(f))}(?!\w)", s)]
