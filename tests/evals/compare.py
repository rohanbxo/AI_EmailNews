"""Compare models on the same articles, with the same judge.

Usage:
    uv run python -m tests.evals.compare openai/gpt-oss-20b openai/gpt-oss-120b

The first model is the current one. The second is only called better when the
95% interval of the difference between them is above zero, so a lucky run is
not enough. Results go to `tests/evals/comparison.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from app.agent.digest_agent import DigestAgent
from tests.evals.judge import JUDGE_MODEL, CaseScore, SummaryJudge
from tests.evals.pacing import DailyLimitNear
from tests.evals.run_evals import _build_report, _load_cases, paced_client, score_case

COMPARISON_PATH = Path(__file__).parent / "comparison.json"

log = logging.getLogger(__name__)


def difference_interval(differences: List[float], rounds: int = 10_000) -> Tuple[float, float]:
    """95% bootstrap interval for the mean difference, resampling articles."""
    rng = random.Random(0)
    means = sorted(
        statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(rounds)
    )
    return means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def compare(current: str, candidate: str) -> dict:
    if JUDGE_MODEL in (current, candidate):
        raise SystemExit(f"{JUDGE_MODEL} can't judge itself. Set EVAL_JUDGE_MODEL to another model.")
    client = paced_client()
    judge = SummaryJudge(client)
    agents = {m: DigestAgent(client, model=m) for m in (current, candidate)}
    scores: Dict[str, List[CaseScore]] = {current: [], candidate: []}
    failed: List[str] = []
    started = time.time()

    # Both models do one article before the next, so stopping early still
    # leaves a fair comparison. An article counts only if both were scored.
    for case in _load_cases():
        try:
            pair = {m: score_case(agent, judge, case) for m, agent in agents.items()}
        except DailyLimitNear as e:
            log.warning("Stopping early: %s", e)
            break
        if all(pair.values()):
            for m, score in pair.items():
                scores[m].append(score)
        else:
            failed.append(case["id"])

    reports = {m: _build_report(s, started, failed, model=m) for m, s in scores.items()}
    differences = [b.total - a.total for a, b in zip(scores[current], scores[candidate])]
    low, high = difference_interval(differences)
    return {
        "current": current,
        "candidate": candidate,
        "judge": JUDGE_MODEL,
        "n_cases": len(differences),
        "mean_difference": round(statistics.mean(differences), 1),
        "interval_95": [round(low, 1), round(high, 1)],
        "candidate_wins": sum(d > 0 for d in differences),
        "current_wins": sum(d < 0 for d in differences),
        "ties": sum(d == 0 for d in differences),
        "candidate_is_better": low > 0,
        "reports": reports,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("current")
    parser.add_argument("candidate")
    args = parser.parse_args()

    result = compare(args.current, args.candidate)
    COMPARISON_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps(result))
    for model, report in result["reports"].items():
        print(model, report["avg_total"], report["per_axis"])


if __name__ == "__main__":
    main()
