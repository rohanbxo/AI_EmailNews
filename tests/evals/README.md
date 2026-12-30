# Summary quality evals

Hand-crafted evaluation harness for the digest agent. Runs the agent against
a fixed set of articles and grades the output with an LLM-as-judge plus
deterministic checks.

## Why this exists

Prompt/model changes are the easiest thing to ship without noticing you broke
something. This suite catches regressions before they hit the daily email:

- **CI-gated:** [`.github/workflows/evals.yml`](../../.github/workflows/evals.yml) runs on any PR that touches `app/agent/**` or `app/services/process_digest.py`. Fails the PR if the composite score drops below `EVAL_PASS_THRESHOLD` (default 55/100).
- **Visible:** results are published as a PR comment and available at [`/evals`](https://ai-news-web-5lhy.onrender.com/evals) on the live site.

## What we measure

Each candidate summary is scored on four LLM-judged axes (1-5) and two deterministic checks:

| Axis | What it catches |
|---|---|
| **faithfulness** | Hallucinated facts, invented numbers. |
| **informativeness** | Misses the main point or the figures that carry it. |
| **concision** | More than 3 short sentences, padding, setup details. |
| **no_hype** | Avoids "revolutionary", "game-changing", etc. |
| **required_facts** | Expected key terms present (deterministic substring). 3 earn full marks. |
| **forbidden_terms** | Any listed forbidden term appearing costs 15 points each. |

Composite score = `70% × normalized_llm_avg + 30% × required_facts_recall − 15 × forbidden_hits`.

## The dataset

[`data/cases.json`](data/cases.json). Each case has a specific purpose — from
faithful-numbers-preservation to adversarial-empty-content. Add cases when
you find real-world failures. Format:

```json
{
  "id": "unique-slug",
  "purpose": "what regression this case is designed to catch",
  "source": "Anthropic blog",
  "kind": "news, tool or research, as the ranking step would say",
  "title": "...",
  "body": "the article body — long enough that summarization is non-trivial",
  "required_facts": ["term", "A OR B (either is fine)", ...],
  "forbidden_terms": ["revolutionary", ...]
}
```

`"status"` is the label the story should get: `released`, `announced`, `unconfirmed`
or `none`. Wrong ones are listed in the report and don't change the score. Leave it
out when the article is unclear.

Some sources have nothing to summarize, and there the right answer is to decline.
`"decline": "must"` marks those: declining scores 100, and a summary scores 0,
because it can only be invented. With `"decline": "may"`, declining scores 100 and
a summary is judged as usual. Declining any other article scores 0.

## Judge design

1. **Independent judge:** `qwen/qwen3.8-27b` grades the summaries and never
   writes them, because models tend to favour their own writing (Zheng et al.
   2023). Change it with `EVAL_JUDGE_MODEL`. It is a preview model on Groq, so
   it may disappear. If it does, the evals fail instead of falling back to a
   model under test.
2. **The judge sees what the summarizer saw:** the publisher and title as well
   as the text.
3. **No invented scores:** a reply without four valid scores is retried, then
   the case is reported as not scored. More than 2 such cases fail the run.
4. **Deterministic side-checks:** `required_facts` and `forbidden_terms` are
   plain text matches, no LLM. Forbidden terms match whole words.

Scores from before 28 December 2026 used 6 cases and the same model as judge,
so they can't be compared with newer ones.

## Running locally

```bash
# One-off
uv run python -m tests.evals.run_evals

# CI-style, exit 1 on regression
EVAL_PASS_THRESHOLD=55 uv run python -m tests.evals.run_evals --check

# Machine-readable
uv run python -m tests.evals.run_evals --json > report.json
```

The latest report is written to `tests/evals/latest.json`, which the web
app reads for the `/evals` route.

## Comparing two models

```bash
uv run python -m tests.evals.compare openai/gpt-oss-20b openai/gpt-oss-120b
```

Or run the **Summary quality evals** workflow by hand and fill in
`compare_with`. Both models summarize the same articles and the same judge
grades them. The candidate only counts as better when the 95% interval of the
difference is above zero.

Result on 29 December 2026 ([comparison.json](comparison.json)): `gpt-oss-20b`
scored 92.4 and `gpt-oss-120b` 93.1. The difference of 0.7 has an interval of
-1.4 to 3.2, so the default stays `gpt-oss-20b`.

## Cost and limits

A run makes 28 calls to the model under test and up to 26 to the judge. Groq lists
10 requests and 8,000 tokens a minute, and 100 requests a day, for each model,
and the daily email shares them. `pacing.py` spaces the calls out and stops
when 40 requests are left for the day, so a run takes several minutes and only
one or two fit in a day.

## Known limitations

- **Invented articles:** the cases are written for the test, mostly about made-up
  companies, so a model can't answer from memory. Real articles are messier and
  often longer. Add real failures you spot in the daily digest.
- **One run per case:** the scores move a little between runs. Trust the interval,
  not a small difference in the average.
- **English-only:** all cases are English AI news; the judge prompt is too.
