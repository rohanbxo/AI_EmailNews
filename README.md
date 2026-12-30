# AI News Aggregator

A daily personalized AI news digest. It collects posts from five AI blogs and newsletters, Hacker News, GitHub Trending and a set of YouTube channels, ranks them against your interests, summarizes the best ones with an LLM, merges stories covered by more than one source, and emails you the top items. A small FastAPI site publishes the archive.

Runs on a **fully free stack**: Groq (`openai/gpt-oss-20b`) + Neon Postgres + GitHub Actions + Gmail SMTP, with the web app hosted on Render free tier.

- **Sources:** Anthropic, OpenAI, Hugging Face, Import AI, Latent Space, popular AI stories on Hacker News, AI repositories on GitHub Trending, and configurable YouTube channels
- **Pipeline:** scrape → markdown/transcripts → rank → summarize → semantic dedup → email
- **Model fallback:** if Groq retires the primary model, or its daily limit is used up, the next one in the chain is tried
- **Failures are visible:** a source that cannot be read is named in the email and on the Actions run page, and a failed step marks the run as failed without stopping the email
- **Personalized:** ranking uses your interest profile in [app/profiles/user_profile.py](app/profiles/user_profile.py)
- **Public archive site:** FastAPI + Jinja2 at [app/web/](app/web/), reuses the same DB
- **No duplicates:** the ranking step spots the same story from two sources before anything is summarized, and sentence embeddings catch what it misses
- **Summaries that fit the story:** news, tools and research get different points, and a follow-up links to the earlier story it continues
- **Out now or only a rumor:** a label says when something can be used today, is only announced or is unconfirmed
- **What people think:** one line on the Hacker News comments, with a link to them

See [project.md](project.md) for the architecture overview and [DEPLOYMENT.md](DEPLOYMENT.md) for the free-tier deployment walkthrough.

## Quick start (local)

```powershell
uv sync
Copy-Item app\example.env .env
# edit .env with your Groq key, Postgres URL, Gmail App Password
uv run python -m app.database.create_tables
uv run python main.py                                    # run the pipeline
uv run uvicorn app.web.main:app --reload --port 8000     # browse the archive
```

Then open http://localhost:8000.

## Web archive

A small FastAPI app at [app/web/main.py](app/web/main.py) publishes past digests as a browsable site:

- `/` — today's digest
- `/archive` — paginated list of past digests grouped by day
- `/digest/{id}` — one story, with a link to the original article
- `/evals` — latest summary-quality report

It's read-only and reuses the same Neon Postgres database. Deploy it to Render free tier with the included [render.yaml](render.yaml) — see [DEPLOYMENT.md](DEPLOYMENT.md) for the walkthrough.

## Summary quality evals

28 test articles are summarized, then scored by a different model (`qwen/qwen3.8-27b`) plus fixed checks for required facts and forbidden terms. Pull requests that change the agents or the digest step run the suite and fail below 55/100.

Latest results, 29 December 2026 ([full comparison](tests/evals/comparison.json)):

| Measure | `gpt-oss-20b` (default) | `gpt-oss-120b` |
|---|---|---|
| Average score | 92.4 / 100 | 93.1 / 100 |
| Lowest case | 72.5 | 82.5 |
| Faithfulness | 4.82 / 5 | 4.64 / 5 |
| Informativeness | 3.71 / 5 | 3.82 / 5 |
| Concision | 4.93 / 5 | 4.96 / 5 |
| No hype | 5 / 5 | 5 / 5 |

The larger model is not clearly better: the difference of 0.7 points has a 95% interval of -1.4 to 3.2. The smaller model's lowest score is a summary that stopped mid-sentence, and the app now asks again when that happens. Since labels were added on 30 December, the default model scores 92.2, with 4.61 for faithfulness, and got 22 of 24 labels right. Both misses were a missing label. The articles are written for the test, so real ones may score differently. See [tests/evals/README.md](tests/evals/README.md) for the method.

## Customize

- **Your interests** — edit `USER_PROFILE` in [app/profiles/user_profile.py](app/profiles/user_profile.py)
- **YouTube channels** — edit `YOUTUBE_CHANNELS` in [app/config.py](app/config.py)
- **How many items in the email** — `EMAIL_TOP_N` in `.env`
- **How picky it is** — `MIN_SCORE` drops weak stories, `MAX_PER_SOURCE` limits each source
- **Schedule** — `cron:` line in [.github/workflows/daily.yml](.github/workflows/daily.yml)
- **LLM model / provider** — `LLM_MODEL` and `LLM_MODEL_FALLBACKS` in `.env`. The provider is the first API key found: Groq, then Gemini, then OpenAI

## License

MIT, see [LICENSE](LICENSE).
