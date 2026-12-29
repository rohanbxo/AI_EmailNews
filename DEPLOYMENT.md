# Deployment — Free Stack

Run the daily digest entirely for free with:

| Component | Provider | Cost |
| --- | --- | --- |
| LLM | Groq (`openai/gpt-oss-20b`) | Free tier, no billing |
| Database | Neon (Postgres) | Free, 0.5 GB, doesn't expire |
| Scheduler | GitHub Actions cron | Free, 2000 min/mo (public repo) |
| Email | Gmail SMTP | Free |

---

## 1. Get a Groq API key

1. Open https://console.groq.com and sign up (email or Google login)
2. Go to **API Keys** → **Create API Key**
3. Copy the key (starts with `gsk_...`)

No credit card. No billing setup. The free tier is rate-limited per model; see your current limits at https://console.groq.com/settings/limits.

If you prefer Gemini or OpenAI, set `GEMINI_API_KEY` or `OPENAI_API_KEY` instead, and set `LLM_MODEL` to one of that provider's models (the default is a Groq model). The first key found is used, in the order Groq → Gemini → OpenAI.

## 2. Create a Neon Postgres database

1. Open https://neon.tech and sign up (GitHub login is fastest)
2. Create a new project. Region: pick one near you.
3. From the project dashboard, copy the **Connection string** — it looks like
   `postgresql://user:pass@ep-xxx.neon.tech/neondb?sslmode=require`.
4. That's your `DATABASE_URL`.

## 3. Get a Gmail App Password

Required because Gmail SMTP doesn't accept your normal password.

1. Enable 2-Step Verification on your Google account: https://myaccount.google.com/security
2. Open https://myaccount.google.com/apppasswords
3. Create an app password (name it "AI News"). Copy the 16-char password.
4. That's your `APP_PASSWORD`. `MY_EMAIL` is the Gmail address itself.

## 4. Push this repo to GitHub

```powershell
git init
git add .
git commit -m "Initial commit"
gh repo create ai-news-aggregator --public --source=. --push
# or create the repo on github.com and push the usual way
```

A **public** repo gets 2000 free Actions minutes/month — plenty.
A private repo gets 500/month — also enough for a daily run.

## 5. Add secrets to the GitHub repo

In the repo on github.com: **Settings → Secrets and variables → Actions → New repository secret**. Add:

| Name | Value |
| --- | --- |
| `GROQ_API_KEY` | from step 1 |
| `GEMINI_API_KEY` or `OPENAI_API_KEY` | *(optional)* instead of `GROQ_API_KEY`, see step 1 |
| `DATABASE_URL` | from step 2 |
| `MY_EMAIL` | your Gmail address |
| `APP_PASSWORD` | from step 3 |
| `HEALTHCHECK_URL` | *(optional)* see [Get told when a run is missed](#get-told-when-a-run-is-missed) |
| `WEBSHARE_USERNAME` | *(optional)* Webshare proxy username |
| `WEBSHARE_PASSWORD` | *(optional)* Webshare proxy password |

Optionally also set repo **Variables** (same settings page, "Variables" tab) to tune behavior without editing code:

| Variable | Default |
| --- | --- |
| `LLM_MODEL` | `openai/gpt-oss-20b` |
| `LLM_MODEL_FALLBACKS` | `openai/gpt-oss-20b,openai/gpt-oss-120b,qwen/qwen3.8-27b` |
| `DIGEST_LOOKBACK_HOURS` | `72` |
| `EMAIL_TOP_N` | `10` |
| `MIN_SCORE` (0-100, weaker stories are dropped) | `50` |
| `MAX_PER_SOURCE` (stories from one source per email) | `3` |

## 6. Initialize the database tables

The daily pipeline auto-creates tables on first run. To initialize them by hand:

```powershell
# locally, with DATABASE_URL pointed at Neon
uv run python -m app.database.create_tables
```

## 7. Trigger the first run

In the repo: **Actions → Daily AI News Digest → Run workflow**. After ~2 minutes you should get an email.

After that, it runs automatically every day at 13:00 UTC. GitHub often starts scheduled runs hours late, so the pipeline looks back 72 hours and skips what it already has. Change the schedule by editing the `cron:` line in `.github/workflows/daily.yml`.

### Get told when a run is missed

GitHub can delay or skip scheduled runs, and it [switches them off](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/disable-and-enable-workflows) in a public repo after 60 days without activity. It emails you about a failed run, but not about one that never started.

To catch that, create a free check at https://healthchecks.io with a period of 1 day and a grace time of 12 hours, and add its ping URL as the `HEALTHCHECK_URL` secret. The pipeline pings it after each good run, and you get an email when a ping is missing. If the schedule was switched off, turn it back on in **Actions → Daily AI News Digest → Enable workflow**.

---

## Running locally

```powershell
Copy-Item app\example.env .env
# edit .env with your Groq key, Neon URL, Gmail creds
uv sync
uv run python -m app.database.check_connection
uv run python -m app.database.create_tables
uv run python main.py
```

---

## Troubleshooting

- **`No LLM key found`** — set `GROQ_API_KEY` (or `GEMINI_API_KEY` / `OPENAI_API_KEY`) in the env/secrets.
- **`model_decommissioned` or `model_not_found` from Groq** — model names change. Check https://console.groq.com/docs/models and update `LLM_MODEL`. The pipeline tries each model in `LLM_MODEL_FALLBACKS` when Groq has removed or retired one, so this only fails once all of them are gone.
- **`rate_limit_exceeded` from Groq** — you've hit the free-tier limit for that model. The retry logic in `BaseAgent` handles short bursts; if it keeps happening, lower `EMAIL_TOP_N` or switch `LLM_MODEL` to another model.
- **No email arrives** — confirm `APP_PASSWORD` is a Gmail App Password, not your normal password, and that 2FA is on for the Google account.
- **`SSL connection has been closed unexpectedly`** — make sure your Neon `DATABASE_URL` includes `?sslmode=require` (Neon URLs usually do by default).
- **No YouTube transcripts** — GitHub Actions IPs are data-center ranges, which YouTube usually blocks. A video without a transcript is summarized from its description only when the description says something real. Otherwise the email lists it as a link. Webshare residential proxy credentials can bring transcripts back.
- **"No new AI stories today"** — the run worked, but there was nothing worth sending.
- **Empty digest emails** — usually means no new source items in the last 72h. Increase `DIGEST_LOOKBACK_HOURS` to verify.

---

## Deploy the public archive site (optional)

The repo ships with a small FastAPI archive at [app/web/main.py](app/web/main.py). Deploy it so you have a live URL to share (resume, portfolio, interviews).

**On Render (free tier):**

1. Push the repo to GitHub if you haven't already.
2. In Render dashboard: **New → Blueprint** → connect the repo. Render reads [render.yaml](render.yaml).
3. It provisions a web service called `ai-news-web`.
4. In the service's **Environment** tab, add one secret: `DATABASE_URL` — same Neon connection string you used for the cron.
5. First deploy takes ~2 minutes. You get a URL like `https://ai-news-web.onrender.com`.

**Cold-start caveat:** Render's free tier sleeps the service after 15 minutes of no traffic. The first visitor after a sleep waits ~15-30 seconds. Subsequent visits are instant. Fine for a portfolio link.

**Alternative hosts:**
- **Fly.io** — free tier doesn't sleep; needs a `fly.toml` (not included).
- **Vercel** — works for Python serverless but adds complexity for SQL connections.
- **Railway** — $5/mo, no sleep; uses the included [Procfile](Procfile).
- **Self-host** — just `uvicorn app.web.main:app --host 0.0.0.0 --port 8000` behind nginx.

## Alternative cron: Render instead of GitHub Actions

The `cron` block in `render.yaml` is commented out by default — GitHub Actions is the recommended scheduler because Render's free Postgres expires after 30 days. If you'd rather run the daily pipeline on Render, uncomment that block and add the same secrets the GitHub workflow uses.
