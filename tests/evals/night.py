"""Temporary: try the new lines on a few cases and live stories."""
import logging
from app.agent import DigestAgent, NotEnoughContent
from app.content import has_enough_text
from app.scrapers.hackernews import HackerNewsScraper, top_comments
from app.services.process_anthropic import html_to_markdown
from tests.evals import run_evals as R
logging.basicConfig(level=logging.INFO)
client = R.paced_client()
agent = DigestAgent(client, model="openai/gpt-oss-20b")
raw = []
complete = agent.complete
def spy(prompt, parse=str):
    def p(t):
        raw.append(t); return parse(t)
    return complete(prompt, parse=p)
agent.complete = spy
def show(name, **kw):
    try: r = agent.summarize(**kw)
    except NotEnoughContent: print("CHECK", name, "| declined"); return
    except Exception as e: print("CHECK", name, "| FAILED", repr(e)[:200]); return
    print("CHECK", name, "|", repr(raw[-1]), "| KEPT", r)
IDS = ("release-numbers-1", "unconfirmed-report", "regulation", "deprecation-dates", "negative-result", "marketing-heavy", "short-but-real", "survey-percentages")
for c in R._load_cases():
    if c["id"] in IDS: show(c["id"], title=c["title"], body=c["body"], source=c["source"], kind=c["kind"])
n = 0
for a in HackerNewsScraper().get_articles(hours=72):
    body = html_to_markdown(a.raw_html) or ""
    if not has_enough_text(body): continue
    talk = top_comments(a.discussion_url)
    print("CHECK LIVE", a.title, a.discussion_url, len(talk), [t[:300] for t in talk])
    show(a.title, title=a.title, body=body, source="Web page shared on Hacker News", kind="news", comments=talk)
    n += 1
    if n == 3: break
print("CHECK left", client.remaining)
