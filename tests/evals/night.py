"""Temporary: the full test on the default model, then live stories."""
import json, logging, time
from app.agent import DigestAgent
from app.content import has_enough_text
from app.scrapers.hackernews import HackerNewsScraper, top_comments
from app.services.process_anthropic import html_to_markdown
from tests.evals import run_evals as R
from tests.evals.judge import SummaryJudge
logging.basicConfig(level=logging.INFO)
M = "openai/gpt-oss-20b"
client = R.paced_client()
agent, judge = DigestAgent(client, model=M), SummaryJudge(client)
complete, asked = agent.complete, 0
def spy(prompt, parse=str):
    def p(t):
        print("CHECK RAW", repr(t)); return parse(t)
    return complete(prompt, parse=p)
agent.complete = spy
scores, failed, started = [], [], time.time()
try:
    for c in R._load_cases():
        s = R.score_case(agent, judge, c)
        scores.append(s) if s else failed.append(c["id"])
        print("CHECK CASE", c["id"], s and (s.total, s.faithfulness, s.wrong_label))
except R.DailyLimitNear as e:
    print("CHECK stop", e, client.remaining)
print("RESULT " + json.dumps(R._build_report(scores, started, failed, M)))
EXTRA = [("Orrin 3 preview", "Kestrel Labs today showed Orrin 3, a 30-billion-parameter coding model. In our own tests it fixes 61% of real bug reports, up from 44% for Orrin 2. Twelve partner companies are testing it now. We plan to open the API to everyone in April, and the price is not decided. Orrin 2 stays available until then."),
 ("Introducing Fathom Notes for desktop", "Fathom Notes for desktop turns meetings into searchable notes on your own computer, without sending audio to a server. It works in 11 languages and keeps recordings encrypted. You can join the waitlist from today. The first invitations go out in the summer, and the app will cost 8 dollars a month.")]
for t, b in EXTRA:
    print("CHECK EXTRA", t, agent.summarize(title=t, body=b, source="Company blog", kind="news"))
n = 0
for a in HackerNewsScraper().get_articles(hours=72):
    body = html_to_markdown(a.raw_html) or ""
    if not has_enough_text(body): continue
    talk = top_comments(a.discussion_url)
    print("CHECK LIVE", a.title, a.discussion_url, [t[:500] for t in talk])
    try: print("CHECK KEPT", agent.summarize(title=a.title, body=body, source="Web page shared on Hacker News", kind="news", comments=talk))
    except Exception as e: print("CHECK FAILED", repr(e)[:300])
    n += 1
    if n == 2: break
print("CHECK left", client.remaining)
