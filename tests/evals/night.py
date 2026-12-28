"""Temporary: ranking on 20b, one long article, then old and new summaries on 120b."""
import json, logging, time
from types import SimpleNamespace
from app.agent import CuratorAgent, DigestAgent, base
from app.profiles import USER_PROFILE
from app.scrapers import GitHubTrendingScraper, HackerNewsScraper, HuggingFaceScraper, LatentSpaceScraper, OpenAIScraper
from app.services.process_anthropic import html_to_markdown
from tests.evals import run_evals as R
from tests.evals.compare import compare_reports
from tests.evals.judge import SummaryJudge
from app.agent.digest_agent import _excerpt
logging.basicConfig(level=logging.INFO)
BIG = "openai/gpt-oss-120b"

def ranking():
    sent = json.load(open("tests/evals/sent_tmp.json")); names = {s["id"]: s["title"] for s in sent}
    items, longest = [], ("", "")
    for name, s in (("hackernews", HackerNewsScraper()), ("github", GitHubTrendingScraper()), ("latentspace", LatentSpaceScraper()), ("huggingface", HuggingFaceScraper()), ("openai", OpenAIScraper())):
        for a in s.get_articles(hours=72)[:16]:
            body = html_to_markdown(a.raw_html) or a.summary or ""
            if len(longest[1]) < len(body) < 60000: longest = (a.title, body)
            items.append({"id": len(items), "source_type": name, "title": a.title, "summary": " ".join(body[:4000].split())})
    items = items[:40]
    base._active_model = "openai/gpt-oss-20b"
    agent = CuratorAgent(); agent.client = agent.client.with_options(max_retries=4)
    got = agent.rank(profile_prompt=USER_PROFILE.as_prompt(), items=items, sent=sent)
    print("CHECK IDS missing", sorted(set(range(len(items))) - {g.id for g in got}))
    print("CHECK RANK", base._active_model, len(got), "of", len(items))
    for g in got:
        x = ""
        if g.same_as is not None: x += " | SAME AS " + items[g.same_as]["title"][:60]
        if g.already_sent: x += " | SENT " + names[g.already_sent][:60]
        if g.follows: x += " | FOLLOWS " + names[g.follows][:60]
        print("CHECK", g.score, g.kind, items[g.id]["source_type"], items[g.id]["title"][:75], x)
    return longest

long_real = None
try: long_real = ranking()
except Exception as e: print("CHECK RANK failed", repr(e)[:400])

client = R.paced_client()
new = DigestAgent(client, model=BIG)
cases = R._load_cases(); judge = SummaryJudge(client); started = time.time()
olds = json.load(open("tests/evals/old_tmp.json"))
class Old:
    model = "old prompt"
    def summarize(self, *, title, **_):
        s = olds[next(c["id"] for c in cases if c["title"] == title)]
        if s == "(declined)": raise R.NotEnoughContent(title)
        return SimpleNamespace(summary=s)
res = {"old": [], "new": []}; failed = []
for case in cases:
    try:
        pair = {"new": R.score_case(new, judge, case), "old": R.score_case(Old(), judge, case)}
    except R.DailyLimitNear as e:
        print("CHECK stopping early", e); break
    if all(pair.values()):
        for k, v in pair.items(): res[k].append(v)
    else: failed.append(case["id"])
reports = {k: R._build_report(v, started, failed, model=m) for (k, v), m in zip(res.items(), ("old prompt", BIG))}
print("RESULT " + json.dumps(compare_reports(reports["old"], reports["new"])))
