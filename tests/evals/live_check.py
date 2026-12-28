import json, logging, sys
from app import config
from app.agent import CuratorAgent, base
from app.content import has_enough_text
from app.profiles import USER_PROFILE
from app.scrapers import *
from app.services.process_anthropic import html_to_markdown
logging.basicConfig(level=logging.INFO)
sent = json.load(open("tests/evals/sent_tmp.json"))
names = {s["id"]: s["title"] for s in sent}
items = []
for name, s in (("hackernews", HackerNewsScraper()), ("github", GitHubTrendingScraper()), ("latentspace", LatentSpaceScraper()), ("huggingface", HuggingFaceScraper()), ("openai", OpenAIScraper())):
    for a in s.get_articles(hours=72)[:16]:
        body = html_to_markdown(a.raw_html) or a.summary or ""
        items.append({"id": len(items), "source_type": name, "title": a.title, "summary": " ".join(body[:4000].split())})
print("CHECK items", len(items))
for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
    base._active_model = model
    agent = CuratorAgent()
    agent.client = agent.client.with_options(max_retries=6)
    try:
        got = agent.rank(profile_prompt=USER_PROFILE.as_prompt(), items=items[:40], sent=sent)
    except Exception as e:
        print("CHECK", model, "failed", repr(e)[:300]); continue
    print("CHECK MODEL", base._active_model, len(got), "of", len(items[:40]))
    for g in got:
        t = items[g.id]
        x = ""
        if g.same_as is not None: x += " | SAME AS " + items[g.same_as]["title"][:60]
        if g.already_sent: x += " | SENT " + names[g.already_sent][:60]
        if g.follows: x += " | FOLLOWS " + names[g.follows][:60]
        print("CHECK", g.score, g.kind, t["source_type"], t["title"][:75], x)
