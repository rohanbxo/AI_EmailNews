import logging
from app.agent import DigestAgent, NotEnoughContent, base
from app.scrapers.base import BaseScraper
from app.services.process_anthropic import html_to_markdown
from app.scrapers import HackerNewsScraper
logging.basicConfig(level=logging.INFO)
base._active_model = "openai/gpt-oss-120b"
f = BaseScraper()
hn = {a.title: a for a in HackerNewsScraper().get_articles(hours=96)}
jobs = [(r, "tool", "README of a trending GitHub repository", f._fetch_html("https://github.com/" + r)) for r in ("opendatalab/MinerU", "google-gemini/demolab", "agegr/pi-web")]
for t, a in hn.items():
    if t.startswith(("Frontier AI arrives", "Evil Attractor", "Bash is the only")):
        jobs.append((t, "research", "Web page shared on Hacker News", a.raw_html))
for title, kind, src, html in jobs:
    body = html_to_markdown(html) or ""
    try: s = DigestAgent().summarize(title=title, body=body, source=src, kind=kind).summary
    except NotEnoughContent: s = "(declined)"
    print("CHECK", len(s.split()), "words |", title, "=>", s)
    for k in ("OmniDocBench",):
        if k in body: print("CHECK body has", k, "at", body.index(k))
