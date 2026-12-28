import logging
from collections import Counter
from app.agent import CuratorAgent, DigestAgent, NotEnoughContent
from app.content import has_enough_text
from app.profiles import USER_PROFILE
from app.scrapers import GitHubTrendingScraper, HackerNewsScraper
from app.services.process_anthropic import html_to_markdown

logging.basicConfig(level=logging.INFO)
items = []
for name, s in (("hackernews", HackerNewsScraper()), ("github", GitHubTrendingScraper())):
    arts = s.get_articles(hours=72)
    print("CHECK", name, len(arts), "failures", s.failures)
    for a in arts:
        body = html_to_markdown(a.raw_html) or a.summary or ""
        ok = has_enough_text(body)
        items.append((name, a, body, ok))
use = [x for x in items if x[3]]
print("CHECK enough text:", len(use), "of", len(items))
for x in items:
    if not x[3]: print("CHECK no text:", x[1].url)
use = [x for x in use if x[0] == "github"][:15] + [x for x in use if x[0] == "hackernews"][:25]
scores = CuratorAgent().rank(profile_prompt=USER_PROFILE.as_prompt(), items=[
    {"id": i, "source_type": n, "title": a.title, "summary": " ".join(b[:4000].split())}
    for i, (n, a, b, _) in enumerate(use)])
for s in sorted(scores, key=lambda s: -s.score):
    n, a, b, _ = use[s.id]
    print("CHECK", s.score, n, a.title[:110], "|", " ".join(b.split())[:90])
seen = Counter()
for s in sorted(scores, key=lambda s: -s.score):
    n, a, b, _ = use[s.id]
    if seen[n] >= 2: continue
    seen[n] += 1
    try: print("CHECK SUMMARY", a.title[:80], "=>", DigestAgent().summarize(title=a.title, body=b, source=n).summary)
    except NotEnoughContent: print("CHECK DECLINED", a.title)
