"""Temporary: the full test on the default model, then live stories."""
import json, logging, time
from app.agent import DigestAgent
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
print("CHECK left", client.remaining)
