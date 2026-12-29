"""Temporary: score both models on every case with the final prompt."""
import json, logging, time
from app.agent import DigestAgent
from tests.evals import run_evals as R
from tests.evals.compare import compare_reports
from tests.evals.judge import SummaryJudge
logging.basicConfig(level=logging.INFO)
MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
client = R.paced_client()
judge = SummaryJudge(client)
agents = {m: DigestAgent(client, model=m) for m in MODELS}
cases = R._load_cases(); started = time.time()
scores = {m: [] for m in MODELS}; failed = {m: [] for m in MODELS}
try:
    for done, case in enumerate(cases):
        if done == 1:
            for m in MODELS: client.check_enough_for(m, len(cases) - done)
        for m in MODELS:
            s = R.score_case(agents[m], judge, case)
            scores[m].append(s) if s else failed[m].append(case["id"])
except R.DailyLimitNear as e:
    print("CHECK stop", e)
print("CHECK left", client.remaining)
reports = {m: R._build_report(scores[m], started, failed[m], m) for m in MODELS}
out = compare_reports(*reports.values()); out["reports"] = reports
print("RESULT " + json.dumps(out))
