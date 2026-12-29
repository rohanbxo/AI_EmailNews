"""Daily pipeline orchestrator."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List

import requests

from .database import Base, engine
from .database.migrate import main as _run_migrations
from .runner import run_all_scrapers
from .services.process_anthropic import ProcessAnthropic
from .services.process_curator import ProcessCurator
from .services.process_dedup import ProcessDedup
from .services.process_digest import ProcessDigest
from .services.process_email import run as run_email
from .services.process_youtube import ProcessYouTube


log = logging.getLogger(__name__)


def _ensure_schema() -> None:
    # Register models on import side-effect via app.database.__init__
    Base.metadata.create_all(engine)
    _run_migrations()


def _ping_healthcheck() -> None:
    """Tell an outside monitor that today's run worked, if one is set up.

    GitHub can delay, skip or switch off a schedule without telling anyone, so
    only something outside GitHub can notice a run that never happened.
    """
    url = os.getenv("HEALTHCHECK_URL")
    if not url:
        return
    try:
        requests.get(url, timeout=10).raise_for_status()
    except requests.RequestException as e:
        # The URL is a secret, so log only the kind of error.
        log.warning("Health check ping failed: %s", type(e).__name__)


def _failed_names(failures: List[str]) -> List[str]:
    """"youtube: OpenAI: https://..." and more like it -> "youtube (OpenAI, ...)"."""
    parts: Dict[str, List[str]] = {}
    for failure in failures:
        source, _, rest = failure.partition(": ")
        feeds = parts.setdefault(source, [])
        feed = rest.partition(": http")[0]
        if feed != rest and feed not in feeds:
            feeds.append(feed)
    return [f"{s} ({', '.join(feeds)})" if feeds else s for s, feeds in sorted(parts.items())]


def run_daily_pipeline() -> None:
    """Run every step, then fail if one of them failed.

    A broken step doesn't stop the email. The run still ends in an error, so
    GitHub marks it red and notifies the owner.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log.info("=== Daily pipeline start ===")
    started = datetime.now(timezone.utc) - timedelta(minutes=5)  # clocks may differ
    problems: List[str] = []

    def step(label: str, fn: Callable[[], object]) -> None:
        log.info(label)
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            log.exception("%s failed", label)
            problems.append(f"{label}: {type(e).__name__}")

    _ensure_schema()

    log.info("Step 1/6: scraping")
    source_failures = run_all_scrapers()
    for failure in source_failures:
        # Shown as an annotation on the GitHub Actions run page.
        print(f"::warning title=News source failed::{' '.join(failure.split())}", flush=True)

    skipped_videos: List[dict] = []

    step("Step 2/6: markdown conversion", lambda: ProcessAnthropic().run())
    step("Step 3/6: youtube transcripts", lambda: ProcessYouTube().run())

    def digests() -> None:
        service = ProcessDigest(new_since=started)
        processed = service.run()
        skipped_videos.extend(service.skipped_videos)
        if processed == 0 and service.failed:
            raise RuntimeError(f"none of {service.failed} items could be summarized")

    step("Step 4/6: digests", digests)
    step("Step 5/6: semantic dedup", lambda: ProcessDedup().run())
    step("Step 6/6: curator", lambda: ProcessCurator().run())

    sent = run_email(
        _failed_names(source_failures),
        skipped_videos,
        # "No new stories" would be wrong if a step broke on the way.
        send_if_empty=not problems,
    )
    log.info("Email step sent %d items.", sent)

    if problems:
        raise RuntimeError("Finished with failed steps: " + "; ".join(problems))
    _ping_healthcheck()
    log.info("=== Daily pipeline done ===")


if __name__ == "__main__":
    run_daily_pipeline()
