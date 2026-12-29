"""Public archive site for past AI news digests.

Routes:
  GET /            — landing page + today's top digests
  GET /archive     — paginated list of all past digests grouped by date
  GET /digest/{id} — full single-digest page (deep-link from email or archive)
  GET /evals       — latest summary-quality eval report (LLM-as-judge)

Reuses the same Neon Postgres DB as the cron pipeline. It only reads,
apart from adding columns that a new version needs.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..config import EMAIL_TOP_N
from ..content import STATUS_LABELS
from ..database import Digest, get_session, migrate
from ..links import safe_url
from ..profiles import USER_PROFILE


BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
templates.env.filters["safe_url"] = safe_url

log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    try:
        await run_in_threadpool(migrate.run_if_needed)
    except Exception:  # noqa: BLE001
        log.exception("Could not check the database for missing columns")
    yield


app = FastAPI(
    lifespan=_lifespan,
    title="AI News Digest Archive",
    description="Personalized AI news, delivered daily.",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

_SECURITY_HEADERS = {
    # Pages use inline styles and no scripts, images or outside resources.
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(_SECURITY_HEADERS)
    return response


def _error_page(request: Request, status: int, message: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "error.html",
        {"message": message, "profile": USER_PROFILE},
        status_code=status,
    )


@app.exception_handler(StarletteHTTPException)
def _http_error(request: Request, exc: StarletteHTTPException) -> HTMLResponse:
    message = "This page does not exist." if exc.status_code == 404 else "Something went wrong."
    return _error_page(request, exc.status_code, message)


@app.exception_handler(RequestValidationError)
def _bad_address(request: Request, exc: RequestValidationError) -> HTMLResponse:
    return _error_page(request, 404, "This page does not exist.")


@app.exception_handler(Exception)
def _server_error(request: Request, exc: Exception) -> HTMLResponse:
    response = _error_page(request, 500, "Something went wrong. Please try again in a minute.")
    response.headers.update(_SECURITY_HEADERS)  # this one runs outside the middleware
    return response


# -- helpers ----------------------------------------------------------------


_SOURCE_LABEL = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "youtube": "YouTube",
    "huggingface": "Hugging Face",
    "importai": "Import AI",
    "latentspace": "Latent Space",
    "hackernews": "Hacker News",
    "github": "GitHub Trending",
}


def _serialize(d: Digest, *, include_dups: bool = False) -> dict:
    out = {
        "id": d.id,
        "source_type": d.source_type,
        "source_label": _SOURCE_LABEL.get(d.source_type, d.source_type),
        "title": d.title,
        "url": d.url,
        "summary": d.summary,
        "why": d.why,
        "status_label": STATUS_LABELS.get(d.status),
        "opinions": d.opinions,
        "discussion_url": d.discussion_url,
        "score": d.score,
        "published_at": d.published_at,
        "sent_at": d.sent_at,
        "also_covered_by": [],
    }
    if include_dups:
        # `duplicates` is the reverse relationship set up on Digest.canonical.
        dups = getattr(d, "duplicates", None) or []
        out["also_covered_by"] = [
            {
                "id": x.id,
                "source_type": x.source_type,
                "source_label": _SOURCE_LABEL.get(x.source_type, x.source_type),
                "title": x.title,
                "url": x.url,
            }
            for x in dups
        ]
    return out


def _latest_digest_day() -> Optional[date]:
    """Return the calendar date of the most recent sent digest."""
    with get_session() as s:
        stmt = select(func.max(Digest.sent_at))
        latest = s.scalar(stmt)
    if latest is None:
        return None
    return latest.astimezone(timezone.utc).date()


def _serialized_items_for_day(day: date) -> List[dict]:
    """Sent, non-duplicate digests for a given UTC calendar day, pre-serialized.

    Serialization happens inside the session so lazy-loaded relationships
    (e.g. `duplicates`) don't blow up as detached-instance errors after the
    session closes.
    """
    start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    with get_session() as s:
        stmt = (
            select(Digest)
            .options(selectinload(Digest.duplicates))
            .where(Digest.sent_at.is_not(None))
            .where(Digest.dup_of_id.is_(None))
            .where(Digest.sent_at >= start)
            .where(Digest.sent_at < end)
            .order_by(Digest.score.desc().nullslast(), Digest.published_at.desc().nullslast())
            .limit(EMAIL_TOP_N)
        )
        digests = list(s.scalars(stmt))
        return [_serialize(d, include_dups=True) for d in digests]


# -- routes -----------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    day = _latest_digest_day()
    items = _serialized_items_for_day(day) if day else []
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "day": day,
            "items": items,
            "profile": USER_PROFILE,
        },
    )


@app.get("/archive", response_class=HTMLResponse)
def archive(request: Request, page: int = Query(1, ge=1, le=10_000)) -> HTMLResponse:
    page_size = 7  # one week per page
    with get_session() as s:
        # distinct sent dates, newest first
        date_col = func.date(Digest.sent_at)
        stmt = (
            select(date_col)
            .where(Digest.sent_at.is_not(None))
            .group_by(date_col)
            .order_by(date_col.desc())
            .offset((page - 1) * page_size)
            .limit(page_size + 1)  # +1 to detect next page
        )
        rows = list(s.scalars(stmt))

    has_next = len(rows) > page_size
    days = rows[:page_size]

    grouped = []
    for day in days:
        items = _serialized_items_for_day(day)
        grouped.append({"day": day, "items": items})

    return templates.TemplateResponse(
        request,
        "archive.html",
        {
            "groups": grouped,
            "page": page,
            "has_prev": page > 1,
            "has_next": has_next,
            "profile": USER_PROFILE,
        },
    )


@app.get("/digest/{digest_id}", response_class=HTMLResponse)
def digest_detail(
    request: Request, digest_id: int = PathParam(ge=1, le=2_147_483_647)
) -> Response:
    with get_session() as s:
        d = s.get(Digest, digest_id)
        # Duplicates are never emailed, so send their links to the original.
        if d is not None and d.dup_of_id is not None:
            original = s.get(Digest, d.dup_of_id)
            if original is not None and original.sent_at is not None:
                return RedirectResponse(f"/digest/{original.id}")
        if d is None or d.sent_at is None:
            raise HTTPException(status_code=404)
        # Serialize inside the session — `duplicates` is lazy-loaded.
        item = _serialize(d, include_dups=True)
    return templates.TemplateResponse(
        request,
        "digest.html",
        {"item": item, "profile": USER_PROFILE},
    )


_EVAL_REPORT_PATH = Path(__file__).resolve().parents[2] / "tests" / "evals" / "latest.json"


@app.get("/evals", response_class=HTMLResponse)
def evals(request: Request) -> HTMLResponse:
    """Render the latest summary-quality eval report if one exists."""
    report: Optional[dict] = None
    if _EVAL_REPORT_PATH.exists():
        try:
            report = json.loads(_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = None
    return templates.TemplateResponse(
        request,
        "evals.html",
        {"report": report, "profile": USER_PROFILE},
    )


@app.get("/health")
def health() -> dict:
    return {"ok": True}
