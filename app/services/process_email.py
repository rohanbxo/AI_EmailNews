"""Compose and send the daily personalized digest email."""
from __future__ import annotations

import logging
import os
from html import escape
from typing import Optional, Sequence

from ..agent import EmailAgent
from ..agent.email_agent import EmailContent
from ..config import DIGEST_LOOKBACK_HOURS, EMAIL_TOP_N, MAX_PER_SOURCE
from ..content import STATUS_LABELS
from ..database import Repository, get_session
from ..links import safe_url
from ..profiles import USER_PROFILE
from ..selection import limit_per_source
from .email import send_email


log = logging.getLogger(__name__)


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


_FAILED_NOTE = "Not checked today because of an error: "
_VIDEOS_NOTE = "New videos without a summary, because YouTube gave no transcript:"
_EMPTY = EmailContent(
    subject="No new AI stories today",
    intro="There were no new stories worth sending since the last email.",
)


def _tag(item: dict) -> str:
    """"Hacker News", or "Hacker News · Unconfirmed"."""
    source = _SOURCE_LABEL.get(item["source_type"], item["source_type"])
    status = STATUS_LABELS.get(item.get("status"))
    return f"{source} · {status}" if status else source


def _extras_html(item: dict) -> str:
    style = "margin:8px 0 0;color:#374151;font-size:14px;line-height:1.5;"
    out = ""
    if item.get("why"):
        out += f'<p style="{style}"><b>Why it matters:</b> {escape(item["why"])}</p>'
    if item.get("opinions"):
        url = escape(safe_url(item["discussion_url"]))
        out += (
            f'<p style="{style}"><b>What people think:</b> {escape(item["opinions"])} '
            f'<a href="{url}" style="color:#6b7280;">Read the comments</a></p>'
        )
    return out


def _earlier_html(earlier: Optional[dict]) -> str:
    if not earlier:
        return ""
    return (
        '<p style="margin:8px 0 0;color:#6b7280;font-size:13px;">Earlier, '
        f'{escape(earlier["sent"])}: <a href="{escape(safe_url(earlier["url"]))}" '
        f'style="color:#374151;">{escape(earlier["title"])}</a></p>'
    )


def _render_html(
    intro: str, items, failed_sources: Sequence[str] = (), videos: Sequence[dict] = ()
) -> str:
    cards = []
    for it in items:
        cards.append(
            f"""
            <div style="margin:0 0 22px 0;padding:14px 16px;border:1px solid #e5e7eb;
                        border-radius:8px;background:#fff;">
              <div style="font-size:12px;color:#6b7280;text-transform:uppercase;
                          letter-spacing:.06em;margin-bottom:4px;">
                {escape(_tag(it))}
              </div>
              <a href="{escape(safe_url(it['url']))}"
                 style="color:#111827;text-decoration:none;font-size:17px;font-weight:600;">
                {escape(it['title'])}
              </a>
              <p style="margin:8px 0 0;color:#374151;font-size:14px;line-height:1.5;">
                {escape(it['summary'])}
              </p>{_extras_html(it)}{_earlier_html(it.get("earlier"))}
            </div>
            """
        )
    body = "\n".join(cards)
    note = ""
    if videos:
        links = "".join(
            f'<li><a href="{escape(safe_url(v["url"]))}" style="color:#374151;">'
            f"{escape(v['title'])}</a></li>"
            for v in videos
        )
        note += (
            f'<p style="color:#6b7280;font-size:13px;margin-bottom:4px;">{escape(_VIDEOS_NOTE)}</p>'
            f'<ul style="font-size:13px;margin-top:0;">{links}</ul>'
        )
    if failed_sources:
        note += (
            '<p style="color:#9ca3af;font-size:12px;">'
            f"{escape(_FAILED_NOTE + ', '.join(failed_sources))}</p>"
        )
    return f"""<!doctype html>
<html><body style="margin:0;padding:24px;background:#f9fafb;
                   font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
                   color:#111827;">
  <div style="max-width:680px;margin:0 auto;">
    <h1 style="font-size:22px;margin:0 0 8px;">Your AI news digest</h1>
    <p style="color:#374151;font-size:15px;line-height:1.55;margin:0 0 22px;">{escape(intro)}</p>
    {body}
    {note}
    <p style="color:#9ca3af;font-size:12px;margin-top:24px;">
      Curated for {escape(USER_PROFILE.name)} — based on your interests profile.
    </p>
  </div>
</body></html>"""


def _render_text(
    intro: str, items, failed_sources: Sequence[str] = (), videos: Sequence[dict] = ()
) -> str:
    lines = [intro, ""]
    for it in items:
        lines.append(f"[{_tag(it)}] {it['title']}")
        lines.append(safe_url(it["url"]))
        lines.append(it["summary"])
        if it.get("why"):
            lines.append(f"Why it matters: {it['why']}")
        if it.get("opinions"):
            lines.append(f"What people think: {it['opinions']} {safe_url(it['discussion_url'])}")
        if it.get("earlier"):
            e = it["earlier"]
            lines.append(f"Earlier, {e['sent']}: {e['title']} {safe_url(e['url'])}")
        lines.append("")
    if videos:
        lines.append(_VIDEOS_NOTE)
        lines.extend(f"- {v['title']}: {safe_url(v['url'])}" for v in videos)
        lines.append("")
    if failed_sources:
        lines.append(_FAILED_NOTE + ", ".join(failed_sources))
    return "\n".join(lines)


def run(
    failed_sources: Sequence[str] = (),
    skipped_videos: Sequence[dict] = (),
    *,
    send_if_empty: bool = False,
) -> int:
    """Build and send today's digest email. Returns number of items sent.

    `failed_sources` are named at the bottom, so a dead feed gets noticed.
    `skipped_videos` are listed there as links, without a summary. With
    `send_if_empty`, a day without stories gets a short email that says so.
    """
    to = os.getenv("MY_EMAIL")
    if not to:
        raise RuntimeError("MY_EMAIL must be set")

    with get_session() as session:
        repo = Repository(session)
        digests = repo.unsent_digests(hours=DIGEST_LOOKBACK_HOURS)
        if not digests:
            log.info("No unsent digests.")
            if send_if_empty:
                parts = (_EMPTY.intro, [], failed_sources, skipped_videos)
                send_email(
                    to=to,
                    subject=_EMPTY.subject,
                    html=_render_html(*parts),
                    text=_render_text(*parts),
                )
            return 0

        top = limit_per_source(digests, lambda d: d.source_type, MAX_PER_SOURCE)[:EMAIL_TOP_N]
        earlier = {d.id: repo.earlier_story(d) for d in top}
        items = [
            {
                "id": d.id,
                "source_type": d.source_type,
                "title": d.title,
                "url": d.url,
                "summary": d.summary,
                "why": d.why,
                "status": d.status,
                "opinions": d.opinions,
                "discussion_url": d.discussion_url,
                "earlier": earlier[d.id]
                and {
                    "title": earlier[d.id].title,
                    "url": earlier[d.id].url,
                    "sent": f"{earlier[d.id].sent_at:%d %b}",
                },
            }
            for d in top
        ]

        try:
            content = EmailAgent().compose(
                profile_prompt=USER_PROFILE.as_prompt(), items=items
            )
        except Exception:  # noqa: BLE001
            log.exception("Could not write the intro; sending with a plain subject")
            content = EmailContent()

        html = _render_html(content.intro, items, failed_sources, skipped_videos)
        text = _render_text(content.intro, items, failed_sources, skipped_videos)

        # Record the send before sending. If the database went away afterwards,
        # the same stories would be emailed again tomorrow.
        ids = [d.id for d in top]
        repo.mark_digests_sent(ids)
        session.commit()
        try:
            send_email(to=to, subject=content.subject, html=html, text=text)
        except Exception:
            repo.mark_digests_unsent(ids)
            session.commit()
            raise
        return len(ids)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    n = run()
    log.info("Sent %d items.", n)


if __name__ == "__main__":
    main()
