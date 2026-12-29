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


# Text and background of the label that says how sure a story is.
_STATUS_COLOURS = {
    "released": ("#166534", "#dcfce7"),
    "announced": ("#1e40af", "#dbeafe"),
    "unconfirmed": ("#92400e", "#fef3c7"),
    "claim": ("#92400e", "#fef3c7"),
}
# Mail apps that ignore <style> show the light version, set inline.
_STYLE = """
@media (max-width:480px) { .wrap { padding:20px 12px !important; } }
@media (prefers-color-scheme:dark) {
  .page { background:#111827 !important; }
  .card { background:#1f2937 !important; border-color:#374151 !important; }
  .head { color:#f9fafb !important; }
  .text { color:#d1d5db !important; }
  .soft { color:#9ca3af !important; }
  .link { color:#93c5fd !important; }
  .said { background:#374151 !important; }
}
"""


def _top_line_html(item: dict) -> str:
    """The source, then a coloured label when the story has a status."""
    source = _SOURCE_LABEL.get(item["source_type"], item["source_type"])
    out = f'<span class="soft" style="color:#6b7280;">{escape(source)}</span>'
    status = item.get("status")
    if status in STATUS_LABELS:
        colour, background = _STATUS_COLOURS[status]
        out += (
            f' <span style="display:inline-block;margin-left:6px;padding:1px 9px;'
            f"border-radius:10px;background:{background};color:{colour};font-size:13px;"
            f'font-weight:600;white-space:nowrap;">{escape(STATUS_LABELS[status])}</span>'
        )
    return f'<div style="font-size:14px;line-height:22px;margin-bottom:6px;">{out}</div>'


def _extras_html(item: dict) -> str:
    out = ""
    if item.get("why"):
        out += (
            '<p class="text" style="margin:12px 0 0;color:#374151;font-size:16px;line-height:1.55;">'
            f'<b>Why it matters:</b> {escape(item["why"])}</p>'
        )
    if item.get("opinions"):
        out += (
            '<p class="text said" style="margin:14px 0 0;padding:10px 14px;border-radius:8px;'
            'background:#f3f4f6;color:#374151;font-size:15px;line-height:1.5;">'
            f'<b>What people think:</b> {escape(item["opinions"])}</p>'
        )
    return out


def _links_html(item: dict) -> str:
    style = (
        "display:inline-block;padding:10px 0;margin-right:22px;color:#1d4ed8;"
        "font-size:15px;font-weight:600;text-decoration:none;"
    )
    links = [("Read the article", item["url"])]
    if item.get("opinions"):
        links.append(("Read the comments", item["discussion_url"]))
    return '<div style="margin-top:6px;">' + "".join(
        f'<a class="link" href="{escape(safe_url(url))}" style="{style}">{text}</a>'
        for text, url in links
    ) + "</div>"


def _earlier_html(earlier: Optional[dict]) -> str:
    if not earlier:
        return ""
    return (
        '<p class="soft" style="margin:12px 0 0;color:#6b7280;font-size:14px;line-height:1.5;">'
        f'Earlier, {escape(earlier["sent"])}: '
        f'<a class="text" href="{escape(safe_url(earlier["url"]))}" '
        f'style="color:#374151;">{escape(earlier["title"])}</a></p>'
    )


def _card_html(item: dict, lead: bool) -> str:
    """One story. The first, which matches the reader best, gets a larger title."""
    size = "24px;line-height:30px" if lead else "19px;line-height:25px"
    return f"""
    <div class="card" style="margin:0 0 16px;padding:18px 18px 10px;border:1px solid #e5e7eb;
                border-radius:10px;background:#ffffff;">
      {_top_line_html(item)}
      <a class="head" href="{escape(safe_url(item['url']))}"
         style="display:block;color:#111827;text-decoration:none;font-size:{size};font-weight:700;">
        {escape(item['title'])}
      </a>
      <p class="text" style="margin:10px 0 0;color:#374151;font-size:16px;line-height:1.55;">
        {escape(item['summary'])}
      </p>{_extras_html(item)}{_earlier_html(item.get("earlier"))}{_links_html(item)}
    </div>"""


def _render_html(
    intro: str, items, failed_sources: Sequence[str] = (), videos: Sequence[dict] = ()
) -> str:
    body = "".join(_card_html(it, lead=i == 0) for i, it in enumerate(items))
    note = ""
    if videos:
        links = "".join(
            f'<li style="padding:5px 0;"><a class="link" href="{escape(safe_url(v["url"]))}" '
            f'style="color:#1d4ed8;">{escape(v["title"])}</a></li>'
            for v in videos
        )
        note += (
            '<p class="soft" style="color:#6b7280;font-size:14px;line-height:1.5;margin:20px 0 0;">'
            f"{escape(_VIDEOS_NOTE)}</p>"
            f'<ul class="soft" style="color:#6b7280;font-size:14px;line-height:1.5;margin:4px 0 0;'
            f'padding-left:20px;">{links}</ul>'
        )
    if failed_sources:
        note += (
            '<p class="soft" style="color:#6b7280;font-size:14px;line-height:1.5;">'
            f"{escape(_FAILED_NOTE + ', '.join(failed_sources))}</p>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="supported-color-schemes" content="light dark">
<style>{_STYLE}</style></head>
<body class="page" style="margin:0;padding:0;background:#f9fafb;">
<div class="page wrap" style="padding:28px 24px;background:#f9fafb;
     font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;">
  <div style="max-width:640px;margin:0 auto;">
    <h1 class="head" style="font-size:26px;line-height:32px;margin:0 0 6px;color:#111827;">Your AI news digest</h1>
    <p class="text" style="color:#374151;font-size:16px;line-height:1.55;margin:0 0 20px;">{escape(intro)}</p>
    {body}
    {note}
    <p class="soft" style="color:#6b7280;font-size:13px;margin:22px 0 0;">
      Picked for {escape(USER_PROFILE.name)} from your interests, best match first.
    </p>
  </div>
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
