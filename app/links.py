"""Links that come from feeds are not trusted."""
from urllib.parse import urlsplit


def safe_url(url: str) -> str:
    """The URL if it is an http(s) link, otherwise "#" (e.g. for `javascript:`)."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return "#"
    return url.strip() if parts.scheme in ("http", "https") and parts.netloc else "#"
