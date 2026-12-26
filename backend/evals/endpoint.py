"""Where a model credential may be sent. Checked before the credential is attached, with no network request.

python -m evals.endpoint            # validates PMM_LLM_BASE_URL (blank = the provider default)"""

from __future__ import annotations

import os
import sys
from urllib.parse import urlsplit

DEFAULT_HOST = "api.openai.com"
TRUSTED_HOSTS = frozenset({DEFAULT_HOST, "openrouter.ai", "api.x.ai", "api.groq.com"})
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


class UntrustedEndpointError(ValueError):
    pass


def trusted_host(base_url: str | None, *, allow_loopback: bool = True) -> str:
    """The host a validated base URL points at. Extra hosts come from PMM_EVAL_ALLOWED_HOSTS (comma separated), which
    only the person running the eval sets; the CI workflow never takes it, or the URL, from a run's inputs."""
    if not base_url:
        return DEFAULT_HOST
    if any(c.isspace() or c == "\\" for c in base_url):
        raise UntrustedEndpointError("base URL contains whitespace or a backslash")
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError as exc:
        raise UntrustedEndpointError("base URL is not a valid URL") from exc
    host = (url.hostname or "").lower()
    if url.username is not None or url.password is not None:
        raise UntrustedEndpointError("base URL must not contain credentials")
    if url.query or url.fragment:
        raise UntrustedEndpointError("base URL must not have a query or fragment")
    if allow_loopback and host in LOOPBACK and url.scheme in ("http", "https"):
        return host
    if url.scheme != "https":
        raise UntrustedEndpointError("base URL must use https")
    extra = {h.strip().lower() for h in os.environ.get("PMM_EVAL_ALLOWED_HOSTS", "").split(",") if h.strip()}
    if host not in TRUSTED_HOSTS | extra:
        raise UntrustedEndpointError(f"host {host!r} is not in the trusted list")
    if port not in (None, 443):
        raise UntrustedEndpointError("base URL must use port 443")
    return host


def main() -> int:
    try:
        print(f"endpoint ok: {trusted_host(os.environ.get('PMM_LLM_BASE_URL'), allow_loopback=False)}")
    except UntrustedEndpointError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
