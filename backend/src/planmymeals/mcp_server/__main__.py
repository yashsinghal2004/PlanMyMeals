"""CLI entry point: `planmymeals-mcp [stdio|http|token]`.

stdio  -> local clients (Claude Desktop, Cursor). One process = one user, identified by PMM_MCP_TOKEN.
http   -> remote/shared deployments. Streamable HTTP, stateless, bearer JWT verified on every request.
token  -> issue a long-lived, revocable API token (paste into the client config); revoke -> kill one.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import ipaddress
import sys
from contextlib import AsyncExitStack

from mcp.server.transport_security import TransportSecuritySettings

from planmymeals.container import build_container
from planmymeals.core.config import get_settings
from planmymeals.core.logging import configure_logging
from planmymeals.core.telemetry import configure_telemetry
from planmymeals.mcp_server.identity import AuthenticationError, verify_bearer
from planmymeals.mcp_server.server import build_server
from planmymeals.services.auth import InvalidCredentialsError


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


async def serve_stdio() -> None:
    settings = get_settings()
    settings.resolved_jwt_secret  # noqa: B018 - fail fast in prod if the secret is missing
    configure_logging(settings.log_level, settings.log_json, stream=sys.stderr)  # stdout is the protocol channel
    configure_telemetry(settings)
    async with AsyncExitStack() as stack:
        container = await build_container(settings, stack)
        if not settings.mcp_token:
            raise SystemExit("PMM_MCP_TOKEN is required for stdio mode (get one with: planmymeals-mcp token)")
        try:
            user_id = await verify_bearer(container, settings.mcp_token)
        except AuthenticationError as exc:
            raise SystemExit(f"PMM_MCP_TOKEN rejected: {exc}") from exc
        await build_server(container, static_user_id=user_id, static_token=settings.mcp_token).run_stdio_async()


async def serve_http(host: str, port: int, allowed_hosts: list[str]) -> None:
    settings = get_settings()
    settings.resolved_jwt_secret  # noqa: B018
    configure_logging(settings.log_level, settings.log_json, stream=sys.stderr)
    configure_telemetry(settings)
    if not _is_loopback(host) and not allowed_hosts:
        raise SystemExit("Binding to a non-loopback address requires --allowed-host (DNS-rebinding protection).")
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[*allowed_hosts, f"127.0.0.1:{port}", f"localhost:{port}"],
        allowed_origins=[f"http://{h}" for h in allowed_hosts] + [f"https://{h}" for h in allowed_hosts],
    )
    async with AsyncExitStack() as stack:
        container = await build_container(settings, stack)
        server = build_server(container, http_auth=True)
        await server.run_streamable_http_async(
            host=host, port=port, stateless_http=True, json_response=True, transport_security=security
        )


async def issue_token(email: str, password: str, name: str, days: int | None) -> None:
    settings = get_settings()
    configure_logging("WARNING", False, stream=sys.stderr)
    async with AsyncExitStack() as stack:
        container = await build_container(settings, stack)
        try:
            user_id = await verify_bearer(container, await container.auth.login(email, password))
        except InvalidCredentialsError:
            raise SystemExit("Invalid email or password") from None
        issued = await container.tokens.issue(user_id, name, days)
        expiry = issued.expires_at.date().isoformat() if issued.expires_at else "never"
        print(f"token id: {issued.id}  (expires {expiry}; revoke with: planmymeals-mcp revoke)", file=sys.stderr)  # noqa: T201
        print(issued.secret)  # noqa: T201 - the one intentional stdout write; shown once, only a hash is stored


async def revoke_token(email: str, password: str, token_id: str) -> None:
    settings = get_settings()
    configure_logging("WARNING", False, stream=sys.stderr)
    async with AsyncExitStack() as stack:
        container = await build_container(settings, stack)
        try:
            user_id = await verify_bearer(container, await container.auth.login(email, password))
        except InvalidCredentialsError:
            raise SystemExit("Invalid email or password") from None
        ok = await container.tokens.revoke(user_id, token_id)
        print("revoked" if ok else "no such token", file=sys.stderr)  # noqa: T201


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="planmymeals-mcp", description=__doc__)
    sub = parser.add_subparsers(dest="mode")
    sub.add_parser("stdio", help="serve one user over stdio (default)")
    http = sub.add_parser("http", help="serve many users over streamable HTTP")
    http.add_argument("--host", default="127.0.0.1")
    http.add_argument("--port", type=int, default=8001)
    http.add_argument("--allowed-host", action="append", default=[], help="public host:port (repeatable)")
    tok = sub.add_parser("token", help="log in and print a long-lived revocable API token for PMM_MCP_TOKEN")
    tok.add_argument("--name", default="mcp", help="label to recognise the token later")
    tok.add_argument("--days", type=int, default=90, help="lifetime in days (0 = never expires)")
    rev = sub.add_parser("revoke", help="revoke an API token by id")
    rev.add_argument("token_id")
    args = parser.parse_args(argv)

    mode = args.mode or "stdio"
    if mode == "stdio":
        asyncio.run(serve_stdio())
    elif mode == "http":
        asyncio.run(serve_http(args.host, args.port, args.allowed_host))
    else:
        email, password = input("Email: ").strip(), getpass.getpass("Password: ")
        if mode == "token":
            asyncio.run(issue_token(email, password, args.name, args.days or None))
        else:
            asyncio.run(revoke_token(email, password, args.token_id))


if __name__ == "__main__":
    main()
