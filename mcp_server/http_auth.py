"""Shared access control for the HTTP and SSE front ends of the memory agent."""

import hmac
import os
import sys
from typing import Optional

from fastapi import Header, HTTPException

TOKEN_ENV = "MEM_AGENT_HTTP_TOKEN"

# Loopback only; expose through a tunnel (e.g. ngrok) rather than every interface.
BIND_HOST = "127.0.0.1"

ALLOWED_ORIGINS = ["https://chatgpt.com", "https://chat.openai.com"]

CORS_OPTIONS = dict(
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "Mcp-Session-Id"],
)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_bearer_token(authorization: Optional[str] = Header(default=None)) -> None:
    """FastAPI dependency: refuse the request unless it carries the configured bearer token.

    The token is read at request time so it can be rotated without a code change.
    When no token is configured every request is refused.
    """
    expected = os.environ.get(TOKEN_ENV, "")
    if not expected:
        raise _unauthorized(f"Server has no access token configured; set {TOKEN_ENV}")

    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        presented.strip().encode("utf-8"), expected.encode("utf-8")
    ):
        raise _unauthorized("Invalid or missing bearer token")


def warn_if_token_missing() -> None:
    if not os.environ.get(TOKEN_ENV):
        print(
            f"⚠️  {TOKEN_ENV} is not set: every tool call will be refused. "
            f"Set it to a long random value and configure the same value as the "
            f"bearer token in your client.",
            file=sys.stderr,
        )
