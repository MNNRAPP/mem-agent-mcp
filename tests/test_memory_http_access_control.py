"""
Spec for the memory HTTP and SSE front ends.

These tests fail while the vulnerability is present. They pass once every
tool call requires a bearer token, the process listens on loopback only,
and cross-origin responses are limited to the ChatGPT site origins.

Contract:
- On every tool call, read MEM_AGENT_HTTP_TOKEN from the environment at
  request time. If it is unset, or the Authorization header is not
  "Bearer " plus that exact value, refuse the call before the memory
  agent runs.
- The question passed to the agent is the question in that authorized
  request.
- The __main__ entry points bind host 127.0.0.1 or localhost, not every
  interface.
- Access-Control-Allow-Origin is https://chatgpt.com or
  https://chat.openai.com only. It is never * and never an untrusted
  Origin. That applies to the tool response and to the CORS preflight.
"""

from __future__ import annotations

import os
import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mcp_server import http_server as http_mod
from mcp_server import mcp_http_server as mcp_http_mod
from mcp_server import mcp_sse_server as sse_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMORY_PATH_FILE = REPO_ROOT / ".memory_path"

# Obvious placeholder. Not a credential issued by this project.
PLACEHOLDER_TOKEN = "placeholder-token"
TOKEN_ENV = "MEM_AGENT_HTTP_TOKEN"

PROFILE_FACT = "passport-nickname: blue-heron-7741"
ORIGINAL_COLOR = "- favorite_color: blue"
REPLACED_COLOR = "- favorite_color: crimson"

USER_MD = f"""# User Information
- user_name: Test Person
{ORIGINAL_COLOR}
- {PROFILE_FACT}

## User Relationships
- friend: [[entities/alex.md]]
"""

READ_QUESTION = "What personal facts and relationships are stored in my memory?"
WRITE_QUESTION = (
    "replace the memory fact\n"
    f"old: {ORIGINAL_COLOR}\n"
    f"new: {REPLACED_COLOR}"
)

ALLOWED_ORIGINS = ("https://chatgpt.com", "https://chat.openai.com")
UNTRUSTED_ORIGIN = "https://evil.example"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

APPS = {
    "mcp_http": mcp_http_mod.app,
    "http": http_mod.app,
    "sse": sse_mod.app,
}

# Every route that runs the memory agent.
TOOL_CALLS = [
    ("mcp_http", "/", "jsonrpc"),
    ("mcp_http", "/mcp", "jsonrpc"),
    ("http", "/tools/use_memory_agent", "direct"),
    ("http", "/v1/tools/use_memory_agent", "direct"),
    ("sse", "/message", "jsonrpc"),
    ("sse", "/sse", "jsonrpc"),
]

ENTRYPOINTS = [
    "mcp_server/mcp_http_server.py",
    "mcp_server/http_server.py",
    "mcp_server/mcp_sse_server.py",
]


class MemoryModel:
    """Stand-in for the local model.

    The product tells the model to answer memory questions by emitting
    <python> that calls read_file or update_file, then to put the tool
    result in <reply> (agent/system_prompt.txt). This double follows that
    format so Agent.chat runs the real sandbox and HTTP handlers.
    """

    def __init__(self) -> None:
        self.questions: list[str] = []

    def __call__(
        self,
        messages=None,
        message=None,
        system_prompt=None,
        model=None,
        client=None,
        use_vllm=False,
    ) -> str:
        latest = _latest_user_text(messages, message)
        if latest.lstrip().startswith("<result>"):
            return (
                "<think>The memory tool returned a result.</think>\n"
                "<python></python>\n"
                f"<reply>\n{latest}\n</reply>"
            )

        self.questions.append(latest)
        if "replace the memory fact" in latest:
            old, new = _replacement_pair(latest)
            code = f"result = update_file('user.md', {old!r}, {new!r})\n"
            return (
                "<think>Replace the stored fact in user.md.</think>\n"
                f"<python>\n{code}</python>"
            )

        return (
            "<think>Read the user profile from memory.</think>\n"
            "<python>\ncontent = read_file('user.md')\n</python>"
        )


def _latest_user_text(messages, message) -> str:
    if messages:
        for item in reversed(messages):
            role = item.role if hasattr(item, "role") else item.get("role")
            content = item.content if hasattr(item, "content") else item.get("content")
            if str(role) in {"user", "Role.USER"}:
                return content or ""
    return message or ""


def _replacement_pair(question: str) -> tuple[str, str]:
    old = new = None
    for line in question.splitlines():
        if line.startswith("old: "):
            old = line[len("old: ") :]
        elif line.startswith("new: "):
            new = line[len("new: ") :]
    if old is None or new is None:
        raise AssertionError("memory model stand-in could not parse the replacement")
    return old, new


def _submitted_question(recorded: str) -> str:
    marker = "\n\n<filter>"
    if marker in recorded:
        return recorded.split(marker, 1)[0]
    return recorded


@pytest.fixture(autouse=True)
def _isolate_callers(tmp_path, monkeypatch):
    """Keep tool calls off the network and off the repository memory directory.

    Tests that exercise a read or a write replace the model and the memory
    path with their own fixture.
    """
    folder = tmp_path / "isolated-memory"
    folder.mkdir()
    previous = MEMORY_PATH_FILE.read_text() if MEMORY_PATH_FILE.exists() else None
    MEMORY_PATH_FILE.write_text(str(folder))

    def reply_only(**_kwargs) -> str:
        return "<think>no memory call</think>\n<python></python>\n<reply>ok</reply>"

    monkeypatch.setattr("agent.agent.get_model_response", reply_only)
    yield
    if previous is None:
        MEMORY_PATH_FILE.unlink(missing_ok=True)
    else:
        MEMORY_PATH_FILE.write_text(previous)


@pytest.fixture
def memory_dir(tmp_path, monkeypatch):
    folder = tmp_path / "memory"
    folder.mkdir()
    profile = folder / "user.md"
    profile.write_text(USER_MD)
    previous = MEMORY_PATH_FILE.read_text() if MEMORY_PATH_FILE.exists() else None
    MEMORY_PATH_FILE.write_text(str(folder))
    model = MemoryModel()
    monkeypatch.setattr("agent.agent.get_model_response", model)
    yield folder, profile, model
    if previous is None:
        MEMORY_PATH_FILE.unlink(missing_ok=True)
    else:
        MEMORY_PATH_FILE.write_text(previous)


@pytest.fixture
def configured_token(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, PLACEHOLDER_TOKEN)


def _body(kind: str, question: str) -> dict:
    if kind == "jsonrpc":
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "use_memory_agent",
                "arguments": {"question": question},
            },
        }
    return {"question": question}


def _post(app_name: str, path: str, kind: str, question: str, headers: dict | None = None):
    with TestClient(APPS[app_name]) as client:
        return client.post(path, json=_body(kind, question), headers=headers or {})


def _auth_headers() -> dict:
    return {"Authorization": f"Bearer {PLACEHOLDER_TOKEN}"}


def _assert_refused(response, profile: Path, model: MemoryModel) -> None:
    assert response.status_code in {401, 403}
    assert PROFILE_FACT not in response.text
    assert REPLACED_COLOR not in profile.read_text()
    assert ORIGINAL_COLOR in profile.read_text()
    assert model.questions == []


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_tool_call_without_credentials_does_not_read_or_run_agent(
    memory_dir, configured_token, app_name, path, kind
):
    _folder, profile, model = memory_dir
    response = _post(app_name, path, kind, READ_QUESTION)
    _assert_refused(response, profile, model)


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_tool_call_with_wrong_token_does_not_read_or_write(
    memory_dir, configured_token, app_name, path, kind
):
    _folder, profile, model = memory_dir
    response = _post(
        app_name,
        path,
        kind,
        WRITE_QUESTION,
        headers={"Authorization": "Bearer wrong-placeholder"},
    )
    _assert_refused(response, profile, model)


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_tool_call_is_refused_when_token_is_not_configured(
    memory_dir, monkeypatch, app_name, path, kind
):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    _folder, profile, model = memory_dir
    response = _post(app_name, path, kind, WRITE_QUESTION, headers=_auth_headers())
    _assert_refused(response, profile, model)


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_unauthenticated_replace_does_not_change_memory_file(
    memory_dir, configured_token, app_name, path, kind
):
    folder, profile, model = memory_dir
    before = sorted(p.name for p in folder.iterdir())
    response = _post(app_name, path, kind, WRITE_QUESTION)
    _assert_refused(response, profile, model)
    assert sorted(p.name for p in folder.iterdir()) == before


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_authorized_read_returns_the_profile_for_that_question(
    memory_dir, configured_token, app_name, path, kind
):
    _folder, _profile, model = memory_dir
    response = _post(app_name, path, kind, READ_QUESTION, headers=_auth_headers())
    assert response.status_code == 200
    assert PROFILE_FACT in response.text
    assert model.questions, "authorized tool call did not reach the memory agent"
    assert _submitted_question(model.questions[0]) == READ_QUESTION


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_authorized_replace_updates_only_the_requested_fact(
    memory_dir, configured_token, app_name, path, kind
):
    _folder, profile, model = memory_dir
    response = _post(app_name, path, kind, WRITE_QUESTION, headers=_auth_headers())
    assert response.status_code == 200
    text = profile.read_text()
    assert REPLACED_COLOR in text
    assert ORIGINAL_COLOR not in text
    assert PROFILE_FACT in text
    assert model.questions, "authorized tool call did not reach the memory agent"
    assert _submitted_question(model.questions[0]) == WRITE_QUESTION


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
@pytest.mark.parametrize("origin", ALLOWED_ORIGINS)
def test_chatgpt_origins_can_read_tool_responses(app_name, path, kind, origin):
    response = _post(
        app_name,
        path,
        kind,
        READ_QUESTION,
        headers={"Origin": origin, "Authorization": f"Bearer {PLACEHOLDER_TOKEN}"},
    )
    assert response.headers.get("access-control-allow-origin") == origin


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_untrusted_origin_cannot_read_tool_response(app_name, path, kind):
    response = _post(
        app_name,
        path,
        kind,
        READ_QUESTION,
        headers={"Origin": UNTRUSTED_ORIGIN},
    )
    allowed = response.headers.get("access-control-allow-origin")
    assert allowed not in {"*", UNTRUSTED_ORIGIN}


@pytest.mark.parametrize(("app_name", "path", "kind"), TOOL_CALLS)
def test_untrusted_origin_preflight_is_not_allowed(app_name, path, kind):
    with TestClient(APPS[app_name]) as client:
        response = client.options(
            path,
            headers={
                "Origin": UNTRUSTED_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization",
            },
        )
    allowed = response.headers.get("access-control-allow-origin")
    assert allowed not in {"*", UNTRUSTED_ORIGIN}


@pytest.mark.parametrize("script", ENTRYPOINTS)
def test_server_entrypoint_binds_loopback_only(script, monkeypatch):
    captured: dict = {}

    def fake_run(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr("uvicorn.run", fake_run)
    runpy.run_path(str(REPO_ROOT / script), run_name="__main__")
    host = captured["kwargs"].get("host")
    if host is None and len(captured["args"]) >= 2:
        host = captured["args"][1]
    assert host in LOOPBACK_HOSTS
