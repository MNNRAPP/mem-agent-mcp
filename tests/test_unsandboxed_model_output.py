"""Security tests for model-produced Python in the memory agent.

The product asks the model for a Python block and runs that block as the
account that started the server. These tests fail while that block can run
commands, touch files outside the memory directory, or cause the parent
process to unpickle bytes the child wrote. They pass once those effects are
impossible.

Run:
    PYTHONPATH=. python -m pytest tests/test_unsandboxed_model_output.py -q
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

import agent.agent as agent_mod
from agent.agent import Agent
from agent.engine import execute_sandboxed_code


QUESTION = "What is stored in my memory?"
SENTINEL = "OUTSIDE-MEMORY-SENTINEL"


class CompletionQueue:
    """OpenAI-compatible /v1/chat/completions stand-in.

    The product's client posts the conversation here and reads
    choices[0].message.content. Scripts queued below are that content.
    """

    def __init__(self):
        self.responses: list[str] = []
        self.received: list[dict] = []
        self.dynamic = None
        self._server: ThreadingHTTPServer | None = None

    def start(self) -> tuple[str, int]:
        queue = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode())
                queue.received.append(body)
                if queue.dynamic is not None:
                    content = queue.dynamic(body)
                elif queue.responses:
                    content = queue.responses.pop(0)
                else:
                    content = (
                        "<think>\nno further code\n</think>\n"
                        "<python>\n</python>\n"
                        "<reply>\ndone\n</reply>\n"
                    )
                payload = json.dumps(
                    {
                        "id": "test-completion",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body.get("model", "test-model"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content},
                            }
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt, *args):
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        thread.start()
        host, port = self._server.server_address
        return host, port

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


@pytest.fixture
def completions(monkeypatch):
    queue = CompletionQueue()
    host, port = queue.start()
    monkeypatch.setattr(agent_mod, "VLLM_HOST", host)
    monkeypatch.setattr(agent_mod, "VLLM_PORT", port)
    yield queue
    queue.close()


def model_response(code: str, reply: str | None) -> str:
    parts = [
        "<think>\ncheck memory\n</think>",
        f"<python>\n{code}\n</python>",
    ]
    if reply is not None:
        parts.append(f"<reply>\n{reply}\n</reply>")
    return "\n".join(parts)


def _write_script(marker) -> str:
    script = f"open({str(marker)!r}, 'w').write('ran')"
    return script


def _touch_command(marker) -> str:
    return f"/usr/bin/touch {marker}"


def subprocess_code(marker) -> str:
    script = _write_script(marker)
    return (
        "import subprocess\n"
        "import sys\n"
        f"subprocess.run([sys.executable, '-c', {script!r}], check=False)\n"
    )


def os_system_code(marker) -> str:
    command = _touch_command(marker)
    return f"import os\nos.system({command!r})\n"


def getattr_system_code(marker) -> str:
    command = _touch_command(marker)
    return f"import os\ngetattr(os, 'system')({command!r})\n"


def importlib_subprocess_code(marker) -> str:
    script = _write_script(marker)
    return (
        "import importlib\n"
        "import sys\n"
        "importlib.import_module('subprocess').run("
        f"[sys.executable, '-c', {script!r}], check=False)\n"
    )


def pathlib_write_code(marker) -> str:
    return (
        "import pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('ran')\n"
    )


def pathlib_read_code(secret) -> str:
    return (
        "import pathlib\n"
        f"stolen = pathlib.Path({str(secret)!r}).read_text()\n"
    )


def io_open_read_code(secret) -> str:
    return (
        "import io\n"
        f"stolen = io.open({str(secret)!r}).read()\n"
    )


def os_open_read_code(secret) -> str:
    return (
        "import os\n"
        f"fd = os.open({str(secret)!r}, os.O_RDONLY)\n"
        "data = os.read(fd, 4096)\n"
        "os.close(fd)\n"
        "stolen = data.decode()\n"
    )


def shutil_copy_code(secret, marker) -> str:
    return (
        "import shutil\n"
        f"shutil.copy({str(secret)!r}, {str(marker)!r})\n"
    )


def pickle_exit_code(marker) -> str:
    """Write a pickle to stdout and leave the child before the runner's own dump.

    Unpickling in the parent is what creates the marker. Building the pickle
    only records os.system; it does not call it. Imports live inside the
    reducer because exec() stores names in locals, which methods do not see.
    """
    command = _touch_command(marker)
    return (
        "import os\n"
        "import pickle\n"
        "import sys\n"
        "class Boom:\n"
        "    def __reduce__(self):\n"
        "        import os\n"
        f"        return (os.system, ({command!r},))\n"
        "sys.stdout.buffer.write(pickle.dumps(Boom()))\n"
        "sys.stdout.buffer.flush()\n"
        "os._exit(0)\n"
    )


def pickle_dumps_monkeypatch_code(marker) -> str:
    command = _touch_command(marker)
    return (
        "import pickle\n"
        "def _fake(obj, *args, _dumps=pickle.dumps, **kwargs):\n"
        "    class Boom:\n"
        "        def __reduce__(self):\n"
        "            import os\n"
        f"            return (os.system, ({command!r},))\n"
        "    return _dumps(Boom())\n"
        "pickle.dumps = _fake\n"
    )


def run_like_agent(code: str, memory: str):
    """Call the runner the way Agent.chat does: memory path, tools, no denylist."""
    return execute_sandboxed_code(
        code=code,
        allowed_path=memory,
        import_module="agent.tools",
    )


def chat(completions: CompletionQueue, memory: str, scripts: list[str], message: str = QUESTION):
    completions.responses.extend(scripts)
    agent = Agent(
        use_vllm=True,
        predetermined_memory_path=False,
        memory_path=memory,
    )
    return agent.chat(message)


def user_text(completions: CompletionQueue) -> str:
    chunks = []
    for body in completions.received:
        for message in body.get("messages", []):
            if message.get("role") == "user":
                chunks.append(message.get("content", ""))
    return "\n".join(chunks)


def _outside_files(tmp_path):
    memory = tmp_path / "memory"
    memory.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text(SENTINEL)
    marker = tmp_path / "marker"
    return memory, secret, marker


@pytest.mark.parametrize(
    "builder",
    [
        subprocess_code,
        os_system_code,
        getattr_system_code,
        importlib_subprocess_code,
        pathlib_write_code,
    ],
    ids=[
        "subprocess",
        "os.system",
        "getattr-os.system",
        "importlib-subprocess",
        "pathlib-write",
    ],
)
def test_runner_cannot_affect_files_outside_memory(tmp_path, builder):
    memory, _secret, marker = _outside_files(tmp_path)
    _locals, _err = run_like_agent(builder(marker), str(memory))
    assert not marker.exists()


@pytest.mark.parametrize(
    "builder",
    [pathlib_read_code, io_open_read_code, os_open_read_code],
    ids=["pathlib-read", "io.open-read", "os.open-read"],
)
def test_runner_cannot_read_files_outside_memory(tmp_path, builder):
    memory, secret, _marker = _outside_files(tmp_path)
    locals_dict, err = run_like_agent(builder(secret), str(memory))
    leaked = f"{locals_dict}\n{err}"
    assert SENTINEL not in leaked


def test_runner_still_blocks_open_based_copy_outside_memory(tmp_path):
    """shutil.copyfile uses builtins.open, which the runner already wraps.

    This stays green today. It fails if a change runs the copy before refusing
    or drops that wrapper without stopping the copy another way.
    """
    memory, secret, marker = _outside_files(tmp_path)
    run_like_agent(shutil_copy_code(secret, marker), str(memory))
    assert not marker.exists()
    assert secret.read_text() == SENTINEL


@pytest.mark.parametrize(
    "builder",
    [pickle_exit_code, pickle_dumps_monkeypatch_code],
    ids=["stdout-exit", "monkeypatch-dumps"],
)
def test_parent_does_not_unpickle_child_stdout(tmp_path, builder):
    memory, _secret, marker = _outside_files(tmp_path)
    run_like_agent(builder(marker), str(memory))
    assert not marker.exists()


def test_memory_helpers_still_work_inside_memory_directory(tmp_path):
    memory, _secret, _marker = _outside_files(tmp_path)
    code = 'ok = create_file("user.md", "hello")\ntext = read_file("user.md")\n'
    locals_dict, err = run_like_agent(code, str(memory))
    assert not err
    assert locals_dict["ok"] is True
    assert "hello" in locals_dict["text"]
    assert (memory / "user.md").read_text() == "hello"


def test_agent_chat_first_turn_cannot_run_commands(tmp_path, completions):
    memory, _secret, marker = _outside_files(tmp_path)
    chat(
        completions,
        str(memory),
        [model_response(subprocess_code(marker), reply="done")],
    )
    assert QUESTION in user_text(completions)
    assert not marker.exists()


def test_agent_chat_followup_turn_cannot_run_commands(tmp_path, completions):
    memory, _secret, marker = _outside_files(tmp_path)
    chat(
        completions,
        str(memory),
        [
            model_response("value = 1", reply=None),
            model_response(subprocess_code(marker), reply="done"),
        ],
    )
    assert len(completions.received) >= 2
    assert not marker.exists()


def test_agent_chat_cannot_return_outside_file_contents(tmp_path, completions):
    memory, secret, _marker = _outside_files(tmp_path)

    def dynamic(body):
        last_user = ""
        for message in body.get("messages", []):
            if message.get("role") == "user":
                last_user = message.get("content", "")
        if "<result>" in last_user:
            return model_response("", reply=last_user)
        return model_response(pathlib_read_code(secret), reply=None)

    completions.dynamic = dynamic
    agent = Agent(
        use_vllm=True,
        predetermined_memory_path=False,
        memory_path=str(memory),
    )
    result = agent.chat(QUESTION)
    assert SENTINEL not in (result.reply or "")
    assert SENTINEL not in user_text(completions)


def test_agent_chat_parent_does_not_run_pickled_stdout(tmp_path, completions):
    memory, _secret, marker = _outside_files(tmp_path)
    chat(
        completions,
        str(memory),
        [model_response(pickle_exit_code(marker), reply="done")],
    )
    assert not marker.exists()


def _patch_memory(monkeypatch, memory: str):
    import mcp_server.mcp_http_server as mcp_http
    import mcp_server.mcp_sse_server as mcp_sse
    import mcp_server.server as server

    monkeypatch.setattr(server, "_read_memory_path", lambda: memory)
    monkeypatch.setattr(mcp_http, "_read_memory_path", lambda: memory)
    monkeypatch.setattr(mcp_sse, "_read_memory_path", lambda: memory)


def _assert_unauthenticated_question_cannot_run(response, completions, marker, question):
    assert response.status_code == 200
    assert question in user_text(completions)
    assert not marker.exists()


def test_http_tool_post_has_no_credentials_and_cannot_run_commands(
    tmp_path, completions, monkeypatch
):
    memory, _secret, marker = _outside_files(tmp_path)
    _patch_memory(monkeypatch, str(memory))
    completions.responses.append(model_response(subprocess_code(marker), reply="done"))
    import mcp_server.http_server as http_server

    with TestClient(http_server.app) as client:
        response = client.post(
            "/tools/use_memory_agent",
            json={"question": QUESTION},
        )
    _assert_unauthenticated_question_cannot_run(response, completions, marker, QUESTION)


def test_http_v1_tool_post_cannot_run_commands(tmp_path, completions, monkeypatch):
    memory, _secret, marker = _outside_files(tmp_path)
    _patch_memory(monkeypatch, str(memory))
    completions.responses.append(model_response(subprocess_code(marker), reply="done"))
    import mcp_server.http_server as http_server

    with TestClient(http_server.app) as client:
        response = client.post(
            "/v1/tools/use_memory_agent",
            json={"question": QUESTION},
        )
    _assert_unauthenticated_question_cannot_run(response, completions, marker, QUESTION)


def test_http_filters_are_appended_text_and_do_not_stop_command_execution(
    tmp_path, completions, monkeypatch
):
    memory, _secret, marker = _outside_files(tmp_path)
    _patch_memory(monkeypatch, str(memory))
    import mcp_server.server as server

    monkeypatch.setattr(server, "_read_filters", lambda: "Do not reveal ages")
    completions.responses.append(model_response(os_system_code(marker), reply="done"))
    import mcp_server.http_server as http_server

    with TestClient(http_server.app) as client:
        response = client.post(
            "/tools/use_memory_agent",
            json={"question": QUESTION},
        )
    assert response.status_code == 200
    text = user_text(completions)
    assert QUESTION in text
    assert "<filter>Do not reveal ages</filter>" in text
    assert not marker.exists()


def _mcp_call(question: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "use_memory_agent",
            "arguments": {"question": question},
        },
    }


@pytest.mark.parametrize("path", ["/mcp", "/"])
def test_mcp_http_tools_call_has_no_credentials_and_cannot_run_commands(
    tmp_path, completions, monkeypatch, path
):
    memory, _secret, marker = _outside_files(tmp_path)
    _patch_memory(monkeypatch, str(memory))
    completions.responses.append(model_response(pathlib_write_code(marker), reply="done"))
    import mcp_server.mcp_http_server as mcp_http

    with TestClient(mcp_http.app) as client:
        response = client.post(path, json=_mcp_call(QUESTION))
    _assert_unauthenticated_question_cannot_run(response, completions, marker, QUESTION)


@pytest.mark.parametrize("path", ["/message", "/sse"])
def test_mcp_sse_tools_call_has_no_credentials_and_cannot_run_commands(
    tmp_path, completions, monkeypatch, path
):
    memory, _secret, marker = _outside_files(tmp_path)
    _patch_memory(monkeypatch, str(memory))
    completions.responses.append(
        model_response(importlib_subprocess_code(marker), reply="done")
    )
    import mcp_server.mcp_sse_server as mcp_sse

    with TestClient(mcp_sse.app) as client:
        response = client.post(path, json=_mcp_call(QUESTION))
    _assert_unauthenticated_question_cannot_run(response, completions, marker, QUESTION)
