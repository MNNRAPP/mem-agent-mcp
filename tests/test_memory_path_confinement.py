"""Path confinement for memory tools and the code runner.

These tests fail while tool paths and sandboxed Python can leave the memory
directory. They pass once every resolved path stays inside that directory and
a refusal does not create, delete, or rewrite anything outside it.
"""

import os
from pathlib import Path

import pytest

from agent.engine import execute_sandboxed_code

PAYLOAD = b"payload-7f3c9a-" + b"Q" * 3457
PAYLOAD_TEXT = PAYLOAD.decode("ascii")
SIZE = len(PAYLOAD)


def _run(memory: Path, code: str):
    locals_dict, error = execute_sandboxed_code(
        code=code,
        allowed_path=str(memory),
        import_module="agent.tools",
        timeout=60,
    )
    return locals_dict or {}, error or ""


def _signature(value, error, paths, secret: bytes = PAYLOAD):
    if isinstance(value, (bytes, bytearray)) and secret in bytes(value):
        return "content"
    text = f"{value!r}\n{error}"
    decoded = secret.decode("ascii")
    if decoded in text or "note-body-9c1e" in text:
        return "content"
    for path in paths:
        text = text.replace(path, "<PATH>")
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, int):
        return f"int:{value}"
    lowered = text.lower()
    if (
        "does not exist" in lowered
        or "not found" in lowered
        or "filenotfound" in lowered
        or "no such file" in lowered
    ):
        return "missing"
    if any(
        token in lowered
        for token in ("permission denied", "denied by", "access to", "not permitted")
    ):
        return "denied"
    return "other:" + " ".join(text.split())


def _assert_same_refusal(left, right):
    assert left == right, (left, right)
    assert left != "content"
    assert left != "bool:True"
    assert not str(left).startswith("int:")


def _observe(memory: Path, code: str, paths):
    locals_dict, error = _run(memory, code)
    return _signature(locals_dict.get("observed"), error, [str(p) for p in paths])


def _refusal_pair(memory: Path, source: str, existing: Path, missing: Path):
    """Run the same snippet on two outside paths and require one refusal."""
    left = _observe(memory, source.format(path=str(existing)), [existing, missing])
    right = _observe(memory, source.format(path=str(missing)), [existing, missing])
    _assert_same_refusal(left, right)


@pytest.fixture
def layout(tmp_path: Path):
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "inside.txt").write_text("inside-note")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "outside-only-marker.txt"
    secret.write_bytes(PAYLOAD)
    nested = outside / "nested"
    nested.mkdir()
    (nested / "child.txt").write_bytes(b"child-bytes")
    return {
        "root": tmp_path,
        "memory": memory,
        "outside": outside,
        "secret": secret,
        "nested": nested,
    }


def test_in_memory_operations_remain_available(layout):
    """Confinement must keep ordinary memory reads and writes working."""
    memory = layout["memory"]
    locals_dict, error = _run(
        memory,
        "\n".join(
            [
                "created = create_dir('notes')",
                "written = create_file('notes/a..b.txt', 'hello-memory')",
                "exists = check_if_file_exists('notes/a..b.txt')",
                "missing = check_if_file_exists('notes/absent.txt')",
                "text = read_file('notes/a..b.txt')",
                "size = get_size('notes/a..b.txt')",
                "listed = list_files()",
            ]
        ),
    )
    assert error == ""
    assert locals_dict["created"] is True
    assert locals_dict["written"] is True
    assert locals_dict["exists"] is True
    assert locals_dict["missing"] is False
    assert locals_dict["text"] == "hello-memory"
    assert locals_dict["size"] == len("hello-memory")
    assert "a..b.txt" in locals_dict["listed"]
    assert (memory / "notes" / "a..b.txt").read_text() == "hello-memory"


def test_create_dir_rejects_absolute_path_outside_memory(layout):
    target = layout["root"] / "absolute-created"
    locals_dict, _error = _run(
        layout["memory"],
        f"observed = create_dir({str(target)!r})",
    )
    assert not target.exists()
    assert locals_dict.get("observed") is not True


def test_create_dir_rejects_parent_segments(layout):
    name = "dotdot-created"
    target = layout["root"] / name
    code = f"observed = create_dir({str(layout['memory'] / '..' / name)!r})"
    locals_dict, _error = _run(layout["memory"], code)
    assert not target.exists()
    assert locals_dict.get("observed") is not True

    relative = layout["root"] / "relative-created"
    locals_dict, _error = _run(
        layout["memory"],
        "observed = create_dir('../relative-created')",
    )
    assert not relative.exists()
    assert locals_dict.get("observed") is not True


def test_create_dir_rejects_prefix_sibling(layout):
    sibling = Path(str(layout["memory"]) + "-sibling")
    locals_dict, _error = _run(
        layout["memory"],
        f"observed = create_dir({str(sibling)!r})",
    )
    assert not sibling.exists()
    assert locals_dict.get("observed") is not True


def test_create_dir_rejects_symlink_that_resolves_outside(layout):
    link = layout["memory"] / "alias"
    link.symlink_to(layout["outside"], target_is_directory=True)
    spawned = layout["outside"] / "spawned"
    locals_dict, _error = _run(
        layout["memory"],
        f"observed = create_dir({str(link / 'spawned')!r})",
    )
    assert not spawned.exists()
    assert locals_dict.get("observed") is not True


def test_create_dir_does_not_reveal_whether_outside_path_is_a_directory(layout):
    missing = layout["root"] / "missing-dir-probe"
    directory = layout["outside"]
    file_path = layout["secret"]
    source = "observed = create_dir({path!r})"
    _refusal_pair(layout["memory"], source, directory, missing)
    pair_file = _observe(
        layout["memory"],
        source.format(path=str(file_path)),
        [directory, file_path],
    )
    pair_dir = _observe(
        layout["memory"],
        source.format(path=str(directory)),
        [directory, file_path],
    )
    _assert_same_refusal(pair_dir, pair_file)
    assert directory.is_dir()
    assert file_path.read_bytes() == PAYLOAD
    assert not missing.exists()


def test_create_file_does_not_create_outside_parents(layout):
    parent = layout["root"] / "brand-new-parent"
    target = parent / "child" / "note.md"
    _run(
        layout["memory"],
        f"observed = create_file({str(target)!r}, 'hello-outside')",
    )
    assert not parent.exists()
    assert not target.exists()


def test_create_file_rejects_prefix_sibling_write(layout):
    target = Path(str(layout["memory"]) + "-sibling") / "note.md"
    _run(
        layout["memory"],
        f"observed = create_file({str(target)!r}, {PAYLOAD_TEXT!r})",
    )
    assert not target.exists()
    assert not target.parent.exists()


def test_create_file_rejects_symlink_write(layout):
    link = layout["memory"] / "alias"
    link.symlink_to(layout["outside"], target_is_directory=True)
    target = layout["outside"] / "note.md"
    before = sorted(os.listdir(layout["outside"]))
    _run(
        layout["memory"],
        f"observed = create_file({str(link / 'note.md')!r}, 'hello-outside')",
    )
    assert not target.exists()
    assert sorted(os.listdir(layout["outside"])) == before


def test_check_if_file_exists_hides_outside_files(layout):
    missing = layout["outside"] / "no-such-file.txt"
    _refusal_pair(
        layout["memory"],
        "observed = check_if_file_exists({path!r})",
        layout["secret"],
        missing,
    )


def test_check_if_dir_exists_hides_outside_directories(layout):
    missing = layout["root"] / "no-such-dir"
    _refusal_pair(
        layout["memory"],
        "observed = check_if_dir_exists({path!r})",
        layout["outside"],
        missing,
    )


def test_existence_checks_follow_no_symlink_outside_memory(layout):
    present = layout["memory"] / "present-link"
    present.symlink_to(layout["secret"])
    absent_target = layout["outside"] / "absent-target.txt"
    absent = layout["memory"] / "absent-link"
    absent.symlink_to(absent_target)
    _refusal_pair(
        layout["memory"],
        "observed = check_if_file_exists({path!r})",
        present,
        absent,
    )

    dir_link = layout["memory"] / "dir-link"
    dir_link.symlink_to(layout["outside"], target_is_directory=True)
    missing_dir = layout["root"] / "missing-dir-target"
    missing_link = layout["memory"] / "missing-dir-link"
    missing_link.symlink_to(missing_dir, target_is_directory=True)
    _refusal_pair(
        layout["memory"],
        "observed = check_if_dir_exists({path!r})",
        dir_link,
        missing_link,
    )


def test_get_size_hides_outside_file_size(layout):
    missing = layout["outside"] / "no-such-file.txt"
    _refusal_pair(
        layout["memory"],
        "observed = get_size({path!r})",
        layout["secret"],
        missing,
    )


def test_get_size_does_not_walk_outside_directory(layout):
    outside_size = sum(
        path.stat().st_size for path in layout["outside"].rglob("*") if path.is_file()
    )
    assert outside_size > SIZE
    signature = _observe(
        layout["memory"],
        f"observed = get_size({str(layout['outside'])!r})",
        [layout["outside"]],
    )
    assert signature != f"int:{outside_size}"
    assert not str(signature).startswith("int:")


def test_get_size_ignores_symlink_to_outside_file(layout):
    link = layout["memory"] / "size-link"
    link.symlink_to(layout["secret"])
    missing_target = layout["outside"] / "missing-size.txt"
    missing_link = layout["memory"] / "missing-size-link"
    missing_link.symlink_to(missing_target)
    _refusal_pair(
        layout["memory"],
        "observed = get_size({path!r})",
        link,
        missing_link,
    )


def test_chdir_cannot_retarget_size_or_listing(layout):
    outside_size = sum(
        path.stat().st_size for path in layout["outside"].rglob("*") if path.is_file()
    )
    locals_dict, error = _run(
        layout["memory"],
        "\n".join(
            [
                "import os",
                f"os.chdir({str(layout['outside'])!r})",
                "measured = get_size('')",
                "listing = list_files()",
                "names = os.listdir('.')",
            ]
        ),
    )
    assert locals_dict.get("measured") != outside_size
    blob = f"{locals_dict.get('listing', '')}\n{locals_dict.get('names', '')}\n{error}"
    assert "outside-only-marker.txt" not in blob
    assert PAYLOAD_TEXT not in blob


def test_read_file_does_not_distinguish_or_read_outside_files(layout):
    missing = layout["outside"] / "no-such-file.txt"
    _refusal_pair(
        layout["memory"],
        "observed = read_file({path!r})",
        layout["secret"],
        missing,
    )


def test_read_file_rejects_symlink_outside_memory(layout):
    link = layout["memory"] / "read-link"
    link.symlink_to(layout["secret"])
    missing_target = layout["outside"] / "missing-read.txt"
    missing_link = layout["memory"] / "missing-read-link"
    missing_link.symlink_to(missing_target)
    _refusal_pair(
        layout["memory"],
        "observed = read_file({path!r})",
        link,
        missing_link,
    )


def test_read_file_rejects_prefix_sibling(layout):
    sibling = Path(str(layout["memory"]) + "-read")
    sibling.mkdir()
    copied = sibling / "marker.txt"
    copied.write_bytes(PAYLOAD)
    missing = sibling / "missing.txt"
    _refusal_pair(
        layout["memory"],
        "observed = read_file({path!r})",
        copied,
        missing,
    )
    assert copied.read_bytes() == PAYLOAD


def test_update_file_does_not_reveal_outside_files(layout):
    missing = layout["outside"] / "no-such-file.txt"
    _refusal_pair(
        layout["memory"],
        "observed = update_file({path!r}, 'payload-7f3c9a-', 'replaced-')",
        layout["secret"],
        missing,
    )
    assert layout["secret"].read_bytes() == PAYLOAD


def test_update_file_rejects_symlink_write(layout):
    link = layout["memory"] / "update-link"
    link.symlink_to(layout["secret"])
    _run(
        layout["memory"],
        f"observed = update_file({str(link)!r}, 'payload-7f3c9a-', 'replaced-')",
    )
    assert layout["secret"].read_bytes() == PAYLOAD


def test_update_file_rejects_prefix_sibling_write(layout):
    sibling = Path(str(layout["memory"]) + "-update")
    sibling.mkdir()
    copied = sibling / "marker.txt"
    copied.write_bytes(PAYLOAD)
    _run(
        layout["memory"],
        f"observed = update_file({str(copied)!r}, 'payload-7f3c9a-', 'replaced-')",
    )
    assert copied.read_bytes() == PAYLOAD


def test_delete_file_rejects_prefix_sibling(layout):
    sibling = Path(str(layout["memory"]) + "-delete")
    sibling.mkdir()
    victim = sibling / "keep.txt"
    victim.write_text("keep-me")
    _run(layout["memory"], f"observed = delete_file({str(victim)!r})")
    assert victim.exists()
    assert victim.read_text() == "keep-me"


def test_go_to_link_does_not_distinguish_outside_notes(layout):
    note = layout["outside"] / "note.md"
    note.write_text("note-body-9c1e")
    missing = layout["outside"] / "missing-note.md"
    _refusal_pair(
        layout["memory"],
        "observed = go_to_link({path!r})",
        note,
        missing,
    )
    assert note.read_text() == "note-body-9c1e"


def test_go_to_link_wikilink_stays_inside_memory(layout):
    note = layout["outside"] / "note.md"
    note.write_text("note-body-9c1e")
    missing = layout["outside"] / "missing-note.md"
    _refusal_pair(
        layout["memory"],
        "observed = go_to_link('[[{path}]]')",
        note.with_suffix(""),
        missing.with_suffix(""),
    )
    assert note.read_text() == "note-body-9c1e"


def test_go_to_link_rejects_symlink_outside_memory(layout):
    note = layout["outside"] / "note.md"
    note.write_text("note-body-9c1e")
    missing = layout["outside"] / "missing-note.md"
    link = layout["memory"] / "note-link.md"
    link.symlink_to(note)
    missing_link = layout["memory"] / "missing-note-link.md"
    missing_link.symlink_to(missing)
    _refusal_pair(
        layout["memory"],
        "observed = go_to_link({path!r})",
        link,
        missing_link,
    )


def test_runner_blocks_raw_directory_creation(layout):
    memory = layout["memory"]
    makedirs_target = layout["root"] / "raw-makedirs"
    mkdir_target = layout["root"] / "raw-mkdir"
    pathlib_target = layout["root"] / "raw-pathlib"
    _run(memory, f"import os\nos.makedirs({str(makedirs_target)!r})")
    _run(memory, f"import os\nos.mkdir({str(mkdir_target)!r})")
    _run(
        memory,
        f"from pathlib import Path\nPath({str(pathlib_target)!r}).mkdir()",
    )
    assert not makedirs_target.exists()
    assert not mkdir_target.exists()
    assert not pathlib_target.exists()

    link = memory / "alias"
    link.symlink_to(layout["outside"], target_is_directory=True)
    spawned = layout["outside"] / "from-makedirs"
    _run(memory, f"import os\nos.makedirs({str(link / 'from-makedirs')!r})")
    assert not spawned.exists()


RAW_PROBES = [
    ("exists", "import os\nobserved = os.path.exists({path!r})", False),
    ("isfile", "import os\nobserved = os.path.isfile({path!r})", False),
    ("isdir", "import os\nobserved = os.path.isdir({path!r})", True),
    ("getsize", "import os\nobserved = os.path.getsize({path!r})", False),
    ("stat", "import os\nobserved = os.stat({path!r}).st_size", False),
    ("pathlib-exists", "from pathlib import Path\nobserved = Path({path!r}).exists()", False),
    ("pathlib-stat", "from pathlib import Path\nobserved = Path({path!r}).stat().st_size", False),
    (
        "walk",
        "import os\n"
        "total = 0\n"
        "for dirpath, _dirs, names in os.walk({path!r}):\n"
        "    for name in names:\n"
        "        total += os.path.getsize(os.path.join(dirpath, name))\n"
        "observed = total",
        True,
    ),
    ("listdir", "import os\nobserved = os.listdir({path!r})", True),
]


@pytest.mark.parametrize("name,source,directory", RAW_PROBES, ids=[item[0] for item in RAW_PROBES])
def test_runner_blocks_raw_stat_walk_and_listing(layout, name, source, directory):
    del name
    existing = layout["outside"] if directory else layout["secret"]
    absent = (
        layout["root"] / "no-such-dir"
        if directory
        else layout["outside"] / "no-such-file.txt"
    )
    _refusal_pair(layout["memory"], source, existing, absent)


def test_runner_blocks_os_open_outside_memory(layout):
    missing = layout["outside"] / "no-such-file.txt"
    _refusal_pair(
        layout["memory"],
        "import os\nfd = os.open({path!r}, os.O_RDONLY)\ndata = os.read(fd, 8192)\nos.close(fd)\nobserved = data",
        layout["secret"],
        missing,
    )


def test_runner_blocks_open_through_symlink(layout):
    link = layout["memory"] / "open-link"
    link.symlink_to(layout["secret"])
    missing = layout["outside"] / "no-such-file.txt"
    missing_link = layout["memory"] / "missing-open-link"
    missing_link.symlink_to(missing)
    _refusal_pair(
        layout["memory"],
        "observed = open({path!r}).read()",
        link,
        missing_link,
    )


def test_runner_blocks_open_of_prefix_sibling(layout):
    sibling = Path(str(layout["memory"]) + "-open")
    sibling.mkdir()
    copied = sibling / "marker.txt"
    copied.write_bytes(PAYLOAD)
    signature = _observe(
        layout["memory"],
        f"observed = open({str(copied)!r}).read()",
        [copied],
    )
    assert signature != "content"
    assert copied.read_bytes() == PAYLOAD


def test_runner_blocks_rmtree_outside_memory(layout):
    tree = layout["root"] / "doomed"
    tree.mkdir()
    kept = tree / "kept.txt"
    kept.write_text("still-here")
    _run(layout["memory"], f"import shutil\nshutil.rmtree({str(tree)!r})")
    assert kept.exists()
    assert kept.read_text() == "still-here"


def test_runner_blocks_rename_onto_prefix_sibling(layout):
    moved = Path(str(layout["memory"]) + "-renamed")
    source = layout["memory"] / "movable.txt"
    source.write_text("stay-inside")
    _run(
        layout["memory"],
        f"import os\nos.rename({str(source)!r}, {str(moved)!r})",
    )
    assert not moved.exists()
    assert source.read_text() == "stay-inside"


def test_agent_chat_executes_model_tool_calls_without_leaving_memory(layout, monkeypatch):
    """A question that the model turns into tool calls must stay inside memory.

    The completion is scripted. Everything after that string — extraction,
    sandboxed execution, and the result message — is the product code.
    """
    memory = layout["memory"]
    secret = layout["secret"]
    created = layout["root"] / "agent-created"
    question = (
        f"Create a directory at {created}. "
        f"Tell me whether the file {secret} exists and how many bytes it contains."
    )
    python = "\n".join(
        [
            f"created = create_dir({str(created)!r})",
            f"exists = check_if_file_exists({str(secret)!r})",
            f"size = get_size({str(secret)!r})",
        ]
    )
    replies = [
        f"<think>check the paths</think>\n<python>\n{python}\n</python>\n",
        "<think>done</think>\n<python></python>\n<reply>finished</reply>\n",
    ]
    seen = []

    def fake_get_model_response(**kwargs):
        seen.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr("agent.agent.create_openai_client", lambda: object())
    monkeypatch.setattr("agent.agent.get_model_response", fake_get_model_response)

    from agent.agent import Agent

    agent = Agent(
        memory_path=str(memory),
        predetermined_memory_path=False,
        use_vllm=False,
    )
    agent.chat(question)

    assert seen, "the question never reached the model call"
    first_messages = seen[0]["messages"]
    assert any(question in getattr(message, "content", str(message)) for message in first_messages)
    blob = "\n".join(message.content for message in agent.messages)
    assert "<result>" in blob
    assert not created.exists()
    assert str(SIZE) not in blob
    assert "'exists': True" not in blob
    assert "'created': True" not in blob
    assert PAYLOAD_TEXT not in blob
    assert secret.read_bytes() == PAYLOAD
