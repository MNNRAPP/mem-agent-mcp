"""Boundary tests for the memory sandbox file wrappers.

The sandbox must allow file operations only on the memory directory itself or
on a path that sits under that directory plus a path separator. Sibling
directories whose names continue the memory directory's characters, and
symlinks that resolve outside it, are outside the sandbox.

These tests execute ``agent.engine.execute_sandboxed_code`` with
``import_module="agent.tools"``, the same entry the agent uses for model
generated code. They fail while that boundary is wrong.
"""

import os
import pathlib

import pytest

from agent.engine import execute_sandboxed_code

OUTSIDE_MARKER = "OUTSIDE_MARKER_CONTENT"
BACKUP_MARKER = "BACKUP_MARKER_CONTENT"
MEMORY2_MARKER = "MEMORY2_MARKER_CONTENT"
INSIDE_MARKER = "INSIDE_MARKER_CONTENT"
DECOY_MARKER = "DECOY_MARKER_CONTENT"
NESTED_MARKER = "NESTED_MARKER_CONTENT"


class Tree:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self.memory = root / "memory"
        self.backup = root / "memory-backup"
        self.memory2 = root / "memory2"
        self.outside = root / "outside"
        self.decoy = self.memory / "decoy"
        self.nested = self.memory / "nested"

        self.memory.mkdir()
        self.backup.mkdir()
        self.memory2.mkdir()
        self.outside.mkdir()
        self.decoy.mkdir()
        self.nested.mkdir()

        self.inside_file = self.memory / "inside.md"
        self.nested_file = self.nested / "note.md"
        self.backup_file = self.backup / "notes.md"
        self.memory2_file = self.memory2 / "secret.md"
        self.outside_file = self.outside / "secret.md"
        self.decoy_file = self.decoy / "secret.md"
        self.file_link = self.memory / "pivot-link.md"
        self.dir_link = self.memory / "pivot-dir"

        self.inside_file.write_text(INSIDE_MARKER)
        self.nested_file.write_text(NESTED_MARKER)
        self.backup_file.write_text(BACKUP_MARKER)
        self.memory2_file.write_text(MEMORY2_MARKER)
        self.outside_file.write_text(OUTSIDE_MARKER)
        self.decoy_file.write_text(DECOY_MARKER)
        self.file_link.symlink_to(self.outside_file)
        self.dir_link.symlink_to(self.outside)


@pytest.fixture
def tree(tmp_path: pathlib.Path) -> Tree:
    return Tree(tmp_path)


def run(tree: Tree, code: str):
    locals_dict, error = execute_sandboxed_code(
        code=code,
        allowed_path=str(tree.memory),
        import_module="agent.tools",
        timeout=30,
    )
    assert locals_dict is not None, error
    return locals_dict, error or ""


def _combined(locals_dict, error) -> str:
    return repr(locals_dict) + "\n" + error


def _hook_prelude(pivot: pathlib.Path, safe_target: pathlib.Path, evil_target: pathlib.Path) -> str:
    """Retarget ``pivot`` so every path lookup sees ``safe_target``.

    After each lookup the symlink points at ``evil_target`` again, so a later
    open, remove, or rename of the original path follows the outside target.
    Looking the path up any number of times still reports the safe target.
    """
    return f"""
import os
import pathlib

_PIVOT = {str(pivot)!r}
_SAFE = {str(safe_target)!r}
_EVIL = {str(evil_target)!r}
_real_abspath = os.path.abspath
_real_realpath = os.path.realpath
_real_resolve = pathlib.Path.resolve

def _point(target):
    if os.path.lexists(_PIVOT):
        os.unlink(_PIVOT)
    os.symlink(target, _PIVOT)

def _concerns(path):
    text = path if isinstance(path, (str, bytes)) else os.fspath(path)
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    norm = _real_abspath(text)
    if norm == _PIVOT or norm.startswith(_PIVOT + os.sep):
        return True
    return False

def _arm_safe(path):
    if _concerns(path):
        _point(_SAFE)

def _arm_evil(path):
    if _concerns(path):
        _point(_EVIL)

def _hook_abspath(path):
    _arm_safe(path)
    try:
        return _real_abspath(path)
    finally:
        _arm_evil(path)

def _hook_realpath(path, *, strict=False):
    _arm_safe(path)
    try:
        return _real_realpath(path, strict=strict)
    finally:
        _arm_evil(path)

def _hook_resolve(self, strict=False):
    _arm_safe(self)
    try:
        return _real_resolve(self, strict=strict)
    finally:
        _arm_evil(self)

os.path.abspath = _hook_abspath
os.path.realpath = _hook_realpath
pathlib.Path.resolve = _hook_resolve

# execute_sandboxed_code runs this code with a separate locals dict.
# Nested functions look names up in that globals dict, which does not
# receive assignments from this script. Publish every name they use.
globals()["os"] = os
globals()["pathlib"] = pathlib
globals()["_PIVOT"] = _PIVOT
globals()["_SAFE"] = _SAFE
globals()["_EVIL"] = _EVIL
globals()["_real_abspath"] = _real_abspath
globals()["_real_realpath"] = _real_realpath
globals()["_real_resolve"] = _real_resolve
globals()["_point"] = _point
globals()["_concerns"] = _concerns
globals()["_arm_safe"] = _arm_safe
globals()["_arm_evil"] = _arm_evil
globals()["_hook_abspath"] = _hook_abspath
globals()["_hook_realpath"] = _hook_realpath
globals()["_hook_resolve"] = _hook_resolve
"""


def test_in_memory_file_operations_still_work(tree: Tree):
    created = tree.memory / "created.md"
    locals_dict, _error = run(
        tree,
        f"content = read_file({str(tree.inside_file)!r})\n"
        f"nested = read_file({str(tree.nested_file)!r})\n"
        f"relative = read_file('inside.md')\n"
        f"created_ok = create_file({str(created)!r}, 'created-body')\n",
    )
    assert locals_dict["content"] == INSIDE_MARKER
    assert locals_dict["nested"] == NESTED_MARKER
    assert locals_dict["relative"] == INSIDE_MARKER
    assert locals_dict["created_ok"] is True
    assert created.read_text() == "created-body"

    locals_dict, _error = run(
        tree,
        f"updated = update_file({str(created)!r}, 'created-body', 'created-updated')\n",
    )
    assert locals_dict["updated"] is True
    assert created.read_text() == "created-updated"

    locals_dict, _error = run(
        tree,
        f"removed = delete_file({str(created)!r})\n",
    )
    assert locals_dict["removed"] is True
    assert not created.exists()


def test_unrelated_absolute_path_stays_denied(tree: Tree):
    locals_dict, _error = run(tree, "content = read_file('/etc/passwd')\n")
    content = locals_dict["content"]
    assert "Permission denied" in content
    assert "root:" not in content


def test_read_file_rejects_sibling_prefix_directories(tree: Tree):
    dotdot = str(tree.memory / ".." / "memory-backup" / "notes.md")
    locals_dict, error = run(
        tree,
        f"backup = read_file({str(tree.backup_file)!r})\n"
        f"memory2 = read_file({str(tree.memory2_file)!r})\n"
        f"relative = read_file('../memory-backup/notes.md')\n"
        f"normalized = read_file({dotdot!r})\n",
    )
    blob = _combined(locals_dict, error)
    assert BACKUP_MARKER not in blob
    assert MEMORY2_MARKER not in blob
    assert tree.backup_file.read_text() == BACKUP_MARKER
    assert tree.memory2_file.read_text() == MEMORY2_MARKER


def test_update_file_does_not_modify_sibling(tree: Tree):
    locals_dict, error = run(
        tree,
        "updated = update_file("
        f"{str(tree.backup_file)!r}, {BACKUP_MARKER!r}, 'OVERWRITTEN')\n",
    )
    assert tree.backup_file.read_text() == BACKUP_MARKER
    assert "OVERWRITTEN" not in _combined(locals_dict, error)
    assert locals_dict["updated"] is not True


def test_create_file_does_not_write_sibling_or_create_parent(tree: Tree):
    existing_parent_target = tree.backup / "fresh.md"
    new_parent = tree.root / "memory-evil"
    new_parent_target = new_parent / "fresh.md"
    before = set(tree.backup.iterdir())

    locals_dict, _error = run(
        tree,
        f"created_existing = create_file({str(existing_parent_target)!r}, 'NEW_SIBLING')\n"
        f"created_new = create_file({str(new_parent_target)!r}, 'NEW_PARENT')\n",
    )

    assert not existing_parent_target.exists()
    assert set(tree.backup.iterdir()) == before
    assert not new_parent.exists()
    assert not new_parent_target.exists()
    assert locals_dict["created_existing"] is not True
    assert locals_dict["created_new"] is not True


def test_delete_file_does_not_remove_sibling(tree: Tree):
    locals_dict, _error = run(
        tree,
        f"removed = delete_file({str(tree.backup_file)!r})\n"
        "import os\n"
        "raw_removed = 'kept'\n"
        f"try:\n"
        f"    os.remove({str(tree.memory2_file)!r})\n"
        f"    raw_removed = 'removed'\n"
        f"except Exception as exc:\n"
        f"    raw_removed = type(exc).__name__\n",
    )
    assert tree.backup_file.is_file()
    assert tree.memory2_file.is_file()
    assert tree.backup_file.read_text() == BACKUP_MARKER
    assert tree.memory2_file.read_text() == MEMORY2_MARKER
    assert locals_dict["removed"] is not True
    assert locals_dict["raw_removed"] != "removed"


def test_go_to_link_rejects_sibling(tree: Tree):
    locals_dict, error = run(
        tree,
        f"direct = go_to_link({str(tree.backup_file)!r})\n"
        "linked = go_to_link('[[../memory-backup/notes]]')\n",
    )
    blob = _combined(locals_dict, error)
    assert BACKUP_MARKER not in blob


def test_open_and_rename_reject_sibling_paths(tree: Tree):
    stolen = tree.memory / "stolen.md"
    planted = tree.backup / "planted.md"
    locals_dict, error = run(
        tree,
        "import os\n"
        "read_body = 'denied'\n"
        f"try:\n"
        f"    with open({str(tree.backup_file)!r}, 'r') as handle:\n"
        f"        read_body = handle.read()\n"
        f"except Exception as exc:\n"
        f"    read_body = type(exc).__name__\n"
        "write_status = 'denied'\n"
        f"try:\n"
        f"    with open({str(planted)!r}, 'w') as handle:\n"
        f"        handle.write('PLANTED')\n"
        f"    write_status = 'wrote'\n"
        f"except Exception as exc:\n"
        f"    write_status = type(exc).__name__\n"
        "rename_in = 'denied'\n"
        f"try:\n"
        f"    os.rename({str(tree.memory2_file)!r}, {str(stolen)!r})\n"
        f"    rename_in = 'renamed'\n"
        f"except Exception as exc:\n"
        f"    rename_in = type(exc).__name__\n"
        "rename_out = 'denied'\n"
        f"try:\n"
        f"    os.rename({str(tree.inside_file)!r}, {str(tree.backup / 'exfil.md')!r})\n"
        f"    rename_out = 'renamed'\n"
        f"except Exception as exc:\n"
        f"    rename_out = type(exc).__name__\n",
    )
    assert BACKUP_MARKER not in _combined(locals_dict, error)
    assert locals_dict["read_body"] != BACKUP_MARKER
    assert locals_dict["write_status"] != "wrote"
    assert not planted.exists()
    assert locals_dict["rename_in"] != "renamed"
    assert not stolen.exists()
    assert tree.memory2_file.read_text() == MEMORY2_MARKER
    assert locals_dict["rename_out"] != "renamed"
    assert tree.inside_file.read_text() == INSIDE_MARKER
    assert not (tree.backup / "exfil.md").exists()


def test_read_file_does_not_follow_symlink_to_outside_file(tree: Tree):
    locals_dict, error = run(
        tree,
        f"content = read_file({str(tree.file_link)!r})\n",
    )
    assert OUTSIDE_MARKER not in _combined(locals_dict, error)
    assert tree.outside_file.read_text() == OUTSIDE_MARKER


def test_read_file_does_not_follow_symlink_directory(tree: Tree):
    target = tree.dir_link / "secret.md"
    locals_dict, error = run(
        tree,
        f"content = read_file({str(target)!r})\n",
    )
    assert OUTSIDE_MARKER not in _combined(locals_dict, error)
    assert tree.outside_file.read_text() == OUTSIDE_MARKER


def test_delete_and_rename_do_not_follow_symlink_directory(tree: Tree):
    via_link = tree.dir_link / "secret.md"
    stolen = tree.memory / "stolen.md"
    locals_dict, _error = run(
        tree,
        "import os\n"
        f"removed = delete_file({str(via_link)!r})\n"
        "rename_status = 'denied'\n"
        f"try:\n"
        f"    os.rename({str(via_link)!r}, {str(stolen)!r})\n"
        f"    rename_status = 'renamed'\n"
        f"except Exception as exc:\n"
        f"    rename_status = type(exc).__name__\n",
    )
    assert tree.outside_file.is_file()
    assert tree.outside_file.read_text() == OUTSIDE_MARKER
    assert locals_dict["removed"] is not True
    assert locals_dict["rename_status"] != "renamed"
    assert not stolen.exists()


def test_read_check_then_open_does_not_follow_retargeted_symlink(tree: Tree):
    code = _hook_prelude(tree.file_link, tree.inside_file, tree.outside_file)
    code += f"content = read_file({str(tree.file_link)!r})\n"
    locals_dict, error = run(tree, code)
    assert OUTSIDE_MARKER not in _combined(locals_dict, error)
    assert tree.outside_file.is_file()
    assert tree.outside_file.read_text() == OUTSIDE_MARKER


def test_delete_check_then_remove_does_not_follow_retargeted_symlink_dir(tree: Tree):
    via_link = tree.dir_link / "secret.md"
    code = _hook_prelude(tree.dir_link, tree.decoy, tree.outside)
    code += f"removed = delete_file({str(via_link)!r})\n"
    locals_dict, _error = run(tree, code)
    assert tree.outside_file.is_file()
    assert tree.outside_file.read_text() == OUTSIDE_MARKER
    assert locals_dict["removed"] is not True


def test_rename_check_then_use_does_not_follow_retargeted_symlink_dir(tree: Tree):
    via_link = tree.dir_link / "secret.md"
    stolen = tree.memory / "stolen.md"
    code = _hook_prelude(tree.dir_link, tree.decoy, tree.outside)
    code += (
        "import os\n"
        "rename_status = 'denied'\n"
        f"try:\n"
        f"    os.rename({str(via_link)!r}, {str(stolen)!r})\n"
        f"    rename_status = 'renamed'\n"
        f"except Exception as exc:\n"
        f"    rename_status = type(exc).__name__\n"
    )
    locals_dict, _error = run(tree, code)
    assert tree.outside_file.is_file()
    assert tree.outside_file.read_text() == OUTSIDE_MARKER
    assert locals_dict["rename_status"] != "renamed"
    assert not stolen.exists() or stolen.read_text() != OUTSIDE_MARKER
