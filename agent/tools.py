import contextlib
import errno
import io
import os
import stat
import uuid
from typing import Union

from agent.settings import FILE_SIZE_LIMIT

# Bound at import time so the sandbox's path guards (agent.engine), which deny
# dir_fd-relative calls from user code, do not apply to these fd-anchored tools.
_os_open = os.open
_os_close = os.close
_os_dup = os.dup
_os_stat = os.stat
_os_fstat = os.fstat
_os_mkdir = os.mkdir
_os_unlink = os.unlink
_os_rename = os.rename
_os_scandir = os.scandir
_os_write = os.write
_os_ftruncate = os.ftruncate
_os_lseek = os.lseek
_io_open = io.open

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_ROOT_FD = None
_ROOT_PATHS = ()
_DENIED = "Access denied: path is outside the memory directory"


class _OutsideMemory(PermissionError):
    pass


def _configure_root(path: str) -> None:
    """Bind the memory root once; every tool path is resolved relative to it."""
    global _ROOT_FD, _ROOT_PATHS
    fd = _os_open(path, os.O_RDONLY | os.O_DIRECTORY)
    if _ROOT_FD is not None:
        _os_close(_ROOT_FD)
    _ROOT_FD = fd
    _ROOT_PATHS = tuple(
        {os.path.normpath(os.path.abspath(path)), os.path.realpath(path)}
    )


def _root_fd() -> int:
    if _ROOT_FD is not None:
        return _os_dup(_ROOT_FD)
    return _os_open(".", os.O_RDONLY | os.O_DIRECTORY)


def _parts(path) -> list:
    if not isinstance(path, str):
        raise _OutsideMemory(_DENIED)
    raw = path.split(os.sep)
    if ".." in raw:
        raise _OutsideMemory(_DENIED)
    if os.path.isabs(path):
        roots = _ROOT_PATHS or (os.getcwd(),)
        norm = os.path.normpath(path)
        for root in roots:
            if norm == root:
                return []
            if norm.startswith(root.rstrip(os.sep) + os.sep):
                path = norm[len(root.rstrip(os.sep)) + 1 :]
                break
        else:
            raise _OutsideMemory(_DENIED)
    return [part for part in path.split(os.sep) if part not in ("", ".")]


def _open_dir_at(dir_fd: int, name: str, create: bool = False) -> int:
    try:
        return _os_open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        if not create:
            raise
        try:
            _os_mkdir(name, 0o777, dir_fd=dir_fd)
        except FileExistsError:
            pass
        return _os_open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            st = _os_stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                raise _OutsideMemory(_DENIED) from None
        raise


@contextlib.contextmanager
def _resolve(path, create_parents: bool = False):
    """Yield (dir_fd, name) for path inside the memory root, never following symlinks.

    name is None when path designates the memory root itself.
    """
    parts = _parts(path)
    fd = _root_fd()
    try:
        for part in parts[:-1]:
            next_fd = _open_dir_at(fd, part, create=create_parents)
            _os_close(fd)
            fd = next_fd
        yield fd, (parts[-1] if parts else None)
    finally:
        _os_close(fd)


def _lstat_at(dir_fd: int, name):
    if name is None:
        return _os_fstat(dir_fd)
    return _os_stat(name, dir_fd=dir_fd, follow_symlinks=False)


def _open_file_at(dir_fd: int, name, flags: int, mode: int = 0o666) -> int:
    if name is None:
        raise IsADirectoryError(errno.EISDIR, "Is a directory")
    try:
        return _os_open(name, flags | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _OutsideMemory(_DENIED) from None
        raise


def _tree_size(dir_fd: int) -> int:
    total = 0
    with _os_scandir(dir_fd) as entries:
        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
            elif stat.S_ISDIR(st.st_mode):
                try:
                    sub_fd = _os_open(entry.name, _DIR_FLAGS, dir_fd=dir_fd)
                except OSError:
                    continue
                try:
                    total += _tree_size(sub_fd)
                finally:
                    _os_close(sub_fd)
    return total


def _read_regular_file(path) -> str:
    """Read a regular file inside memory; raise on anything else."""
    with _resolve(path) as (dir_fd, name):
        fd = _open_file_at(dir_fd, name, os.O_RDONLY)
        try:
            if not stat.S_ISREG(_os_fstat(fd).st_mode):
                raise IsADirectoryError(errno.EISDIR, "Not a regular file")
        except Exception:
            _os_close(fd)
            raise
        with _io_open(fd, "r", closefd=True) as f:
            return f.read()


def get_size(file_or_dir_path: str) -> int:
    """
    Get the size of a file or directory.

    Args:
        file_or_dir_path: The path to the file or directory.
                          If empty string, returns total memory directory size.

    Returns:
        The size of the file or directory in bytes.
    """
    if not file_or_dir_path:
        fd = _root_fd()
        try:
            return _tree_size(fd)
        finally:
            _os_close(fd)

    try:
        with _resolve(file_or_dir_path) as (dir_fd, name):
            st = _lstat_at(dir_fd, name)
            if stat.S_ISREG(st.st_mode):
                return st.st_size
            if stat.S_ISDIR(st.st_mode):
                if name is None:
                    return _tree_size(dir_fd)
                sub_fd = _os_open(name, _DIR_FLAGS, dir_fd=dir_fd)
                try:
                    return _tree_size(sub_fd)
                finally:
                    _os_close(sub_fd)
            if stat.S_ISLNK(st.st_mode):
                raise _OutsideMemory(_DENIED)
    except FileNotFoundError:
        pass
    except NotADirectoryError:
        pass
    raise FileNotFoundError(f"Path not found: {file_or_dir_path}")


def create_file(file_path: str, content: str = "") -> bool:
    """
    Create a new file in the memory with the given content (if any).
    The content is written to a temporary file next to the target, the size
    limit is checked, and the temporary file is then moved into place.

    Args:
        file_path: The path to the file.
        content: The content of the file.

    Returns:
        True if the file was created successfully, False otherwise.
    """
    try:
        data = content.encode("utf-8")
        if len(data) > FILE_SIZE_LIMIT:
            raise Exception(f"File {file_path} is too large to create")
        with _resolve(file_path, create_parents=True) as (dir_fd, name):
            if name is None:
                raise IsADirectoryError(errno.EISDIR, "Is a directory")
            temp_name = f"temp_{uuid.uuid4().hex[:8]}.txt"
            fd = _open_file_at(
                dir_fd, temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
            )
            try:
                try:
                    view = memoryview(data)
                    while view:
                        view = view[_os_write(fd, view) :]
                finally:
                    _os_close(fd)
                _os_rename(temp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except BaseException:
                try:
                    _os_unlink(temp_name, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
        return True
    except Exception as e:
        raise Exception(f"Error creating file {file_path}: {e}")


def create_dir(dir_path: str) -> bool:
    """
    Create a new directory in the memory.

    Args:
        dir_path: The path to the directory.

    Returns:
        True if the directory was created successfully, False otherwise.
    """
    try:
        with _resolve(dir_path, create_parents=True) as (dir_fd, name):
            if name is not None:
                _os_close(_open_dir_at(dir_fd, name, create=True))
        return True
    except Exception:
        return False


def update_file(file_path: str, old_content: str, new_content: str) -> Union[bool, str]:
    """
    Simple find-and-replace update method for files.

    This is an easier alternative to write_to_file() that doesn't require
    creating git-style diffs. It performs a simple string replacement.

    Parameters
    ----------
    file_path : str
        Path to the file to update.
    old_content : str
        The exact text to find and replace in the file.
    new_content : str
        The text to replace old_content with.

    Returns
    -------
    Union[bool, str]
        True if successful, error message string if failed.

    Examples
    --------
    # Add a new row to a table
    old = "| TKT-1056  | 2024-09-25 | Late Delivery   | Resolved |"
    new = "| TKT-1056  | 2024-09-25 | Late Delivery   | Resolved |\\n| TKT-1057  | 2024-11-11 | Damaged Item    | Open     |"
    result = update_file("user.md", old, new)
    """
    try:
        with _resolve(file_path) as (dir_fd, name):
            try:
                fd = _open_file_at(dir_fd, name, os.O_RDWR)
            except FileNotFoundError:
                return f"Error: File '{file_path}' does not exist"
            except IsADirectoryError:
                return f"Error: '{file_path}' is not a file"
            with _io_open(fd, "r+", closefd=True) as f:
                if not stat.S_ISREG(_os_fstat(fd).st_mode):
                    return f"Error: '{file_path}' is not a file"
                current_content = f.read()

                if old_content not in current_content:
                    preview_length = 50
                    preview = old_content[:preview_length] + "..." if len(old_content) > preview_length else old_content
                    return f"Error: Could not find the specified content in the file. Looking for: '{preview}'"

                occurrences = current_content.count(old_content)
                if occurrences > 1:
                    print(f"Warning: Found {occurrences} occurrences of the content. Replacing only the first one.")

                updated_content = current_content.replace(old_content, new_content, 1)

                if updated_content == current_content:
                    return "Error: No changes were made to the file"

                f.seek(0)
                f.write(updated_content)
                f.truncate()
        return True

    except _OutsideMemory:
        return f"Error: {_DENIED}"
    except PermissionError:
        return f"Error: Permission denied writing to '{file_path}'"
    except FileNotFoundError:
        return f"Error: File '{file_path}' does not exist"
    except Exception as e:
        return f"Error: Unexpected error - {str(e)}"


def read_file(file_path: str) -> str:
    """
    Read a file in the memory.

    Args:
        file_path: The path to the file.

    Returns:
        The content of the file, or an error message if the file cannot be read.
    """
    try:
        return _read_regular_file(file_path)
    except _OutsideMemory:
        return f"Error: {_DENIED}"
    except (FileNotFoundError, NotADirectoryError):
        return f"Error: File {file_path} does not exist"
    except IsADirectoryError:
        return f"Error: {file_path} is not a file"
    except PermissionError:
        return f"Error: Permission denied accessing {file_path}"
    except Exception as e:
        return f"Error: {e}"


def list_files() -> str:
    """
    Display all files and directories in the memory directory as a tree structure.

    Example output:
    ```
    ./
    ├── user.md
    └── entities/
        ├── 452_willow_creek_dr.md
        └── frank_miller_plumbing.md
    ```

    Returns:
        A string representation of the directory tree.
    """

    def visible(dir_fd):
        with _os_scandir(dir_fd) as entries:
            items = [
                (entry.name, entry.is_dir(follow_symlinks=False))
                for entry in entries
                if not entry.name.startswith(".") and entry.name != "__pycache__"
            ]
        return sorted(items)

    def build_tree(dir_fd, prefix=""):
        entries = []
        try:
            items = visible(dir_fd)
        except PermissionError:
            return f"{prefix}[Permission Denied]\n"

        for i, (item, is_dir) in enumerate(items):
            is_last_item = i == len(items) - 1
            if is_last_item:
                current_prefix = prefix + "└── "
                extension = prefix + "    "
            else:
                current_prefix = prefix + "├── "
                extension = prefix + "│   "

            if is_dir:
                try:
                    sub_fd = _os_open(item, _DIR_FLAGS, dir_fd=dir_fd)
                except PermissionError:
                    entries.append(f"{current_prefix}{item}/ [Permission Denied]\n")
                    continue
                except OSError:
                    entries.append(f"{current_prefix}{item}\n")
                    continue
                try:
                    if not visible(sub_fd):
                        entries.append(f"{current_prefix}{item}/ (empty)\n")
                    else:
                        entries.append(f"{current_prefix}{item}/\n")
                        entries.append(build_tree(sub_fd, extension))
                except PermissionError:
                    entries.append(f"{current_prefix}{item}/ [Permission Denied]\n")
                finally:
                    _os_close(sub_fd)
            else:
                entries.append(f"{current_prefix}{item}\n")

        return "".join(entries)

    try:
        fd = _root_fd()
        try:
            tree = f"./\n{build_tree(fd)}"
        finally:
            _os_close(fd)
        return tree.rstrip()
    except Exception as e:
        return f"Error: {e}"


def delete_file(file_path: str) -> bool:
    """
    Delete a file in the memory.

    Args:
        file_path: The path to the file.

    Returns:
        True if the file was deleted successfully, False otherwise.
    """
    try:
        with _resolve(file_path) as (dir_fd, name):
            if name is None:
                return False
            _os_unlink(name, dir_fd=dir_fd)
        return True
    except Exception:
        return False


def go_to_link(link_string: str) -> str:
    """
    Go to a link in the memory and return the content of the note Y. A link in a note X to a note Y, with the
    path path/to/note/Y.md, is structured like this:
    [[path/to/note/Y]]

    Args:
        link_string: The link to go to.

    Returns:
        The content of the note Y, or an error message if the link cannot be accessed.
    """
    try:
        if link_string.startswith("[[") and link_string.endswith("]]"):
            file_path = link_string[2:-2]
            if not file_path.endswith('.md'):
                file_path += '.md'
        else:
            file_path = link_string
        return _read_regular_file(file_path)
    except _OutsideMemory:
        return f"Error: {_DENIED}"
    except (FileNotFoundError, NotADirectoryError):
        return f"Error: File {file_path} not found"
    except IsADirectoryError:
        return f"Error: {file_path} is not a file"
    except PermissionError:
        return f"Error: Permission denied accessing {link_string}"
    except Exception as e:
        return f"Error: {e}"


def check_if_file_exists(file_path: str) -> bool:
    """
    Check if a file exists in the given filepath.

    Args:
        file_path: The path to the file.

    Returns:
        True if the file exists and is a file, False otherwise.
    """
    try:
        with _resolve(file_path) as (dir_fd, name):
            return name is not None and stat.S_ISREG(_lstat_at(dir_fd, name).st_mode)
    except (OSError, TypeError, ValueError):
        return False


def check_if_dir_exists(dir_path: str) -> bool:
    """
    Check if a directory exists in the given filepath.

    Args:
        dir_path: The path to the directory.

    Returns:
        True if the directory exists and is a directory, False otherwise.
    """
    try:
        with _resolve(dir_path) as (dir_fd, name):
            return stat.S_ISDIR(_lstat_at(dir_fd, name).st_mode)
    except (OSError, TypeError, ValueError):
        return False
