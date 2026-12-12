"""
Runner for the Python blocks the model writes.

Model output is never handed to ``exec``. The block is parsed with ``ast`` and
walked by a small interpreter that understands only literals, variables,
f-strings, simple control flow, a few harmless builtins and methods, and
calls to the memory functions. Imports, attribute access other than the
listed methods, function definitions, and every other construct are refused.
Path arguments to memory functions are resolved and must stay inside the
memory directory. The interpreter runs in a child process and reports back as
JSON, so the parent never deserializes objects the child could forge.
"""

import ast
import importlib
import inspect
import json
import logging
import operator
import os
import subprocess
import sys

from agent.settings import SANDBOX_TIMEOUT

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

MAX_SEQUENCE_LENGTH = 10_000_000
MAX_LOOP_ITERATIONS = 100_000


class SandboxViolation(Exception):
    """Raised when model code uses a construct or path the runner refuses."""


_SAFE_BUILTINS = {
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "sorted": sorted,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "any": any,
    "all": all,
    "enumerate": enumerate,
    "zip": zip,
    "range": range,
    "reversed": reversed,
}

_SAFE_METHODS = {
    str: {
        "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "lower",
        "upper", "title", "capitalize", "replace", "startswith", "endswith",
        "find", "rfind", "index", "rindex", "count", "join", "isdigit",
        "isalpha", "isalnum", "isspace", "partition", "rpartition",
    },
    list: {
        "append", "extend", "insert", "pop", "remove", "index", "count",
        "reverse", "copy",
    },
    dict: {"get", "keys", "values", "items", "update", "pop", "setdefault", "copy"},
    set: {"add", "discard", "remove", "union", "intersection", "difference", "copy"},
    tuple: {"index", "count"},
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS = {
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}

_DATA_TYPES = (str, int, float, bool, type(None), list, dict, tuple, set)


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


def _is_within(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


class _MemoryTool:
    """A memory function whose path arguments are confined to the memory root."""

    def __init__(self, name: str, func, root: str):
        self.name = name
        self.func = func
        self.root = root
        self.signature = inspect.signature(func)

    def _confine(self, value: str, link: bool = False) -> str:
        if link and value.startswith("[[") and value.endswith("]]"):
            value = value[2:-2]
            if not value.endswith(".md"):
                value += ".md"
        resolved = os.path.realpath(os.path.join(self.root, value))
        if not _is_within(resolved, self.root):
            raise SandboxViolation(
                f"Access to '{value}' is outside the memory directory."
            )
        return resolved

    def __call__(self, *args, **kwargs):
        bound = self.signature.bind(*args, **kwargs)
        for param, value in list(bound.arguments.items()):
            is_link = param == "link_string"
            if not (param.endswith("path") or is_link):
                continue
            if not isinstance(value, str):
                raise SandboxViolation(f"{self.name}: '{param}' must be a string.")
            if value == "" and param == "file_or_dir_path":
                bound.arguments[param] = self.root
                continue
            bound.arguments[param] = self._confine(value, link=is_link)
        return self.func(*bound.args, **bound.kwargs)


class _Interpreter:
    def __init__(self, tools: dict):
        self.tools = tools
        self.env: dict = {}

    def run(self, code: str) -> None:
        tree = ast.parse(code, mode="exec")
        self._exec_block(tree.body)

    def _exec_block(self, body):
        for stmt in body:
            self._exec(stmt)

    def _exec(self, node):
        if isinstance(node, ast.Expr):
            self._eval(node.value)
        elif isinstance(node, ast.Assign):
            value = self._eval(node.value)
            for target in node.targets:
                self._assign(target, value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise SandboxViolation("Unsupported operator.")
            current = self._lookup(node.target.id)
            self._assign(node.target, self._binop(op, current, self._eval(node.value)))
        elif isinstance(node, ast.If):
            if self._eval(node.test):
                self._exec_block(node.body)
            else:
                self._exec_block(node.orelse)
        elif isinstance(node, ast.For):
            self._for(node)
        elif isinstance(node, ast.While):
            self._while(node)
        elif isinstance(node, ast.Try):
            self._try(node)
        elif isinstance(node, ast.Pass):
            pass
        elif isinstance(node, ast.Break):
            raise _Break()
        elif isinstance(node, ast.Continue):
            raise _Continue()
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SandboxViolation("Import statements are not allowed.")
        else:
            raise SandboxViolation(
                f"Statement '{type(node).__name__}' is not allowed."
            )

    def _for(self, node):
        iterations = 0
        broke = False
        for item in self._eval(node.iter):
            iterations += 1
            if iterations > MAX_LOOP_ITERATIONS:
                raise SandboxViolation("Loop iteration limit exceeded.")
            self._assign(node.target, item)
            try:
                self._exec_block(node.body)
            except _Break:
                broke = True
                break
            except _Continue:
                continue
        if not broke:
            self._exec_block(node.orelse)

    def _while(self, node):
        iterations = 0
        broke = False
        while self._eval(node.test):
            iterations += 1
            if iterations > MAX_LOOP_ITERATIONS:
                raise SandboxViolation("Loop iteration limit exceeded.")
            try:
                self._exec_block(node.body)
            except _Break:
                broke = True
                break
            except _Continue:
                continue
        if not broke:
            self._exec_block(node.orelse)

    def _try(self, node):
        if node.finalbody:
            raise SandboxViolation("'finally' is not allowed.")
        try:
            self._exec_block(node.body)
        except (_Break, _Continue):
            raise
        except Exception as exc:
            if not node.handlers:
                raise
            handler = node.handlers[0]
            if handler.name:
                self.env[handler.name] = f"{type(exc).__name__}: {exc}"
            self._exec_block(handler.body)
        else:
            self._exec_block(node.orelse)

    def _assign(self, target, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = list(value)
            if len(values) != len(target.elts):
                raise ValueError("Unpacking length mismatch.")
            for elt, item in zip(target.elts, values):
                self._assign(elt, item)
        elif isinstance(target, ast.Subscript):
            container = self._eval(target.value)
            if not isinstance(container, (list, dict)):
                raise SandboxViolation("Item assignment is only allowed on lists and dicts.")
            container[self._eval(target.slice)] = value
        else:
            raise SandboxViolation("Unsupported assignment target.")

    def _lookup(self, name: str):
        if name in self.env:
            return self.env[name]
        raise NameError(f"name '{name}' is not defined")

    def _binop(self, op, left, right):
        result = op(left, right)
        if isinstance(result, (str, list, tuple)) and len(result) > MAX_SEQUENCE_LENGTH:
            raise SandboxViolation("Result is too large.")
        return result

    def _eval(self, node):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (str, int, float, bool, type(None))):
                raise SandboxViolation("Unsupported literal.")
            return node.value
        if isinstance(node, ast.Name):
            return self._lookup(node.id)
        if isinstance(node, ast.JoinedStr):
            return "".join(str(self._eval(v)) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            value = self._eval(node.value)
            if not isinstance(value, _DATA_TYPES):
                raise SandboxViolation("Unsupported value in f-string.")
            if node.conversion == ord("r"):
                value = repr(value)
            elif node.conversion == ord("s"):
                value = str(value)
            elif node.conversion == ord("a"):
                value = ascii(value)
            spec = self._eval(node.format_spec) if node.format_spec else ""
            return format(value, spec)
        if isinstance(node, ast.List):
            return [self._eval(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(e) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval(e) for e in node.elts}
        if isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                raise SandboxViolation("Dict unpacking is not allowed.")
            return {self._eval(k): self._eval(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise SandboxViolation("Unsupported operator.")
            return self._binop(op, self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise SandboxViolation("Unsupported operator.")
            return op(self._eval(node.operand))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result = True
                for v in node.values:
                    result = self._eval(v)
                    if not result:
                        return result
                return result
            result = False
            for v in node.values:
                result = self._eval(v)
                if result:
                    return result
            return result
        if isinstance(node, ast.Compare):
            left = self._eval(node.left)
            for op_node, comp in zip(node.ops, node.comparators):
                right = self._eval(comp)
                if not _CMP_OPS[type(op_node)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._eval(node.body) if self._eval(node.test) else self._eval(node.orelse)
        if isinstance(node, ast.Subscript):
            container = self._eval(node.value)
            if not isinstance(container, (str, list, tuple, dict)):
                raise SandboxViolation("Subscript is only allowed on data values.")
            return container[self._eval(node.slice)]
        if isinstance(node, ast.Slice):
            return slice(
                self._eval(node.lower) if node.lower else None,
                self._eval(node.upper) if node.upper else None,
                self._eval(node.step) if node.step else None,
            )
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return self._comprehension(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise SandboxViolation(f"Expression '{type(node).__name__}' is not allowed.")

    def _comprehension(self, node):
        results = []
        saved = dict(self.env)

        def walk(generators):
            if not generators:
                results.append(self._eval(node.elt))
                if len(results) > MAX_LOOP_ITERATIONS:
                    raise SandboxViolation("Comprehension size limit exceeded.")
                return
            gen = generators[0]
            if gen.is_async:
                raise SandboxViolation("Async comprehensions are not allowed.")
            for item in self._eval(gen.iter):
                self._assign(gen.target, item)
                if all(self._eval(cond) for cond in gen.ifs):
                    walk(generators[1:])

        try:
            walk(node.generators)
        finally:
            self.env = saved
        return results

    def _call(self, node):
        args = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise SandboxViolation("Star arguments are not allowed.")
            args.append(self._eval(a))
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise SandboxViolation("Keyword unpacking is not allowed.")
            kwargs[kw.arg] = self._eval(kw.value)

        func = node.func
        if isinstance(func, ast.Name):
            if func.id in self.tools:
                return self.tools[func.id](*args, **kwargs)
            if func.id == "print":
                return None
            if func.id in _SAFE_BUILTINS:
                result = _SAFE_BUILTINS[func.id](*args, **kwargs)
                if isinstance(result, (list, tuple)) and len(result) > MAX_SEQUENCE_LENGTH:
                    raise SandboxViolation("Result is too large.")
                return result
            raise SandboxViolation(f"Call to '{func.id}' is not allowed.")
        if isinstance(func, ast.Attribute):
            obj = self._eval(func.value)
            allowed = _SAFE_METHODS.get(type(obj), set())
            if func.attr not in allowed:
                raise SandboxViolation(
                    f"Method '{func.attr}' is not allowed on {type(obj).__name__}."
                )
            return getattr(obj, func.attr)(*args, **kwargs)
        raise SandboxViolation("Only direct calls to named functions are allowed.")


def _to_json_safe(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def _load_tools(function_refs: dict, root: str) -> dict:
    tools = {}
    for name, ref in function_refs.items():
        module_name, _, attr = ref.partition(":")
        target = importlib.import_module(module_name)
        for part in attr.split("."):
            target = getattr(target, part)
        if not callable(target):
            continue
        tools[name] = _MemoryTool(name, target, root)
    return tools


def _run_user_code(code: str, allowed_path: str, function_refs: dict) -> tuple[dict, str]:
    """Interpret ``code`` against the memory functions and return (locals, error)."""
    if not allowed_path:
        return None, "Sandbox error: a memory directory is required."
    root = os.path.realpath(allowed_path)
    try:
        os.chdir(root)
    except OSError as e:
        return None, f"Sandbox error: cannot enter memory directory: {e}"

    interpreter = _Interpreter(_load_tools(function_refs, root))
    error_msg = None
    try:
        interpreter.run(code)
    except (_Break, _Continue):
        error_msg = "Exception in sandboxed code:\nSyntaxError: 'break' or 'continue' outside loop"
    except RecursionError:
        error_msg = "Exception in sandboxed code:\nRecursionError: code is nested too deeply"
    except Exception as e:
        error_msg = f"Exception in sandboxed code:\n{type(e).__name__}: {e}"

    safe_locals = {name: _to_json_safe(val) for name, val in interpreter.env.items()}
    return safe_locals, error_msg


def _function_refs(available_functions: dict, import_module: str, blacklist: list) -> dict:
    refs = {}
    if import_module:
        module = importlib.import_module(import_module)
        for name in dir(module):
            if name.startswith("_"):
                continue
            attr = getattr(module, name)
            if inspect.isfunction(attr) and attr.__module__ == module.__name__:
                refs[name] = f"{module.__name__}:{attr.__qualname__}"
    for name, func in (available_functions or {}).items():
        if not inspect.isfunction(func) or "<locals>" in func.__qualname__:
            raise ValueError(f"available function '{name}' must be a module-level function")
        refs[name] = f"{func.__module__}:{func.__qualname__}"
    for name in blacklist or []:
        refs.pop(name, None)
    return refs


def execute_sandboxed_code(
    code: str,
    timeout: int = SANDBOX_TIMEOUT,
    allow_installs: bool = False,
    requirements_path: str = None,
    allowed_path: str = None,
    blacklist: list = None,
    available_functions: dict = None,
    import_module: str = None,
    log: bool = False,
) -> tuple[dict, str]:
    """
    Interpret a model-written Python block against the memory functions.

    Parameters:
        code (str): The Python block. Only the restricted subset described in
            this module is accepted; anything else returns an error.
        timeout (int): Maximum execution time in seconds.
        allow_installs (bool): Ignored. Model code cannot import modules.
        requirements_path (str): Path to a requirements.txt file to install before execution.
        allowed_path (str): Memory directory. Path arguments of memory functions
            must resolve inside it.
        blacklist (list): Names of memory functions to withhold from the code.
        available_functions (dict): Module-level functions to expose, by name.
        import_module (str): Module whose public functions are exposed.

    Returns:
        (dict, str): The variables the code assigned (or None on failure) and an
        error message, or "" on success.
    """
    if requirements_path:
        if not os.path.isfile(requirements_path):
            logger.error("Requirements file %s not found.", requirements_path)
            return None, f"Requirements file not found: {requirements_path}"
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", requirements_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            logger.error("Failed to install requirements from %s: %s", requirements_path, e)
            return None, f"Failed to install requirements: {e}"

    if isinstance(available_functions, str) and not import_module:
        import_module = available_functions
        available_functions = None

    try:
        refs = _function_refs(available_functions, import_module, blacklist)
    except (ImportError, ValueError) as e:
        logger.error("Failed to prepare sandbox functions: %s", e)
        return None, f"Failed to prepare sandbox functions: {e}"

    params = json.dumps(
        {"code": code, "allowed_path": allowed_path, "functions": refs}
    ).encode()

    try:
        result = subprocess.run(
            [sys.executable, "-m", "agent.engine"],
            input=params,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.error("Sandboxed code exceeded time limit of %d seconds; terminating.", timeout)
        return None, f"TimeoutError: Code execution exceeded {timeout} seconds."

    if result.returncode != 0:
        return None, result.stderr.decode(errors="replace").strip()

    try:
        payload = json.loads(result.stdout.decode())
        local_vars = payload["locals"]
        error_msg = payload["error"]
    except Exception as e:
        return None, f"Failed to decode sandbox output: {e}"

    if local_vars is not None and not isinstance(local_vars, dict):
        return None, "Failed to decode sandbox output: unexpected locals"
    if error_msg is not None and not isinstance(error_msg, str):
        return None, "Failed to decode sandbox output: unexpected error"

    return local_vars, error_msg or ""


def _subprocess_entry() -> None:
    """Entry point for the sandbox subprocess."""
    params = json.loads(sys.stdin.buffer.read().decode())
    out = sys.stdout
    sys.stdout = sys.stderr
    locals_dict, error = _run_user_code(
        params["code"], params.get("allowed_path"), params.get("functions", {})
    )
    out.write(json.dumps({"locals": locals_dict, "error": error}))
    out.flush()


if __name__ == "__main__":
    _subprocess_entry()
