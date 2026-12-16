# matformer/interface/commands/base.py
"""Unified command & RPC abstraction for Matformer.

Every interactive shell, CLI subcommand, and server RPC endpoint builds on one
base class (:class:`MatformerCommands`). Subclasses live alongside their domain
modules, declare typed methods, and register via ``@registry.register_commands``:

    @registry.register_commands("mdat", expose_meta=True)
    class MDatCommands(MatformerCommands):
        ...

From that single definition this module derives:
  - JSON/form schemas (``methods_schema``) for the GUI and ``*.methods`` RPCs
  - ``Cmd2ArgumentParser`` parsers and ``cmd2.CommandSet``s for ``cli.py`` and shells
  - Server RPC registration (``<namespace>.<method>``, ``*.call``, ``*.line``)
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import shlex
import threading
import traceback
import typing
from abc import ABC
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

from cmd2 import (Cmd, Cmd2ArgumentParser, CommandSet, as_subcommand_to, with_argument_list,
                  with_argparser, with_category)

from matformer.utils import env_variables
from matformer.utils.presentations.table import Table

NS_SUBCOMMAND_ATTR = "cmd2_subcommand_func"   # set by cmd2 on the namespace when a subcommand ran


def show_traceback(cmd: Cmd, exc: BaseException) -> None:
    """Print the full traceback to stderr after the one-line error. Without it an interactive
    session shows only ``name 'sys' is not defined`` and leaves no clue about where it broke."""
    cmd.perror(''.join(traceback.format_exception(type(exc), exc, exc.__traceback__)), end='')


class NamespaceShell(Cmd):
    """A cmd2 loop over one command namespace: every verb is the generated CommandSet, never a
    hand-written do_*. Subclasses add only what the namespace itself cannot know (a default text,
    extra aliases, a different prompt)."""

    def __init__(self, cmd_cls: type[MatformerCommands], factory: Callable, prompt: str = None,
                 intro: str = None, on_event: Optional[Callable] = None,
                 result_handler: Optional[Callable] = None, skip: tuple = (), **kwargs):
        self.factory = factory
        command_set = build_command_set(factory, cmd_cls_hint=cmd_cls, on_event=on_event,
                                        result_handler=result_handler, skip=skip)()
        kwargs.setdefault('allow_cli_args', False)
        super().__init__(command_sets=[command_set], **kwargs)
        self.prompt = prompt or getattr(self, 'prompt', '> ')
        if intro is not None:
            self.intro = intro


class RemoteCommands:
    """A MatformerCommands stand-in that forwards every call to a wire caller, so a console or a
    script drives a remote instance through the same `call` surface it uses locally."""

    def __init__(self, namespace: str, caller: Callable):
        self.namespace, self._caller = namespace, caller

    def call(self, method_name: str, params: Optional[dict] = None,
             ctx: Optional[CommandContext] = None, on_event: Optional[Callable] = None) -> Any:
        return self._caller(f"{self.namespace}.{method_name}", params or {}, on_event=on_event)



def internal(fn: Callable) -> Callable:
    """Mark a public method on a MatformerCommands subclass as non-CLI/non-RPC."""
    fn._matformer_internal = True
    return fn


@dataclass
class CommandContext:
    """Execution context injected by the server (or local runner) during a call."""
    emit_fn: Optional[Callable[[str, Any], None]] = None
    broadcast_fn: Optional[Callable[[str, Any], None]] = None
    stop_check: Optional[Callable[[], bool]] = None
    server_mode: bool = False
    extra: dict = field(default_factory=dict)

    def emit(self, event: str, data: Any = None) -> None:
        if self.emit_fn is not None:
            self.emit_fn(event, data)

    def broadcast(self, event: str, data: Any = None) -> None:
        if self.broadcast_fn is not None:
            self.broadcast_fn(event, data)

    def is_cancelled(self) -> bool:
        return bool(self.stop_check and self.stop_check())


def _is_bool_type(annotation: Any, default: Any) -> bool:
    if annotation is bool or isinstance(default, bool):
        return True
    args = typing.get_args(annotation)
    return bool in args and str not in args


def _is_int_type(annotation: Any, default: Any) -> bool:
    if annotation is int or (isinstance(default, int) and not isinstance(default, bool)):
        return True
    args = typing.get_args(annotation)
    return int in args and float not in args


def _is_float_type(annotation: Any, default: Any) -> bool:
    if annotation is float or isinstance(default, float):
        return True
    return float in typing.get_args(annotation)


def _is_list_type(annotation: Any, default: Any) -> bool:
    origin = typing.get_origin(annotation)
    if origin in (list, tuple, set) or annotation in (list, tuple):
        return True
    if isinstance(default, (list, tuple)):
        return True
    return any(typing.get_origin(a) in (list, tuple) or a in (list, tuple)
               for a in typing.get_args(annotation))


def _is_dict_type(annotation: Any, default: Any) -> bool:
    origin = typing.get_origin(annotation)
    if origin is dict or annotation is dict or isinstance(default, dict):
        return True
    return any(typing.get_origin(a) is dict or a is dict for a in typing.get_args(annotation))


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"cannot parse '{value}' as bool")


def _parse_json_or_raw(value: Any):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _resolve_hints(fn: Callable) -> dict:
    try:
        return typing.get_type_hints(fn)
    except Exception:
        return {}


def _param_kind(annotation: Any, default: Any) -> tuple[str, list]:
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return "choice", list(typing.get_args(annotation))
    if _is_bool_type(annotation, default):
        return "bool", []
    if _is_int_type(annotation, default):
        return "int", []
    if _is_float_type(annotation, default):
        return "float", []
    if _is_list_type(annotation, default):
        return "list", []
    if _is_dict_type(annotation, default):
        return "dict", []
    return "str", []


def _coerce_value(value: Any, kind: str, choices: list) -> Any:
    if value is None:
        return None
    if kind == "bool":
        return _parse_bool(value)
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "list":
        if isinstance(value, (list, tuple)):
            return list(value)
        parsed = _parse_json_or_raw(value)
        if isinstance(parsed, list):
            return parsed
        return shlex.split(str(value)) if " " in str(value) else [
            part for part in str(value).split(",") if part != ""
        ]
    if kind == "dict":
        if isinstance(value, dict):
            return value
        parsed = _parse_json_or_raw(value)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"expected JSON object for dict parameter, got {value!r}")
    if kind == "choice" and choices:
        if value not in choices:
            # Try matching JSON-typed literal (e.g. int literals)
            parsed = _parse_json_or_raw(value)
            if parsed in choices:
                return parsed
            raise ValueError(f"invalid choice {value!r}; expected one of {choices}")
    return value


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _apply_view(view: dict, result: Any) -> Any:
    """Turn a command return value into a Table according to a declarative view spec."""
    path = view.get("path")
    target = result
    if path:
        if not isinstance(result, dict) or path not in result:
            return None
        target = result[path]
    if not isinstance(target, list):
        return None
    columns = view.get("columns")
    extra = view.get("extra_columns")
    if extra and columns:
        # Include dynamic keys (e.g. runs.query metric) that aren't in the static columns list
        known = {c[0] if isinstance(c, tuple) else c for c in columns}
        seen = []
        for row in target:
            if isinstance(row, dict):
                for key in row:
                    if key not in known and key not in extra and key not in seen:
                        seen.append(key)
        columns = list(columns) + seen
    return Table.from_rows(target, columns=columns, empty_text=view.get("empty", "(empty)"))


def present_result(result: Any, *, cmd_cls: Optional[type] = None,
                   method_name: Optional[str] = None, raw_json: bool = False) -> Any:
    """Resolve a command return value into a Table (or keep as-is) for terminal rendering."""
    if raw_json or result is None or isinstance(result, (Table, str)):
        return result
    if Table.is_payload(result):
        return Table.from_dict(result)
    if cmd_cls is not None and method_name:
        views = getattr(cmd_cls, "result_views", None)
        if not isinstance(views, dict):
            views = getattr(cmd_cls, "views", None)
        if isinstance(views, dict):
            view = views.get(method_name)
            if view:
                rendered = _apply_view(view, result)
                if rendered is not None:
                    return rendered
    if isinstance(result, dict):
        if set(result.keys()) in ({"msg"}, {"text"}):
            return result
        if 0 < len(result) <= 20 and all(_is_scalar(v) for v in result.values()):
            return Table.kv(result)
    if isinstance(result, list) and result and all(_is_scalar(v) for v in result):
        return "\n".join(str(v) for v in result)
    return result


def _lookup_command_view(method: str) -> tuple[Optional[type], Optional[str]]:
    """Resolve 'namespace.method' to (cmd_cls, method_name) if registered, without crashing."""
    if not method or "." not in method:
        return None, None
    ns, _, m_name = method.partition(".")
    try:
        from matformer.matformer_registry import registry
        if ns in registry.list_commands():
            cmd_cls = registry.get_commands(ns)
            return cmd_cls, cmd_cls.aliases.get(m_name, m_name)
    except Exception:
        pass
    return None, None


def format_result(result: Any, *, cmd_cls: Optional[type] = None,
                  method_name: Optional[str] = None, raw_json: bool = False) -> str:
    """Human-readable terminal representation of any command return value."""
    if result is None:
        return ""
    presented = present_result(result, cmd_cls=cmd_cls, method_name=method_name, raw_json=raw_json)
    if isinstance(presented, Table):
        return str(presented)
    if isinstance(presented, str):
        return presented
    if not raw_json and isinstance(presented, dict) and set(presented.keys()) == {"msg"}:
        return str(presented["msg"])
    if not raw_json and isinstance(presented, dict) and set(presented.keys()) == {"text"}:
        return str(presented["text"])
    return json.dumps(presented, indent=2, default=str, ensure_ascii=False)


def emit_result(cmd: Cmd, result: Any, *, cmd_cls: Optional[type] = None,
                method_name: Optional[str] = None, raw_json: Optional[bool] = None) -> None:
    """Print a command result in a cmd2 shell: a Table renders as a real rich table, everything
    else falls back to :func:`format_result`. Shared so every shell (cli.py, MDatShell, ...) shows
    the same output without any of them knowing about Tables."""
    raw = bool(getattr(cmd, "raw_json", False)) if raw_json is None else raw_json
    presented = present_result(result, cmd_cls=cmd_cls, method_name=method_name, raw_json=raw)
    if isinstance(presented, Table):
        cmd.poutput(presented)
        return
    text = format_result(presented, raw_json=raw)
    if text:
        cmd.poutput(text)


def status_banner(info: Optional[dict] = None, *, url: Optional[str] = None,
                  title: str = "Matformer"):
    """A rich welcome/status block reused by ``cli.py`` (its intro and ``status``): where commands
    run (in-process or a server), the machine, and what the job queue currently holds. ``info`` is
    whatever the ``sys`` command group returns; missing keys are skipped, so it degrades quietly."""
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    info = info or {}
    body = [Text.assemble(("server    ", "bold green"), (url, "cyan")) if url
            else Text.assemble(("local     ", "bold yellow"), ("in-process, no port open", "dim"))]
    machine = "  ·  ".join(x for x in (info.get("host"), info.get("os"),
                                       f"{info['cpus']} cpus" if info.get("cpus") else None,
                                       f"py{info['python']}" if info.get("python") else None,
                                       f"torch {info['torch']}" if info.get("torch") else None) if x)
    if machine:
        body.append(Text(machine, style="dim"))

    gpus = info.get("gpus") or []
    if gpus:
        used = sum(g.get("mem_used_mib", 0) for g in gpus) / 1024
        total = sum(g.get("mem_total_mib", 0) for g in gpus) / 1024
        names = ", ".join(str(g.get("name", f"gpu{g.get('index', i)}")) for i, g in enumerate(gpus))
        body.append(Text.assemble(("GPUs      ", "bold"), (f"{len(gpus)}  ", "green"),
                                  (f"{used:.1f}/{total:.0f} GiB  ", "cyan"), (names, "dim")))
    else:
        body.append(Text.assemble(("GPUs      ", "bold"), ("none (CPU only)", "dim")))

    jobs = info.get("jobs") or {}
    if jobs:
        per = "; ".join(f"{name} {one.get('queued', 0)} queued, "
                        f"{len(one.get('cpu_jobs', []))}/{one.get('max_cpu_jobs', '?')} cpu"
                        for name, one in jobs.items())
        body.append(Text.assemble(("queue     ", "bold"), (per, "cyan")))
    body.append(Text("help · '<ns> --help' · connect HOST:PORT · serve · ipy · quit", style="italic dim"))
    return Panel(Group(Text(title, style="bold magenta"), *body), border_style="dim", padding=(0, 2))


class ServerControls:
    """Reusable cmd2 controls shared by every Matformer shell (`cli.py`, MDatShell, ...).

    Commands run in-process by default; `connect HOST:PORT` points them at a running NDJSON-RPC
    server and `disconnect` comes back, `serve` starts one here, `status` shows where things run and
    what the machine/queue hold, and `rpc <method>` is the raw escape hatch (tab-completed from the
    live `rpc.list`). A shell only mixes this in and supplies `local_machine_info()` for the banner."""

    SHELL_CATEGORY = "Matformer"
    url: Optional[str] = None
    key: Optional[str] = None
    raw_json: bool = False
    _server_methods: Optional[list] = None

    def refresh_prompt(self, name: str = "matformer") -> None:
        self.prompt = f"({name + ('@' + self.url if self.url else '')}) > "

    def local_machine_info(self) -> dict:
        """What `sys.info` would return for this process; the default is empty until a shell fills it."""
        return {}

    def banner(self):
        """The intro/status block: the local machine, or the connected server's, never probed twice."""
        if self.url:
            from matformer.interface.server.client import request
            try:
                info = request("sys.info", url=self.url, key=self.key, timeout=5)
            except (OSError, RuntimeError, ValueError):
                info = {}
        else:
            info = self.local_machine_info()
        return status_banner(info, url=self.url)

    @with_category(SHELL_CATEGORY)
    def do_connect(self, line: str) -> None:
        """Send every command to a running server: connect [HOST:PORT] (default the local one)."""
        from matformer.interface.server.client import resolve_url
        self.url = resolve_url(line.strip() or None)
        self.key = self.key or env_variables.api_key()
        self._server_methods = None
        self.refresh_prompt()
        self.poutput(f"commands now go to {self.url}  (disconnect to come back)")

    @with_category(SHELL_CATEGORY)
    def do_disconnect(self, _line: str) -> None:
        """Stop using a server; run every command in this process again."""
        self.url = None
        self.refresh_prompt()
        self.poutput("running locally (in-process)")

    @with_category(SHELL_CATEGORY)
    def do_serve(self, _line: str) -> None:
        """Start the NDJSON-RPC server in this process, so the GUI and other clients can connect."""
        import matformer.interface.server as server
        os.environ["MATFORMER_SERVER"] = "1"
        server.start_server()
        cfg = server.config()
        self.poutput(f"server starting on {cfg['host']}:{cfg['port']}  (status to check)")

    @with_category(SHELL_CATEGORY)
    def do_status(self, _line: str) -> None:
        """Where commands run right now, the machine, and what the queue holds."""
        self.poutput(self.banner())

    @with_category(SHELL_CATEGORY)
    def do_raw(self, line: str) -> None:
        """Toggle raw JSON output instead of formatted tables: raw [on|off]."""
        arg = line.strip().lower()
        if arg in ("on", "true", "1", "yes"):
            self.raw_json = True
        elif arg in ("off", "false", "0", "no"):
            self.raw_json = False
        elif not arg:
            self.raw_json = not self.raw_json
        else:
            self.perror("usage: raw [on|off]")
            return
        self.poutput(f"raw JSON output: {'on' if self.raw_json else 'off'}")

    @with_category(SHELL_CATEGORY)
    @with_argument_list
    def do_rpc(self, args: list) -> None:
        """rpc [--json] <method> [KEY=VALUE | JSON | @file.json]: call any server method directly."""
        from matformer.interface.server.client import format_rpc_result, parse_params, request
        raw = self.raw_json
        if args and args[0] == "--json":
            raw, args = True, args[1:]
        if not args:
            self.perror("usage: rpc [--json] <method> [KEY=VALUE ...]")
            return
        if not self.url:
            self.pwarning("rpc needs a server: 'serve' or 'connect HOST:PORT' first")
            return
        method, params = args[0], parse_params(list(args[1:]))
        try:
            result = request(method, params, url=self.url, key=self.key)
        except (OSError, RuntimeError, ValueError) as problem:
            return self.perror(f"{method}: {problem}")
        cmd_cls, method_name = _lookup_command_view(method)
        if not raw and (Table.is_payload(result) or cmd_cls is not None):
            emit_result(self, result, cmd_cls=cmd_cls, method_name=method_name, raw_json=False)
            return
        self.poutput(format_rpc_result(result, method=method, raw_json=raw))

    def complete_rpc(self, text: str, *_args) -> list:
        if self._server_methods is None and self.url:
            from matformer.interface.server.client import request
            try:
                self._server_methods = [entry["name"] for entry
                                        in request("rpc.list", url=self.url, key=self.key)]
            except (OSError, RuntimeError, KeyError):
                self._server_methods = []
        return [name for name in (self._server_methods or []) if name.startswith(text)]


PATH_ARGUMENTS = ("path", "file", "filename", "folder", "dir", "output", "input", "input_file", "json_path")


def _type_kwargs(arg: dict) -> dict:
    """The argparse kwargs one parameter's kind contributes: type, choices or list nargs, plus
    path completion for the arguments that name a file."""
    kind, options = arg["kind"], arg["options"]
    kwargs: dict[str, Any] = {}
    if kind == "int":
        kwargs["type"] = int
    elif kind == "float":
        kwargs["type"] = float
    elif kind == "choice" and options:
        kwargs["choices"] = options
    elif kind == "list":
        kwargs["nargs"] = "+"
    if arg["name"] in PATH_ARGUMENTS:
        kwargs["completer"] = Cmd.path_complete
    return kwargs


def parse_kv_or_json(tokens: list[str]) -> dict:
    """Parse CLI params given as JSON / @file.json or KEY=VALUE pairs."""
    if not tokens:
        return {}
    if len(tokens) == 1 and ("=" not in tokens[0] or tokens[0].startswith(("{", "@"))):
        raw = tokens[0]
        if raw.startswith("@"):
            from pathlib import Path
            raw = Path(raw[1:]).expanduser().read_text("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON params must be an object")
        return parsed
    params = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"expected KEY=VALUE or JSON object, got '{token}'")
        key, _, value = token.partition("=")
        params[key] = _parse_json_or_raw(value)
    return params


class _UsageError(ValueError):
    """Raised by _CommandParser so dispatch_line returns usage text instead of sys.exit."""


class _CommandParser(Cmd2ArgumentParser):
    def error(self, message):  # type: ignore[override]
        raise _UsageError(message)


class MatformerCommands(ABC):
    """Abstract base class for unified domain command groups and RPC namespaces."""

    namespace: ClassVar[str] = ""
    description: ClassVar[str] = ""
    aliases: ClassVar[dict[str, str]] = {}        # cli_name -> method_name
    rpc_aliases: ClassVar[dict[str, str]] = {}    # full_rpc_name -> method_name
    skip_methods: ClassVar[tuple[str, ...]] = ()
    positionals: ClassVar[dict[str, tuple[str, ...]]] = {}  # method_name -> optional positional param names
    flag_aliases: ClassVar[dict[str, tuple[str, ...]]] = {} # param_name -> extra CLI flags (e.g. ("--ro",))
    views: ClassVar[dict[str, dict]] = {}         # method_name -> {"columns": [...], "path"?: str, "empty"?: str}
    expose_meta: ClassVar[bool] = False           # register <ns>.methods, <ns>.call, <ns>.line
    server_only: ClassVar[bool] = False           # published by the server, not mounted in cli.py

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ctx_local = threading.local()

    @property
    @internal
    def ctx(self) -> Optional[CommandContext]:
        return getattr(self._ctx_local, "ctx", None)

    @ctx.setter
    def ctx(self, value: Optional[CommandContext]) -> None:
        self._ctx_local.ctx = value

    @contextmanager
    @internal
    def use_context(self, ctx: Optional[CommandContext]):
        previous = self.ctx
        self._ctx_local.ctx = ctx
        try:
            yield self
        finally:
            self._ctx_local.ctx = previous

    @classmethod
    @internal
    def command_methods(cls) -> dict[str, Callable]:
        """All public command methods defined on this class (or subclasses), excluding base helpers."""
        base_attrs = set(MatformerCommands.__dict__) | set(ABC.__dict__) | set(object.__dict__)
        skip = set(cls.skip_methods)
        methods = {}
        for name in dir(cls):
            if name.startswith("_") or name in skip:
                continue
            fn = getattr(cls, name, None)
            if not inspect.isfunction(fn) or getattr(fn, "_matformer_internal", False):
                continue
            if name in base_attrs:
                base_val = getattr(MatformerCommands, name, None)
                if callable(base_val) or isinstance(base_val, (classmethod, staticmethod, property)):
                    continue
            methods[name] = fn
        return methods

    @classmethod
    @internal
    def method_spec(cls, method_name: str) -> dict:
        """Introspect one method into {name, doc, args, has_varkw}."""
        fn = cls.command_methods()[method_name]
        hints = _resolve_hints(fn)
        args = []
        has_varkw = False
        for param in inspect.signature(fn).parameters.values():
            if param.name == "self":
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                has_varkw = True
                continue
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                continue
            annotation = hints.get(param.name, param.annotation)
            default = None if param.default is inspect.Parameter.empty else param.default
            kind, options = _param_kind(annotation, default)
            args.append({
                "name": param.name,
                "kind": kind,
                "options": options,
                "default": default,
                "required": param.default is inspect.Parameter.empty,
            })
        doc = (inspect.getdoc(fn) or "").strip()
        return {
            "name": method_name,
            "doc": doc.splitlines()[0] if doc else "",
            "full_doc": doc,
            "args": args,
            "has_varkw": has_varkw,
        }

    @classmethod
    @internal
    def methods_schema(cls) -> list[dict]:
        """GUI/RPC schema list: [{name, doc, args: [{name, kind, options, default}]}]."""
        out = []
        for name in sorted(cls.command_methods()):
            spec = cls.method_spec(name)
            out.append({
                "name": spec["name"],
                "doc": spec["doc"],
                "args": [
                    {"name": a["name"], "kind": a["kind"], "options": a["options"], "default": a["default"]}
                    for a in spec["args"]
                ],
            })
        return out

    @classmethod
    @internal
    def build_parser(cls, method_name: str, prog: Optional[str] = None,
                     strict: bool = False) -> Cmd2ArgumentParser:
        """Build a Cmd2ArgumentParser from one command method's typed signature."""
        spec = cls.method_spec(method_name)
        parser_cls = _CommandParser if strict else Cmd2ArgumentParser
        parser = parser_cls(prog=prog or method_name.replace("_", "-"),
                            description=spec["full_doc"] or None)
        opt_positionals = set(cls.positionals.get(method_name, ()))
        for arg in spec["args"]:
            name, default = arg["name"], arg["default"]
            flag = "--" + name.replace("_", "-")
            extra_flags = tuple(cls.flag_aliases.get(name, ()))
            typed = _type_kwargs(arg)

            if arg["required"]:
                parser.add_argument(name, **typed)
            elif name in opt_positionals:
                # accept both `cmd VALUE` and `cmd --name VALUE`; the _opt_ dest keeps them apart
                parser.add_argument(name, nargs="?", default=argparse.SUPPRESS, **typed)
                parser.add_argument(flag, *extra_flags, dest=f"_opt_{name}", default=argparse.SUPPRESS,
                                    **{k: v for k, v in typed.items() if k != "nargs"})
            elif arg["kind"] == "bool":
                toggle = "--no-" + name.replace("_", "-") if default else flag
                parser.add_argument(toggle, *extra_flags, dest=name,
                                    action="store_false" if default else "store_true", default=default)
            else:
                if default is not None:
                    typed["help"] = f"(default: {default})"
                parser.add_argument(flag, *extra_flags, default=default, **typed)
        return parser

    @internal
    def call(self, method_name: str, params: Optional[dict] = None,
             ctx: Optional[CommandContext] = None, on_event: Optional[Callable] = None) -> Any:
        """Invoke a command method with type coercion for raw string/JSON parameters.
        `on_event` is accepted so a local and a remote caller share one signature; here the
        events are the command's own ctx.emit, and the argument is unused."""
        methods = self.command_methods()
        resolved = self.aliases.get(method_name, method_name)
        if resolved not in methods:
            raise ValueError(f"unknown {self.namespace or type(self).__name__} command: {method_name}")
        spec = self.method_spec(resolved)
        arg_map = {a["name"]: a for a in spec["args"]}
        clean = {}
        for key, value in (params or {}).items():
            if value is None and key in arg_map and not arg_map[key]["required"]:
                continue
            if key in arg_map:
                info = arg_map[key]
                clean[key] = _coerce_value(value, info["kind"], info["options"])
            elif spec["has_varkw"]:
                clean[key] = value
            else:
                raise ValueError(f"{resolved} does not take '{key}'")
        fn = getattr(self, resolved)
        with self.use_context(ctx):
            return fn(**clean)

    @internal
    def dispatch_line(self, line: str, ctx: Optional[CommandContext] = None) -> Any:
        """Execute a single command line (e.g. 'peek --n 3' or 'nodes partition=free')."""
        tokens = shlex.split(str(line).strip())
        if not tokens:
            return ""
        raw_cmd, rest = tokens[0], tokens[1:]
        method_name = self.aliases.get(raw_cmd, raw_cmd).replace("-", "_")
        method_name = self.aliases.get(method_name, method_name)
        if method_name not in self.command_methods():
            available = ", ".join(sorted(self.command_methods()))
            raise ValueError(f"no such {self.namespace or 'command'}: {raw_cmd}. Available: {available}")
        # Support legacy key=value syntax only when no --flag tokens are present
        if rest and not any(tok.startswith("-") for tok in rest) and any("=" in tok for tok in rest):
            spec = self.method_spec(method_name)
            arg_names = [a["name"] for a in spec["args"]]
            kwargs: dict[str, Any] = {}
            pos_idx = 0
            for tok in rest:
                if "=" in tok:
                    k, _, v = tok.partition("=")
                    kwargs[k.replace("-", "_")] = v
                elif pos_idx < len(arg_names):
                    kwargs[arg_names[pos_idx]] = tok
                    pos_idx += 1
            return self.call(method_name, kwargs, ctx=ctx)
        parser = type(self).build_parser(method_name, strict=True)
        ns = parser.parse_args(rest)
        kwargs = _namespace_to_kwargs(type(self), method_name, ns)
        return self.call(method_name, kwargs, ctx=ctx)


def _namespace_to_kwargs(cmd_cls: type[MatformerCommands], method_name: str, ns) -> dict:
    spec = cmd_cls.method_spec(method_name)
    raw = vars(ns)
    kwargs = {}
    for arg in spec["args"]:
        name = arg["name"]
        opt_key = f"_opt_{name}"
        if opt_key in raw:
            kwargs[name] = raw[opt_key]
        elif name in raw:
            kwargs[name] = raw[name]
    return kwargs


def _cli_command_names(cmd_cls: type[MatformerCommands]) -> list[tuple[str, str]]:
    """[(cli_name, method_name)] covering methods + aliases without duplicates."""
    methods = sorted(cmd_cls.command_methods())
    reverse_alias = {}
    for alias, target in cmd_cls.aliases.items():
        reverse_alias.setdefault(target, alias)
    out = []
    for method_name in methods:
        cli_name = reverse_alias.get(method_name, method_name.replace("_", "-"))
        out.append((cli_name, method_name))
    return out


def build_command_set(
    target: type[MatformerCommands] | Callable[[], MatformerCommands],
    *,
    category: Optional[str] = None,
    remote_caller: Optional[Callable[[str, dict], Any]] = None,
    cmd_cls_hint: Optional[type[MatformerCommands]] = None,
    on_event: Optional[Callable] = None,
    result_handler: Optional[Callable[[Cmd, Any], None]] = None,
    skip: tuple = (),
) -> type[CommandSet]:
    """Dynamically build a cmd2.CommandSet subclass from a MatformerCommands class or factory."""
    if isinstance(target, type) and issubclass(target, MatformerCommands):
        cmd_cls = target
        factory = target
    else:
        factory = target
        cmd_cls = cmd_cls_hint or type(target())

    ns_name = cmd_cls.namespace or cmd_cls.__name__
    cat_name = category or ns_name.upper()

    class _GeneratedCommandSet(CommandSet):
        DEFAULT_CATEGORY = cat_name

        def __init__(self):
            super().__init__()
            self._instance: Optional[MatformerCommands] = None

        def _get_instance(self) -> MatformerCommands:
            if self._instance is None:
                self._instance = factory()
            return self._instance

    def _make_handler(m_name: str):
        parser = cmd_cls.build_parser(m_name, prog=m_name.replace("_", "-"))

        @with_argparser(parser)
        def _handler(self, args):
            kwargs = _namespace_to_kwargs(cmd_cls, m_name, args)
            try:
                if remote_caller is not None:
                    result = remote_caller(f"{ns_name}.{m_name}", kwargs)
                else:
                    result = self._get_instance().call(m_name, kwargs, on_event=on_event)
            except Exception as exc:
                self._cmd.poutput(f"ERROR ({type(exc).__name__}): {exc}")
                show_traceback(self._cmd, exc)
                return
            if result_handler is not None:
                result_handler(self._cmd, result)
            else:
                emit_result(self._cmd, result, cmd_cls=cmd_cls, method_name=m_name)

        _handler.__doc__ = cmd_cls.method_spec(m_name)["full_doc"]
        return _handler

    for cli_name, method_name in _cli_command_names(cmd_cls):
        if cli_name in skip or method_name in skip:
            continue
        do_name = "do_" + cli_name.replace("-", "_")
        handler = _make_handler(method_name)
        handler.__name__ = do_name          # cmd2 finds CommandSet verbs by their __name__
        setattr(_GeneratedCommandSet, do_name, handler)

    _GeneratedCommandSet.__name__ = f"{cmd_cls.__name__}Set"
    return _GeneratedCommandSet


def mount_namespace_command(
    cmd_app: Cmd,
    cmd_cls: type[MatformerCommands],
    factory: Callable[[], MatformerCommands],
    *,
    enter_shell: Optional[Callable[[], None]] = None,
    remote_caller: Optional[Callable[[str, dict], Any]] = None,
    category: Optional[str] = None,
) -> None:
    """Attach a whole MatformerCommands namespace to a cmd2 app as `do_<namespace>` with one
    native subcommand per method: help, tab-completion and `--flag` parsing come from the typed
    signatures, and the subcommands route locally (`factory`) or over a caller (`remote_caller`)."""
    ns = cmd_cls.namespace
    summary = cmd_cls.description or f"{ns} commands"

    base = Cmd2ArgumentParser(prog=ns, description=summary)
    base.add_subparsers(title="subcommands", metavar="SUBCOMMAND", dest="_subcommand",
                        required=enter_shell is None)

    box: dict[str, Optional[MatformerCommands]] = {"inst": None}

    def get_inst() -> MatformerCommands:
        if box["inst"] is None:
            box["inst"] = factory()
        return box["inst"]

    def invoke(self: CommandSet, method_name: str, args) -> None:
        kwargs = _namespace_to_kwargs(cmd_cls, method_name, args)
        try:
            result = (remote_caller(f"{ns}.{method_name}", kwargs) if remote_caller is not None
                      else get_inst().call(method_name, kwargs))
        except Exception as exc:
            self._cmd.perror(f"{method_name}: {exc}")
            show_traceback(self._cmd, exc)
            return
        emit_result(self._cmd, result, cmd_cls=cmd_cls, method_name=method_name)

    def _base(self: CommandSet, args) -> None:
        subcommand = getattr(args, NS_SUBCOMMAND_ATTR, None)
        if subcommand is not None:
            subcommand(args)
        elif enter_shell is not None:
            enter_shell()
        else:
            self._cmd.poutput(base.format_help())

    _base.__name__, _base.__qualname__ = f"do_{ns}", f"do_{ns}"
    _base.__doc__ = summary

    class _NamespaceSet(CommandSet):
        DEFAULT_CATEGORY = category or ns.upper()

    setattr(_NamespaceSet, f"do_{ns}", with_argparser(base)(_base))

    for cli_name, method_name in _cli_command_names(cmd_cls):
        spec = cmd_cls.method_spec(method_name)
        sub_parser = cmd_cls.build_parser(method_name, prog=f"{ns} {cli_name}")
        handler_name = f"_sub_{cli_name.replace('-', '_')}"

        def _sub(self: CommandSet, args, _m=method_name) -> None:
            invoke(self, _m, args)

        _sub.__name__ = _sub.__qualname__ = handler_name
        _sub.__doc__ = spec["full_doc"]
        alias = [cli_name.replace("_", "-")] if "_" in cli_name else \
            [cli_name.replace("-", "_")] if "-" in cli_name else []
        setattr(_NamespaceSet, handler_name,
                as_subcommand_to(ns, cli_name, sub_parser, help=spec["doc"], aliases=alias)(_sub))

    cmd_app.register_command_set(_NamespaceSet())
