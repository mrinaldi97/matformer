# matformer/interface/server/core.py
import asyncio
import hmac
import inspect
import json
import traceback
from collections import deque

from matformer.training.control import datetime_now
from matformer.utils import env_variables
from matformer.utils.presentations import PresentationObject, Table

RPC = {}
COMMAND_INSTANCES = {}
SERVER = [None]
FAILURES = deque(maxlen=env_variables.SERVER_FAILURES_MAX)
DEFAULT_MAX_INFLIGHT = env_variables.SERVER_MAX_INFLIGHT


def _record_failure(method, problem):
    err = f"{type(problem).__name__}: {problem}"
    FAILURES.append({"at": datetime_now(), "method": method, "error": err, "traceback": traceback.format_exc()})
    return err


def command_context(conn):
    from matformer.interface.commands.base import CommandContext
    return CommandContext(
        emit_fn=(conn.push if conn is not None else None),
        broadcast_fn=broadcast,
        stop_check=(conn.stop.is_set if conn is not None else None),
        server_mode=True,
        extra=({"conn": conn, "on_close": getattr(conn, "on_close", None)} if conn is not None else {}),
    )


def export_commands(cls, instance=None, namespace=None, expose_meta=None):
    from matformer.interface.commands.base import format_result
    ns = namespace or cls.namespace
    if not ns:
        raise ValueError(f"{cls.__name__} has no namespace")
    inst = COMMAND_INSTANCES[ns] = instance if instance is not None else COMMAND_INSTANCES.setdefault(ns, cls())

    for method_name in cls.command_methods():
        def _handler(conn, p, _m=method_name, _inst=inst):
            return _inst.call(_m, p or {}, ctx=command_context(conn))
        _handler.__doc__ = cls.method_spec(method_name)["doc"]
        RPC[f"{ns}.{method_name}"] = _handler
        for full_alias, target in getattr(cls, "rpc_aliases", {}).items():
            if target == method_name:
                RPC[full_alias] = _handler

    if cls.expose_meta if expose_meta is None else expose_meta:
        def _methods(conn, p, _cls=cls): return _cls.methods_schema()
        def _call(conn, p, _inst=inst): return _inst.call(p["cmd"], p.get("args") or {}, ctx=command_context(conn))
        def _line(conn, p, _inst=inst):
            try:
                res = _inst.dispatch_line(p["line"], ctx=command_context(conn))
                return res if isinstance(res, str) else format_result(res)
            except ValueError as usage:
                return f"ERROR (usage): {usage}"
        _methods.__doc__ = f"Schema of all {ns} operations."
        _call.__doc__ = f"Run one {ns} operation programmatically."
        _line.__doc__ = f"Execute a {ns} command line."
        RPC[f"{ns}.methods"], RPC[f"{ns}.call"], RPC[f"{ns}.line"] = _methods, _call, _line
    return inst


def mount_registered_commands():
    import matformer.interface.server.machine  # noqa: F401  registers slurm.fields & slurm.watch
    from matformer.matformer_registry import registry
    for ns in registry.list_commands():
        if ns not in COMMAND_INSTANCES:
            export_commands(registry.get_commands(ns), namespace=ns)


def _encode(obj):
    return obj.asdict() if isinstance(obj, PresentationObject) else str(obj)


def rpc(name):
    def decorator(f):
        RPC[name] = f
        return f
    return decorator


def broadcast(event, data):
    if SERVER[0] is not None:
        SERVER[0].broadcast_threadsafe(event, data)


class Conn:
    def __init__(self, server, writer):
        self.server, self.writer, self.stop = server, writer, asyncio.Event()
        self.authed = not server.cfg.get("api_key")
        self._write_lock = asyncio.Lock()
        self._cleanups = []

    def on_close(self, fn):
        self._cleanups.append(fn)

    def _run_cleanups(self):
        for fn in list(self._cleanups):
            try:
                fn()
            except Exception:
                pass
        self._cleanups.clear()

    async def send(self, payload: dict):
        try:
            line = (json.dumps(payload, default=_encode) + "\n").encode()
        except Exception as problem:
            err = _record_failure("send", problem)
            fallback = {"id": payload["id"], "error": err} if isinstance(payload, dict) and "id" in payload else {"event": "error", "data": err}
            line = (json.dumps(fallback) + "\n").encode()
        try:
            async with self._write_lock:
                self.writer.write(line)
                await self.writer.drain()
        except (ConnectionError, OSError):
            self.server.conns.discard(self)

    async def emit(self, event, data):
        await self.send({"event": event, "data": data})

    def push(self, event, data):
        loop = self.server.loop
        if loop is not None and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.emit(event, data), loop)


class Server:
    def __init__(self, cfg):
        self.cfg, self.conns, self.loop = cfg, set(), None
        self.max_inflight = max(1, int(cfg.get("max_inflight", DEFAULT_MAX_INFLIGHT)))
        self._stop_event = self._tcp = None
        self.restart_requested = False
        self._tasks, self._active_sync = set(), 0

    def request_stop(self, restart: bool = False, delay: float = 0.15) -> bool:
        self.restart_requested = bool(restart)
        if self._stop_event is None or self.loop is None or self.loop.is_closed():
            return False
        trigger = (lambda: self.loop.call_later(delay, self._stop_event.set)) if delay > 0 else self._stop_event.set
        self.loop.call_soon_threadsafe(trigger)
        return True

    async def broadcast(self, event, data):
        for conn in list(self.conns):
            await conn.emit(event, data)

    def broadcast_threadsafe(self, event, data):
        if self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.broadcast(event, data), self.loop)

    def _authenticate(self, conn, msg) -> bool:
        expected, provided = self.cfg.get("api_key") or "", msg.get("auth")
        conn.authed = (not expected) or (isinstance(provided, str) and hmac.compare_digest(provided, str(expected)))
        return conn.authed

    async def _gate_message(self, conn, msg) -> bool:
        if not isinstance(msg, dict):
            await conn.emit("error", "invalid message: expected JSON object")
            return False
        if "auth" in msg:
            await conn.emit("auth", "ok" if self._authenticate(conn, msg) else "rejected")
            return False
        if not conn.authed:
            err = "auth required: this server needs an api key"
            await (conn.send({"id": msg["id"], "error": err}) if "id" in msg else conn.emit("error", err))
            return False
        return True

    async def dispatch(self, conn, msg):
        if not await self._gate_message(conn, msg):
            return
        try:
            method = msg.get("method")
            if (handler := RPC.get(method)) is None:
                raise KeyError(f"Unknown RPC '{method}' (server may need sync/restart)")
            params = msg.get("params") or {}
            if inspect.iscoroutinefunction(handler):
                result = await handler(conn, params)
            else:
                def _run_sync():
                    self._active_sync += 1
                    try:
                        return handler(conn, params)
                    finally:
                        self._active_sync -= 1
                result = await asyncio.to_thread(_run_sync)
            out = {"id": msg.get("id"), "result": result}
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except BaseException as problem:
            out = {"id": msg.get("id"), "error": _record_failure(msg.get("method"), problem)}
        await conn.send(out)

    async def _run_dispatch(self, conn, msg, sem):
        try:
            await self.dispatch(conn, msg)
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except BaseException as problem:
            _record_failure(msg.get("method") if isinstance(msg, dict) else "dispatch", problem)
        finally:
            sem.release()

    async def _handle(self, reader, writer):
        conn = Conn(self, writer)
        self.conns.add(conn)
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._tasks.add(cur_task)
        sem, tasks = asyncio.Semaphore(self.max_inflight), set()
        try:
            while line := await reader.readline():
                msg = json.loads(line)
                if not await self._gate_message(conn, msg):
                    continue
                await sem.acquire()
                task = asyncio.create_task(self._run_dispatch(conn, msg, sem))
                tasks.add(task)
                self._tasks.add(task)
                task.add_done_callback(tasks.discard)
                task.add_done_callback(self._tasks.discard)
        except (json.JSONDecodeError, ConnectionError, OSError, asyncio.CancelledError, ValueError):
            pass
        except Exception as problem:
            _record_failure("connection", problem)
        finally:
            if cur_task is not None:
                self._tasks.discard(cur_task)
            self.conns.discard(conn)
            conn.stop.set()
            conn._run_cleanups()
            for task in list(tasks):
                if not task.done():
                    task.cancel()
            try:
                writer.close()
            except Exception:
                pass

    async def serving(self):
        self.loop = asyncio.get_running_loop()
        self._stop_event, self.restart_requested = asyncio.Event(), False
        mount_registered_commands()
        if "task" in COMMAND_INSTANCES:
            from matformer.interface.commands.tasks import ServerTaskHost
            COMMAND_INSTANCES["task"].host = ServerTaskHost()
        self._tcp = await asyncio.start_server(
            self._handle, self.cfg["host"], self.cfg["port"], limit=env_variables.SERVER_LINE_LIMIT
        )
        SERVER[0] = self

    async def shutdown(self, timeout: float | None = None):
        wait_limit = env_variables.SERVER_SHUTDOWN_TIMEOUT if timeout is None else max(0.05, float(timeout))
        if self._tcp is not None:
            self._tcp.close()
        for conn in list(self.conns):
            conn.stop.set()
            conn._run_cleanups()
            try:
                conn.writer.close()
            except Exception:
                pass
        self.conns.clear()
        me = asyncio.current_task()
        if pending := [t for t in list(self._tasks) if t is not me and not t.done()]:
            for task in pending:
                task.cancel()
            try:
                await asyncio.wait(pending, timeout=wait_limit)
            except Exception:
                pass
        if self._tcp is not None:
            try:
                await asyncio.wait_for(self._tcp.wait_closed(), timeout=wait_limit)
            except (asyncio.TimeoutError, asyncio.CancelledError, OSError):
                pass
        if SERVER[0] is self:
            SERVER[0] = None


@rpc("rpc.list")
def rpc_list(conn, p):
    return [{"name": name, "doc": (f.__doc__ or "").strip().splitlines()[0] if f.__doc__ else ""}
            for name, f in sorted(RPC.items())]


@rpc("stop")
def stop(conn, p):
    conn.stop.set()


@rpc("rpc.failures")
def rpc_failures(conn, p):
    if p.get("clear"):
        FAILURES.clear()
        return {"msg": "failures cleared"}
    if p.get("index") is not None:
        return {"text": list(reversed(FAILURES))[int(p["index"])]["traceback"]}
    return Table(["at", "method", "error"], [{"at": f["at"], "method": f["method"], "error": f["error"]} for f in reversed(FAILURES)])
