# matformer/interface/server/client.py
from __future__ import annotations

import inspect
import json
import queue
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from matformer.utils import env_variables
from matformer.utils.presentations.table import Table

DEFAULT_URL = f"{env_variables.SERVER_DEFAULT_HOST}:{env_variables.SERVER_DEFAULT_PORT}"


def resolve_url(url: Optional[str] = None, host: Optional[str] = None, port: Optional[int] = None) -> str:
    dp = port or env_variables.SERVER_DEFAULT_PORT
    if url:
        return url if ":" in url else f"{url}:{dp}"
    if host or port:
        return f"{host or env_variables.SERVER_DEFAULT_HOST}:{dp}"
    return env_variables.server_address(DEFAULT_URL)


def parse_params(tokens) -> dict:
    if not tokens:
        return {}
    if isinstance(tokens, str):
        tokens = [tokens]
    if len(tokens) == 1 and ("=" not in tokens[0] or tokens[0].startswith(("{", "@"))):
        raw = Path(tokens[0][1:]).expanduser().read_text("utf-8") if tokens[0].startswith("@") else tokens[0]
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON params must be an object")
        return data
    params = {}
    for pair in tokens:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"expected KEY=VALUE or JSON object, got '{pair}'")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return params


def request(
    method: str,
    params: Optional[dict] = None,
    url: str = DEFAULT_URL,
    key: Optional[str] = None,
    timeout: Optional[float] = None,
    follow: bool = False,
    on_event: Optional[Callable[[dict], None]] = None,
    connect_timeout: Optional[float] = None,
) -> Any:
    host, _, port = url.partition(":")
    c_to = env_variables.CLIENT_CONNECT_TIMEOUT if connect_timeout is None else connect_timeout
    r_to = env_variables.CLIENT_REQUEST_TIMEOUT if timeout is None else timeout
    sock = socket.create_connection((host or env_variables.SERVER_DEFAULT_HOST, int(port or env_variables.SERVER_DEFAULT_PORT)), timeout=c_to)
    try:
        sock.settimeout(r_to)
        stream = sock.makefile("rwb")
        if key:
            stream.write((json.dumps({"auth": key}) + "\n").encode("utf-8"))
        stream.write((json.dumps({"id": 1, "method": method, "params": params or {}}, default=str) + "\n").encode("utf-8"))
        stream.flush()
        answered, result = False, None
        while True:
            line = stream.readline()
            if not line:
                if answered:
                    return result
                raise RuntimeError("the server closed the connection")
            msg = json.loads(line)
            if "event" in msg:
                if on_event is not None:
                    on_event(msg)
                continue
            if "error" in msg:
                raise RuntimeError(msg["error"])
            result, answered = msg.get("result"), True
            if not follow:
                return result
    finally:
        sock.close()


def probe_rpc(host: str, port: int, api_key: str = "", timeout: float = 2.0) -> Optional[dict[str, Any]]:
    try:
        res = request("sys.version", {}, url=f"{host}:{int(port)}", key=api_key or None,
                      timeout=timeout, connect_timeout=timeout)
        return res if isinstance(res, dict) else None
    except RuntimeError as exc:
        return None if "closed the connection" in str(exc) else {"ok": True, "rpc_error": str(exc)}
    except Exception:
        return None


def remote_call(method: str, params=None, *, url: str, key: Optional[str] = None, on_event=None):
    try:
        return request(method, params, url=url, key=key, on_event=on_event)
    except RuntimeError as problem:
        try:
            tb = request("rpc.failures", {"index": 0}, url=url, key=key,
                         timeout=env_variables.RPC_FAILURE_TIMEOUT).get("text", "")
        except Exception:
            tb = ""
        raise RuntimeError(f"{problem}\n{tb}" if tb else str(problem)) from None


def remote_commands(namespace: str, url: str, key: Optional[str] = None):
    from matformer.interface.commands.base import RemoteCommands
    return RemoteCommands(
        namespace,
        lambda method, params, on_event=None: remote_call(method, params, url=url, key=key, on_event=on_event),
    )


def format_rpc_result(result: Any, compact: bool = False, raw_json: bool = False, method: Optional[str] = None) -> str:
    if not raw_json:
        if Table.is_payload(result):
            return str(Table.from_dict(result))
        if method and "." in method:
            from matformer.interface.commands.base import _lookup_command_view, format_result
            cmd_cls, method_name = _lookup_command_view(method)
            if cmd_cls is not None:
                return format_result(result, cmd_cls=cmd_cls, method_name=method_name, raw_json=False)
    return json.dumps(result, indent=None if compact else 1, default=str)


def submit_job_remote(method: str, spec: dict, address: Optional[str] = None,
                      key: Optional[str] = None, id_key: str = "run") -> int:
    url = resolve_url(url=address or None)
    key = key if key is not None else env_variables.api_key()
    reply = request(method, spec, url=url, key=key)
    job_id = reply.get(id_key) or reply.get("job") or reply.get("run")
    print(f"queued as {job_id} on {url}", flush=True)
    offset, job = 0, {}
    while True:
        while True:
            chunk = request("jobs.log", {"id": job_id, "offset": offset}, url=url, key=key)
            text, next_offset = chunk.get("text") or "", chunk.get("offset")
            if next_offset is None:
                sys.stdout.write(text[offset:])
                sys.stdout.flush()
                offset = len(text)
                break
            if text:
                sys.stdout.write(text)
                sys.stdout.flush()
            if next_offset <= offset:
                break
            offset = next_offset
        if job.get("status") in ("done", "failed", "cancelled"):
            break
        job = next((j for j in request("jobs.list", url=url, key=key) if j.get("id") == job_id), job)
        if job.get("status") not in ("done", "failed", "cancelled"):
            time.sleep(2)
    print(f"\n{job_id}: {job.get('status')}", flush=True)
    return 0 if job.get("status") == "done" else 1


def submit_training_remote(spec: dict, address: Optional[str] = None, key: Optional[str] = None) -> int:
    return submit_job_remote("train.start", spec, address=address, key=key, id_key="run")


def submit_task_remote(spec: dict, address: Optional[str] = None, key: Optional[str] = None) -> int:
    return submit_job_remote("task.enqueue", spec, address=address, key=key, id_key="job")


class Server(threading.Thread):
    def __init__(self, name, url, events, key=None, trace=None, resolver=None):
        super().__init__(name=f"matformer-client-{name}", daemon=True)
        self.name, self.url, self.key, self.resolver, self.trace = name, url, key, resolver, trace
        self.host, self.port = url.split(":")[0], int(url.rsplit(":", 1)[1])
        self.events, self.up, self.pending, self.inflight = events, False, {}, {}
        self.stop, self._wake, self._cancel, self.paused = threading.Event(), threading.Event(), threading.Event(), threading.Event()
        self.queued, self.io, self.lock = [], threading.Lock(), threading.Lock()
        self.n, self.sock, self.fh, self._dial_sock = 0, None, None, None
        self.state, self.stage, self.last_error, self.attempts = "disconnected", "", "", 0
        self._ever_connected = self._force_start = False
        self.tx_bytes = self.rx_bytes = 0
        self.tx_last = self.rx_last = self.last_error_at = 0.0

    def _emit_status(self, state: str, error: str = "", attempts: int = None, stage: str = ""):
        with self.lock:
            self.state, self.stage, self.last_error = state, str(stage or ""), str(error or "")
            if attempts is not None:
                self.attempts = int(attempts)
            payload = {"state": self.state, "stage": self.stage, "error": self.last_error,
                       "attempts": self.attempts, "url": self.url}
        self.events.put((self.name, "__conn_status__", payload))

    def _teardown(self):
        self._set(False)
        self._drop_handles()
        self._dead_sockets()

    def _dial(self, host: str, port: int, timeout: float = None):
        timeout = env_variables.CLIENT_CONNECT_TIMEOUT if timeout is None else timeout
        last_exc = None
        for af, socktype, proto, _canon, sa in socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM):
            if self.stop.is_set() or self.paused.is_set():
                raise InterruptedError("connection aborted")
            s = socket.socket(af, socktype, proto)
            s.settimeout(timeout)
            with self.io:
                self._dial_sock = s
            try:
                s.connect(sa)
                return s
            except OSError as exc:
                last_exc = exc
                try:
                    s.close()
                except OSError:
                    pass
            finally:
                with self.io:
                    if self._dial_sock is s:
                        self._dial_sock = None
        raise last_exc or OSError(f"cannot connect to {host}:{port}")

    def _call_resolver(self, attempt: int):
        if self.resolver is None:
            from matformer.interface.server import ssh
            resolved = ssh.active_tunnel(self.name)
        else:
            label = "connecting" if (attempt == 1 and not self._ever_connected) else "reconnecting"
            params = inspect.signature(self.resolver).parameters
            kw = {}
            if "cancel" in params:
                kw["cancel"] = self._cancel
            if "on_status" in params:
                kw["on_status"] = lambda m: (not self.paused.is_set() and not self.stop.is_set()) and self._emit_status(label, "", attempt, stage=m)
            if "force_start" in params:
                kw["force_start"] = self._force_start
            resolved = self.resolver(**kw)
            self._force_start = False
        if resolved:
            host, port = resolved[0], int(resolved[1])
            with self.lock:
                self.host, self.port, self.url = host, port, f"{host}:{port}"
        with self.lock:
            return self.host, self.port

    def run(self):
        while not self.stop.is_set():
            while self.paused.is_set() and not self.stop.is_set():
                if self.state not in ("disconnected", "failed"):
                    self._emit_status("disconnected", "", 0)
                self._wake.wait(0.5)
                self._wake.clear()
            if self.stop.is_set():
                break
            with self.lock:
                attempt = self.attempts + 1
            initial = attempt == 1 and not self._ever_connected
            self._emit_status("connecting" if initial else "reconnecting",
                              "" if initial else self.last_error, attempt,
                              stage="connecting…" if initial else "reconnecting…")
            try:
                host, port = self._call_resolver(attempt)
                if self.stop.is_set() or self.paused.is_set():
                    continue
                sock = self._dial(host, port)
                if self.stop.is_set() or self.paused.is_set():
                    try:
                        sock.close()
                    except OSError:
                        pass
                    continue
                sock.settimeout(None)
                fh = sock.makefile("rwb")
                with self.io:
                    self.sock, self.fh = sock, fh
                    if self.key:
                        raw = (json.dumps({"auth": self.key}) + "\n").encode()
                        self.fh.write(raw)
                        self.fh.flush()
                        with self.lock:
                            self.tx_bytes += len(raw)
                            self.tx_last = time.monotonic()
                self._ever_connected = True
                self._emit_status("connected", "", 0)
                self._set(True)
                while line := fh.readline():
                    with self.lock:
                        self.rx_bytes += len(line)
                        self.rx_last = time.monotonic()
                    try:
                        self._rx(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            except InterruptedError:
                self.paused.set()
                self._teardown()
                self._emit_status("disconnected", "", 0)
                continue
            except Exception as exc:
                if not self.paused.is_set() and not self.stop.is_set():
                    err_msg = str(exc) or type(exc).__name__
                    with self.lock:
                        self.last_error_at = time.monotonic()
                    if self.resolver is not None and not self._ever_connected:
                        self.paused.set()
                        self._teardown()
                        self._emit_status("failed", err_msg, attempt)
                        self.events.put((self.name, "__error__", err_msg))
                        continue
                    self._emit_status("reconnecting", err_msg, attempt)
            self._teardown()
            if self.paused.is_set() or self.stop.is_set():
                if self.state != "failed":
                    self._emit_status("disconnected", "", 0)
                continue
            if self.state != "reconnecting":
                self._emit_status("reconnecting", self.last_error, attempt, stage="connection lost, reconnecting…")
            self._wake.wait(min(env_variables.CLIENT_RECONNECT_MAX, 2.5 + max(0, attempt - 1) * 1.5))
            self._wake.clear()

    def _drop_handles(self):
        with self.io:
            handles = (self.fh, self.sock, self._dial_sock)
            self.fh = self.sock = self._dial_sock = None
        for h in handles:
            if h is not None:
                try:
                    h.close()
                except OSError:
                    pass

    def _close_sock(self):
        with self.io:
            socks = (self.sock, self._dial_sock)
        for s in socks:
            if s is not None:
                for fn in (lambda x=s: x.shutdown(socket.SHUT_RDWR), s.close):
                    try:
                        fn()
                    except OSError:
                        pass

    def set_address(self, host, port):
        with self.lock:
            self.host, self.port, self.url = host, int(port), f"{host}:{int(port)}"
        self._wake.set()
        self._close_sock()

    def disconnect(self):
        self._cancel.set()
        self.paused.set()
        self._ever_connected = self._force_start = False
        self._wake.set()
        self._close_sock()
        with self.lock:
            queued, self.queued = list(self.queued), []
        for _m, _p, cb in queued:
            if cb:
                self.events.put((self.name, "__dead__", {0: cb}))
        self._dead_sockets()
        self._emit_status("disconnected", "", 0)

    def connect(self, *, force_start: bool = False):
        self._cancel.clear()
        self._force_start, self._ever_connected = bool(force_start), False
        self.paused.clear()
        with self.lock:
            self.attempts, self.last_error, self.stage = 0, "", "connecting…"
        self._emit_status("connecting", "", 0, stage="connecting…")
        self._wake.set()
        if not self.is_alive():
            self.start()

    def shutdown(self):
        self._cancel.set()
        self.stop.set()
        self._wake.set()
        self._close_sock()

    def call(self, method, params=None, cb=None):
        with self.lock:
            if not self.up:
                self.queued.append((method, params, cb))
                del self.queued[:-env_variables.CLIENT_QUEUE_MAX]
                return
            self.n += 1
            rid = self.n
            self.inflight[rid] = (method, time.monotonic())
            if cb:
                self.pending[rid] = cb
        self._trace(f"→ {method} {json.dumps(params or {}, default=str)[:400]}")
        try:
            raw = (json.dumps({"id": rid, "method": method, "params": params or {}}) + "\n").encode()
            with self.io:
                if self.fh is None:
                    raise OSError("not connected")
                self.fh.write(raw)
                self.fh.flush()
            with self.lock:
                self.tx_bytes += len(raw)
                self.tx_last = time.monotonic()
        except (OSError, ValueError):
            with self.lock:
                self.pending.pop(rid, None)
                self.inflight.pop(rid, None)
                self.last_error_at = time.monotonic()
            self.events.put((self.name, "error", f"{method}: send failed (connection down)"))

    def inflight_snapshot(self):
        now = time.monotonic()
        with self.lock:
            return [(m, max(0.0, now - t0)) for m, t0 in self.inflight.values()]

    def traffic_snapshot(self) -> dict:
        with self.lock:
            return {
                "up": self.up, "paused": self.paused.is_set(), "state": self.state, "stage": self.stage,
                "last_error": self.last_error, "attempts": self.attempts, "url": self.url,
                "tx_bytes": self.tx_bytes, "rx_bytes": self.rx_bytes, "tx_last": self.tx_last,
                "rx_last": self.rx_last, "inflight": len(self.inflight), "queued": len(self.queued),
                "last_error_at": self.last_error_at,
            }

    def _trace(self, line):
        if self.trace is not None:
            self.trace(self.name, line)

    def _rx(self, msg):
        if "event" in msg:
            self._trace(f"· {msg['event']} {json.dumps(msg.get('data'), default=str)[:200]}")
            self.events.put((self.name, msg["event"], msg["data"]))
            return
        rid = msg.get("id")
        if "error" in msg:
            self._trace(f"✗ {rid} {msg['error']}")
            with self.lock:
                has_pending = rid in self.pending
                self.inflight.pop(rid, None)
            if has_pending:
                self.events.put((self.name, "__result__", (rid, ("error", msg["error"]))))
            self.events.put((self.name, "error", str(msg["error"])))
        else:
            with self.lock:
                self.inflight.pop(rid, None)
            self._trace(f"← {rid} {json.dumps(msg.get('result'), default=str)[:400]}")
            self.events.put((self.name, "__result__", (rid, msg.get("result"))))

    def _set(self, up):
        with self.lock:
            changed, self.up = (self.up != up), up
            backlog = list(self.queued) if up else []
            if up:
                self.queued.clear()
        if changed:
            self.events.put((self.name, "__state__", up))
        for method, params, cb in backlog:
            self.call(method, params, cb)

    def _dead_sockets(self):
        with self.lock:
            pending, self.pending = self.pending, {}
            self.inflight.clear()
        if pending:
            self.events.put((self.name, "__dead__", pending))


class _LocalConn:
    def __init__(self, local):
        self.local, self.stop, self._cleanups = local, threading.Event(), []

    def on_close(self, fn):
        self._cleanups.append(fn)

    def push(self, event, data):
        self.local.events.put((self.local.name, event, data))


class LocalServer:
    name, up = "local", True

    def __init__(self, events=None, trace=None):
        self.events = events if events is not None else queue.Queue()
        self.trace, self._conn = trace, _LocalConn(self)
        from matformer.interface.server.core import mount_registered_commands
        mount_registered_commands()

    def call(self, method, params=None, cb=None):
        from matformer.interface.server.core import RPC
        if self.trace is not None:
            self.trace(self.name, f"→ {method} {params or {}}")
        try:
            result = RPC[method](self._conn, params or {})
        except Exception as problem:
            err = f"{type(problem).__name__}: {problem}"
            if self.trace is not None:
                self.trace(self.name, f"✗ {err}")
            self.events.put((self.name, "error", err))
            if cb:
                cb(("error", err))
            return
        if self.trace is not None:
            self.trace(self.name, f"← {method} {str(result)[:400]}")
        if cb:
            cb(result)

    def result(self, method, params=None):
        from matformer.interface.server.core import RPC
        return RPC[method](self._conn, params or {})

    def stop(self, *_):
        self._conn.stop.set()
