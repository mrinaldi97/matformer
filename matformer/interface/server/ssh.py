# matformer/interface/server/ssh.py
from __future__ import annotations

import os
import re
import select
import shlex
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from matformer.interface.server.client import probe_rpc
from matformer.utils import env_variables

_SSH = None
_ACTIVE_OPS: dict[str, dict[str, set]] = {}
_ACTIVE_LOCK = threading.RLock()
TUNNELS: dict[str, "Tunnel"] = {}
_TUNNELS_LOCK = threading.RLock()
_NAME_LOCKS: dict[str, threading.Lock] = {}


def wait_until(predicate: Callable[[], Any], timeout: float, *, interval: float = 0.05,
               cancel: threading.Event | None = None):
    deadline = time.monotonic() + float(timeout)
    while True:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("connection aborted by user")
        if (val := predicate()):
            return val
        if time.monotonic() >= deadline:
            return None
        time.sleep(interval)


def _name_lock(name: str) -> threading.Lock:
    with _TUNNELS_LOCK:
        return _NAME_LOCKS.setdefault(name, threading.Lock())


def _track_active(name: str, add: bool, *, proc=None, client=None, tunnel=None):
    with _ACTIVE_LOCK:
        entry = _ACTIVE_OPS.setdefault(name, {"procs": set(), "clients": set(), "tunnels": set()}) if add else _ACTIVE_OPS.get(name)
        if not entry:
            return
        for key, obj in (("procs", proc), ("clients", client), ("tunnels", tunnel)):
            if obj is not None:
                (entry[key].add if add else entry[key].discard)(obj)


def abort(name: str) -> None:
    with _ACTIVE_LOCK:
        entry = _ACTIVE_OPS.pop(name, None)
    if entry:
        for obj, fn in (
            *((t, t.close) for t in list(entry["tunnels"])),
            *((p, lambda x=p: x.poll() is None and x.terminate()) for p in list(entry["procs"])),
            *((c, c.close) for c in list(entry["clients"])),
        ):
            try:
                fn()
            except Exception:
                pass
    close_tunnel(name)


def paramiko():
    global _SSH
    if _SSH is None:
        try:
            import paramiko as _p
            _SSH = _p
        except ImportError:
            _SSH = False
    return _SSH


def _use_paramiko(ssh_cfg: dict) -> bool:
    return bool(paramiko()) and not (ssh_cfg.get("ssh_command") or "").strip()


def user_host(spec: str) -> tuple[str, str]:
    user, _, host = (spec or "").rpartition("@")
    return user or os.environ.get("USER", "root"), host or spec


def remote_path_expr(path: str, fallback: str) -> str:
    raw = (path or fallback).strip().rstrip("/") or fallback.rstrip("/")
    if raw == "~":
        return '"$HOME"'
    if raw.startswith("~/"):
        return '"$HOME/"' + shlex.quote(raw[2:])
    return shlex.quote(raw)


def ssh_base_args(ssh_cfg: dict, *, batch: bool = False) -> list[str]:
    if custom := (ssh_cfg.get("ssh_command") or "").strip():
        return shlex.split(custom)
    args = ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", f"ConnectTimeout={int(env_variables.SSH_TIMEOUT)}"]
    if batch:
        args += ["-n", "-o", "BatchMode=yes"]
    if ssh_cfg.get("key"):
        args += ["-i", os.path.expanduser(str(ssh_cfg["key"]))]
    if ssh_cfg.get("port"):
        args += ["-p", str(int(ssh_cfg["port"]))]
    return args


def ssh_cmd(ssh_cfg: dict, *, batch: bool = True) -> list[str]:
    args = ssh_base_args(ssh_cfg, batch=batch)
    if not (ssh_cfg.get("ssh_command") or "").strip():
        user, host = user_host(ssh_cfg["host"])
        args.append(f"{user}@{host}")
    return args


def reachable(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        socket.create_connection((host, int(port)), timeout=timeout).close()
        return True
    except OSError:
        return False


def is_matformer(host: str, port: int, api_key: str = "", timeout: float = 2.0) -> bool:
    return probe_rpc(host, port, api_key=api_key, timeout=timeout) is not None


def active_tunnel_ports() -> set[int]:
    with _TUNNELS_LOCK:
        return {int(t.local_port) for t in TUNNELS.values() if t.alive and t.local_port}


def _port_is_free(host: str, port: int) -> bool:
    if port <= 0 or reachable(host, port, timeout=0.12):
        return False
    if host in ("127.0.0.1", "localhost") and reachable("::1", port, timeout=0.08):
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, port))
            return True
        except OSError:
            return False


def free_port(host: str = "127.0.0.1", preferred: int = 0, *, exclude: set[int] | tuple[int, ...] = ()) -> int:
    blocked = {int(p) for p in (exclude or ())} | active_tunnel_ports()
    pref = int(preferred or 0)
    if pref > 0 and pref not in blocked and _port_is_free(host, pref):
        return pref
    cand = 0
    for _ in range(16):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
            cand = int(probe.getsockname()[1])
        if cand not in blocked:
            return cand
    return cand


def _connect_paramiko(ssh_cfg: dict):
    if (ssh_cfg.get("ssh_command") or "").strip():
        raise RuntimeError("custom ssh_command uses external ssh binary")
    p = paramiko()
    if not p:
        raise RuntimeError("neither paramiko nor ssh is available")
    user, host = user_host(ssh_cfg["host"])
    client = p.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(p.AutoAddPolicy())
    client.connect(
        host, port=int(ssh_cfg.get("port", 22) or 22), username=user,
        key_filename=os.path.expanduser(ssh_cfg["key"]) if ssh_cfg.get("key") else None,
        timeout=env_variables.SSH_TIMEOUT,
    )
    return client


def run_ssh_command(ssh_cfg: dict, script: str, *, timeout: float = 20.0,
                    cancel: threading.Event | None = None, name: str = "remote") -> tuple[int, str, str]:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("connection aborted by user")
    if _use_paramiko(ssh_cfg):
        client = _connect_paramiko(ssh_cfg)
        _track_active(name, True, client=client)
        try:
            _, stdout, stderr = client.exec_command(script, timeout=timeout)
            if not wait_until(stdout.channel.exit_status_ready, timeout, cancel=cancel):
                raise TimeoutError(f"SSH command timed out after {timeout}s")
            return stdout.channel.recv_exit_status(), stdout.read().decode("utf-8", "replace"), stderr.read().decode("utf-8", "replace")
        finally:
            _track_active(name, False, client=client)
            try:
                client.close()
            except Exception:
                pass
    if not (ssh_cfg.get("ssh_command") or "").strip() and not shutil.which("ssh"):
        raise RuntimeError("neither paramiko nor the ssh command is available")
    proc = subprocess.Popen(ssh_cmd(ssh_cfg, batch=True) + [script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _track_active(name, True, proc=proc)
    try:
        try:
            if wait_until(lambda: proc.poll() is not None, timeout, cancel=cancel) is None:
                proc.terminate()
                raise TimeoutError(f"SSH command timed out after {timeout}s")
        except InterruptedError:
            proc.terminate()
            raise
        out, err = proc.communicate(timeout=2)
        return int(proc.returncode or 0), out, err
    finally:
        _track_active(name, False, proc=proc)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass


def remote_log_path(name: str = "remote") -> str:
    return f"/tmp/matformer_server_{re.sub(r'[^A-Za-z0-9_.-]+', '_', name or 'remote')}.log"


def _remote_launch_command(ssh_cfg: dict, name: str = "remote") -> str:
    root, python = ssh_cfg.get("root") or ".", ssh_cfg.get("python") or "python3"
    assets = (ssh_cfg.get("assets") or "").strip()
    preferred = int(ssh_cfg.get("remote_port", env_variables.SERVER_DEFAULT_PORT) or env_variables.SERVER_DEFAULT_PORT)
    log = remote_log_path(name)
    inner = (
        f"import os, socket, subprocess; os.chdir(os.path.expanduser({root!r}))\n"
        f"py = os.path.expanduser({python!r})\n"
        "if os.path.isdir(py):\n"
        "    for r in ('bin/python', 'bin/python3'):\n"
        "        c = os.path.join(py, r)\n"
        "        if os.path.isfile(c): py = c; break\n"
        "def busy(p):\n"
        "    with socket.socket() as t:\n"
        "        t.settimeout(0.15)\n"
        "        try: return t.connect_ex(('127.0.0.1', p)) == 0\n"
        "        except OSError: return False\n"
        f"port = None\nfor cand in ({preferred}, 0):\n"
        "    if cand and busy(cand): continue\n"
        "    with socket.socket() as s:\n"
        "        try: s.bind(('127.0.0.1', cand)); port = s.getsockname()[1]; break\n"
        "        except OSError: pass\n"
        "env = dict(os.environ, MATFORMER_SERVER='1')\n"
        + (f"env['MATFORMER_ASSETS'] = os.path.expanduser({assets!r})\n" if assets else "")
        + f"with open('/dev/null', 'rb') as dn, open({log!r}, 'ab') as lf:\n"
        "    subprocess.Popen([py, '-m', 'matformer.interface.server', '--port', str(port)], "
        "stdin=dn, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)\n"
        "print('PORT=' + str(port))\n"
    )
    py_expr = remote_path_expr(python, "python3")
    return f'PY={py_expr}; [ -d "$PY" ] && [ -x "$PY/bin/python" ] && PY="$PY/bin/python"; "$PY" -c {shlex.quote(inner)}'


def start_remote(ssh_cfg: dict, name: str = "remote", cancel: threading.Event | None = None) -> int:
    rc, output, error = run_ssh_command(ssh_cfg, _remote_launch_command(ssh_cfg, name), timeout=20.0, cancel=cancel, name=name)
    if not (match := re.search(r"PORT=(\d+)", output or "")):
        raise RuntimeError((error or output).strip() or f"remote launch failed (exit {rc})")
    return int(match.group(1))


class Tunnel(threading.Thread):
    def __init__(self, ssh_cfg: dict, name: str = "remote", local_port: int | None = None):
        super().__init__(daemon=True, name=f"ssh-tunnel-{name}")
        self.remote_port = int(ssh_cfg.get("remote_port", env_variables.SERVER_DEFAULT_PORT) or env_variables.SERVER_DEFAULT_PORT)
        self.ssh_cfg, self.name = dict(ssh_cfg), name
        self._requested_port = self.local_port = int(local_port) if local_port else 0
        self.client = self.proc = self.error = None
        self._stop, self.ready = threading.Event(), threading.Event()

    @property
    def alive(self) -> bool:
        if not self.is_alive() or self._stop.is_set() or self.error or not self.local_port:
            return False
        if self.client is not None:
            tr = self.client.get_transport()
            return bool(tr is not None and tr.is_active())
        return self.proc is not None and self.proc.poll() is None

    def run(self):
        try:
            self._run_paramiko() if _use_paramiko(self.ssh_cfg) else self._run_external()
        finally:
            self.ready.set()

    def _run_paramiko(self):
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.settimeout(0.25)
        try:
            try:
                listener.bind(("127.0.0.1", self._requested_port))
            except OSError:
                if not self._requested_port:
                    raise
                listener.bind(("127.0.0.1", 0))
            self.local_port = int(listener.getsockname()[1])
            listener.listen(16)
            self.client = _connect_paramiko(self.ssh_cfg)
            tr = self.client.get_transport()
            if tr is None or not tr.is_active():
                raise RuntimeError("SSH transport inactive after connect")
            tr.set_keepalive(env_variables.SSH_KEEPALIVE)
        except Exception as problem:
            self.error = problem
            listener.close()
            return
        self.ready.set()
        try:
            while not self._stop.is_set() and tr.is_active():
                try:
                    local, _ = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    remote = tr.open_channel("direct-tcpip", ("127.0.0.1", self.remote_port), local.getsockname(), timeout=10)
                except Exception:
                    local.close()
                    if not tr.is_active():
                        break
                    continue
                if remote is None:
                    local.close()
                    continue
                threading.Thread(target=self._pump, args=(local, remote), daemon=True).start()
        finally:
            listener.close()
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass

    def _run_external(self):
        if not (self.ssh_cfg.get("ssh_command") or "").strip() and not shutil.which("ssh"):
            self.error = RuntimeError("the ssh command is not available")
            return
        log_path = f"/tmp/matformer_tunnel_{re.sub(r'[^A-Za-z0-9_.-]+', '_', self.name)}.log"
        candidates = [self._requested_port, 0] if self._requested_port else [0]
        last_err = None
        for idx, req in enumerate(candidates):
            if self._stop.is_set():
                return
            self.local_port = free_port("127.0.0.1", req)
            args = ssh_cmd(self.ssh_cfg, batch=True) + [
                "-N", "-o", "ExitOnForwardFailure=yes",
                "-o", f"ServerAliveInterval={env_variables.SSH_KEEPALIVE}", "-o", "ServerAliveCountMax=3",
                "-L", f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
            ]
            with open(log_path, "ab", buffering=0) as log:
                self.proc = subprocess.Popen(args, stdout=log, stderr=log)
            deadline, listening = time.monotonic() + env_variables.SSH_TIMEOUT, False
            while time.monotonic() < deadline and not self._stop.is_set():
                if self.proc.poll() is not None:
                    last_err = RuntimeError(f"ssh tunnel exited (code {self.proc.returncode}): see {log_path}")
                    break
                if reachable("127.0.0.1", self.local_port, timeout=0.35):
                    listening = True
                    break
                time.sleep(0.15)
            if listening:
                self.ready.set()
                self.proc.wait()
                return
            if self.proc.poll() is None:
                self.proc.terminate()
            if idx == len(candidates) - 1:
                self.error = last_err or RuntimeError(f"ssh tunnel did not listen: see {log_path}")
                return

    @staticmethod
    def _pump(a, b):
        try:
            while True:
                r, _, _ = select.select([a, b], [], [], 1.0)
                for src in r:
                    if not (data := src.recv(env_variables.SSH_PUMP_BYTES)):
                        return
                    (b if src is a else a).sendall(data)
        except OSError:
            pass
        finally:
            for s in (a, b):
                try:
                    s.close()
                except OSError:
                    pass

    def close(self):
        self._stop.set()
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass


def active_tunnel(name: str, *, remote_port: int | None = None) -> tuple[str, int] | None:
    with _TUNNELS_LOCK:
        if (t := TUNNELS.get(name)) is None:
            return None
        if not t.alive:
            TUNNELS.pop(name, None)
            t.close()
            return None
        if remote_port is not None and t.remote_port != int(remote_port):
            return None
        return "127.0.0.1", int(t.local_port)


def close_tunnel(name: str) -> None:
    with _TUNNELS_LOCK:
        t = TUNNELS.pop(name, None)
    if t is not None:
        t.close()


def open_tunnel(ssh_cfg: dict, remote_port: int, name: str = "remote", *,
                cancel: threading.Event | None = None) -> tuple[str, int]:
    target_port = int(remote_port)
    with _name_lock(name):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("connection aborted by user")
        prev_port = None
        with _TUNNELS_LOCK:
            if (existing := TUNNELS.get(name)) is not None:
                if existing.alive and existing.remote_port == target_port:
                    return "127.0.0.1", int(existing.local_port)
                prev_port = existing.local_port if (existing.local_port and existing.local_port != env_variables.SERVER_DEFAULT_PORT) else None
                TUNNELS.pop(name, None)
                existing.close()
        tunnel = Tunnel({**ssh_cfg, "remote_port": target_port}, name, local_port=prev_port)
        _track_active(name, True, tunnel=tunnel)
        tunnel.start()
        try:
            ready = wait_until(lambda: tunnel.ready.wait(0.1), env_variables.SSH_TIMEOUT, interval=0.0, cancel=cancel)
            if not ready:
                tunnel.close()
                raise RuntimeError(f"ssh tunnel to {ssh_cfg['host']}: timed out waiting for tunnel")
            if tunnel.error:
                tunnel.close()
                raise RuntimeError(f"ssh tunnel to {ssh_cfg['host']}: {tunnel.error}")
            if cancel is not None and cancel.is_set():
                tunnel.close()
                raise InterruptedError("connection aborted by user")
        except InterruptedError:
            tunnel.close()
            raise
        finally:
            _track_active(name, False, tunnel=tunnel)
        with _TUNNELS_LOCK:
            TUNNELS[name] = tunnel
        return "127.0.0.1", int(tunnel.local_port)


def ensure(ssh_cfg: dict, name: str = "remote", *, cancel: threading.Event | None = None, on_status=None):
    from matformer.interface.server.fleet import connect_server
    conn = connect_server({"name": name, "ssh": dict(ssh_cfg)}, cancel=cancel, on_status=on_status)
    return conn["host"], int(conn["port"])
