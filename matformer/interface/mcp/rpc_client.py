# matformer/interface/mcp/rpc_client.py
from __future__ import annotations

import time
from typing import Any, Callable, Optional

from matformer.interface.server import config as server_config, fleet as servers_mod
from matformer.interface.server.client import request as rpc_request
from matformer.interface.server.ssh import reachable, wait_until


class RPCClient:
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None,
                 api_key: Optional[str] = None, server_name: Optional[str] = None):
        cfg = server_config()
        self.host = host or cfg["host"]
        self.port = int(port if port is not None else cfg["port"])
        self.api_key = cfg.get("api_key", "") if api_key is None else api_key
        self.server_name: str = server_name or "local"
        self._server_spec: Optional[dict[str, Any]] = None

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    def target_info(self) -> dict[str, Any]:
        ssh = (self._server_spec or {}).get("ssh") or {}
        kind = "ssh" if ssh else ("local" if self.host in ("127.0.0.1", "localhost", "::1") else "direct")
        return {"name": self.server_name, "host": self.host, "port": self.port,
                "address": self.address, "kind": kind, "ssh_host": ssh.get("host")}

    def use_server(self, spec_or_name: dict[str, Any] | str, *, auto_start: bool = True) -> dict[str, Any]:
        conn = servers_mod.connect_server(spec_or_name, auto_start=auto_start)
        self.host, self.port = conn["host"], int(conn["port"])
        self.api_key, self.server_name, self._server_spec = conn.get("api_key", ""), conn["name"], conn.get("spec")
        return {"connected": True, **self.target_info(), "listening": self.is_listening()}

    def _server_python(self) -> tuple[str, bool]:
        py_exe = servers_mod.resolve_python_path()
        return py_exe, servers_mod._in_project_venv(py_exe)

    def is_listening(self, timeout: float = 0.25) -> bool:
        return reachable(self.host, self.port, timeout=timeout)

    def ensure_server(self, timeout: float = 15.0) -> dict[str, Any]:
        if self.is_listening():
            return {"running": True, "started": False, "name": self.server_name, "host": self.host, "port": self.port}
        if self._server_spec is not None and self._server_spec.get("ssh"):
            self.use_server(self._server_spec, auto_start=True)
            return {"running": True, "started": True, "name": self.server_name, "host": self.host, "port": self.port}
        res = servers_mod.spawn_server(self._server_spec, host=self.host, port=self.port,
                                       api_key=self.api_key, force_respawn=False, timeout=timeout)
        if res.get("blocked"):
            raise RuntimeError(f"Blocked matformer.interface.server process detected on {self.address} (pids={res.get('pids')}). "
                               "Use servers(action='respawn') or servers(action='kill', params={'force': true}) to recover.")
        if res.get("port"):
            self.port = int(res["port"])
        if res.get("host"):
            self.host = str(res["host"])
        return res

    def restart_server(self, timeout: float = 20.0) -> dict[str, Any]:
        if not self.is_listening():
            return self.ensure_server(timeout=timeout)
        old_pid = None
        try:
            old_pid = self.call("sys.version", timeout=5.0, auto_start=False).get("pid")
        except Exception:
            pass
        try:
            self.call("sys.restart", timeout=5.0, auto_start=False)
        except Exception:
            pass
        time.sleep(0.3)
        def _new_ver():
            if not self.is_listening(timeout=0.3):
                return None
            try:
                ver = self.call("sys.version", timeout=3.0, auto_start=False)
                return ver if (old_pid is None or ver.get("pid") != old_pid) else None
            except Exception:
                return None
        if ver := wait_until(_new_ver, timeout, interval=0.2):
            return {"restarted": True, "name": self.server_name, "host": self.host, "port": self.port,
                    "pid": ver.get("pid"), "old_pid": old_pid}
        return self.ensure_server(timeout=10.0)

    def call(self, method: str, params: Optional[dict] = None, *, timeout: float = 120.0,
             auto_start: bool = True, on_event: Optional[Callable[[str, Any], None]] = None) -> Any:
        if auto_start and not self.is_listening():
            self.ensure_server()
        cb = (lambda msg: on_event(msg["event"], msg.get("data"))) if on_event is not None else None
        return rpc_request(method, params, url=self.address, key=self.api_key or None, timeout=timeout, on_event=cb)
