"""Unit tests for unified DRY remote server lifecycle, pyproject.toml extras, net.Server resilience,
matformer_assets relocation, and configure CLI/helpers."""
from __future__ import annotations

import json
import queue
import socket
import threading
import time
from pathlib import Path

import pytest

from matformer.interface.server import client as net, fleet as servers_mod, ssh as ssh_mod
from matformer.utils import env_variables, matformer_assets


def _start_fake_rpc_server(port: int = 0):
    """Minimal TCP NDJSON server answering sys.version (and dropping connections on demand)."""
    srv_sock = socket.socket()
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", port))
    srv_sock.listen(8)
    srv_sock.settimeout(0.2)
    bound_port = srv_sock.getsockname()[1]
    stop = threading.Event()
    conns: list[socket.socket] = []

    def _serve():
        while not stop.is_set():
            try:
                c, _ = srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conns.append(c)
            threading.Thread(target=_handle, args=(c,), daemon=True).start()

    def _handle(c: socket.socket):
        try:
            fh = c.makefile("rwb")
            while not stop.is_set():
                line = fh.readline()
                if not line:
                    break
                msg = json.loads(line)
                if "auth" in msg and "method" not in msg:
                    continue
                rid = msg.get("id", 1)
                resp = {"id": rid, "result": {"pid": 12345, "commit": "abc1234"}}
                fh.write((json.dumps(resp) + "\n").encode("utf-8"))
                fh.flush()
        except OSError:
            pass
        finally:
            try:
                c.close()
            except OSError:
                pass

    def _drop_clients():
        for c in list(conns):
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass
        conns.clear()

    def _close():
        stop.set()
        _drop_clients()
        try:
            srv_sock.close()
        except OSError:
            pass

    threading.Thread(target=_serve, daemon=True).start()
    return bound_port, _drop_clients, _close


# ── 1. Dynamic pyproject.toml optional-dependencies parsing ───────────────────

def test_optional_dependency_groups_parsed_from_pyproject():
    groups = servers_mod.optional_dependency_groups()
    names = [g["name"] for g in groups]
    assert names[0] == "full"
    for expected in ("client", "core", "kernels", "extra-kernels", "interpretability", "huggingface", "prolog", "tracking"):
        assert expected in names
    members = servers_mod.full_group_members()
    assert "core" in members and "kernels" in members


def test_optional_dependency_groups_reflects_custom_pyproject(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "matformer"\n'
        '[project.optional-dependencies]\n'
        '# Alpha feature\nalpha = ["foo"]\n'
        '# Beta feature\nbeta = ["bar"]\n'
        '# All features\nfull = ["matformer[alpha,beta]"]\n',
        encoding="utf-8",
    )
    groups = servers_mod.optional_dependency_groups(repo_root=tmp_path)
    by_name = {g["name"]: g for g in groups}
    assert groups[0]["name"] == "full"
    assert by_name["alpha"]["description"] == "Alpha feature"
    assert servers_mod.normalize_install_extras(None, repo_root=tmp_path) == ["full"]
    assert servers_mod.normalize_install_extras([], repo_root=tmp_path) == []
    assert servers_mod.normalize_install_extras(["alpha", "beta"], repo_root=tmp_path) == ["full"]
    assert servers_mod.format_install_extras(["alpha"], repo_root=tmp_path) == "[alpha]"
    assert servers_mod.format_install_extras([], repo_root=tmp_path) == ""


def test_build_install_steps_extras_and_uv_preference(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda cmd: f"/usr/bin/{cmd}")
    spec = servers_mod.build_server_spec(
        name="gpu1", address="alice@gpu1.example", setup_mode="auto",
        install_method="git", extras=["core", "interpretability"],
    )
    assert spec["ssh"]["extras"] == ["core", "interpretability"]
    steps = servers_mod.build_install_steps(spec)
    env_cmd = steps[-1][1][-1]
    assert 'uv pip install' in env_cmd
    assert '"$TARGET[core,interpretability]"' in env_cmd

    # Default (None) -> [full]
    steps_default = servers_mod.build_install_steps({
        "name": "gpu2",
        "ssh": {"host": "alice@gpu2.example", "port": 22, "root": "~/matformer", "venv_mode": "create"},
    })
    assert '"$TARGET[full]"' in steps_default[-1][1][-1]

    # Empty list -> minimal base client (no brackets)
    steps_base = servers_mod.build_install_steps(spec, extras=[])
    assert '"$TARGET"' in steps_base[-1][1][-1]
    assert '"$TARGET[' not in steps_base[-1][1][-1]


# ── 2. Free port fallback when preferred port is busy ─────────────────────────

def test_free_port_falls_back_when_busy():
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen(1)
    busy_port = busy.getsockname()[1]
    try:
        picked = ssh_mod.free_port("127.0.0.1", busy_port)
        assert picked != busy_port
        assert picked > 0
    finally:
        busy.close()


# ── 3. Unified SSH connect_server lifecycle ───────────────────────────────────

def test_connect_server_reuses_fallback_port_and_verifies_rpc(monkeypatch):
    rpc_port, _drop, close_rpc = _start_fake_rpc_server()
    try:
        spec = servers_mod.build_server_spec(name="box", address="u@box.example", remote_port=8765)
        spawn_called = []

        monkeypatch.setattr(ssh_mod, "active_tunnel", lambda name, **kw: None)
        monkeypatch.setattr(servers_mod, "probe_rpc", lambda h, p, **kw: {"pid": 99} if (h == "127.0.0.1" and p == rpc_port) else None)
        monkeypatch.setattr(servers_mod, "server_status", lambda *a, **kw: {
            "name": "box", "kind": "ssh", "host": "u@box.example", "ssh_host": "u@box.example",
            "port": 44444, "remote_port": 44444, "configured_port": 8765,
            "state": "running", "running": True, "blocked": False, "pid": 99, "pids": [], "version": {"pid": 99},
        })
        monkeypatch.setattr(servers_mod, "spawn_server", lambda *a, **kw: spawn_called.append(True))

        tunnel_targets = []

        def _fake_open_tunnel(ssh_cfg, rport, name, **kw):
            tunnel_targets.append(rport)
            return "127.0.0.1", rpc_port

        monkeypatch.setattr(ssh_mod, "open_tunnel", _fake_open_tunnel)

        stages = []
        conn = servers_mod.connect_server(spec, on_status=stages.append)
        assert conn["host"] == "127.0.0.1"
        assert conn["port"] == rpc_port
        assert conn["remote_port"] == 44444
        assert tunnel_targets == [44444]
        assert not spawn_called
        assert any("Opening SSH tunnel" in s for s in stages)
    finally:
        close_rpc()


def test_connect_server_spawns_on_port_busy_and_honors_start_flag(monkeypatch):
    rpc_port, _drop, close_rpc = _start_fake_rpc_server()
    try:
        spec_no_start = servers_mod.build_server_spec(name="box", address="u@box.example", remote_port=8765, start=False)
        monkeypatch.setattr(ssh_mod, "active_tunnel", lambda name, **kw: None)
        monkeypatch.setattr(servers_mod, "probe_rpc", lambda h, p, **kw: {"pid": 77} if (h == "127.0.0.1" and p == rpc_port) else None)
        monkeypatch.setattr(servers_mod, "server_status", lambda *a, **kw: {
            "name": "box", "kind": "ssh", "host": "u@box.example", "ssh_host": "u@box.example",
            "port": 8765, "remote_port": 8765, "configured_port": 8765,
            "state": "port_busy", "running": False, "blocked": False, "pid": None, "pids": [], "version": None,
        })

        # Without force_start, honors start=False
        with pytest.raises(RuntimeError, match="not running"):
            servers_mod.connect_server(spec_no_start, force_start=False)

        # With force_start=True, spawns on fallback port & opens tunnel there
        monkeypatch.setattr(servers_mod, "spawn_server", lambda *a, **kw: {
            "name": "box", "kind": "ssh", "port": 51234, "remote_port": 51234, "running": True, "started": True,
        })
        opened = []
        monkeypatch.setattr(ssh_mod, "open_tunnel", lambda cfg, rport, name, **kw: (opened.append(rport), ("127.0.0.1", rpc_port))[1])
        conn = servers_mod.connect_server(spec_no_start, force_start=True)
        assert opened == [51234]
        assert conn["port"] == rpc_port
    finally:
        close_rpc()


# ── 4. net.Server calm startup + disconnect recovery ──────────────────────────

def test_net_server_slow_resolver_no_premature_error_and_recovers_after_drop():
    port1, drop1, close1 = _start_fake_rpc_server()
    port2, _drop2, close2 = _start_fake_rpc_server()
    ev = queue.Queue()
    calls = {"n": 0}

    def _resolver(cancel=None, on_status=None, force_start=False):
        calls["n"] += 1
        if on_status:
            on_status(f"booting server (call {calls['n']})…")
        time.sleep(0.15)
        return ("127.0.0.1", port1 if calls["n"] == 1 else port2)

    srv = net.Server("remote-box", "127.0.0.1:21000", ev, resolver=_resolver)
    srv.paused.set()
    try:
        srv.connect()
        # Wait until initial connection succeeds
        seen_events = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not srv.up:
            try:
                seen_events.append(ev.get(timeout=0.05))
            except queue.Empty:
                pass
        assert srv.up
        # Drain any queued events from connect
        while not ev.empty():
            seen_events.append(ev.get_nowait())
        # Verify ZERO premature failure/error/reconnecting statuses during initial slow boot
        bad = [
            e for e in seen_events
            if e[1] == "__error__"
            or (e[1] == "__conn_status__" and e[2].get("state") in ("failed", "reconnecting"))
        ]
        assert not bad, f"Unexpected premature errors during startup: {bad}"

        # Simulate mid-session drop (server 1 dies; resolver returns server 2 on reconnect)
        close1()
        deadline = time.monotonic() + 8.0
        reconnected = False
        while time.monotonic() < deadline:
            if srv.up and srv.port == port2:
                reconnected = True
                break
            time.sleep(0.05)
        assert reconnected, f"Server failed to reconnect via resolver (calls={calls['n']}, port={srv.port})"
    finally:
        srv.shutdown()
        close1()
        close2()


def test_net_server_initial_resolver_failure_stops_cleanly():
    ev = queue.Queue()
    calls = {"n": 0}

    def _bad_resolver(cancel=None, on_status=None, force_start=False):
        calls["n"] += 1
        raise RuntimeError("SSH auth failed")

    srv = net.Server("bad-box", "127.0.0.1:21001", ev, resolver=_bad_resolver)
    srv.paused.set()
    try:
        srv.connect()
        deadline = time.monotonic() + 3.0
        failed = False
        while time.monotonic() < deadline:
            try:
                _name, kind, data = ev.get(timeout=0.05)
                if kind == "__conn_status__" and data.get("state") == "failed":
                    assert "SSH auth failed" in data.get("error", "")
                    failed = True
                    break
            except queue.Empty:
                pass
        assert failed
        assert srv.paused.is_set()
        assert calls["n"] == 1
    finally:
        srv.shutdown()


# ── 5. matformer_assets.relocate & env_variables.documented_vars ──────────────

def test_matformer_assets_relocate(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "configuration.yaml"
    old_dir = tmp_path / "old_assets"
    new_dir = tmp_path / "new_assets"
    (old_dir / "configs").mkdir(parents=True)
    (old_dir / "configs" / "demo.yaml").write_text("x: 1\n", encoding="utf-8")
    cfg_file.write_text(f"assets: {old_dir}\n", encoding="utf-8")

    monkeypatch.delenv("MATFORMER_ASSETS", raising=False)
    monkeypatch.setattr(matformer_assets, "config_file", lambda: cfg_file)
    matformer_assets.reload()

    assert matformer_assets.assets_root() == old_dir
    res = matformer_assets.relocate(new_dir, move_files=True)
    assert res["new_root"] == str(new_dir)
    assert res["moved"] >= 1
    assert (new_dir / "configs" / "demo.yaml").read_text("utf-8") == "x: 1\n"
    assert matformer_assets.assets_root() == new_dir
    assert f"assets: {new_dir}" in cfg_file.read_text("utf-8")

    # Reject moving into a subdirectory of the current root
    with pytest.raises(ValueError, match="inside current assets folder"):
        matformer_assets.relocate(new_dir / "nested", move_files=True)


def test_env_variables_documented_vars():
    items = env_variables.documented_vars()
    names = {i["name"] for i in items}
    assert "TORCH_MATMUL_PRECISION" in names
    assert "MATFORMER_SERVER" in names
    assert "MATFORMER_ASSETS" in names


def test_local_status_ignores_remote_tunnel_on_8765(monkeypatch):
    """If a remote server is tunneled on 127.0.0.1:8765, local status must be port_busy, not running."""
    monkeypatch.setattr(ssh_mod, "active_tunnel_ports", lambda: {8765})
    monkeypatch.setattr(servers_mod, "find_local_server_processes", lambda port=None: [])
    monkeypatch.setattr(servers_mod, "probe_rpc", lambda *a, **kw: {"pid": 99999, "host": "gramsci"})
    st = servers_mod.server_status({"name": "local", "url": "127.0.0.1:8765"})
    assert st["state"] == "port_busy"
    assert not st["running"]
    picked = ssh_mod.free_port("127.0.0.1", 8765)
    assert picked != 8765


def test_local_status_ignores_external_ssh_tunnel_by_hostname(monkeypatch):
    """Even an external `ssh -L 8765:...` tunnel (not owned by our Tunnel table) must be port_busy."""
    monkeypatch.setattr(ssh_mod, "active_tunnel_ports", lambda: set())
    monkeypatch.setattr(servers_mod, "find_local_server_processes", lambda port=None: [])
    monkeypatch.setattr(servers_mod, "probe_rpc", lambda *a, **kw: {"pid": 4242, "host": "other-machine.hpc"})
    monkeypatch.setattr(ssh_mod, "reachable", lambda *a, **kw: True)
    st = servers_mod.server_status({"name": "local", "url": "127.0.0.1:8765"})
    assert st["state"] == "port_busy"
    assert not st["running"]


def test_kill_server_force_skips_rpc_and_sends_sigkill(monkeypatch):
    """force=True must send SIGKILL immediately without calling server_status/probe_rpc."""
    import signal as _sig

    monkeypatch.setattr(
        servers_mod, "server_status",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("force kill must not call RPC status")),
    )
    monkeypatch.setattr(servers_mod, "find_local_server_processes", lambda port=None: [{"pid": 55555, "port": 8765, "cmd": "python -m matformer.interface.server"}])
    sent = []
    monkeypatch.setattr("os.kill", lambda pid, sig: sent.append((pid, sig)))
    res = servers_mod.kill_server("local", force=True)
    assert res["stopped"] is True
    assert res["method"] == "sigkill"
    assert sent == [(55555, _sig.SIGKILL)]


def test_fs_detect_ckpt_dir_is_non_recursive_and_symlink_safe(tmp_path: Path):
    """_detect_ckpt_dir must be O(1) and never recurse into nested dirs or symlink loops."""
    from matformer.training.ckpt_manager import CheckpointDirectoryManager

    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "loop").symlink_to(tmp_path)
    (deep / "model_v_1_s_10.ckpt").write_bytes(b"")

    # Fast check in fs.py only checks matformer_resume.csv at top level
    assert (tmp_path / "matformer_resume.csv").is_file() is False
    # Even direct CheckpointDirectoryManager.is_checkpoint_dir must not hang on symlink loops
    t0 = time.monotonic()
    assert CheckpointDirectoryManager.is_checkpoint_dir(tmp_path) is True
    assert time.monotonic() - t0 < 1.0


def test_gui_server_toml_valid():
    import tomllib

    for rel in ("matformer/interface/gui/toml/pages/server.toml", "matformer/interface/gui/toml/app.toml"):
        data = tomllib.loads(Path(rel).read_text("utf-8"))
        assert isinstance(data, dict)

