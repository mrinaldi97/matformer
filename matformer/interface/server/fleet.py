# matformer/interface/server/fleet.py
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Callable, Optional

from matformer.interface.server import ssh as ssh_mod
from matformer.interface.server.client import probe_rpc, request as rpc_request
from matformer.interface.server.ssh import free_port as pick_bind_port, remote_path_expr, wait_until
from matformer.training.control import read_json, write_atomic_json
from matformer.utils import env_variables, matformer_assets, preferences

DEFAULT_REPO_URL = "https://github.com/mrinaldi97/matformer.git"
DEFAULT_INSTALL_PATH = "~/matformer/"
DEFAULT_ASSETS_PATH = "~/matformer_assets"
RSYNC_EXCLUDES = (".git", ".venv", "__pycache__", "experiments")
DEFAULT_LOCAL_SERVER = {
    "name": "local",
    "url": f"{env_variables.SERVER_DEFAULT_HOST}:{env_variables.SERVER_DEFAULT_PORT}",
    "role": "standard",
}

_EPHEMERAL_LOCAL_RE = re.compile(r"^localhost-\d+$")
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_PS_FIND = (
    "pids = []\n"
    "try:\n"
    "    for ln in subprocess.check_output(['ps', '-u', str(os.getuid()), '-o', 'pid=,args='], text=True, timeout=5).splitlines():\n"
    "        ln = ln.strip()\n"
    "        if not ln: continue\n"
    "        p_s, _, cmd = ln.partition(' ')\n"
    "        if not p_s.isdigit() or int(p_s) == os.getpid(): continue\n"
    "        if '-m matformer.interface.server' not in cmd and 'matformer-server' not in cmd: continue\n"
    "        m = re.search(r'(?:--port|-p)\\s+(\\d+)', cmd)\n"
    "        pids.append({'pid': int(p_s), 'port': int(m.group(1)) if m else 8765, 'cmd': cmd.strip()})\n"
    "except Exception: pass\n"
)


def _default_port() -> int:
    if (port := env_variables.server_port()) is not None:
        return int(port)
    return int(preferences.layered("server").get("port") or env_variables.SERVER_DEFAULT_PORT)


def default_local_server() -> dict[str, Any]:
    cfg = preferences.layered("server")
    host = str(cfg.get("host") or env_variables.SERVER_DEFAULT_HOST)
    port = _default_port()
    key = env_variables.api_key()
    key = str(cfg.get("api_key") or "") if key is None else key
    spec: dict[str, Any] = {"name": "local", "url": f"{host}:{port}", "role": "standard"}
    if key:
        spec["key"] = key
    return spec


def local_repo_root() -> Path:
    return matformer_assets.repo_root()


def servers_file() -> Path:
    return preferences.directory() / "servers.json"


def gui_preferences_file() -> Path:
    return preferences.directory() / "gui_preferences.json"


def load_gui_preferences() -> dict[str, Any]:
    data = read_json(gui_preferences_file())
    if not isinstance(data, dict):
        return {}
    data.pop("servers", None)
    return data


def save_gui_preferences(data: dict[str, Any]) -> Path:
    p = gui_preferences_file()
    write_atomic_json(p, {k: v for k, v in (data or {}).items() if k != "servers"})
    return p


def clean_saved_servers(specs: list) -> list[dict[str, Any]]:
    return [
        dict(s) for s in (specs or [])
        if isinstance(s, dict) and s.get("name") and not s.get("local_instance")
        and not _EPHEMERAL_LOCAL_RE.match(str(s.get("name")))
    ]


def list_servers(*, fallback_default: bool = False) -> list[dict[str, Any]]:
    raw = read_json(servers_file())
    if isinstance(raw, dict):
        raw = raw.get("servers", [])
    cleaned = clean_saved_servers(raw if isinstance(raw, list) else [])
    return [dict(DEFAULT_LOCAL_SERVER)] if (not cleaned and fallback_default) else cleaned


def save_servers(specs: list[dict[str, Any]]) -> Path:
    p = servers_file()
    write_atomic_json(p, clean_saved_servers(specs))
    return p


def get_server(name: str) -> Optional[dict[str, Any]]:
    target = (name or "").strip()
    return next((s for s in list_servers() if s.get("name") == target), None) if target else None


def upsert_server(spec: dict[str, Any], old_name: Optional[str] = None) -> dict[str, Any]:
    if not isinstance(spec, dict) or not str(spec.get("name") or "").strip():
        raise ValueError("Server spec must be a dict with a non-empty 'name'.")
    spec = {**spec, "name": str(spec["name"]).strip()}
    specs = list_servers()
    idx = next((i for i, s in enumerate(specs) if s.get("name") in (old_name, spec["name"])), None)
    if idx is not None:
        specs[idx] = spec
    else:
        specs.append(spec)
    save_servers(specs)
    return spec


def delete_server(name: str) -> bool:
    target, specs = (name or "").strip(), list_servers()
    kept = [s for s in specs if s.get("name") != target]
    if len(kept) == len(specs):
        return False
    save_servers(kept)
    return True


def optional_dependency_groups(repo_root: Optional[Path] = None) -> list[dict[str, Any]]:
    toml_path = (Path(repo_root) if repo_root else local_repo_root()) / "pyproject.toml"
    if not toml_path.is_file():
        return [{"name": "full", "description": "Everything (default)", "packages": [], "members": []}]
    text = toml_path.read_text("utf-8")
    opt = (tomllib.loads(text).get("project") or {}).get("optional-dependencies") or {}
    descriptions: dict[str, str] = {}
    in_sec, comments, key_re = False, [], re.compile(r"^([A-Za-z0-9_.-]+)\s*=")
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("["):
            in_sec = (s == "[project.optional-dependencies]")
            comments.clear()
        elif not in_sec or not s:
            comments.clear()
        elif s.startswith("#"):
            comments.append(s.lstrip("#").strip())
        elif m := key_re.match(s):
            if comments:
                descriptions[m.group(1)] = " ".join(comments)
                comments.clear()
    groups = []
    for name, pkgs in opt.items():
        pkg_list = [str(p) for p in (pkgs or [])]
        members = [g.strip() for p in pkg_list for m in [re.search(r"matformer\[([^\]]+)\]", p)] if m
                   for g in m.group(1).split(",") if g.strip()]
        groups.append({"name": name, "description": descriptions.get(name, ", ".join(pkg_list[:4])),
                       "packages": pkg_list, "members": members})
    groups.sort(key=lambda g: (0 if g["name"] == "full" else 1))
    return groups


def full_group_members(repo_root: Optional[Path] = None) -> list[str]:
    return next((list(g["members"]) for g in optional_dependency_groups(repo_root) if g["name"] == "full"), [])


def normalize_install_extras(extras: Optional[list[str] | tuple[str, ...] | str],
                             repo_root: Optional[Path] = None) -> list[str]:
    if extras is None:
        return ["full"]
    raw = [p.strip() for p in (extras.split(",") if isinstance(extras, str) else (str(x) for x in extras)) if p.strip()]
    if not raw:
        return []
    known = {g["name"] for g in optional_dependency_groups(repo_root)}
    dedup = list(dict.fromkeys(g for g in raw if not known or g in known))
    members = full_group_members(repo_root)
    return ["full"] if ("full" in dedup or (members and set(dedup) == set(members))) else dedup


def format_install_extras(extras: Optional[list[str] | tuple[str, ...] | str],
                          repo_root: Optional[Path] = None) -> str:
    norm = normalize_install_extras(extras, repo_root=repo_root)
    return f"[{','.join(norm)}]" if norm else ""


def parse_address(address: str, default_port: int = env_variables.SERVER_DEFAULT_PORT) -> tuple[str, str, int]:
    raw = (address or "").strip().split("://")[-1].split("/", 1)[0]
    user, _, hostport = raw.rpartition("@")
    host, port = hostport, default_port
    if hostport.count(":") == 1:
        h, p = hostport.rsplit(":", 1)
        if p.isdigit():
            host, port = h, int(p)
    return user, host, port


def resolve_python_path(raw: str = "", *, repo_root: Optional[Path] = None) -> str:
    if text := (raw or "").strip():
        p = Path(text).expanduser()
        if p.is_dir():
            for rel in ("bin/python", "bin/python3", "Scripts/python.exe"):
                if (cand := p / rel).exists():
                    return str(cand)
        return str(p)
    if override := (os.environ.get("MATFORMER_PYTHON") or "").strip():
        return resolve_python_path(override, repo_root=repo_root)
    if getattr(sys, "prefix", None) != getattr(sys, "base_prefix", None):
        return sys.executable
    root = Path(repo_root) if repo_root else local_repo_root()
    for rel in (".venv/bin/python", ".venv/bin/python3", ".venv/Scripts/python.exe"):
        if (cand := root / rel).is_file():
            return str(cand)
    return sys.executable


def _in_project_venv(py_exe: str) -> bool:
    return (getattr(sys, "prefix", None) != getattr(sys, "base_prefix", None)
            or ".venv" in Path(py_exe).parts or "venv" in Path(py_exe).parts)


def build_server_spec(
    *, name: str, address: str, remote_port: int = env_variables.SERVER_DEFAULT_PORT,
    auth_mode: str = "ssh_default", ssh_port: int = 22, key_path: str = "", user: str = "",
    ssh_command: str = "", root: str = "~/matformer", python: str = "python3",
    assets: str = DEFAULT_ASSETS_PATH, role: str = "standard", api_key: str = "",
    setup_mode: str = "manual", install_path: str = "", install_method: str = "rsync",
    git_url: str = DEFAULT_REPO_URL, venv_mode: str = "create", pip_install: bool = True,
    extras: Optional[list[str] | str] = None, start: bool = True, existing_url: str = "",
) -> dict[str, Any]:
    name, raw_addr = (name or "").strip(), (address or "").strip()
    if not name:
        raise ValueError("Server name is required.")
    if not raw_addr:
        raise ValueError("Server address is required.")
    dp = env_variables.SERVER_DEFAULT_PORT
    rport = int(remote_port or dp)
    parsed_user, host, parsed_port = parse_address(raw_addr, rport)
    if not host:
        raise ValueError(f"Invalid server address '{address}'.")
    if ":" in raw_addr.rpartition("@")[2] and int(remote_port or dp) == dp:
        rport = parsed_port
    auth_mode = (auth_mode or "ssh_default").strip().lower()
    if auth_mode not in ("direct", "ssh_default", "ssh_key", "password", "advanced"):
        raise ValueError(f"Unknown auth_mode '{auth_mode}'.")
    role, assets_val = (role or "standard").strip().lower(), (assets or DEFAULT_ASSETS_PATH).strip()
    spec: dict[str, Any] = {"name": name, "role": role, "assets": assets_val}
    if role == "cluster":
        spec["cluster"] = True
    if (api_key or "").strip():
        spec["key"] = api_key.strip()
    if auth_mode == "direct":
        spec["url"] = f"{host}:{rport}"
        return spec
    key_clean, cmd_clean = (key_path or "").strip(), (ssh_command or "").strip()
    if auth_mode == "ssh_key" and not key_clean:
        raise ValueError("auth_mode='ssh_key' requires key_path.")
    if auth_mode == "advanced" and not cmd_clean:
        raise ValueError("auth_mode='advanced' requires ssh_command.")
    eff_user = parsed_user or (user.strip() if user else "")
    setup_mode, install_method = (setup_mode or "manual").strip().lower(), (install_method or "rsync").strip().lower()
    if setup_mode == "auto":
        ipath = (install_path or root or DEFAULT_INSTALL_PATH).strip() or DEFAULT_INSTALL_PATH
        eff_root, vmode = ipath.rstrip("/") or "~/matformer", (venv_mode or "create").strip().lower()
        eff_python = (python or "python3").strip() if vmode == "existing" else f"{eff_root}/.venv/bin/python"
    else:
        eff_root, eff_python, ipath, vmode = (root or ".").strip() or ".", (python or "python3").strip() or "python3", "", "existing"
    ssh_block: dict[str, Any] = {
        "host": f"{eff_user}@{host}" if eff_user else host, "port": int(ssh_port or 22), "remote_port": rport,
        "auth_mode": auth_mode, "key": key_clean if auth_mode == "ssh_key" else "",
        "python": eff_python, "root": eff_root, "assets": assets_val,
        "setup_mode": setup_mode, "auto_install": setup_mode == "auto", "start": bool(start),
    }
    if setup_mode == "auto":
        ssh_block.update(install_method=install_method, venv_mode=vmode, pip_install=bool(pip_install),
                         extras=normalize_install_extras(extras))
        if install_method == "git":
            ssh_block["git_url"] = (git_url or DEFAULT_REPO_URL).strip()
    if auth_mode == "password" and eff_user:
        ssh_block["user"] = eff_user
    if auth_mode == "advanced":
        ssh_block["ssh_command"] = cmd_clean
    if ipath:
        ssh_block["install_path"] = ipath
    spec["ssh"] = ssh_block
    if existing_url:
        spec["url"] = existing_url
    return spec


def venv_setup_script(
    venv_expr: str,
    target_expr: str = "",
    *,
    python_bin: str = "python3",
    install_matformer: bool = True,
    extras: Optional[list[str] | str] = None,
    extra_packages: Optional[list[str] | tuple[str, ...]] = None,
    no_deps: bool = False,
    repo_root: Optional[Path] = None,
) -> str:
    py_expr = remote_path_expr(python_bin, "python3") if str(python_bin or "").startswith("~") else shlex.quote(str(python_bin or "python3"))
    extra_suffix = format_install_extras(extras, repo_root=repo_root) if install_matformer else ""
    pkg_args = []
    if install_matformer and target_expr:
        pkg_args.append(f'-e "$TARGET{extra_suffix}"')
    for pkg in (extra_packages or ()):
        if str(pkg).strip():
            pkg_args.append(shlex.quote(str(pkg).strip()))
    no_deps_flag = " --no-deps" if no_deps else ""
    install_uv = f'uv pip install --python "$VENV/bin/python"{no_deps_flag} {" ".join(pkg_args)}' if pkg_args else ":"
    install_pip = f'"$VENV/bin/python" -m pip install --no-cache-dir{no_deps_flag} {" ".join(pkg_args)}' if pkg_args else ":"
    prefix = f"TARGET={target_expr}; " if target_expr else ""
    return (
        f"{prefix}VENV={venv_expr}; PY_BASE={py_expr}; "
        'if command -v uv >/dev/null 2>&1; then '
        '  [ -x "$VENV/bin/python" ] || uv venv --python "$PY_BASE" "$VENV"; '
        f'  {install_uv}; '
        'else '
        '  if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then '
        '    "$PY_BASE" -m venv "$VENV" >/dev/null 2>&1 || "$PY_BASE" -m venv --without-pip "$VENV"; '
        '    if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then '
        '      if command -v curl >/dev/null 2>&1; then curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python"; '
        '      elif command -v wget >/dev/null 2>&1; then wget -qO- https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python"; '
        '      else echo "ERROR: cannot bootstrap pip (install uv or python3-venv)" >&2; exit 1; fi; '
        '    fi; '
        '  fi; '
        f'  "$VENV/bin/python" -m pip install --upgrade pip && {install_pip}; '
        'fi'
    )


def env_install_step(
    target_expr: str, *, create_venv: bool = True, python_path: str = "",
    pip_install: bool = True, extras: Optional[list[str] | str] = None, repo_root: Optional[Path] = None,
) -> Optional[tuple[str, str]]:
    extra_suffix = format_install_extras(extras, repo_root=repo_root)
    pkg_arg = f'"$TARGET{extra_suffix}"'
    if create_venv:
        script = venv_setup_script(
            '"$TARGET/.venv"', target_expr,
            python_bin=python_path or "python3",
            install_matformer=bool(pip_install),
            extras=extras, repo_root=repo_root,
        )
        return (f"Preparing Python virtual environment & installing matformer{extra_suffix}", script)
    if pip_install:
        py_raw = (python_path or "python3").strip()
        py_expr = remote_path_expr(py_raw, "python3") if py_raw.startswith("~") else shlex.quote(py_raw)
        script = (
            f"TARGET={target_expr}; PY={py_expr}; "
            '[ -d "$PY" ] && [ -x "$PY/bin/python" ] && PY="$PY/bin/python"; '
            f'if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" -e {pkg_arg}; '
            f'else "$PY" -m pip install -e {pkg_arg}; fi'
        )
        return (f"Installing matformer{extra_suffix} into selected remote environment", script)
    return None


def _resolve_spec(spec_or_name: Optional[dict | str], host=None, port=None, api_key=None) -> dict[str, Any]:
    if spec_or_name is None and (host is not None or port is not None):
        spec = {"name": "local", "url": f"{host or env_variables.SERVER_DEFAULT_HOST}:{int(port or env_variables.SERVER_DEFAULT_PORT)}"}
        if api_key:
            spec["key"] = api_key
        return spec
    if isinstance(spec_or_name, dict):
        return spec_or_name
    if isinstance(spec_or_name, str) and (target := spec_or_name.strip()):
        if (spec := get_server(target)) is not None:
            return spec
        if target == "local":
            return default_local_server()
        raise KeyError(f"Unknown server '{spec_or_name}'. Available: {['local', *(s['name'] for s in list_servers())]}")
    return default_local_server()


def build_install_steps(
    spec_or_name: dict | str, *, method: Optional[str] = None, create_venv: Optional[bool] = None,
    python_path: Optional[str] = None, pip_install: Optional[bool] = None,
    extras: Optional[list[str] | str] = None, git_url: Optional[str] = None, repo_root: Optional[Path] = None,
) -> list[tuple[str, list[str]]]:
    spec = _resolve_spec(spec_or_name)
    ssh = spec.get("ssh") or {}
    host = (ssh.get("host") or "").strip()
    if not host:
        raise ValueError(f"Server '{spec.get('name', '?')}' has no SSH configuration.")
    eff_method = (method or ssh.get("install_method") or "rsync").strip().lower()
    if eff_method not in ("rsync", "git"):
        raise ValueError(f"Unsupported install method '{eff_method}' (expected 'rsync' or 'git').")
    if not (ssh.get("ssh_command") or "").strip() and not shutil.which("ssh"):
        raise RuntimeError("No 'ssh' executable found on PATH.")
    if eff_method == "rsync" and not shutil.which("rsync"):
        raise RuntimeError("No 'rsync' executable found on PATH.")
    install_path = (ssh.get("install_path") or ssh.get("root") or DEFAULT_INSTALL_PATH).strip()
    assets_path = (ssh.get("assets") or spec.get("assets") or DEFAULT_ASSETS_PATH).strip()
    target_expr, assets_expr = remote_path_expr(install_path, DEFAULT_INSTALL_PATH), remote_path_expr(assets_path, DEFAULT_ASSETS_PATH)
    ssh_argv = ssh_mod.ssh_cmd(ssh, batch=False)
    if eff_method == "git":
        q_url = shlex.quote((git_url or ssh.get("git_url") or DEFAULT_REPO_URL).strip())
        clone = f'TARGET={target_expr}; ASSETS={assets_expr}; mkdir -p "$ASSETS"; if [ -d "$TARGET/.git" ]; then git -C "$TARGET" pull --ff-only; else git clone {q_url} "$TARGET"; fi'
        steps: list[tuple[str, list[str]]] = [("Updating / cloning repository on remote server", ssh_argv + [clone])]
    else:
        local_root = str((repo_root or local_repo_root()).resolve()).rstrip("/") + "/"
        rsh = shlex.join(ssh_mod.ssh_base_args(ssh, batch=False))
        rsync_cmd = ["rsync", "-az", *(arg for pat in RSYNC_EXCLUDES for arg in ("--exclude", pat)),
                     "-e", rsh, local_root, f"{host}:{(install_path or DEFAULT_INSTALL_PATH).strip().rstrip('/')}/"]
        steps = [
            ("Creating remote directories", ssh_argv + [f'TARGET={target_expr}; ASSETS={assets_expr}; mkdir -p "$TARGET" "$ASSETS"']),
            ("Copying local matformer_root via rsync", rsync_cmd),
        ]
    vmode = ssh.get("venv_mode")
    eff_venv = bool(create_venv) if create_venv is not None else ((vmode == "create") if vmode else not bool(python_path))
    env_step = env_install_step(
        target_expr, create_venv=eff_venv,
        python_path=(python_path if python_path is not None else (ssh.get("python") or "python3")).strip(),
        pip_install=bool(ssh.get("pip_install", True)) if pip_install is None else bool(pip_install),
        extras=extras if extras is not None else ssh.get("extras"), repo_root=repo_root,
    )
    if env_step is not None:
        steps.append((env_step[0], ssh_argv + [env_step[1]]))
    return steps


def build_sync_steps(spec_or_name: dict | str, method: str = "rsync", *, repo_root: Optional[Path] = None):
    return build_install_steps(spec_or_name, method=method, create_venv=False, pip_install=False, repo_root=repo_root)


def run_steps(
    steps: list[tuple[str, list[str]]], *, on_step: Optional[Callable[[int, int, str, list[str]], None]] = None,
    on_line: Optional[Callable[[str], None]] = None, cancel: Optional[threading.Event] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    timeout = env_variables.INSTALL_TIMEOUT if timeout is None else float(timeout)
    results, tail_buf, ok, error, total = [], [], True, "", len(steps)
    for idx, (label, cmd) in enumerate(steps, start=1):
        if cancel is not None and cancel.is_set():
            ok, error = False, "Cancelled"
            break
        if callable(on_step):
            on_step(idx, total, label, cmd)
        t0, proc, stop_watch = time.monotonic(), None, threading.Event()
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            if cancel is not None:
                def _watch(p=proc, st=stop_watch):
                    while not st.is_set() and p.poll() is None:
                        if cancel.wait(0.15):
                            try:
                                p.terminate()
                            except OSError:
                                pass
                            return
                threading.Thread(target=_watch, daemon=True).start()
            deadline = t0 + timeout
            for raw in proc.stdout:
                if raw:
                    tail_buf.append(raw)
                    del tail_buf[:-200]
                    if callable(on_line):
                        on_line(raw)
                if cancel is not None and cancel.is_set():
                    proc.terminate()
                    raise InterruptedError("Cancelled")
                if time.monotonic() > deadline:
                    proc.terminate()
                    raise TimeoutError(f"{label} timed out after {timeout}s")
            rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            results.append({"step": label, "returncode": rc, "elapsed_s": round(time.monotonic() - t0, 2)})
            if cancel is not None and cancel.is_set():
                ok, error = False, "Cancelled"
                break
            if rc != 0:
                ok, error = False, f"{label} exited with code {rc}"
                break
        except Exception as exc:
            ok, error = False, str(exc)
            results.append({"step": label, "returncode": -1, "elapsed_s": round(time.monotonic() - t0, 2), "error": error})
            break
        finally:
            stop_watch.set()
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
    return {"ok": ok, "error": error, "steps": results, "output_tail": "".join(tail_buf)[-4000:].strip()}


def install_remote(spec_or_name: dict | str, *, method: Optional[str] = None, create_venv: Optional[bool] = None,
                   python_path: Optional[str] = None, pip_install: Optional[bool] = None,
                   extras: Optional[list[str] | str] = None, git_url: Optional[str] = None,
                   on_step=None, on_line=None, cancel=None, timeout: Optional[float] = None) -> dict[str, Any]:
    spec = _resolve_spec(spec_or_name)
    steps = build_install_steps(spec, method=method, create_venv=create_venv, python_path=python_path,
                                pip_install=pip_install, extras=extras, git_url=git_url)
    res = run_steps(steps, on_step=on_step, on_line=on_line, cancel=cancel, timeout=timeout)
    ssh = spec.get("ssh") or {}
    res.update(server=spec.get("name"), method=method or ssh.get("install_method") or "rsync",
               extras=normalize_install_extras(extras if extras is not None else ssh.get("extras")))
    return res


def sync_remote(spec_or_name: dict | str, *, method: str = "rsync", on_step=None, on_line=None,
                cancel=None, timeout: float = 300.0) -> dict[str, Any]:
    spec = _resolve_spec(spec_or_name)
    res = run_steps(build_sync_steps(spec, method=method), on_step=on_step, on_line=on_line, cancel=cancel, timeout=timeout)
    res.update(server=spec.get("name"), method=method)
    return res


def _server_log_path(name: str = "local") -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name or "local")
    base = matformer_assets.assets_root() or (Path.home() / ".matformer")
    return base / "logs" / f"spawned_server_{safe}.log"


def _rpc_stop(host: str, port: int, api_key: str = "", timeout: float = 4.0) -> bool:
    try:
        rpc_request("sys.stop", {}, url=f"{host}:{int(port)}", key=api_key or None,
                    timeout=timeout, connect_timeout=timeout)
        return True
    except Exception:
        return False


def _extract_port_from_cmd(cmd: str) -> int:
    m = re.search(r"(?:--port|-p)\s+(\d+)", cmd or "")
    return int(m.group(1)) if m else _default_port()


def find_local_server_processes(port: Optional[int] = None) -> list[dict[str, Any]]:
    me, found = os.getpid(), []
    if Path("/proc").is_dir():
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or (pid := int(entry.name)) == me:
                continue
            try:
                parts = [p for p in (entry / "cmdline").read_bytes().decode("utf-8", "replace").split("\x00") if p]
            except OSError:
                continue
            cmd = " ".join(parts)
            if "-m matformer.interface.server" not in cmd and not any(p.endswith("matformer-server") for p in parts):
                continue
            p_port = _extract_port_from_cmd(cmd)
            if port is None or p_port == int(port):
                found.append({"pid": pid, "port": p_port, "cmd": cmd})
        return found
    try:
        for line in (subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=5).stdout or "").splitlines():
            pid_s, _, cmd = line.strip().partition(" ")
            if not pid_s.isdigit() or int(pid_s) == me or ("-m matformer.interface.server" not in cmd and "matformer-server" not in cmd):
                continue
            p_port = _extract_port_from_cmd(cmd)
            if port is None or p_port == int(port):
                found.append({"pid": int(pid_s), "port": p_port, "cmd": cmd.strip()})
    except Exception:
        pass
    return found


def _run_remote_json(ssh_cfg: dict, inner: str, *, timeout: float = 15.0, cancel=None, name: str = "remote",
                     require: bool = True) -> dict[str, Any]:
    rc, out, err = ssh_mod.run_ssh_command(ssh_cfg, f"python3 -c {shlex.quote(inner)}", timeout=timeout, cancel=cancel, name=name)
    for line in reversed((out or "").splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
    if rc != 0 or require:
        raise RuntimeError((err or out).strip() or f"SSH command failed (exit {rc})")
    return {}


def _remote_probe(ssh_cfg: dict, api_key: str = "", *, timeout: float = 15.0, cancel=None, name: str = "remote") -> dict[str, Any]:
    rport = int(ssh_cfg.get("remote_port", env_variables.SERVER_DEFAULT_PORT) or env_variables.SERVER_DEFAULT_PORT)
    inner = (
        f"import json, os, re, socket, subprocess; rport = {rport}; key = {api_key!r}\n"
        "def _probe(p):\n"
        "    try:\n"
        "        with socket.create_connection(('127.0.0.1', p), timeout=2.0) as s:\n"
        "            s.settimeout(2.0); f = s.makefile('rwb')\n"
        "            if key: f.write((json.dumps({'auth': key}) + '\\n').encode())\n"
        "            f.write(b'{\"id\":1,\"method\":\"sys.version\",\"params\":{}}\\n'); f.flush()\n"
        "            if ln := f.readline():\n"
        "                msg = json.loads(ln)\n"
        "                if isinstance(msg.get('result'), dict): return True, msg['result']\n"
        "                if 'error' in msg: return True, {'ok': True, 'rpc_error': str(msg['error'])}\n"
        "            return True, None\n"
        "    except Exception: return False, None\n"
        + _PS_FIND
        + "port_open, version = _probe(rport); actual_port = rport\n"
        "if version is None:\n"
        "    seen = {rport}\n"
        "    for it in pids:\n"
        "        if (pp := it['port']) in seen: continue\n"
        "        seen.add(pp); ok_p, ver_p = _probe(pp)\n"
        "        if ver_p is not None: port_open, version, actual_port = ok_p, ver_p, pp; break\n"
        "print(json.dumps({'port_open': port_open, 'version': version, 'actual_port': actual_port, 'pids': pids}))\n"
    )
    return _run_remote_json(ssh_cfg, inner, timeout=timeout, cancel=cancel, name=name)


def _remote_kill(ssh_cfg: dict, pids: Optional[list[int]] = None, *, force: bool = False, timeout: float = 15.0) -> list[int]:
    if pids is not None and not pids:
        return []
    sig = "signal.SIGKILL" if force else "signal.SIGTERM"
    if pids is None:
        inner = ("import json, os, re, signal, subprocess\n" + _PS_FIND
                 + "targets = [p['pid'] for p in pids]\n")
    else:
        inner = f"import json, os, signal\ntargets = {[int(p) for p in pids]!r}\n"
    inner += f"killed = []\nfor p in targets:\n    try: os.kill(p, {sig}); killed.append(p)\n    except ProcessLookupError: pass\nprint(json.dumps({{'killed': killed}}))\n"
    return _run_remote_json(ssh_cfg, inner, timeout=timeout, require=False).get("killed", [])


def _remote_log_tail(ssh_cfg: dict, name: str, max_lines: int = 25) -> str:
    try:
        rc, out, _ = ssh_mod.run_ssh_command(ssh_cfg, f"tail -n {int(max_lines)} {shlex.quote(ssh_mod.remote_log_path(name))} 2>/dev/null || true", timeout=6.0, name=name)
        return out.strip() if rc == 0 else ""
    except Exception:
        return ""


def _status_payload(name, kind, host, actual_port, cfg_port, ver, pids, port_open, **extra) -> dict[str, Any]:
    if ver is not None:
        state = "running"
    elif pids:
        state, actual_port = "blocked", int(pids[0].get("port") or cfg_port)
    elif port_open:
        state = "port_busy"
    else:
        state = "stopped"
    return {
        "name": name, "kind": kind, "host": host, "port": actual_port, "configured_port": cfg_port,
        "state": state, "running": state == "running", "blocked": state == "blocked",
        "pid": ver.get("pid") if isinstance(ver, dict) else (pids[0]["pid"] if pids else None),
        "pids": pids, "version": ver, **extra,
    }


def server_status(spec_or_name: Optional[dict | str] = None, *, host: Optional[str] = None,
                  port: Optional[int] = None, api_key: Optional[str] = None,
                  timeout: float = 3.0, cancel: Optional[threading.Event] = None) -> dict[str, Any]:
    spec = _resolve_spec(spec_or_name, host, port, api_key)
    name, key, ssh_cfg = spec.get("name", "local"), (spec.get("key") or "") if api_key is None else api_key, spec.get("ssh")
    dp = env_variables.SERVER_DEFAULT_PORT
    if ssh_cfg:
        rport = int(ssh_cfg.get("remote_port", dp) or dp)
        tunnel = ssh_mod.active_tunnel(name)
        info = _remote_probe(ssh_cfg, api_key=key, timeout=max(10.0, timeout * 4), cancel=cancel, name=name)
        actual_port = int(info.get("actual_port") or rport)
        return _status_payload(name, "ssh", ssh_cfg.get("host"), actual_port, rport,
                               info.get("version"), info.get("pids") or [], info.get("port_open"),
                               ssh_host=ssh_cfg.get("host"), remote_port=actual_port,
                               tunnel=f"{tunnel[0]}:{tunnel[1]}" if tunnel else None)
    _, target_host, target_port = parse_address(spec.get("url") or f"{env_variables.SERVER_DEFAULT_HOST}:{dp}", dp)
    target_host, target_port = host or target_host, int(port) if port is not None else target_port
    is_local = target_host in _LOCAL_HOSTS
    tunnel_ports = ssh_mod.active_tunnel_ports() if is_local else set()
    pids = find_local_server_processes(port=None) if is_local else []
    local_pids, local_host = {int(p["pid"]) for p in pids}, socket.gethostname()

    def _valid(cp, cv):
        if cv is None:
            return False
        if not is_local:
            return True
        if cp in tunnel_ports:
            return False
        if isinstance(cv, dict):
            if cv.get("host") and cv["host"] != local_host:
                return False
            if cv.get("pid") is not None and local_pids and int(cv["pid"]) not in local_pids:
                return False
        return True

    ver, actual_port = None, target_port
    for cand_port in [target_port, *(int(p.get("port") or target_port) for p in (pids if is_local else ()))]:
        if cand_port in tunnel_ports:
            continue
        if _valid(cand_port, cand := probe_rpc(target_host, cand_port, api_key=key, timeout=timeout)):
            ver, actual_port = cand, cand_port
            break
        if not is_local:
            break
    port_open = ver is not None or target_port in tunnel_ports or ssh_mod.reachable(target_host, target_port, timeout=min(timeout, 1.0))
    return _status_payload(name, "local" if is_local else "direct", target_host, actual_port, target_port, ver, pids, port_open)


def spawn_local_process(*, host: str = env_variables.SERVER_DEFAULT_HOST, port: int = env_variables.SERVER_DEFAULT_PORT,
                        python: str = "", assets: str = "", name: str = "local",
                        repo_root: Optional[Path] = None, detach: bool = True) -> tuple[subprocess.Popen, str, Path]:
    root = Path(repo_root) if repo_root else local_repo_root()
    py_exe, log_path = resolve_python_path(python, repo_root=root), _server_log_path(name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MATFORMER_SERVER="1")
    if assets:
        assets_dir = Path(assets).expanduser()
        try:
            assets_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        env["MATFORMER_ASSETS"] = str(assets_dir)
    cmd = [py_exe, "-m", "matformer.interface.server", "--host", host, "--port", str(int(port))]
    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                                stdout=log_fh, stderr=log_fh, start_new_session=detach)
    return proc, py_exe, log_path


def _signal_pids(pids: list[int], sig: int) -> list[int]:
    hit = []
    for pid in pids:
        try:
            os.kill(pid, sig)
            hit.append(pid)
        except ProcessLookupError:
            pass
    return hit


def kill_server(spec_or_name: Optional[dict | str] = None, *, host: Optional[str] = None,
                port: Optional[int] = None, api_key: Optional[str] = None,
                force: bool = False, timeout: float = 8.0) -> dict[str, Any]:
    spec = _resolve_spec(spec_or_name, host, port, api_key)
    name, ssh_cfg = spec.get("name", "local"), spec.get("ssh")
    dp = env_variables.SERVER_DEFAULT_PORT
    if force:
        if ssh_cfg:
            killed = _remote_kill(ssh_cfg, None, force=True, timeout=max(10.0, timeout))
            ssh_mod.close_tunnel(name)
            return {"name": name, "stopped": True, "already_stopped": not killed, "method": "sigkill" if killed else "none", "killed_pids": killed}
        _, thost, _ = parse_address(spec.get("url") or f"{env_variables.SERVER_DEFAULT_HOST}:{dp}", dp)
        if (host or thost) not in _LOCAL_HOSTS:
            return {"name": name, "stopped": False, "method": "none", "killed_pids": [],
                    "warning": "Cannot send SIGKILL to a direct non-local server without SSH config."}
        killed = _signal_pids([int(p["pid"]) for p in find_local_server_processes(port=None)], signal.SIGKILL)
        if killed:
            time.sleep(0.15)
        return {"name": name, "stopped": True, "already_stopped": not killed, "method": "sigkill" if killed else "none", "killed_pids": killed}

    st = server_status(spec, host=host, port=port, api_key=api_key, timeout=2.0)
    key = (spec.get("key") or "") if api_key is None else api_key
    if st["state"] == "stopped":
        if ssh_cfg:
            ssh_mod.close_tunnel(name)
        return {"name": name, "stopped": True, "already_stopped": True, "method": "none", "killed_pids": []}

    killed, method = [], "none"
    if ssh_cfg:
        if st["running"] and (tunnel := ssh_mod.active_tunnel(name)) and _rpc_stop(tunnel[0], tunnel[1], api_key=key):
            method = "rpc"
            wait_until(lambda: not ssh_mod.reachable(tunnel[0], tunnel[1], timeout=0.3), timeout, interval=0.2)
        if method != "rpc":
            pids = list(dict.fromkeys([*(int(p["pid"]) for p in (st.get("pids") or []) if p.get("pid")),
                                       *([int(st["pid"])] if st.get("pid") else [])]))
            if pids:
                killed, method = _remote_kill(ssh_cfg, pids, force=False), "signal"
        ssh_mod.close_tunnel(name)
        return {"name": name, "stopped": True, "method": method, "killed_pids": killed}

    thost, tport = st["host"], int(st["port"])
    if st["running"] and _rpc_stop(thost, tport, api_key=key):
        method = "rpc"
        if wait_until(lambda: not ssh_mod.reachable(thost, tport, timeout=0.25), timeout, interval=0.15):
            return {"name": name, "stopped": True, "method": "rpc", "killed_pids": []}
    if thost not in _LOCAL_HOSTS:
        up = ssh_mod.reachable(thost, tport, timeout=0.5)
        return {"name": name, "stopped": not up, "method": method, "killed_pids": [],
                "warning": "Cannot force-kill a direct non-local server without SSH config." if up else ""}
    pids = list(dict.fromkeys([*(int(p["pid"]) for p in find_local_server_processes(port=None)),
                               *([int(st["pid"])] if st.get("pid") and int(st["pid"]) != os.getpid() else [])]))
    if killed := _signal_pids(pids, signal.SIGTERM):
        method = "signal"
        wait_until(lambda: not _signal_pids(killed, 0), min(3.0, timeout), interval=0.1)
    return {"name": name, "stopped": not ssh_mod.reachable(thost, tport, timeout=0.25), "method": method, "killed_pids": killed}


def spawn_server(
    spec_or_name: Optional[dict | str] = None, *, host: Optional[str] = None, port: Optional[int] = None,
    api_key: Optional[str] = None, python: str = "", assets: str = "", force_respawn: bool = False,
    timeout: Optional[float] = None, exclude_ports: Optional[set[int] | tuple[int, ...]] = None,
    cancel: Optional[threading.Event] = None, on_status: Optional[Callable[[str], None]] = None,
    _initial_status: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    timeout = env_variables.SERVER_START_TIMEOUT if timeout is None else float(timeout)
    if cancel is not None and cancel.is_set():
        raise InterruptedError("connection aborted by user")
    st = _initial_status if _initial_status is not None else server_status(spec_or_name, host=host, port=port, api_key=api_key, timeout=2.0, cancel=cancel)
    excluded = {int(p) for p in (exclude_ports or ())}
    if st["state"] == "running" and not force_respawn and int(st.get("port") or 0) not in excluded:
        return {**st, "started": False, "already_running": True}
    if st["state"] == "blocked" and not force_respawn and int(st.get("port") or 0) not in excluded:
        return {**st, "started": False, "already_running": False,
                "hint": "Blocked matformer.interface.server process detected; call with force_respawn=True (or kill force=True) to terminate and respawn."}
    emit = (lambda m: callable(on_status) and on_status(m))
    if force_respawn and st["state"] in ("running", "blocked"):
        emit(f"Stopping existing server '{st['name']}'…")
        kill_server(spec_or_name, host=host, port=port, api_key=api_key, force=True)
        time.sleep(0.3)
    spec = _resolve_spec(spec_or_name, st.get("host"), st.get("configured_port", st.get("port")), api_key)
    key, ssh_cfg = (spec.get("key") or "") if api_key is None else api_key, spec.get("ssh")
    if ssh_cfg:
        emit(f"Starting remote server on {ssh_cfg.get('host')}…")
        bound_port = ssh_mod.start_remote(ssh_cfg, st["name"], cancel=cancel)
        emit(f"Waiting for remote server on port {bound_port}…")
        probe_cfg = {**ssh_cfg, "remote_port": bound_port}
        def _check_remote():
            try:
                p = _remote_probe(probe_cfg, api_key=key, timeout=8.0, cancel=cancel, name=st["name"])
                return p if p.get("version") is not None else None
            except InterruptedError:
                raise
            except Exception:
                return None
        if probe := wait_until(_check_remote, timeout, interval=0.45, cancel=cancel):
            aport = int(probe.get("actual_port") or bound_port)
            ver = probe["version"]
            return {"name": st["name"], "kind": "ssh", "ssh_host": ssh_cfg.get("host"), "host": ssh_cfg.get("host"),
                    "port": aport, "remote_port": aport, "running": True, "started": True, "already_running": False,
                    "state": "running", "pid": ver.get("pid") if isinstance(ver, dict) else None, "version": ver}
        tail = _remote_log_tail(ssh_cfg, st["name"])
        raise TimeoutError(f"Remote server '{st['name']}' ({ssh_cfg.get('host')}:{bound_port}) did not answer RPC within {timeout}s."
                           + (f"\nRemote log ({ssh_mod.remote_log_path(st['name'])}):\n{tail}" if tail else ""))

    thost, pport = st["host"], int(st.get("configured_port", st["port"]))
    if thost not in _LOCAL_HOSTS:
        raise RuntimeError(f"Cannot spawn non-local direct server '{st['name']}' ({thost}:{pport}) without SSH.")
    tport = pick_bind_port(thost, pport, exclude=exclude_ports or ())
    emit(f"Starting local server on {thost}:{tport}…")
    proc, py_exe, log_path = spawn_local_process(host=thost, port=tport, python=python, assets=assets or spec.get("assets") or "", name=st["name"])
    def _check_local():
        if (ver := probe_rpc(thost, tport, api_key=key, timeout=0.4)) is not None:
            return ver
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:].strip()
            hint = "" if _in_project_venv(py_exe) else "\nHint: running outside a virtualenv and no project .venv was found. Set MATFORMER_PYTHON or pass python=/path/to/venv/bin/python."
            raise RuntimeError(f"matformer.interface.server exited early (code {proc.returncode}, python={py_exe}):\n{tail}{hint}")
        return None
    if (ver := wait_until(_check_local, timeout, interval=0.15, cancel=cancel)) is not None:
        return {"name": st["name"], "kind": "local", "host": thost, "port": tport, "running": True, "started": True,
                "already_running": False, "state": "running", "pid": ver.get("pid") or proc.pid,
                "python": py_exe, "log": str(log_path), "version": ver}
    raise TimeoutError(f"matformer.interface.server did not listen on {thost}:{tport} within {timeout}s (python={py_exe}; log={log_path})")


def respawn_server(spec_or_name=None, *, host=None, port=None, api_key=None, force: bool = True,
                   python: str = "", assets: str = "", timeout: Optional[float] = None,
                   cancel=None, on_status=None) -> dict[str, Any]:
    killed = kill_server(spec_or_name, host=host, port=port, api_key=api_key, force=force)
    time.sleep(0.25)
    spawned = spawn_server(spec_or_name, host=host, port=port, api_key=api_key, python=python,
                           assets=assets, force_respawn=False, timeout=timeout, cancel=cancel, on_status=on_status)
    spawned["previous_kill"] = killed
    return spawned


def connect_server(spec_or_name: dict | str, *, auto_start: Optional[bool] = None, force_start: bool = False,
                   timeout: float = 35.0, cancel: Optional[threading.Event] = None,
                   on_status: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("connection aborted by user")
    spec = _resolve_spec(spec_or_name)
    name, api_key, ssh_cfg = spec.get("name", "local"), spec.get("key") or "", spec.get("ssh")
    emit = (lambda m: callable(on_status) and on_status(m))
    dp = env_variables.SERVER_DEFAULT_PORT
    if ssh_cfg:
        if (existing := ssh_mod.active_tunnel(name)) is not None:
            emit(f"Checking active tunnel to {name}…")
            if probe_rpc(existing[0], existing[1], api_key=api_key, timeout=1.5) is not None:
                return {"name": name, "host": existing[0], "port": int(existing[1]), "api_key": api_key,
                        "kind": "ssh", "ssh_host": ssh_cfg.get("host"), "spec": spec}
            ssh_mod.close_tunnel(name)
        _, raw_host = ssh_mod.user_host(ssh_cfg["host"])
        rport = int(ssh_cfg.get("remote_port", dp) or dp)
        if not ssh_cfg.get("force_tunnel", False):
            emit(f"Checking direct port {raw_host}:{rport}…")
            if probe_rpc(raw_host, rport, api_key=api_key, timeout=0.8) is not None:
                return {"name": name, "host": raw_host, "port": rport, "remote_port": rport,
                        "api_key": api_key, "kind": "ssh", "ssh_host": ssh_cfg.get("host"), "spec": spec}
        emit(f"Probing remote server on {ssh_cfg.get('host')}…")
        st = server_status(spec, api_key=api_key, timeout=3.0, cancel=cancel)
        if st["state"] == "running":
            target_rport = int(st["port"])
        elif st["state"] == "blocked":
            raise RuntimeError(f"Blocked matformer.interface.server on {ssh_cfg.get('host')}:{st['port']} (PID {st.get('pid')}). Terminate or restart the server to recover.")
        else:
            should_start = True if force_start else (bool(ssh_cfg.get("start", True)) if auto_start is None else bool(auto_start))
            if not should_start:
                raise RuntimeError(f"Remote server '{name}' is not running on {ssh_cfg.get('host')} (enable auto-start or use Start Server).")
            target_rport = int(spawn_server(spec, api_key=api_key, force_respawn=False, timeout=timeout,
                                            cancel=cancel, on_status=on_status, _initial_status=st)["port"])
        emit(f"Opening SSH tunnel to {ssh_cfg.get('host')}:{target_rport}…")
        lhost, lport = ssh_mod.open_tunnel(ssh_cfg, target_rport, name, cancel=cancel)
        emit(f"Verifying RPC over tunnel ({lhost}:{lport})…")
        if wait_until(lambda: probe_rpc(lhost, lport, api_key=api_key, timeout=1.5) is not None, 8.0, interval=0.25, cancel=cancel):
            return {"name": name, "host": lhost, "port": int(lport), "remote_port": target_rport,
                    "api_key": api_key, "kind": "ssh", "ssh_host": ssh_cfg.get("host"), "spec": spec}
        ssh_mod.close_tunnel(name)
        raise RuntimeError(f"SSH tunnel to {ssh_cfg.get('host')}:{target_rport} opened, but Matformer RPC did not respond.")

    _, host, port = parse_address(spec.get("url") or f"{env_variables.SERVER_DEFAULT_HOST}:{dp}", dp)
    if host in _LOCAL_HOSTS:
        st = server_status(spec, host=host, port=port, api_key=api_key, timeout=1.0, cancel=cancel)
        if st["running"]:
            port = int(st["port"])
        elif force_start or (True if auto_start is None else bool(auto_start)):
            res = spawn_server(spec, host=host, port=port, api_key=api_key, force_respawn=False,
                               timeout=timeout, cancel=cancel, on_status=on_status, _initial_status=st)
            if res.get("blocked"):
                raise RuntimeError(res.get("hint") or f"Blocked local server detected (pids={res.get('pids')}).")
            port = int(res["port"])
    return {"name": name, "host": host, "port": int(port), "api_key": api_key,
            "kind": "local" if host in _LOCAL_HOSTS else "direct", "spec": spec}


def disconnect_server(name: str) -> dict[str, Any]:
    ssh_mod.close_tunnel(name)
    return {"name": name, "disconnected": True}


def help_spec() -> dict[str, Any]:
    return {
        "storage": {"servers_file": str(servers_file()), "gui_preferences_file": str(gui_preferences_file())},
        "install_groups": [g["name"] for g in optional_dependency_groups()],
        "actions": {
            "help": "Return this reference.",
            "list": "List configured servers and active MCP target.",
            "get": "Inspect one configured server spec. Args: name.",
            "save": "Add/update server in servers.json. Args: name, params={address, auth_mode, remote_port, ssh_port, key_path, user, ssh_command, root, python, assets, role, api_key, setup_mode, install_method, git_url, venv_mode, pip_install, extras, start, old_name}.",
            "delete": "Remove a server from servers.json. Args: name.",
            "status": "Probe a server (running | blocked | port_busy | stopped, PIDs).",
            "connect": "Connect/switch to a server (opens SSH tunnel if needed). Args: name, params={auto_start}.",
            "spawn": "Spawn matformer.interface.server on localhost or SSH. Args: name, params={force_respawn, python, assets, timeout}.",
            "kill": "Stop a running or blocked server. Args: name, params={force, timeout}.",
            "respawn": "Kill existing instance and spawn fresh server. Args: name, params={force, python, assets, timeout}.",
            "install": "Install Matformer on an SSH server. Args: name, params={method, create_venv, python_path, pip_install, extras, git_url, timeout}.",
            "sync": "Sync local code to an SSH server without recreating its venv. Args: name, params={method, timeout}.",
        },
    }
