# matformer/interface/server/__init__.py
import asyncio
import os
import socket
import sys
import threading
import traceback
from pathlib import Path

from matformer.utils import env_variables, matformer_assets, preferences

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULTS = {
    "host": env_variables.SERVER_DEFAULT_HOST,
    "port": env_variables.SERVER_DEFAULT_PORT,
    "name": "local",
    "api_key": "",
    "roots": [str(REPO)],
    "run_roots": [str(REPO / "checkpoints")],
    "fav_file": str(Path.home() / ".matformer" / "favourites.json"),
    "jobs": {"max_cpu_jobs": env_variables.JOBS_MAX_CPU, "gpus": "auto", "backend": "local"},
}
CONFIG, _started, _start_called, _STANDALONE = None, threading.Lock(), False, False
SERVING, HOSTING = threading.Event(), [False]
_ANNOUNCE_MSG = {
    "standalone": "running standalone",
    "hosting": "server started on {address}",
    "connected": "using server at {address}",
}


def config() -> dict:
    global CONFIG
    if CONFIG is None:
        cfg = {**DEFAULTS, **preferences.layered("server")}
        for key in ("roots", "run_roots"):
            cfg[key] = [
                str((REPO / p if not Path(p).is_absolute() else Path(p)).expanduser().resolve())
                for p in (matformer_assets.expand(raw) for raw in cfg[key])
            ]
        if (port := env_variables.server_port()) is not None:
            cfg["port"] = port
        if (key := env_variables.api_key()) is not None:
            cfg["api_key"] = key
        _add_assets(cfg)
        CONFIG = cfg
    return CONFIG


def _add_assets(cfg):
    root = matformer_assets.assets_root()
    if root is None or not root.is_dir():
        return
    root = root.resolve()
    cfg["roots"] = [str(root), *(r for r in cfg["roots"] if r != str(root))]
    for area in ("logs", "checkpoints", "experiments"):
        folder = (root / area).resolve()
        if folder.is_dir() and str(folder) not in cfg["run_roots"]:
            cfg["run_roots"].append(str(folder))


def is_distributed_worker() -> bool:
    return any(os.environ.get(k) not in (None, "") for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK"))


def enabled() -> bool:
    return env_variables.server_enabled() and not is_distributed_worker()


def _address() -> str:
    cfg = config()
    return f"{cfg['host']}:{cfg['port']}"


def _listening(timeout: float = 0.25) -> bool:
    cfg = config()
    try:
        socket.create_connection((cfg["host"], cfg["port"]), timeout=timeout).close()
        return True
    except OSError:
        return False


def hosting(wait: float = 0.0) -> bool:
    if wait and not SERVING.is_set():
        SERVING.wait(wait)
    return HOSTING[0]


def situation(wait: float = None) -> tuple:
    wait = env_variables.SERVER_START_TIMEOUT if wait is None else wait
    if not enabled():
        return ("standalone", None)
    if HOSTING[0]:
        return ("hosting", _address())
    if _listening():
        return ("connected", _address())
    start_server()
    if hosting(wait):
        return ("hosting", _address())
    return ("connected", _address()) if _listening() else ("standalone", None)


def announce(what: str, address: str = "") -> str | None:
    kind, address = ("connected", address) if address else situation()
    print(f"matformer: {what} {_ANNOUNCE_MSG[kind].format(address=address)}", flush=True)
    return None if kind == "standalone" else address


def connect(cfg, events=None, *, cancel=None, on_status=None, auto_start=None, force_start=False):
    from matformer.interface.server.fleet import connect_server
    conn = connect_server(cfg, auto_start=auto_start, force_start=force_start, cancel=cancel, on_status=on_status)
    return conn["host"], int(conn["port"])


def abort(name: str):
    from matformer.interface.server import ssh
    ssh.abort(name)


def start_server():
    global _start_called
    if _STANDALONE:
        return
    if not enabled() or _listening():
        SERVING.set()
        return
    with _started:
        if _start_called or _STANDALONE:
            return
        _start_called = True
        threading.Thread(target=_serve, name="matformer-server", daemon=True).start()


def _serve():
    try:
        asyncio.run(_amain(config()))
    except OSError:
        pass
    except Exception as problem:
        print(f"matformer-server: not started ({type(problem).__name__}: {problem})", file=sys.stderr)
        traceback.print_exc()
    finally:
        SERVING.set()


def _exec_restart():
    sys.stdout.flush()
    sys.stderr.flush()
    argv = list(sys.argv)
    if argv and (argv[0].endswith("__main__.py") or "matformer/server" in argv[0].replace("\\", "/")):
        cmd = [sys.executable, "-m", "matformer.interface.server", *argv[1:]]
    else:
        cmd = [sys.executable, *argv]
    os.execv(sys.executable, cmd)


async def _amain(cfg):
    global _STANDALONE
    _STANDALONE = True
    from matformer.interface.server.core import Server
    server = Server(cfg)
    await server.serving()
    HOSTING[0] = True
    SERVING.set()
    print(f"matformer-server [{cfg['name']}]: tcp://{cfg['host']}:{cfg['port']}", flush=True)
    try:
        await server._stop_event.wait()
    finally:
        HOSTING[0] = False
        from matformer.interface.server import jobs
        jobs.shutdown_all()
        await server.shutdown()
    if server.restart_requested:
        _exec_restart()
    if server._active_sync > 0 and threading.current_thread() is threading.main_thread() and "pytest" not in sys.modules:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
