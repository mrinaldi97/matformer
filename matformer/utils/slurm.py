from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from matformer.dataclasses.slurm_dataclasses import SlurmConfig
from matformer.training.control import (
    CONTROL_FILE,
    SAVED_FILE,
    STATUS_FILE,
    datetime_now,
    read_json,
    send_command as send_control_command,
    write_atomic_json,
)
from matformer.utils import env_variables, matformer_assets, preferences

REPO = matformer_assets.repo_root()
USER = os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"

_DYNAMIC_DEFAULTS = {
    "cluster": {"default_partition": "", "account": "", "qos": ""},
    "submit": {
        "time": "01:00:00", "cpus_per_task": env_variables.SLURM_DEFAULT_CPUS,
        "signal_warn": env_variables.SLURM_SIGNAL_WARN, "requeue": True,
        "crash_restarts": env_variables.SLURM_CRASH_RESTARTS, "crash_requeue": False,
        "retry_delay": env_variables.SLURM_RETRY_DELAY, "max_requeues": env_variables.SLURM_MAX_REQUEUES,
        "chain_depth": 1, "job_dir": "$ASSETS/logs/slurm", "repo": str(REPO),
    },
    "venv": {"root": "$ASSETS/venvs", "extra": [], "by_arch": {}, "by_partition": {}},
    "gateway": {"port": env_variables.SLURM_GATEWAY_PORT},
    "autotune": {"enabled": False, "auto_spend": False, "max_wait_sec": env_variables.SLURM_AUTOTUNE_WAIT_SEC},
    "env": {},
}

PROTECTED_PACKAGES = (
    "torch", "triton", "flash-attn", "flash_attn", "nvidia-",
    "transformer-engine", "transformer_engine", "xformers",
)
ACTIVE_SLURM_STATES = frozenset({
    "PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "RESIZING",
    "REQUEUE_PENDING", "REQUEUED", "SUSPENDED", "STAGE_OUT",
})
DOWN_NODE_FLAGS = frozenset({
    "DOWN", "DRAIN", "DRAINED", "DRAINING", "FAIL", "FAILING",
    "NOT_RESPONDING", "UNKNOWN", "POWER_DOWN", "POWERING_DOWN", "MAINT", "INVALID_REG",
})
RESERVED_NODE_FLAGS = frozenset({"RESERVED", "PLANNED"})
ELF_MACHINE = {62: "x86_64", 183: "aarch64", 40: "arm", 3: "i386", 21: "ppc64le"}
_SCONTROL_KV_RE = re.compile(r"([A-Za-z0-9_]+)=(.*?)(?=\s+[A-Za-z0-9_]+=|$)")
_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")

DEFAULT_PROBE = r"""
echo "== host"; hostname; uname -m; head -2 /etc/os-release 2>/dev/null || true
echo "== cpus"; nproc; free -g 2>/dev/null | head -2 || true
echo "== slurm"; env | grep '^SLURM' | sort
echo "== venv"; echo "$VIRTUAL_ENV"; "$VENV/bin/python" -VV 2>&1
"$VENV/bin/python" -c "import sys, site; print(' prefix', sys.prefix); print(' site', site.getsitepackages())" 2>&1
echo "== nvidia"; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>&1 || true
echo "== net"; ip -o addr 2>/dev/null | awk '$2!="lo" {print "  "$2" "$4}' || true
echo "== python"
"$VENV/bin/python" - <<'PY'
import importlib, platform, sys
print("machine", platform.machine(), "python", sys.version.split()[0], "prefix", sys.prefix)
for name in ("torch", "lightning", "transformers", "numpy"):
    try:
        importlib.import_module(name)
        print("  ok  ", name)
    except Exception as problem:
        print("  FAIL", name, type(problem).__name__, str(problem)[:160])
try:
    import torch
    print("  torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("  gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "count", torch.cuda.device_count())
except Exception as problem:
    print("  FAIL torch detail", type(problem).__name__, str(problem)[:160])
try:
    import torch
    from flash_attn import flash_attn_func
    q, k, v = (torch.randn(1, 64, 4, 64, dtype=torch.float16, device="cuda") for _ in range(3))
    out = flash_attn_func(q, k, v)
    torch.cuda.synchronize()
    print("  ok   flash_attn forward", tuple(out.shape), float(out.float().abs().mean()))
except Exception as problem:
    print("  FAIL flash_attn", type(problem).__name__, str(problem)[:200])
try:
    sys.path.insert(0, "$REPO")
    import matformer.utils.slurm  # noqa: F401
    print("  ok   matformer imports")
except Exception as problem:
    print("  FAIL matformer", type(problem).__name__, str(problem)[:200])
PY
"""

_CONFIG = None
_CACHE: dict = {}
_JSON_OK: dict[str, bool] = {}
_LOCK = threading.RLock()
ERRORS: list[str] = []


def _slug(text) -> str:
    return _SLUG_RE.sub("-", str(text or "job")).strip("-") or "job"


def config(refresh: bool = False) -> dict:
    global _CONFIG
    if _CONFIG is not None and not refresh:
        return _CONFIG
    cfg = preferences.merge(_DYNAMIC_DEFAULTS, preferences.layered("slurm"))
    if matformer_assets.assets_root(create=False) is not None:
        cfg = matformer_assets.expand_tree(cfg)
    else:
        fallback = str(REPO / ".matformer_server")
        cfg["submit"]["job_dir"] = cfg["submit"]["job_dir"].replace("$ASSETS", fallback)
        cfg["venv"]["root"] = cfg["venv"]["root"].replace("$ASSETS", fallback)
    if os.environ.get("SLURM_PARTITION"):
        cfg["cluster"]["default_partition"] = os.environ["SLURM_PARTITION"]
    _CONFIG = cfg
    return cfg


def clear_cache(prefix: str = "") -> None:
    with _LOCK:
        if not prefix:
            _CACHE.clear()
        else:
            for k in [k for k in _CACHE if k.startswith(prefix)]:
                _CACHE.pop(k, None)


def job_root() -> Path:
    configured = config()["submit"]["job_dir"]
    if configured:
        path = Path(configured)
    elif (assets := matformer_assets.assets_root()) is not None:
        path = assets / "server" / "slurm"
    else:
        path = REPO / ".matformer_server" / "slurm"
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_dir() -> Path:
    path = job_root() / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_dir(matformer_id: str) -> Path:
    path = jobs_dir() / matformer_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def available() -> bool:
    return shutil.which("scontrol") is not None


def _note(text: str) -> None:
    limit = max(1, int(env_variables.SLURM_ERRORS_MAX))
    ERRORS[:] = (ERRORS + [f"{datetime.now():%H:%M:%S} {text}"])[-limit:]


def _run(argv: list, timeout: int | None = None) -> tuple[int, str, str]:
    if not available():
        return 127, "", "slurm is not installed on this host"
    wait = env_variables.SLURM_SUBMIT_TIMEOUT if timeout is None else timeout
    try:
        proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=wait)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.SubprocessError) as problem:
        return 1, "", f"{type(problem).__name__}: {problem}"


def _slurm(argv: list, timeout: int | None = None) -> str:
    wait = env_variables.SLURM_CMD_TIMEOUT if timeout is None else timeout
    rc, out, err = _run(argv, timeout=wait)
    if rc != 0:
        _note(f"{argv[0]}: {(err or out)[:200]}")
        return ""
    return out


def _slurm_json(argv: list, timeout: int | None = None) -> dict | None:
    cmd = str(argv[0])
    if not available() or _JSON_OK.get(cmd) is False:
        return None
    wait = env_variables.SLURM_CMD_TIMEOUT if timeout is None else timeout
    rc, out, _ = _run(list(argv) + ["--json"], timeout=wait)
    if rc != 0 or not out.startswith("{"):
        _JSON_OK[cmd] = False
        return None
    try:
        data = json.loads(out)
    except ValueError:
        _JSON_OK[cmd] = False
        return None
    if not isinstance(data, dict):
        _JSON_OK[cmd] = False
        return None
    _JSON_OK[cmd] = True
    return data


def _cached(name: str, seconds: int, producer):
    with _LOCK:
        stamp, value = _CACHE.get(name, (0.0, None))
        if value is not None and time.time() - stamp < seconds:
            return value
    value = producer()
    with _LOCK:
        _CACHE[name] = (time.time(), value)
    return value


def slurm_version() -> str:
    return _cached("version", env_variables.SLURM_VENVS_TTL, lambda: _slurm(["scontrol", "-V"]))


def cluster() -> dict:
    out = {
        "available": available(), "reachable": False, "name": "",
        "version": slurm_version() if available() else "", "errors": list(ERRORS),
    }
    if not out["available"]:
        return out
    text = _slurm(["scontrol", "show", "config"])
    for line in (text or "").splitlines():
        if match := re.match(r"\s*ClusterName\s*=\s*(\S+)", line):
            out["name"], out["reachable"] = match.group(1), True
            break
    return out


# ── Version-robust parsing helpers ──────────────────────────────────────────────────────────────

def _num(value, default: int = 0) -> int:
    if isinstance(value, dict):
        if value.get("infinite") or not value.get("set", True):
            return default
        value = value.get("number", default)
    if value in (None, "", "N/A", "NONE", "UNLIMITED", "INFINITE", "(null)"):
        return default
    try:
        return int(float(re.sub(r"[^0-9.+-].*$", "", str(value).strip()) or default))
    except (TypeError, ValueError):
        return default


def _is_infinite(value) -> bool:
    if isinstance(value, dict):
        return bool(value.get("infinite"))
    return str(value or "").strip().lower() in ("unlimited", "infinite", "none", "n/a", "unknown")


def _float(value, default: float = 0.0) -> float:
    if isinstance(value, dict):
        if value.get("infinite") or not value.get("set", True):
            return default
        value = value.get("number", default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_pipe(text: str, names: list[str]) -> list[dict]:
    rows = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        values = [v.strip() for v in line.split("|")]
        rows.append({name: (values[i] if i < len(values) else "") for i, name in enumerate(names)})
    return rows


def _sinfo(spec: list, argv: list | None = None) -> list[dict]:
    names = [name for name, _ in spec]
    text = _slurm(["sinfo", "-h", "-o", "|".join(f"%{code}" for _, code in spec)] + list(argv or []))
    return _parse_pipe(text, names)


def _scontrol_text(query: list) -> list[dict]:
    text = _slurm(["scontrol", "show"] + list(query) + ["-o"])
    return [{k: v.strip() for k, v in _SCONTROL_KV_RE.findall(line)} for line in text.splitlines() if line.strip()]


def _squeue_text(names: list[str], argv: list | None = None) -> list[dict]:
    columns, refused = list(names), set()
    while columns:
        rc, out, err = _run(
            ["squeue", "-h", "-O", ",".join(f"{c}:|" for c in columns)] + list(argv or []),
            timeout=env_variables.SLURM_CMD_TIMEOUT,
        )
        refused |= set(re.findall(r"Invalid job format specification:\s*(\S+)", err or ""))
        refused = {r.rstrip(":|,") for r in refused}
        kept = [c for c in columns if c not in refused]
        if rc != 0:
            if len(kept) < len(columns) and kept:
                columns = kept
                continue
            _note(f"squeue: {(err or out)[:200]}")
            return []
        if len(kept) < len(columns):
            columns = kept
            continue
        return _parse_pipe(out, columns)
    return []


def _parse_tres(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in str(text or "").split(","):
        key, sep, val = item.strip().partition("=")
        if not sep:
            continue
        k = key.strip().lower()
        if k in ("cpu", "mem", "node", "billing") or k.startswith("gres"):
            out[k] = _num(val)
    return out


def _parse_gres(text: str) -> tuple[str, int]:
    raw = str(text or "").strip()
    if not raw or raw.lower() in ("(null)", "n/a", "none"):
        return "", 0
    for item in raw.split(","):
        clean = re.sub(r"\([^)]*\)", "", item).strip()
        if not clean:
            continue
        if "=" in clean:
            k, _, v = clean.partition("=")
            kl = k.lower()
            if "gpu" in kl:
                parts = kl.split(":")
                model = parts[-1] if len(parts) >= 2 and parts[-1] != "gpu" else ""
                return model, _num(v)
            continue
        parts = [p for p in clean.split(":") if p]
        if parts and parts[0].lower() == "gres":
            parts = parts[1:]
        if parts and parts[0].lower() == "gpu":
            if len(parts) >= 3:
                return parts[1], _num(parts[2])
            if len(parts) == 2:
                return ("", _num(parts[1])) if re.match(r"^\d+", parts[1]) else (parts[1], 1)
            return "", 1
    return "", 0


def to_seconds(value) -> int:
    if isinstance(value, dict):
        if _is_infinite(value) or not value.get("set", True):
            return -1
        return int(value.get("number", 0)) * 60
    text = str(value or "").strip()
    if not text or _is_infinite(text):
        return -1
    if text.isdigit():
        return int(text) * 60
    days, dash, rest = text.partition("-")
    parts = [int(p) for p in re.findall(r"\d+", rest if dash else days)]
    if not parts:
        return -1
    if len(parts) == 1:
        total = parts[0] * 60
    elif len(parts) == 2:
        total = parts[0] * 60 + parts[1]
    else:
        total = parts[0] * 3600 + parts[1] * 60 + parts[2]
    if dash and days.isdigit():
        total += int(days) * 86400
    return total


def from_seconds(total) -> str:
    if total is None or int(total) < 0:
        return "-"
    days, rest = divmod(int(total), 86400)
    clock = f"{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"
    return f"{days}-{clock}" if days else clock


def _ts(value) -> datetime | None:
    if isinstance(value, dict):
        if not value.get("set") or value.get("infinite"):
            return None
        num = int(value.get("number") or 0)
        return datetime.fromtimestamp(num) if num > 0 else None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value) if value > 0 else None
    text = str(value or "").strip()
    if not text or text.upper() in ("NONE", "N/A", "UNKNOWN"):
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _iso(value) -> str:
    dt = _ts(value)
    return dt.isoformat(timespec="seconds") if dt else ""


def _state_tokens(raw) -> list[str]:
    if isinstance(raw, (list, tuple)):
        return [str(s).strip().upper() for s in raw if str(s).strip()]
    cleaned = re.sub(r"[*~#$@!%+-]+$", "", str(raw or "").strip())
    return [t.strip().upper() for t in re.split(r"[+,|\s]+", cleaned) if t.strip()]


# ── Cluster state views ─────────────────────────────────────────────────────────────────────────

def _normalize_node(raw: dict, from_json: bool) -> dict:
    if from_json:
        tokens = _state_tokens(raw.get("state"))
        flags = "+".join(tokens) or "UNKNOWN"
        model, gpus = _parse_gres(raw.get("gres", ""))
        _, gpus_used = _parse_gres(raw.get("gres_used", ""))
        if not gpus_used:
            gpus_used = _parse_tres(raw.get("tres_used", "")).get("gres/gpu", 0)
        if not gpus:
            gpus = _parse_tres(raw.get("tres", "")).get("gres/gpu", 0)
        raw_load = _float(raw.get("cpu_load"))
        load = round(raw_load / 100.0, 2) if raw_load > 0 else 0.0
        parts = raw.get("partitions") or []
        parts = list(parts) if isinstance(parts, list) else [p for p in str(parts).split(",") if p]
        feats = raw.get("features") or raw.get("active_features") or []
        features = ",".join(feats) if isinstance(feats, list) else str(feats)
        resv = str(raw.get("reservation") or "")
        info = {
            "node": str(raw.get("name") or ""),
            "arch": str(raw.get("architecture") or ""),
            "os": str(raw.get("operating_system") or ""),
            "partitions": parts,
            "gpu_model": model, "gpus": gpus, "gpus_used": gpus_used,
            "cpus": _num(raw.get("cpus")), "cpus_alloc": _num(raw.get("alloc_cpus")),
            "memory": _num(raw.get("real_memory")), "free_memory": _num(raw.get("free_mem")),
            "load": load, "features": features, "reason": str(raw.get("reason") or ""),
            "reservation": resv,
        }
    else:
        tokens = _state_tokens(raw.get("State", "UNKNOWN"))
        flags = str(raw.get("State", "UNKNOWN"))
        model, gpus = _parse_gres(raw.get("Gres", ""))
        if not gpus:
            gpus = _parse_tres(raw.get("CfgTRES", "")).get("gres/gpu", 0)
        gpus_used = _parse_tres(raw.get("AllocTRES", "")).get("gres/gpu", 0)
        resv = str(raw.get("ReservationName") or "")
        if resv.lower() in ("(null)", "n/a", "none"):
            resv = ""
        feats = str(raw.get("AvailableFeatures") or "")
        if feats.lower() in ("(null)", "none"):
            feats = ""
        info = {
            "node": raw.get("NodeName", ""),
            "arch": raw.get("Arch", ""),
            "os": raw.get("OS") or raw.get("OSVersion", ""),
            "partitions": [p for p in (raw.get("Partitions") or "").split(",") if p],
            "gpu_model": model, "gpus": gpus, "gpus_used": gpus_used,
            "cpus": _num(raw.get("CPUTot")), "cpus_alloc": _num(raw.get("CPUAlloc")),
            "memory": _num(raw.get("RealMemory")), "free_memory": _num(raw.get("FreeMem")),
            "load": _float((raw.get("CPULoad") or raw.get("LoadAvg") or "0").split("/")[0]),
            "features": feats, "reason": raw.get("Reason", ""),
            "reservation": resv,
        }
    tset = set(tokens)
    down = bool(tset & DOWN_NODE_FLAGS)
    reserved = bool((tset & RESERVED_NODE_FLAGS) or info["reservation"])
    state = (tokens[0].lower() if tokens else "unknown")
    info.update(
        state=state, flags=flags, down=down, reserved=reserved, usable=(not down and not reserved),
        gpus_free=0 if down else max(info["gpus"] - info["gpus_used"], 0),
        cpus_free=0 if down else max(info["cpus"] - info["cpus_alloc"], 0),
    )
    return info


def nodes() -> list[dict]:
    def produce():
        if (data := _slurm_json(["scontrol", "show", "nodes"])) and isinstance(data.get("nodes"), list):
            return [_normalize_node(n, True) for n in data["nodes"]]
        return [_normalize_node(n, False) for n in _scontrol_text(["nodes"])]
    return _cached("nodes", env_variables.SLURM_CACHE_TTL, produce)


def _normalize_partition(raw: dict, inventory: list[dict], from_json: bool) -> dict:
    if from_json:
        name = str(raw.get("name") or "")
        flags = {str(f).upper() for f in (raw.get("flags") or [])}
        pblock = raw.get("partition") or {}
        maxes = raw.get("maximums") or {}
        defs = raw.get("defaults") or {}
        pstates = _state_tokens(pblock.get("state") or ["UP"])
        avail = pstates[0].lower() if pstates else "unknown"
        t_obj = maxes.get("time") or {}
        max_time = "UNLIMITED" if _is_infinite(t_obj) or not t_obj.get("set") else from_seconds(int(t_obj.get("number", 0)) * 60)
        n_obj = maxes.get("nodes") or {}
        max_nodes = 0 if _is_infinite(n_obj) or not n_obj.get("set") else _num(n_obj)
        excl_raw = str(pblock.get("exclusive") or "NO").upper()
        exclusive = excl_raw not in ("NO", "FALSE", "NONE", "")
        default = "DEFAULT" in flags
        hidden = "HIDDEN" in flags
        req_resv = "REQ_RESV" in flags or "REQRESV" in flags
        oversub = str(pblock.get("oversubscribe") or "")
        preempt = ",".join(raw.get("preempt_mode") or []) if isinstance(raw.get("preempt_mode"), list) else str(raw.get("preempt_mode") or "")
        allow_qos = str((raw.get("qos") or {}).get("allowed") or "")
        allow_accounts = str((raw.get("accounts") or {}).get("allowed") or "")
        def_mem = _num(defs.get("partition_memory_per_node"))
        node_list = str((raw.get("nodes") or {}).get("configured") or "")
    else:
        name = raw.get("PartitionName", "")
        avail = raw.get("State", "unknown").lower()
        max_time = raw.get("MaxTime", "UNLIMITED")
        max_nodes = 0 if _is_infinite(raw.get("MaxNodes")) else _num(raw.get("MaxNodes"))
        exclusive = not str(raw.get("Exclusive", "NO")).upper().startswith("NO")
        default = str(raw.get("Default", "NO")).upper().startswith("Y")
        hidden = str(raw.get("Hidden", "NO")).upper().startswith("Y")
        req_resv = str(raw.get("ReqResv", "NO")).upper().startswith("Y")
        oversub = raw.get("OverSubscribe", "")
        preempt = raw.get("PreemptMode", "")
        allow_qos = raw.get("AllowQos", "")
        allow_accounts = raw.get("AllowAccounts", "")
        def_mem = _num(raw.get("DefMemPerNode"))
        node_list = raw.get("Nodes", "")

    owned = [one for one in inventory if name in one["partitions"]]
    up_nodes = [one for one in owned if not one["down"]]
    usable = [one for one in owned if one["usable"]]
    reserved = [one for one in up_nodes if one["reserved"]]
    archs = sorted({one["arch"] for one in owned if one["arch"]})
    gpu_models = sorted({one["gpu_model"] for one in owned if one["gpu_model"]})
    return {
        "name": name, "default": default, "avail": avail,
        "state": "/".join(sorted({one["state"] for one in owned})) or "empty",
        "nodes": len(owned), "nodes_up": len(up_nodes),
        "nodes_usable": len(usable), "nodes_reserved": len(reserved),
        "max_time": max_time, "max_nodes": max_nodes,
        "exclusive": exclusive, "hidden": hidden, "req_resv": req_resv, "booked": req_resv,
        "oversubscribe": oversub, "preempt": preempt,
        "allow_qos": allow_qos, "allow_accounts": allow_accounts,
        "archs": archs, "gpu_models": gpu_models,
        "gres": ",".join(gpu_models),
        "gpus": sum(one["gpus"] for one in owned),
        "gpus_free": sum(one["gpus_free"] for one in usable),
        "gpus_per_node": max((one["gpus"] for one in owned), default=0),
        "cpus_per_node": max((one["cpus"] for one in owned), default=0),
        "memory": def_mem or (owned[0]["memory"] if owned else 0),
        "node_list": node_list,
    }


def partitions() -> list[dict]:
    def produce():
        inventory = nodes()
        if (data := _slurm_json(["scontrol", "show", "partition"])) and isinstance(data.get("partitions"), list):
            rows = [_normalize_partition(p, inventory, True) for p in data["partitions"]]
        else:
            rows = [_normalize_partition(p, inventory, False) for p in _scontrol_text(["partition"])]
        return sorted(rows, key=lambda r: (r["hidden"], r["req_resv"], r["name"]))
    return _cached("partitions", env_variables.SLURM_PARTITIONS_TTL, produce)


def summary() -> list[dict]:
    return _sinfo([
        ("partition", "P"), ("avail", "a"), ("state", "t"), ("nodes", "D"),
        ("cpus", "c"), ("memory", "m"), ("gres", "G"), ("reason", "E"),
    ])


def gres() -> list[dict]:
    tally = {}
    for node in nodes():
        if not node["gpu_model"]:
            continue
        row = tally.setdefault(
            (node["gpu_model"], node["arch"]),
            {"gpu_model": node["gpu_model"], "arch": node["arch"], "nodes": 0,
             "nodes_idle": 0, "gpus": 0, "gpus_free": 0, "gpus_per_node": 0, "partitions": set()},
        )
        row["nodes"] += 1
        row["gpus"] += node["gpus"]
        if node["usable"]:
            row["gpus_free"] += node["gpus_free"]
            row["nodes_idle"] += 1 if node["gpus_free"] else 0
        row["gpus_per_node"] = max(row["gpus_per_node"], node["gpus"])
        row["partitions"].update(node["partitions"])
    rows = list(tally.values())
    for row in rows:
        row["partitions"] = ",".join(sorted(row["partitions"]))
    return sorted(rows, key=lambda r: (-r["gpus_free"], r["gpu_model"]))


def shapes(partition: str = "", only_free: bool = True) -> list[dict]:
    groups = {}
    for node in nodes():
        if partition and partition not in node["partitions"]:
            continue
        key = (node["arch"], node["gpu_model"] or "cpu-only", node["gpus"])
        group = groups.setdefault(
            key, {"arch": key[0], "gpu_model": key[1], "gpus_per_node": key[2],
                  "usable": [], "all": [], "partitions": set()},
        )
        group["all"].append(node["node"])
        free = node["gpus_free"] == node["gpus"] or not node["gpus"]
        if node["usable"] and (free or not only_free):
            group["usable"].append(node["node"])
        group["partitions"].update(node["partitions"])
    return sorted(
        [dict(g, nodes=len(g["all"]), partitions=",".join(sorted(g["partitions"]))) for g in groups.values()],
        key=lambda g: (-len(g["usable"]), g["gpu_model"]),
    )


def _left(row: dict) -> int:
    if row.get("State") != "RUNNING":
        return -1
    if (tl := row.get("TimeLeft")) and not _is_infinite(tl):
        sec = to_seconds(tl)
        if sec >= 0:
            return sec
    end_dt = _ts(row.get("EndTime"))
    if end_dt:
        return max(0, int((end_dt - datetime.now()).total_seconds()))
    limit = to_seconds(row.get("Timelimit", ""))
    start = _ts(row.get("StartTime", ""))
    if limit < 0 or not start:
        return -1
    return max(0, limit - int((datetime.now() - start).total_seconds()))


def _enrich_queue_row(row: dict) -> dict:
    now = datetime.now()
    gres_src = row.get("Gres") or row.get("tres-per-node") or row.get("tres-alloc") or ""
    model, gpus = _parse_gres(gres_src)
    row["gpus"] = gpus
    row["gpu_model"] = model
    row["seconds_left"] = _left(row)
    state = str(row.get("State") or "").upper()
    row["State"] = state
    reason = str(row.get("Reason") or "").strip()
    rlist = str(row.get("ReasonList") or "").strip()
    if not reason or reason.lower() in ("none", "n/a"):
        reason = rlist.strip("()") if state == "PENDING" else ""
    row["Reason"] = reason
    if not rlist:
        row["ReasonList"] = f"({reason})" if (state == "PENDING" and reason) else row.get("NodeList", "")
    submit_dt = _ts(row.get("SubmitTime"))
    start_dt = _ts(row.get("StartTime"))
    row["wait_seconds"] = max(0, int((now - submit_dt).total_seconds())) if (state == "PENDING" and submit_dt) else 0
    row["est_wait_seconds"] = (
        max(0, int((start_dt - now).total_seconds()))
        if (state == "PENDING" and start_dt and start_dt > now) else -1
    )
    row["matformer_id"] = _tracked(row.get("JobID", ""))
    return row


def _normalize_queue_json(raw: dict) -> dict:
    states = _state_tokens(raw.get("job_state"))
    state = states[0] if states else "UNKNOWN"
    tlim = raw.get("time_limit") or {}
    tlim_s = "UNLIMITED" if _is_infinite(tlim) or not tlim.get("set") else from_seconds(int(tlim.get("number", 0)) * 60)
    gres = raw.get("tres_per_node") or raw.get("tres_alloc_str") or raw.get("tres_req_str") or ""
    row = {
        "JobID": str(raw.get("job_id") or ""),
        "UserName": str(raw.get("user_name") or ""),
        "Name": str(raw.get("name") or ""),
        "Partition": str(raw.get("partition") or ""),
        "State": state,
        "Reason": str(raw.get("state_reason") or ""),
        "ReasonList": "",
        "NumNodes": str(_num(raw.get("node_count"), 1)),
        "NodeList": str(raw.get("nodes") or ""),
        "NumCPUs": str(_num(raw.get("cpus"), 0)),
        "Timelimit": tlim_s,
        "QOS": str(raw.get("qos") or ""),
        "Account": str(raw.get("account") or ""),
        "Priority": str(_num(raw.get("priority"), 0)),
        "Gres": str(gres),
        "SubmitTime": _iso(raw.get("submit_time")),
        "StartTime": _iso(raw.get("start_time")),
        "EndTime": _iso(raw.get("end_time")),
    }
    return _enrich_queue_row(row)


def queue(states: str = "ALL", mine: bool = False, user: str = "") -> list[dict]:
    argv = []
    if states and states != "ALL":
        argv.append(f"--states={states}")
    who = user or (USER if mine else "")
    if who:
        argv.append(f"--user={who}")
    if (data := _slurm_json(["squeue"] + argv)) and isinstance(data.get("jobs"), list):
        return [_normalize_queue_json(j) for j in data["jobs"]]
    rows = _squeue_text([
        "JobID", "UserName", "Name", "Partition", "State", "Reason", "ReasonList",
        "NumNodes", "NodeList", "NumCPUs", "TimeLimit", "TimeLeft", "QOS", "Account",
        "PriorityLong", "tres-per-node", "tres-alloc", "SubmitTime", "StartTime", "EndTime",
    ], argv)
    for row in rows:
        row.setdefault("Timelimit", row.get("TimeLimit", ""))
        row.setdefault("Priority", row.get("PriorityLong", ""))
        row.setdefault("Gres", row.get("tres-per-node") or row.get("tres-alloc", ""))
        _enrich_queue_row(row)
    return rows


def sprio(job_ids: list[str] | str | None = None) -> dict[str, dict]:
    if not available() or shutil.which("sprio") is None:
        return {}
    argv = ["sprio", "-h", "-o", "%i|%Y|%A|%F|%J|%P|%Q|%T"]
    if job_ids:
        ids = [job_ids] if isinstance(job_ids, str) else [str(i) for i in job_ids if i]
        if ids:
            argv += ["-j", ",".join(ids)]
    rc, out, _ = _run(argv, timeout=env_variables.SLURM_CMD_TIMEOUT)
    if rc != 0 or not out:
        return {}
    cols = ["job_id", "priority", "age", "fairshare", "jobsize", "partition", "qos", "tres"]
    res = {}
    for row in _parse_pipe(out, cols):
        jid = row.get("job_id", "")
        if jid:
            res[jid] = {k: (_num(v) if k not in ("job_id", "tres") else v) for k, v in row.items()}
    return res


def _job_details(ids: list[str]) -> dict[str, dict]:
    ids = [str(one) for one in ids if one]
    if not ids:
        return {}
    out = {}
    for row in _scontrol_text(["job", ",".join(ids)]):
        key = str(row.get("JobId") or row.get("JobID") or row.get("JobIDRaw") or "")
        if key:
            out[key] = row
    return out


def job_detail(job_id: str) -> dict:
    if not job_id:
        return {}
    return _cached(f"detail:{job_id}", env_variables.SLURM_CACHE_TTL, lambda: _job_details([str(job_id)]).get(str(job_id), {}))


def _sacct(ids: list[str]) -> dict[str, dict]:
    ids = [str(one) for one in ids if one]
    if not ids or shutil.which("sacct") is None:
        return {}
    columns = ["JobID", "State", "ExitCode", "End", "Elapsed", "TotalCPU", "MaxRSS", "NodeList"]
    while columns:
        rc, out, err = _run(
            ["sacct", "-n", "-P", "-X", "-j", ",".join(ids), f"--format={','.join(columns)}"],
            timeout=env_variables.SLURM_CMD_TIMEOUT,
        )
        if rc == 0:
            return {row.get("JobID", ""): row for row in _parse_pipe(out, columns) if row.get("JobID")}
        refused = set(re.findall(r'Invalid field requested:\s*"?(\w+)"?', err or ""))
        kept = [c for c in columns if c not in refused]
        if len(kept) == len(columns) or not kept:
            return {}
        columns = kept
    return {}


# ── Virtualenvs ─────────────────────────────────────────────────────────────────────────────────

def _elf_arch(path: Path) -> str:
    try:
        with open(path, "rb") as handle:
            head = handle.read(20)
        return ELF_MACHINE.get(head[18] | (head[19] << 8), "") if len(head) >= 20 and head[:4] == b"\x7fELF" else ""
    except OSError:
        return ""


def _sample_binary(site: Path) -> Path:
    for pattern in ("torch/lib/lib*.so", "*/*.so", "**/*.so"):
        for candidate in sorted(site.glob(pattern)):
            if candidate.is_file():
                return candidate
    return Path(os.devnull)


def _pkg_version(site: Path, *names: str) -> str:
    for name in names:
        for spelling in {name, name.replace("-", "_"), name.replace("_", "-")}:
            for meta in sorted(site.glob(f"{spelling}-*.dist-info/METADATA")):
                try:
                    with open(meta, encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if line.startswith("Version:"):
                                return line.split(":", 1)[1].strip()
                            if not line.strip():
                                break
                except OSError:
                    pass
    return ""


def _size_mb(site: Path) -> int:
    try:
        proc = subprocess.run(
            ["du", "-sx", "--block-size=1M", str(site)],
            capture_output=True, text=True, timeout=env_variables.SLURM_DU_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    fields = proc.stdout.split()
    return _num(fields[0]) if proc.returncode == 0 and fields else 0


def _venv_gpu_tags(name: str, site: Path | None) -> list[str]:
    known = ("v100", "a100", "h100", "h200", "gh200", "l40", "l40s", "l4", "t4", "a40", "a10", "rtx", "b200", "mi250", "mi300", "rocm")
    tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
    return sorted(t for t in known if t in tokens)


def describe_venv(path, size: bool = False) -> dict:
    real = Path(os.path.realpath(str(path)))
    info = {
        "name": Path(str(path)).name, "path": str(real), "exists": real.is_dir(), "arch": "",
        "python": "", "torch": "", "flash_attn": "", "gpu_tags": [], "size_mb": 0, "site": "",
    }
    site_found = None
    for site in sorted(real.glob("lib/python*/site-packages")):
        site_found = site
        info["site"] = str(site)
        info["python"] = site.parent.name.replace("python", "")
        info["arch"] = _elf_arch(_sample_binary(site))
        info["torch"] = _pkg_version(site, "torch")
        info["flash_attn"] = _pkg_version(site, "flash_attn", "flash-attn", "flash-attn-v100", "flash_attn_v100")
        info["size_mb"] = _size_mb(site) if size else 0
        break
    if not info["arch"]:
        info["arch"] = _elf_arch(real / "bin" / "python3") or _elf_arch(real / "bin" / "python")
    info["gpu_tags"] = _venv_gpu_tags(info["name"], site_found)
    return info


def venvs() -> list[dict]:
    def produce():
        cfg = config()["venv"]
        roots = [Path(os.path.expandvars(str(cfg["root"])))] if cfg.get("root") else []
        roots += [Path(os.path.expandvars(str(p))) for p in cfg.get("extra", [])]
        found, seen = [], set()
        for root in roots:
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if not (entry / "pyvenv.cfg").exists() and not (entry / "bin" / "python").exists():
                    continue
                described = describe_venv(entry)
                if described["path"] not in seen:
                    seen.add(described["path"])
                    found.append(described)
        for target in [*(cfg.get("by_arch") or {}).values(), *(cfg.get("by_partition") or {}).values()]:
            if target:
                real = str(Path(os.path.realpath(str(matformer_assets.expand(str(target))))))
                if real not in seen and Path(real).is_dir():
                    seen.add(real)
                    found.append(describe_venv(target))
        return found
    return _cached("venvs", env_variables.SLURM_VENVS_TTL, produce)


def venv(name_or_path: str = "") -> dict:
    if not name_or_path:
        return {}
    text = str(name_or_path)
    if text.startswith("/") or text.startswith("$") or text.startswith("~"):
        return describe_venv(Path(matformer_assets.expand(text)).expanduser())
    for one in venvs():
        if one["name"] == text:
            return one
    return {
        "name": text, "path": text, "exists": Path(text).is_dir(), "arch": "", "python": "",
        "torch": "", "flash_attn": "", "gpu_tags": [], "size_mb": 0, "site": "",
    }


def _score_venv(candidate: dict, arch: str = "", gpu_models: list[str] | tuple[str, ...] = ()) -> tuple:
    gset = {g.lower() for g in gpu_models if g}
    tags = set(candidate.get("gpu_tags") or [])
    exact_gpu = 1 if (gset and (tags & gset)) else 0
    generic_penalty = 1 if (tags and not exact_gpu) else 0
    arch_ok = 1 if (not arch or not candidate.get("arch") or candidate.get("arch") == arch) else 0
    arch_named = 1 if (arch and arch.lower() in candidate.get("name", "").lower()) else 0
    return (
        arch_ok, exact_gpu, -generic_penalty,
        1 if candidate.get("torch") else 0,
        1 if candidate.get("flash_attn") else 0,
        arch_named,
    )


def venv_for(partition: str = "", name: str = "", arch: str = "", gpu_model: str = "") -> dict:
    cfg = config()
    vcfg = cfg["venv"]
    if name:
        return venv(name)
    part_nodes = [n for n in nodes() if partition and partition in n["partitions"]]
    if partition and not arch:
        arch = next((n["arch"] for n in part_nodes if n["arch"]), "")
    gpu_models = [gpu_model] if gpu_model else sorted({n["gpu_model"] for n in part_nodes if n["gpu_model"]})
    if partition:
        p_mapped = (cfg.get("partition") or {}).get(partition, {}).get("venv") or (vcfg.get("by_partition") or {}).get(partition)
        if p_mapped:
            return venv(p_mapped)
    all_venvs = venvs()
    if arch:
        compatible = [v for v in all_venvs if not v["arch"] or v["arch"] == arch]
        if gpu_models and compatible:
            tagged = [v for v in compatible if set(v.get("gpu_tags") or []) & {g.lower() for g in gpu_models}]
            if tagged:
                return max(tagged, key=lambda v: _score_venv(v, arch, gpu_models))
        if mapped := (vcfg.get("by_arch") or {}).get(arch):
            return venv(mapped)
        if compatible:
            return max(compatible, key=lambda v: _score_venv(v, arch, gpu_models))
    return all_venvs[0] if all_venvs else {}


def _venv_for_alloc(alloc: Allocation) -> dict:
    return venv_for(alloc.partition, alloc.venv, gpu_model=alloc.gpu_model) if alloc.gpu_model else venv_for(alloc.partition, alloc.venv)


def _pick_partition_for_arch(arch: str, partition: str = "") -> str:
    if partition:
        return partition
    opts = partitions_for(arch)
    return next((p for p in opts if not _partition_booked(p)), "") or (opts[0] if opts else "")


def partitions_for(arch: str) -> list[str]:
    return sorted({p for n in nodes() if n["arch"] == arch for p in n["partitions"]})


def _blocked_packages(packages: list[str]) -> list[str]:
    out = []
    for pkg in packages:
        base = re.split(r"[=<>!~\[@]", str(pkg).strip(), maxsplit=1)[0].lower()
        if any(base == p or base.startswith(p) for p in PROTECTED_PACKAGES):
            out.append(pkg)
    return out


def pip(
    venv_name: str,
    packages,
    upgrade: bool = False,
    no_deps: bool = True,
    partition: str = "",
    timeout: int | None = None,
    allow_protected: bool = False,
    run_on_compute: bool = False,
) -> dict:
    target = venv(venv_name)
    if not target.get("path") or not target.get("exists"):
        return {"code": 1, "text": f"unknown or missing venv: {venv_name}"}
    requested = [str(p) for p in (packages if isinstance(packages, (list, tuple)) else shlex.split(str(packages)))]
    if not allow_protected and (blocked := _blocked_packages(requested)):
        return {
            "code": 1,
            "text": f"refusing to modify protected compiled packages {blocked}; pass allow_protected=True to override",
        }
    argv = [target["path"] + "/bin/python", "-m", "pip", "install", "--no-cache-dir"]
    argv += (["--upgrade"] if upgrade else []) + (["--no-deps"] if no_deps else []) + requested
    wait = env_variables.SLURM_PROBE_TIMEOUT if timeout is None else timeout
    if target["arch"] in (platform.machine(), ""):
        code, out, err = _run(argv, timeout=wait)
        clear_cache("venvs")
        lim = env_variables.SLURM_PROBE_OUTPUT_CHARS
        return {"where": f"{socket.gethostname()} ({platform.machine()})", "code": code, "text": (out + "\n" + err)[-lim:]}
    where = _pick_partition_for_arch(target["arch"], partition)
    if not where:
        return {"code": 1, "text": f"no partition offers {target['arch']}: pass partition= explicitly"}
    if not run_on_compute:
        return {
            "code": 2, "needs_compute_node": True, "arch": target["arch"], "partition": where,
            "text": f"venv '{target['name']}' is {target['arch']} while this login node is {platform.machine()}; "
                    f"pass run_on_compute=True to run a short CPU job on partition '{where}'",
        }
    res = probe(where, venv_name=target["name"], script=" ".join(shlex.quote(a) for a in argv),
                gpus=0, exclusive=False, time_limit="00:10:00", timeout=wait)
    clear_cache("venvs")
    return res


def create_venv(
    name: str,
    *,
    partition: str = "",
    arch: str = "",
    extras: list[str] | str | None = None,
    python: str = "python3",
    extra_packages: list[str] | tuple[str, ...] = (),
    install_matformer: bool = True,
    run_on_compute: bool = False,
    bind: bool = False,
    time_limit: str = "00:15:00",
    dry_run: bool = False,
) -> dict:
    """Create a virtualenv under $VENV_ASSETS, recycling fleet.venv_setup_script.
    Runs locally on the login node when architectures match; never submits a cluster job unless run_on_compute=True."""
    from matformer.interface.server import fleet

    clean_name = _slug(name)
    root = Path(os.path.expandvars(str(config()["venv"]["root"])))
    venv_path = root / clean_name
    part_nodes = [n for n in nodes() if partition and partition in n["partitions"]]
    target_arch = arch or next((n["arch"] for n in part_nodes if n["arch"]), "") or platform.machine()
    repo_dir = config()["submit"]["repo"]
    script = fleet.venv_setup_script(
        shlex.quote(str(venv_path)),
        shlex.quote(str(repo_dir)),
        python_bin=python,
        install_matformer=install_matformer,
        extras=extras,
        extra_packages=extra_packages,
    )
    out = {
        "name": clean_name, "path": str(venv_path), "arch": target_arch,
        "partition": partition, "script": script, "created": False,
    }
    if dry_run:
        return out
    root.mkdir(parents=True, exist_ok=True)
    host_arch = platform.machine()
    if target_arch == host_arch and not run_on_compute:
        res = fleet.run_steps([(f"Create venv {clean_name} ({target_arch})", ["bash", "-lc", script])])
        clear_cache("venvs")
        out.update(created=bool(res["ok"]), where=f"{socket.gethostname()} ({host_arch})",
                   error=res.get("error", ""), output=res.get("output_tail", ""))
    else:
        where = _pick_partition_for_arch(target_arch, partition)
        if not where:
            out["error"] = f"no partition found for architecture '{target_arch}'"
            return out
        if not run_on_compute:
            out["needs_compute_node"] = True
            out["partition"] = where
            out["msg"] = (
                f"target architecture '{target_arch}' differs from login node '{host_arch}'; "
                f"pass run_on_compute=True to run a non-exclusive CPU job on '{where}'"
            )
            return out
        res = probe(where, gpus=0, exclusive=False, script=script, time_limit=time_limit, cpus=4)
        clear_cache("venvs")
        out.update(created=(res.get("code") == 0 and not res.get("error")),
                   where=where, slurm_id=res.get("slurm_id", ""), log=res.get("log", ""),
                   output=res.get("text", ""), error=res.get("error", ""))
    if out.get("created") and bind:
        if partition:
            configure_partition(partition, venv_name=clean_name)
        else:
            preferences.set("slurm", f"venv.by_arch.{target_arch}", clean_name)
            config(refresh=True)
    return out


# ── Self-configuration assistant (read-only discovery; zero auto-submitted jobs) ───────────────

def _partition_booked(name: str) -> bool:
    return any(p["name"] == name and p["req_resv"] for p in partitions())


def _discover_accounts() -> dict:
    if not available() or shutil.which("sacctmgr") is None:
        return {"accounts": [], "qos": [], "default_account": "", "default_qos": ""}
    rc, out, _ = _run(
        ["sacctmgr", "-n", "-P", "show", "assoc", f"where", f"user={USER}", "format=Account,Partition,QOS,DefaultQOS"],
        timeout=env_variables.SLURM_CMD_TIMEOUT,
    )
    if rc != 0 or not out:
        return {"accounts": [], "qos": [], "default_account": "", "default_qos": ""}
    rows = _parse_pipe(out, ["account", "partition", "qos", "default_qos"])
    accounts = list(dict.fromkeys(r["account"] for r in rows if r.get("account")))
    qoses = list(dict.fromkeys(q for r in rows for q in (r.get("qos") or "").split(",") if q))
    def_qos = next((r["default_qos"] for r in rows if r.get("default_qos")), "")
    return {
        "accounts": accounts, "qos": qoses,
        "default_account": accounts[0] if accounts else "",
        "default_qos": def_qos or (qoses[0] if qoses else ""),
    }


def _legacy_slurm_toml() -> tuple[Path | None, dict]:
    cfg_dir = matformer_assets.area("configs")
    if cfg_dir is None:
        return None, {}
    legacy = cfg_dir / "slurm.toml"
    if not legacy.is_file():
        return None, {}
    try:
        import tomllib
        return legacy, tomllib.loads(legacy.read_text("utf-8"))
    except Exception:
        return legacy, {}


def discover() -> dict:
    """Read-only cluster discovery: inspects partitions, hardware, accounts, and local venvs without submitting jobs."""
    cl = cluster()
    parts = partitions()
    all_venvs = venvs()
    acct = _discover_accounts()
    legacy_path, legacy_data = _legacy_slurm_toml()

    visible = [p for p in parts if not p["hidden"]]
    non_booked = [p for p in visible if not p["req_resv"] and p["avail"] == "up"]
    gpu_parts = [p for p in non_booked if p["gpus"] > 0]
    chosen_default = (
        next((p["name"] for p in gpu_parts if p["nodes_usable"] > 0), "")
        or (gpu_parts[0]["name"] if gpu_parts else "")
        or next((p["name"] for p in non_booked if p["default"]), "")
        or (non_booked[0]["name"] if non_booked else "")
        or (visible[0]["name"] if visible else "")
    )

    cluster_archs = sorted({a for p in visible for a in p["archs"] if a})
    by_arch: dict[str, str] = {}
    missing_archs: list[str] = []
    for arch in cluster_archs:
        matches = [v for v in all_venvs if v["arch"] == arch]
        if matches:
            best = max(matches, key=lambda v: _score_venv(v, arch, ()))
            by_arch[arch] = best["name"]
        else:
            missing_archs.append(arch)

    by_partition: dict[str, str] = {}
    part_sections: dict[str, dict] = {}
    login_arch = platform.machine()
    for p in visible:
        p_arch = p["archs"][0] if p["archs"] else login_arch
        candidates = [v for v in all_venvs if not v["arch"] or v["arch"] == p_arch] or all_venvs
        if candidates:
            best = max(candidates, key=lambda v: _score_venv(v, p_arch, p["gpu_models"]))
            by_partition[p["name"]] = best["name"]
        cpus_per_gpu = max(1, p["cpus_per_node"] // max(p["gpus_per_node"], 1)) if p["cpus_per_node"] else env_variables.SLURM_DEFAULT_CPUS
        p_entry = {"env": {}}
        if p["gpus_per_node"]:
            p_entry["gpus_per_node"] = p["gpus_per_node"]
        if cpus_per_gpu:
            p_entry["cpus_per_task"] = min(cpus_per_gpu, env_variables.SLURM_MAX_AUTO_CPUS)
        if p["max_time"] and not _is_infinite(p["max_time"]):
            p_entry["max_time"] = p["max_time"]
        part_sections[p["name"]] = p_entry

    default_part_info = next((p for p in visible if p["name"] == chosen_default), None)
    default_time = "01:00:00"
    if default_part_info:
        lim = to_seconds(default_part_info["max_time"])
        if 0 < lim < to_seconds(default_time):
            default_time = from_seconds(lim)

    proposed: dict = {
        "cluster": {
            "default_partition": chosen_default,
            "account": acct["default_account"],
            "qos": acct["default_qos"],
        },
        "submit": {
            "time": default_time,
            "cpus_per_task": (
                part_sections.get(chosen_default, {}).get("cpus_per_task", env_variables.SLURM_DEFAULT_CPUS)
            ),
            "signal_warn": env_variables.SLURM_SIGNAL_WARN,
            "requeue": True,
            "crash_restarts": env_variables.SLURM_CRASH_RESTARTS,
            "crash_requeue": False,
            "max_requeues": env_variables.SLURM_MAX_REQUEUES,
            "chain_depth": 1,
            "job_dir": "$ASSETS/logs/slurm",
        },
        "venv": {
            "root": "$ASSETS/venvs",
            "by_arch": by_arch,
            "by_partition": by_partition,
        },
        "env": {k: os.environ[k] for k in ("HF_HOME", "WANDB_MODE") if os.environ.get(k)},
        "partition": part_sections,
    }
    return {
        "cluster": cl,
        "login_host": socket.gethostname(),
        "login_arch": platform.machine(),
        "accounts": acct,
        "partitions": visible,
        "venvs": all_venvs,
        "cluster_archs": cluster_archs,
        "missing_archs": missing_archs,
        "legacy_config": str(legacy_path) if legacy_path else "",
        "legacy_data": legacy_data,
        "proposed": proposed,
        "preferences_path": str(preferences.path("slurm")),
    }


def configure(
    *,
    apply: bool = False,
    default_partition: str = "",
    account: str = "",
    qos: str = "",
    default_time: str = "",
    by_arch: dict | None = None,
    by_partition: dict | None = None,
    partition_opts: dict | None = None,
    env: dict | None = None,
    import_legacy: bool = False,
) -> dict:
    """Compile (and optionally write) $PREFERENCES_ASSETS/slurm.ini from live read-only cluster discovery."""
    info = discover()
    proposed = info["proposed"]
    if import_legacy and info["legacy_data"]:
        proposed = preferences.merge(proposed, info["legacy_data"])
    if default_partition:
        proposed["cluster"]["default_partition"] = default_partition
    if account:
        proposed["cluster"]["account"] = account
    if qos:
        proposed["cluster"]["qos"] = qos
    if default_time:
        proposed["submit"]["time"] = default_time
    if by_arch:
        proposed["venv"]["by_arch"].update(by_arch)
    if by_partition:
        proposed["venv"]["by_partition"].update(by_partition)
    if partition_opts:
        proposed["partition"] = preferences.merge(proposed.get("partition") or {}, partition_opts)
    if env:
        proposed["env"].update(env)

    pref = preferences.PreferenceFile("slurm")
    toml_text = pref.dump(proposed)
    if apply:
        pref.write(proposed)
        config(refresh=True)
    return {
        "applied": bool(apply),
        "path": str(pref.path),
        "cluster": info["cluster"],
        "login_arch": info["login_arch"],
        "missing_archs": info["missing_archs"],
        "legacy_config": info["legacy_config"],
        "config": proposed,
        "toml": toml_text,
        "hints": [
            f"Architecture '{a}' has no local venv yet: run `slurm create_venv matformer_{a} arch={a} run_on_compute=True`"
            for a in info["missing_archs"]
        ],
    }


def configure_partition(
    partition: str,
    *,
    venv_name: str = "",
    time: str = "",
    cpus_per_task: int = 0,
    exclusive: bool | None = None,
    max_nodes: int = 0,
    cost_weight: float | None = None,
    env: dict | None = None,
) -> dict:
    pref = preferences.PreferenceFile("slurm")
    data = pref.read()
    if venv_name:
        data.setdefault("venv", {}).setdefault("by_partition", {})[partition] = venv_name
    psec = data.setdefault("partition", {}).setdefault(partition, {})
    if time:
        psec["time"] = time
    if cpus_per_task:
        psec["cpus_per_task"] = int(cpus_per_task)
    if exclusive is not None:
        psec["exclusive"] = bool(exclusive)
    if max_nodes:
        psec["max_nodes"] = int(max_nodes)
    if cost_weight is not None:
        psec["cost_weight"] = float(cost_weight)
    if env:
        psec.setdefault("env", {}).update(env)
    path = pref.write(data)
    config(refresh=True)
    return {"partition": partition, "path": str(path), "config": psec, "venv": venv_name or data.get("venv", {}).get("by_partition", {}).get(partition, "")}


# ── Allocation (SlurmConfig), overlap protection & job submission ───────────────────────────────

Allocation = SlurmConfig


def _iter_spec_yamls(spec: dict | None):
    cfgs = (spec or {}).get("config") or (spec or {}).get("cfg") or ()
    for cfg_path in ([cfgs] if isinstance(cfgs, str) else cfgs):
        try:
            import yaml
            p = Path(matformer_assets.expand(str(cfg_path)))
            if p.is_file() and isinstance(doc := yaml.safe_load(p.read_text("utf-8")), dict):
                yield doc
        except Exception:
            pass


def extract_slurm_config(spec: dict | None) -> dict:
    """Extract merged `slurm:` settings from a job spec's YAML configs, nested runtime blocks, and overrides."""
    spec = spec or {}
    merged: dict = {}
    for doc in _iter_spec_yamls(spec):
        for block in (doc.get("slurm"), (doc.get("training") or {}).get("slurm") if isinstance(doc.get("training"), dict) else None):
            if isinstance(block, dict):
                merged = preferences.merge(merged, block)
        tsec = doc.get("task")
        items = [tsec] if isinstance(tsec, dict) else (tsec if isinstance(tsec, list) else [])
        want = spec.get("task")
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("slurm"), dict):
                if not want or item.get("name") == want or item.get("type") == want:
                    merged = preferences.merge(merged, item["slurm"])
    for block in (spec.get("slurm"), (spec.get("options") or {}).get("slurm")):
        if isinstance(block, dict):
            merged = preferences.merge(merged, block)
    for ov in (spec.get("overrides") or ()):
        key, sep, raw_val = str(ov).partition("=")
        if not sep:
            continue
        parts = [p.strip() for p in key.strip().split(".") if p.strip()]
        sub = parts[1:] if (parts and parts[0] == "slurm") else (
            parts[parts.index("slurm") + 1:] if (parts and parts[0] in ("training", "task") and "slurm" in parts) else []
        )
        if not sub:
            continue
        try:
            import yaml
            val = yaml.safe_load(raw_val.strip())
        except Exception:
            val = raw_val.strip()
        cursor = merged
        for seg in sub[:-1]:
            cursor = cursor.setdefault(seg, {})
        cursor[sub[-1]] = val
    return merged


def recommend_allocation(alloc: Allocation) -> tuple[Allocation, list[str]]:
    """Resolve 'auto' walltime or nodes_count=0 against live partition limits and free hardware shapes."""
    notes: list[str] = []
    out = Allocation(**alloc.as_dict())
    parts = {p["name"]: p for p in partitions()}
    part = parts.get(out.partition, {})
    if str(out.time).strip().lower() == "auto":
        lim = to_seconds(part.get("max_time", ""))
        cap_t = env_variables.SLURM_AUTO_TIME_CAP_SEC
        chosen = from_seconds(min(lim, cap_t)) if lim > 0 else from_seconds(cap_t)
        out.time = chosen
        notes.append(f"auto time -> {chosen}")
    if out.nodes_count <= 0:
        cap = int((config().get("partition") or {}).get(out.partition, {}).get("max_nodes")
                  or part.get("max_nodes") or env_variables.SLURM_AUTO_MAX_NODES)
        fits = [g for g in shapes(out.partition, only_free=True)
                if (not out.gpu_model or g["gpu_model"] == out.gpu_model)
                and (not out.gpus_per_node or g["gpus_per_node"] >= out.gpus_per_node)]
        best_n = max((len(g["usable"]) for g in fits), default=1)
        out.nodes_count = max(1, min(best_n, cap if cap > 0 else best_n))
        notes.append(f"auto nodes -> {out.nodes_count}")
    return out, notes


def effective_signal_warn(alloc: Allocation) -> int:
    warn = max(0, int(alloc.signal_warn or 0))
    tsec = to_seconds(alloc.time)
    if tsec > 0 and warn >= tsec:
        return max(10, tsec // 3)
    if tsec > 0 and warn > tsec // 2:
        return max(10, tsec // 3)
    return warn


def allocation_fields(section: str = "Cluster / SLURM") -> list[dict]:
    from matformer.utils.schema import fields_schema
    options = [p["name"] for p in partitions() if not p["hidden"]]
    names = [one["name"] for one in venvs()]
    models = sorted({one["gpu_model"] for one in nodes() if one["gpu_model"]})
    overrides = {
        "partition": {"kind": "choice", "options": options},
        "venv": {"kind": "choice", "options": [""] + names},
        "gpu_model": {"kind": "choice", "options": [""] + models, "doc": "empty: any model the partition has"},
        "dependency_type": {"kind": "choice", "options": ["afterok", "afterany", "afternotok"]},
    }
    int_fields = {"nodes_count", "gpus_per_node", "cpus_per_task", "crash_restarts", "chain_depth", "chain_max"}
    skip = ("name", "extra_sbatch", "env", "tasks_per_node", "autotune_config", "depends_on")
    out = []
    for one in fields_schema(Allocation, skip=skip):
        if one["name"] in overrides:
            one.update(overrides[one["name"]])
        elif one["name"] in int_fields:
            one.update(kind="int", min=0)
        if section and not one.get("section"):
            one["section"] = section
        out.append(one)
    return out


def env_for(alloc: Allocation) -> dict:
    env = {
        "OMP_NUM_THREADS": str(alloc.cpus_per_task or 1),
        "MKL_NUM_THREADS": str(alloc.cpus_per_task or 1),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "NCCL_NSOCKS_PERTHREAD": "4",
        "NCCL_SOCKET_NTHREADS": "2",
    }
    if alloc.nodes_count > 1:
        env["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = str(env_variables.SLURM_NCCL_HEARTBEAT_SEC)
        env["NCCL_ASYNC_ERROR_HANDLING"] = "1"
    if os.environ.get("HF_HOME"):
        env["HF_HOME"] = os.environ["HF_HOME"]
    env.update(config()["env"])
    for key, value in (config().get("partition") or {}).get(alloc.partition, {}).get("env", {}).items():
        env[key] = value
    env.update(alloc.env or {})
    return {key: str(value) for key, value in env.items() if str(value) != ""}


def gres_spec(alloc: Allocation) -> str:
    if not alloc.gpus_per_node:
        return ""
    return f"gpu:{alloc.gpu_model}:{alloc.gpus_per_node}" if alloc.gpu_model else f"gpu:{alloc.gpus_per_node}"


def _resolve_dependencies(depends_on: list[str]) -> list[str]:
    out = []
    for item in depends_on or ():
        s = str(item).strip()
        if not s:
            continue
        if s.isdigit():
            out.append(s)
        else:
            try:
                out.append(slurm_id_of(s))
            except ValueError:
                pass
    return out


def directives(alloc: Allocation, name: str, log: Path, requeue_capable: bool = True) -> str:
    warn = effective_signal_warn(alloc)
    lines = [
        f"#SBATCH --job-name={name[:64]}",
        f"#SBATCH --partition={alloc.partition}",
        f"#SBATCH --nodes={max(alloc.nodes_count, 1)}",
        f"#SBATCH --ntasks-per-node={max(alloc.tasks_per_node or alloc.gpus_per_node, 1)}",
        f"#SBATCH --cpus-per-task={alloc.cpus_per_task or 1}",
        f"#SBATCH --time={alloc.time}",
        f"#SBATCH --output={log}",
        f"#SBATCH --error={log}",
        "#SBATCH --export=NONE",
        "#SBATCH --open-mode=append",
    ]
    if warn > 0:
        lines.append(f"#SBATCH --signal=B:USR1@{warn}")
    if alloc.gpus_per_node:
        lines.insert(3, f"#SBATCH --gres={gres_spec(alloc)}")
    if alloc.exclusive:
        lines.append("#SBATCH --exclusive")
    if requeue_capable:
        lines.append("#SBATCH --requeue" if alloc.requeue else "#SBATCH --no-requeue")
    dep_ids = _resolve_dependencies(alloc.depends_on)
    if dep_ids:
        dep_kind = alloc.dependency_type or "afterok"
        lines.append(f"#SBATCH --dependency={dep_kind}:{':'.join(dep_ids)}")
    for option, value in (
        ("mem", alloc.memory), ("qos", alloc.qos), ("account", alloc.account),
        ("nodelist", alloc.nodelist), ("exclude", alloc.exclude),
    ):
        if value:
            lines.append(f"#SBATCH --{option}={value}")
    lines += [str(extra) for extra in alloc.extra_sbatch]
    return "\n".join(lines) + "\n"


def environment_block(alloc: Allocation, venv_path: str, runtime: Path, mid: str) -> str:
    port_base = int(env_variables.SLURM_MASTER_PORT_BASE)
    return f"""export RUNTIME={shlex.quote(str(runtime))}
REPO={shlex.quote(str(config()['submit']['repo']))}
VENV={shlex.quote(str(venv_path))}
SPEC="$RUNTIME/spec.json"
mkdir -p "$RUNTIME"
cd "$REPO" 2>/dev/null || echo "[matformer] repo $REPO is missing"
export PYTHONPATH="$REPO${{PYTHONPATH:+:$PYTHONPATH}}"
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
{chr(10).join(f'export {key}={shlex.quote(value)}' for key, value in env_for(alloc).items())}
export MASTER_ADDR="${{MASTER_ADDR:-$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | head -1)}}"
export MASTER_ADDR="${{MASTER_ADDR:-127.0.0.1}}"
export MASTER_PORT="${{MASTER_PORT:-$(( {port_base} + (${{SLURM_JOB_ID:-0}} % 9973) ))}}"
export MATFORMER_CONTROL="$RUNTIME/{CONTROL_FILE}"
export MATFORMER_STATUS="$RUNTIME/{STATUS_FILE}"
export MATFORMER_JOB={shlex.quote(mid)}
IFACE="$(ip -o route get "$MASTER_ADDR" 2>/dev/null | sed -n 's/.* dev \\([^ ]*\\).*/\\1/p')"
[ -n "$IFACE" ] && export NCCL_SOCKET_IFNAME="${{NCCL_SOCKET_IFNAME:-$IFACE}}"
echo "[matformer] {mid} job=${{SLURM_JOB_ID:-local}} nodes=${{SLURM_JOB_NODELIST:-1}} gpus/node={alloc.gpus_per_node} arch=$(uname -m) venv=$(basename "$VENV") master=$MASTER_ADDR:$MASTER_PORT iface=${{NCCL_SOCKET_IFNAME:-none}}"
"""


# Background `srun &` + `wait` loop ensures bash invokes `trap` IMMEDIATELY on SIGUSR1/SIGTERM
# instead of deferring it until `srun` is killed by walltime.
TRAIN_BODY = """if [ -f "$RUNTIME/done.json" ] || [ -f "$RUNTIME/fatal.json" ] || [ -f "$RUNTIME/cancelled.json" ]; then
  echo "[matformer] run already terminated (done/fatal/cancelled); skipping segment."
  exit 0
fi

INTERRUPTED=0
STOP_REASON=""
SRUN_PID=""
write_control_atomic() {{
  local tmp="$RUNTIME/.control.json.$$.tmp"
  printf '{{"id": "sig-%s-%s", "cmd": "save_and_stop", "reason": "%s", "at": "%s"}}' "$(date +%s)" "$$" "$1" "$(date -Iseconds)" > "$tmp"
  mv -f "$tmp" "$RUNTIME/control.json"
}}
stop_for() {{
  INTERRUPTED=1
  STOP_REASON="$1"
  echo "[matformer] signal received ($1); requesting checkpoint save and clean stop"
  write_control_atomic "$1"
}}
trap 'stop_for time_limit' USR1
trap 'stop_for sigterm' TERM

cancel_chain_remaining() {{
  [ -f "$RUNTIME/chain.json" ] || return 0
  "$VENV/bin/python" -c '
import json, os, subprocess, sys
p = sys.argv[1]
cur = os.environ.get("SLURM_JOB_ID", "")
try:
    d = json.loads(open(p).read())
except Exception:
    sys.exit(0)
rest = [str(j) for j in d.get("jobs", []) if str(j) and str(j) != cur]
if rest:
    subprocess.run(["scancel"] + rest, check=False)
' "$RUNTIME/chain.json" 2>/dev/null || true
}}

rm -f "$RUNTIME/stopped.json" "$RUNTIME/control.json"
RERUNS="$(cat "$RUNTIME/reruns" 2>/dev/null || echo 0)"
NEXT_RERUN=$((RERUNS + 1))
echo "$NEXT_RERUN" > "$RUNTIME/reruns"
export MATFORMER_SLURM_RERUN="$NEXT_RERUN"

ATTEMPT=0
CODE=1
while : ; do
  ATTEMPT=$((ATTEMPT + 1))
  srun --export=ALL python -m matformer.utils.slurm run "$SPEC" &
  SRUN_PID=$!
  while kill -0 "$SRUN_PID" 2>/dev/null; do
    wait "$SRUN_PID"
    CODE=$?
    kill -0 "$SRUN_PID" 2>/dev/null || break
  done
  SRUN_PID=""
  echo "[matformer] step exited with code=$CODE attempt=$ATTEMPT interrupted=$INTERRUPTED"
  [ "$CODE" = "0" ] && break
  [ "$INTERRUPTED" = "1" ] && break
  [ -f "$RUNTIME/done.json" ] && break
  [ -f "$RUNTIME/stopped.json" ] && break
  [ "$ATTEMPT" -gt "{restarts}" ] && break
  sleep {retry_delay}
done

if [ -f "$RUNTIME/done.json" ]; then
  cancel_chain_remaining
  exit 0
fi

SHOULD_REQUEUE=0
if [ -f "$RUNTIME/stopped.json" ]; then
  REQUEUE_FLAG="$("$VENV/bin/python" -c 'import json,sys; d=json.loads(open(sys.argv[1]).read()); print("1" if d.get("requeue", True) else "0")' "$RUNTIME/stopped.json" 2>/dev/null || echo 1)"
  if [ "$REQUEUE_FLAG" = "1" ]; then
    SHOULD_REQUEUE=1
  else
    cp -f "$RUNTIME/stopped.json" "$RUNTIME/cancelled.json" 2>/dev/null || true
    cancel_chain_remaining
    exit 0
  fi
elif [ "$INTERRUPTED" = "1" ]; then
  SHOULD_REQUEUE=1
elif [ "$CODE" != "0" ]; then
  if [ "{crash_requeue}" = "1" ] && [ "$NEXT_RERUN" -lt "{max_requeues}" ]; then
    SHOULD_REQUEUE=1
  else
    printf '{{"at": "%s", "code": %s, "attempt": %s, "reason": "crash_loop"}}' "$(date -Iseconds)" "$CODE" "$ATTEMPT" > "$RUNTIME/fatal.json"
    cancel_chain_remaining
    exit "$CODE"
  fi
fi

if [ "$SHOULD_REQUEUE" = "1" ] && [ "{chained}" = "0" ] && [ "{requeue}" = "1" ] && [ "$NEXT_RERUN" -lt "{max_requeues}" ]; then
  echo "[matformer] requeueing ${{SLURM_JOB_ID}} (segment $NEXT_RERUN of {max_requeues})"
  scontrol requeue "${{SLURM_JOB_ID}}" || true
fi
exit "$CODE"
"""


def script_text(
    alloc: Allocation,
    mid: str,
    body: str = "",
    name: str = "training",
    *,
    chained: bool = False,
) -> str:
    runtime = job_dir(mid)
    vpath = _venv_for_alloc(alloc).get("path", "")
    return (
        "#!/bin/bash\n"
        + directives(alloc, name, runtime / "job.out", requeue_capable=not chained)
        + f"# Matformer job {mid}, generated by matformer/utils/slurm.py.\n"
        + environment_block(alloc, vpath, runtime, mid)
        + (body or TRAIN_BODY.format(
            restarts=alloc.crash_restarts,
            retry_delay=int(config()["submit"].get("retry_delay", env_variables.SLURM_RETRY_DELAY)),
            crash_requeue="1" if alloc.crash_requeue else "0",
            max_requeues=alloc.max_requeues,
            requeue="1" if alloc.requeue else "0",
            chained="1" if chained else "0",
        ))
    )


def _run_identity(spec: dict | None) -> tuple[str, str, str, str]:
    """Extract (project, run_name, sweep, save_dir) from a launch spec without importing torch."""
    spec = spec or {}
    options = spec.get("options") or {}
    project = str(spec.get("project") or options.get("project_name") or "")
    run_name = str(spec.get("name") or options.get("run_name") or "")
    sweep = str(spec.get("sweep") or "")
    save_dir = str(options.get("save_dir") or "")

    for doc in _iter_spec_yamls(spec):
        if isinstance(t := doc.get("training"), dict):
            project = str(t.get("project_name") or project)
            run_name = str(t.get("run_name") or run_name)
            save_dir = str(t.get("save_dir") or save_dir)

    for ov in (spec.get("overrides") or ()):
        key, sep, val = str(ov).partition("=")
        if not sep:
            continue
        k, v = key.strip(), val.strip().strip("\"'")
        if k == "training.project_name":
            project = v
        elif k == "training.run_name":
            run_name = v
        elif k == "training.save_dir":
            save_dir = v
    if save_dir:
        try:
            save_dir = str(Path(matformer_assets.expand(save_dir)).expanduser().resolve())
        except Exception:
            pass
    return project, run_name, sweep, save_dir


def overlapping_jobs(spec: dict | None, *, exclude_ids: set[str] | tuple[str, ...] = ()) -> list[dict]:
    """Return active tracked SLURM jobs targeting the exact same (project, run_name, sweep, save_dir)."""
    ident = _run_identity(spec)
    if not ident[1]:
        return []
    excluded = {str(x) for x in exclude_ids if x}
    live_ids = {str(r.get("JobID")): r.get("State", "") for r in queue() if r.get("State") in ACTIVE_SLURM_STATES}
    hits = []
    for mid, entry in _registry().items():
        if mid in excluded or str(entry.get("slurm_id", "")) in excluded:
            continue
        chain_ids = [str(j) for j in (entry.get("chain_jobs") or [entry.get("slurm_id", "")]) if j]
        if any(cid in excluded for cid in chain_ids):
            continue
        active_cids = [cid for cid in chain_ids if cid in live_ids]
        if not active_cids:
            continue
        other_ident = tuple(entry.get("run_identity") or ())
        if not other_ident:
            other_spec = read_json(jobs_dir() / mid / "spec.json") or {}
            other_ident = _run_identity(other_spec)
        if other_ident == ident:
            hits.append({"matformer_id": mid, "slurm_id": active_cids[0], "state": live_ids[active_cids[0]], "identity": ident})
    return hits


def _unique_id(name: str, wanted_id: str = "") -> str:
    base = _slug(wanted_id) if wanted_id else f"{_slug(name)}-{datetime.now():%y%m%d%H%M%S}"
    reg = _registry()
    candidate, idx = base, 2
    while candidate in reg or (jobs_dir() / candidate).exists():
        candidate, idx = f"{base}-{idx}", idx + 1
    return candidate


def _sbatch_script(script_path: Path) -> str:
    code, out, err = _run(["sbatch", str(script_path)], timeout=env_variables.SLURM_SUBMIT_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"sbatch failed: {err or out}")
    slurm_id = next(iter(re.findall(r"\d+", out)), "")
    if not slurm_id:
        raise RuntimeError(f"sbatch did not return a job id: {out}")
    return slurm_id


def submit(
    alloc: Allocation,
    spec: dict | None = None,
    name: str = "",
    dry_run: bool = False,
    entry: str | None = None,
    matformer_id: str = "",
) -> dict:
    alloc, auto_notes = recommend_allocation(alloc)
    spec = dict(spec or {})
    spec["name"] = name or spec.get("name") or "training"
    if entry:
        spec["_entry"] = entry
    options = dict(spec.get("options") or {})
    options.update({"num_nodes": alloc.nodes_count, "device_count": max(alloc.gpus_per_node, 1)})
    spec["options"] = options
    if entry and "tasks.launch" in entry:
        spec["num_nodes"] = alloc.nodes_count
        spec["device_count"] = max(alloc.gpus_per_node, 1)

    mid = _unique_id(spec["name"], wanted_id=matformer_id)
    runtime = job_dir(mid)
    write_atomic_json(runtime / "spec.json", spec)

    chain_depth = max(1, int(alloc.chain_depth or 1))
    chain_max = max(chain_depth, int(alloc.chain_max or alloc.max_requeues or chain_depth))
    chained = chain_depth > 1

    script_path = runtime / "job.sh"
    script_path.write_text(script_text(alloc, mid, name=spec["name"], chained=chained), encoding="utf-8")

    problems = preflight(alloc, spec)
    errors = [one for one in problems if one["severity"] == "error"]
    if dry_run or errors:
        return {
            "matformer_id": mid, "script": str(script_path), "submitted": False,
            "problems": problems, "auto_notes": auto_notes, "allocation": alloc.as_dict(),
            "error": "; ".join(one["problem"] for one in errors) or None,
        }

    if not chained:
        slurm_id = _sbatch_script(script_path)
        chain_ids = [slurm_id]
    else:
        chain_ids = []
        prev_id = ""
        for idx in range(min(chain_depth, chain_max)):
            seg_alloc = Allocation(**alloc.as_dict())
            if prev_id:
                seg_alloc.depends_on = [prev_id]
                seg_alloc.dependency_type = "afterany"
            seg_script = runtime / f"job_seg{idx + 1}.sh"
            seg_script.write_text(script_text(seg_alloc, mid, name=f"{spec['name']}-s{idx + 1}", chained=True), encoding="utf-8")
            prev_id = _sbatch_script(seg_script)
            chain_ids.append(prev_id)
        slurm_id = chain_ids[0]
        write_atomic_json(runtime / "chain.json", {
            "matformer_id": mid, "name": spec["name"], "depth": chain_depth,
            "max_jobs": chain_max, "submitted": len(chain_ids),
            "jobs": chain_ids, "allocation": alloc.as_dict(),
        })

    vinfo = _venv_for_alloc(alloc)
    reg_entry = {
        "matformer_id": mid, "slurm_id": slurm_id, "chain_jobs": chain_ids,
        "name": spec["name"], "partition": alloc.partition,
        "nodes": alloc.nodes_count, "gpus": alloc.gpus_per_node, "gpu_model": alloc.gpu_model,
        "venv": vinfo.get("name", ""), "time": alloc.time,
        "submitted": datetime_now(), "script": str(script_path), "log": str(runtime / "job.out"),
        "requeue": alloc.requeue, "chain_depth": chain_depth, "chain_max": chain_max,
        "autotune": alloc.autotune, "autotune_adjustments": 0,
        "original_allocation": alloc.as_dict(), "allocation": alloc.as_dict(),
        "run_identity": list(_run_identity(spec)), "state": "PENDING",
    }
    _store(reg_entry)
    return dict(reg_entry, submitted=True, problems=problems, auto_notes=auto_notes)


def submit_training(
    spec: dict,
    params: dict | None = None,
    name: str = "",
    entry: str | None = None,
    matformer_id: str = "",
) -> dict:
    params = params or {}
    alloc = Allocation.from_flat({
        **(params.get("slurm") or {}),
        **params,
        **(params.get("options") or {}),
        **(params.get("cluster") or {}),
    })
    entry_res = submit(alloc, spec, name=name or spec.get("name", "training"), entry=entry, matformer_id=matformer_id)
    if entry_res.get("error"):
        raise ValueError(entry_res["error"])
    return {
        "run": entry_res["matformer_id"], "slurm_id": entry_res["slurm_id"],
        "partition": entry_res["partition"], "chain_jobs": entry_res.get("chain_jobs", []),
        "cluster": True, "problems": entry_res.get("problems", []),
    }


# ── Shared-filesystem job registry ──────────────────────────────────────────────────────────────

def registry_file() -> Path:
    return job_root() / "jobs.json"


def _registry() -> dict:
    data = read_json(registry_file())
    return data if isinstance(data, dict) else {}


def _store(entry: dict) -> None:
    with _LOCK:
        data = _registry()
        data[entry["matformer_id"]] = entry
        write_atomic_json(registry_file(), data)


def _tracked(slurm_id: str) -> str:
    if not slurm_id:
        return ""
    sid = str(slurm_id)
    for mid, entry in _registry().items():
        if str(entry.get("slurm_id")) == sid or sid in [str(j) for j in (entry.get("chain_jobs") or ())]:
            return mid
    return ""


def tracked() -> dict:
    return _registry()


def resolve(job: str) -> dict:
    text = str(job)
    data = _registry()
    if text in data:
        return data[text]
    for entry in data.values():
        if text in (str(entry.get("slurm_id")), entry.get("name")) or text in [str(j) for j in (entry.get("chain_jobs") or ())]:
            return entry
    if text.isdigit():
        return {"matformer_id": "", "slurm_id": text}
    raise ValueError(f"unknown job: {job}")


def slurm_id_of(job: str) -> str:
    entry = resolve(job)
    slurm_id = str(entry.get("slurm_id") or "")
    if not slurm_id:
        raise ValueError(f"{job} has no slurm job id")
    return slurm_id


def job_info(job: str) -> dict:
    entry = resolve(job)
    mid = entry.get("matformer_id") or ""
    runtime = job_dir(mid) if mid else Path(".")
    return {
        "entry": entry,
        "allocation": entry.get("allocation", {}),
        "spec": (read_json(runtime / "spec.json") or {}) if mid else {},
        "detail": job_detail(entry.get("slurm_id", "")),
        "heartbeat": (read_json(runtime / STATUS_FILE) or {}) if mid else {},
        "saved": (read_json(runtime / SAVED_FILE) or {}) if mid else {},
        "control": (read_json(runtime / CONTROL_FILE) or {}) if mid else {},
        "chain": (read_json(runtime / "chain.json") or {}) if mid else {},
        "tuning_log": autotune_report(mid) if mid else [],
        "files": sorted(f.name for f in runtime.iterdir()) if mid else [],
    }


# ── Lifecycle commands ──────────────────────────────────────────────────────────────────────────

def command(job: str, cmd: str, **extra) -> dict:
    entry = resolve(job)
    folder = job_dir(entry["matformer_id"])
    send_control_command(folder, cmd, **extra)
    return {
        "msg": f"{cmd} requested for {entry['matformer_id'] or entry.get('slurm_id')}",
        "control": str(folder / CONTROL_FILE),
    }


def save(job: str) -> dict:
    return command(job, "save")


def stop(job: str, save_first: bool = True) -> dict:
    return command(job, "save_and_stop" if save_first else "stop", reason="manual")


def setvar(job: str, path: str, value) -> dict:
    return command(job, "set", field=path, value=value)


def cancel(job: str, signal_name: str = "", cancel_chain: bool = True) -> dict:
    entry = resolve(job)
    ids = [str(j) for j in (entry.get("chain_jobs") or [entry.get("slurm_id", "")]) if j] if cancel_chain else [slurm_id_of(job)]
    if not ids:
        raise ValueError(f"{job} has no slurm job id")
    if cancel_chain and entry.get("matformer_id"):
        write_atomic_json(job_dir(entry["matformer_id"]) / "cancelled.json", {"at": datetime_now(), "reason": "manual_cancel"})
    argv = ["scancel"] + ([f"--signal={signal_name}"] if signal_name else []) + ids
    code, out, err = _run(argv)
    return {"code": code, "cancelled": ids, "msg": (out or err or f"cancelled {', '.join(ids)}").strip()}


def requeue(job: str, checkpoint: bool = True, wait_seconds: float | None = None) -> dict:
    """Checkpoint (waiting for saved.json) before requesting `scontrol requeue` so progress is never lost."""
    entry = resolve(job)
    slurm_id = slurm_id_of(job)
    mid = entry.get("matformer_id") or ""
    saved_ok = False
    if checkpoint and mid:
        from matformer.interface.server.ssh import wait_until
        runtime = job_dir(mid)
        saved_path = runtime / SAVED_FILE
        before_mtime = saved_path.stat().st_mtime if saved_path.is_file() else 0.0
        command(job, "save_and_stop", reason="manual_requeue")
        wait = env_variables.SLURM_REQUEUE_WAIT_SEC if wait_seconds is None else float(wait_seconds)
        def _checkpoint_done():
            if saved_path.is_file() and saved_path.stat().st_mtime > before_mtime:
                return True
            if (runtime / "stopped.json").is_file():
                return True
            return False
        saved_ok = bool(wait_until(_checkpoint_done, wait, interval=1.0))
    code, out, err = _run(["scontrol", "requeue", slurm_id])
    return {"code": code, "checkpointed": saved_ok, "msg": (out or err or f"requeue requested for {slurm_id}").strip()}


def hold(job: str, release: bool = False) -> dict:
    code, out, err = _run(["scontrol", "release" if release else "hold", slurm_id_of(job)])
    return {"code": code, "msg": (out or err or "").strip()}


def prioritize(job: str, adjust: int | None = None) -> dict:
    delta = env_variables.SLURM_PRIORITY_BOOST if adjust is None else int(adjust)
    code, out, err = _run(["scontrol", "update", f"JobId={slurm_id_of(job)}", f"Priority={delta}"])
    return {"code": code, "msg": (out or err or "priority update requested").strip()}


def _log_path(job: str) -> Path:
    entry = resolve(job)
    return Path(entry.get("log") or (job_dir(entry["matformer_id"]) / "job.out")) if entry else Path("")


def tail(job: str, lines: int = 80) -> str:
    path = _log_path(job)
    if not path.is_file():
        return f"(no log at {path})"
    return "\n".join(path.read_text(errors="replace").splitlines()[-int(lines):])


def log_text(job: str, maximum: int | None = None) -> str:
    maximum = env_variables.SLURM_LOG_TAIL_BYTES if maximum is None else int(maximum)
    path = _log_path(job)
    if not path.is_file():
        return ""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        if size > maximum:
            handle.seek(size - maximum)
        return handle.read().decode("utf-8", errors="replace")


def status(job: str = "", fast: bool = False) -> list[dict]:
    return _cached(f"status:{job or '*'}:{bool(fast)}", env_variables.SLURM_CACHE_TTL, lambda: _status(job, fast))


def _status(job: str = "", fast: bool = False) -> list[dict]:
    rows = []
    live = _cached("status_queue", max(1, env_variables.SLURM_CACHE_TTL - 2), queue) or []
    live_by_id = {str(one.get("JobID")): one for one in live}
    reg = _registry()
    selected = {
        mid: entry for mid, entry in reg.items()
        if not job or job in (mid, str(entry.get("slurm_id")), entry.get("name"))
        or job in [str(j) for j in (entry.get("chain_jobs") or ())]
    }
    missing = []
    active_sid: dict[str, str] = {}
    for mid, entry in selected.items():
        cids = [str(j) for j in (entry.get("chain_jobs") or [entry.get("slurm_id", "")]) if j]
        live_match = (
            next((c for c in cids if live_by_id.get(c, {}).get("State") == "RUNNING"), "")
            or next((c for c in cids if c in live_by_id), "")
            or (cids[-1] if cids else "")
        )
        active_sid[mid] = live_match
        if live_match and live_match not in live_by_id and not (read_json(job_dir(mid) / "done.json")):
            missing.append(live_match)

    details = _job_details(missing) if missing and not fast else {}
    ended_map = _sacct(missing) if missing and not fast else {}

    for mid, entry in selected.items():
        runtime = job_dir(mid)
        slurm_id = active_sid[mid]
        row = live_by_id.get(slurm_id, {})
        done = read_json(runtime / "done.json") or {}
        fatal = read_json(runtime / "fatal.json") or {}
        cancelled = read_json(runtime / "cancelled.json") or {}
        detail = details.get(slurm_id, {})
        ended = ended_map.get(slurm_id, {})
        heart = read_json(runtime / STATUS_FILE) or {}
        saved = read_json(runtime / SAVED_FILE) or {}
        state = (
            row.get("State")
            or detail.get("JobState")
            or ("DONE" if done else "CANCELLED" if cancelled else "FAILED" if fatal else ended.get("State") or (entry.get("state") if fast else "GONE"))
        )
        rows.append({
            "matformer_id": mid, "slurm_id": slurm_id, "chain_jobs": entry.get("chain_jobs") or [slurm_id],
            "name": entry.get("name", ""), "state": state,
            "reason": row.get("Reason") or row.get("ReasonList") or detail.get("Reason", "") or ended.get("ExitCode", ""),
            "partition": entry.get("partition", ""), "nodes": entry.get("nodes", 1),
            "gpus": entry.get("gpus", 0), "venv": entry.get("venv", ""),
            "step": heart.get("step"), "total": heart.get("total"), "loss": heart.get("loss"),
            "epoch": heart.get("epoch"), "host": heart.get("host") or row.get("NodeList", ""),
            "nodelist": row.get("NodeList", "") or ended.get("NodeList", ""),
            "gpu_mem_mib": heart.get("gpu_mem_mib"), "saved_step": saved.get("step"),
            "seconds_left": row.get("seconds_left", -1) if row else -1,
            "wait_seconds": row.get("wait_seconds", 0) if row else 0,
            "est_wait_seconds": row.get("est_wait_seconds", -1) if row else -1,
            "used": detail.get("RunTime", "") or ended.get("Elapsed", ""),
            "limit": row.get("Timelimit", "") or entry.get("time", ""),
            "log": entry.get("log", ""),
        })
    return sorted(rows, key=lambda r: r["matformer_id"], reverse=True)


def attach(job: str) -> dict:
    rows = status(job)
    row = rows[0] if rows else {}
    host = row.get("host", "").split(",")[0]
    port = int(config()["gateway"]["port"])
    vinfo = venv(row.get("venv", "")) if row.get("venv") else {}
    vpath = vinfo.get("path") or row.get("venv", ".")
    python = str(Path(vpath) / "bin" / "python")
    return {
        "host": host, "port": port, "python": python, "status": row,
        "tunnel": f"ssh -N -L {port}:localhost:{port} {USER}@{host}",
        "start": f"ssh {USER}@{host} 'cd {config()['submit']['repo']} && "
                 f"MATFORMER_SERVER_PORT={port} nohup {python} -m matformer.interface.server "
                 f"> /tmp/matformer_server_{host}.log 2>&1 &'",
    }


# ── Diagnostics, REASON + sprio intelligence, preflight & opt-in auto-tuner ─────────────────────

PATTERNS = [
    (r"CUDA out of memory|out of memory", "the GPU ran out of memory",
     "lower batch_size or max_seq_len; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is already set"),
    (r"collective operation timeout|NCCL.*timed out", "a collective timed out",
     "check tasks_per_node == gpus_per_node and pin NCCL_SOCKET_IFNAME or NCCL_IB_DISABLE=1"),
    (r"NCCL INFO Bootstrap|unhandled system error", "NCCL could not establish communication",
     "pin NCCL_SOCKET_IFNAME in [env] of slurm.ini"),
    (r"No module named 'tomllib'", "venv is running under Python < 3.11",
     "check the venv interpreter with `slurm probe <partition>`"),
    (r"No module named '([\w.]+)'", "the venv is missing {}",
     "install it with `slurm pip <venv> {}`"),
    (r"is non-finite, so it cannot be clipped", "gradients became infinite or NaN",
     "lower lr, raise accumulate_grad_batches, or change training.precision"),
    (r"Attempting to unscale FP16 gradients", "fp16 weights with AMP GradScaler",
     "use training.precision=16-mixed instead of 16-true"),
    (r"not implemented for 'BFloat16'", "this GPU does not support bf16",
     "use training.precision=16-mixed on pre-Ampere GPUs"),
    (r"undefined symbol|cannot open shared object file.*\.so'?", "binary built for another arch/toolchain",
     "select the venv matching this partition's architecture (`slurm venvs`)"),
    (r"no kernel image is available|CUDA arch mismatch", "torch CUDA build does not cover this GPU",
     "select or create a venv built for this GPU architecture"),
    (r"FlashAttention|flash_attn", "flash attention failure",
     "do not blindly reinstall; choose a venv with a wheel matching this GPU and CUDA build"),
    (r"Permission denied: '(/[^']*)'", "cannot write {}",
     "check directory ownership or relocate MATFORMER_ASSETS"),
    (r"Address already in use", "rendezvous port is in use",
     "set MASTER_PORT explicitly (the wrapper derives it from SLURM_JOB_ID)"),
    (r"FileNotFoundError: (\S+)", "{} is missing",
     "check the path and $*_ASSETS tokens on this cluster"),
    (r"assert[^\n]*'trainer' section|No training section", "config has no training section",
     "include a YAML file declaring `training:`"),
    (r"Killed|memory cgroup out of memory|oom-kill", "job exceeded RAM limit",
     "request more memory or reduce num_workers / batch_size"),
]

REASON_RULES = [
    (r"partitiontimelimit|qosmaxwallduration", "impossible", True,
     "requested walltime exceeds partition or QOS ceiling",
     "shorten walltime (checkpoint + requeue or chain_depth>1 handles long runs cleanly)"),
    (r"partitionnodelimit|qosmaxnode|maxnodes|assocmaxnodes", "impossible", True,
     "requested node count exceeds partition or QOS ceiling",
     "reduce nodes_count to fit partition limits"),
    (r"qosmaxgres|assocmaxgres|partitiongres|gres.*limit", "impossible", True,
     "requested GRES/GPUs exceeds QOS or partition ceiling",
     "reduce gpus_per_node or nodes_count"),
    (r"badconstraints|invalidfeature", "impossible", True,
     "requested node constraints/features cannot be satisfied",
     "check node features (`slurm nodes`) and remove invalid constraints"),
    (r"invalidaccount|invalidqos|assocmaxjobs", "impossible", True,
     "account or QOS policy rejects this job",
     "set valid account/qos in slurm.ini (`slurm setup`)"),
    (r"partitiondown|partitioninactive", "impossible", True,
     "target partition is down or inactive",
     "switch to an UP partition (`slurm partitions`)"),
    (r"dependencyneversatisfied", "impossible", True,
     "parent job dependency failed and can never be satisfied",
     "cancel this job and inspect the failed dependency"),
    (r"reservation|reqnodenotavail|unavailable", "blocked_reservation", False,
     "required nodes are currently reserved, down, or drained",
     "wait for maintenance/reservation to end or switch to another partition"),
    (r"resources|nodes required|assocgrpgres|qosgrpgres", "blocked_capacity", False,
     "cluster lacks enough free nodes/GPUs for this shape right now",
     "check `slurm shapes` / `slurm gres`; reducing nodes or walltime may fit immediate backfill"),
    (r"priority|assocgrpbilling|qosgrpcputime|fairshare", "blocked_priority", False,
     "queued behind higher-priority jobs",
     "shorter walltime or fewer nodes can backfill ahead of larger jobs"),
    (r"dependency", "blocked_dependency", False,
     "waiting on a predecessor job in a chain or dependency",
     "wait for the parent job to finish"),
    (r"jobheld|held", "held", False,
     "job is on hold",
     "release with `slurm hold <job> release=True`"),
]


def classify_reason(
    reason: str,
    *,
    row: dict | None = None,
    partition_info: dict | None = None,
    prio: dict | None = None,
) -> dict:
    clean = str(reason or "").strip().strip("()")
    low = clean.lower()
    category, impossible, summary, fix = "unknown", False, clean or "waiting", clean
    for pattern, cat, imp, desc, hint in REASON_RULES:
        if re.search(pattern, low):
            category, impossible, summary, fix = cat, imp, desc, hint
            break

    suggestions: list[str] = []
    if row and partition_info:
        ask_nodes = _num(row.get("nodes") or row.get("NumNodes"), 1)
        ask_gpus = _num(row.get("gpus"), 0)
        ask_time = to_seconds(row.get("limit") or row.get("Timelimit", ""))
        max_time = to_seconds(partition_info.get("max_time", ""))
        if max_time > 0 and ask_time > max_time:
            impossible, category = True, "impossible"
            suggestions.append(f"shorten time from {from_seconds(ask_time)} to <= {partition_info['max_time']}")
        if partition_info.get("nodes_up", 0) == 0 and partition_info.get("nodes", 0) > 0:
            impossible, category = True, "impossible"
            suggestions.append(f"all nodes in '{partition_info['name']}' are DOWN/DRAIN")
        elif partition_info.get("nodes_usable", 0) == 0 and partition_info.get("nodes_reserved", 0) > 0:
            category = "blocked_reservation"
            suggestions.append(f"all up nodes in '{partition_info['name']}' are currently RESERVED")
        elif ask_nodes > 1:
            free_shapes = shapes(partition_info["name"], only_free=True)
            best_now = max((len(g["usable"]) for g in free_shapes if g["gpus_per_node"] >= ask_gpus), default=0)
            if 0 < best_now < ask_nodes:
                suggestions.append(f"{best_now} node(s) are free right now vs {ask_nodes} asked: reducing nodes to {best_now} can start immediately")
    if prio:
        if prio.get("fairshare", 0) == 0 and prio.get("priority", 0) <= 1:
            suggestions.append("low fairshare/priority: shorter walltime improves backfill chances")
    return {
        "reason": clean, "category": category, "impossible": impossible,
        "summary": summary, "fix": fix, "suggestions": suggestions,
    }


def analyze(job: str = "") -> list[dict]:
    """Combine queue state, REASON, sprio factors, estimated start, and hardware shapes into actionable analysis."""
    rows = status(job) if job else status()
    if not rows and job and str(job).isdigit():
        q = [r for r in queue() if str(r.get("JobID")) == str(job)]
        rows = [{
            "matformer_id": "", "slurm_id": r["JobID"], "name": r["Name"], "state": r["State"],
            "reason": r["Reason"], "partition": r["Partition"], "nodes": _num(r["NumNodes"], 1),
            "gpus": r["gpus"], "limit": r["Timelimit"], "wait_seconds": r["wait_seconds"],
            "est_wait_seconds": r["est_wait_seconds"], "seconds_left": r["seconds_left"],
        } for r in q]
    pending_ids = [r["slurm_id"] for r in rows if r.get("state") == "PENDING" and r.get("slurm_id")]
    prio_map = sprio(pending_ids) if pending_ids else {}
    parts = {p["name"]: p for p in partitions()}
    out = []
    for r in rows:
        sid = str(r.get("slurm_id") or "")
        prio = prio_map.get(sid, {})
        part = parts.get(r.get("partition", ""), {})
        cls = classify_reason(r.get("reason", ""), row=r, partition_info=part, prio=prio) if r.get("state") == "PENDING" else {
            "reason": r.get("reason", ""), "category": r.get("state", "").lower(),
            "impossible": False, "summary": r.get("state", ""), "fix": "", "suggestions": [],
        }
        out.append({
            "matformer_id": r.get("matformer_id", ""), "slurm_id": sid, "state": r.get("state", ""),
            "partition": r.get("partition", ""), "nodes": r.get("nodes", 1), "gpus": r.get("gpus", 0),
            "limit": r.get("limit", ""), "wait_seconds": r.get("wait_seconds", 0),
            "est_wait_seconds": r.get("est_wait_seconds", -1),
            "priority": prio.get("priority", 0), "sprio": prio,
            "reason": cls["reason"], "category": cls["category"], "impossible": cls["impossible"],
            "fix": cls["fix"], "suggestions": cls["suggestions"],
        })
    return out


def problems_in(text: str) -> list[dict]:
    found = {}
    for pattern, problem, fix in PATTERNS:
        for match in re.finditer(pattern, text or "", re.IGNORECASE):
            detail = match.group(1) if match.groups() else ""
            key = problem.replace("{}", str(detail))
            found.setdefault(key, {
                "severity": "error", "problem": key,
                "fix": fix.replace("{}", str(detail)), "evidence": match.group(0)[:120],
            })
    return list(found.values())


def preflight(alloc: Allocation, spec: dict | None = None) -> list[dict]:
    out = []
    parts = {one["name"]: one for one in partitions()}
    if not alloc.partition:
        out.append({"severity": "error", "problem": "no partition was asked for",
                    "fix": "set cluster.default_partition in slurm.ini (`slurm setup`) or pass partition="})
    elif parts and alloc.partition not in parts:
        out.append({"severity": "error", "problem": f"unknown partition '{alloc.partition}'", "fix": "slurm partitions"})
    part = parts.get(alloc.partition, {})
    present = [node for node in nodes() if alloc.partition in node["partitions"]]
    archs = sorted({node["arch"] for node in present if node["arch"]})

    if part.get("req_resv") and not any("--reservation" in str(x) for x in alloc.extra_sbatch):
        out.append({"severity": "warning", "problem": f"partition '{alloc.partition}' requires a SLURM reservation (ReqResv=YES)",
                    "fix": "pass --reservation=<name> in extra_sbatch or pick a non-booked partition"})
    if alloc.gpu_model and present:
        models = sorted({node["gpu_model"] for node in present if node["gpu_model"]})
        if alloc.gpu_model not in models:
            out.append({"severity": "error", "problem": f"{alloc.partition} has no {alloc.gpu_model} GPUs ({', '.join(models)})",
                        "fix": "pick a partition that owns that model (`slurm gres`)"})
    if not present and parts:
        out.append({"severity": "warning", "problem": f"no node visible in '{alloc.partition}'",
                    "fix": "the partition may be hidden or empty (`slurm partitions`)"})

    up_nodes = [n for n in present if not n["down"]]
    per_node = [n["gpus"] for n in up_nodes]
    if alloc.gpus_per_node and per_node and alloc.gpus_per_node > max(per_node):
        out.append({"severity": "error", "problem": f"{alloc.partition} nodes have at most {max(per_node)} GPUs, {alloc.gpus_per_node} asked",
                    "fix": "lower gpus_per_node or spread over more nodes"})
    if part.get("max_nodes") and alloc.nodes_count > part["max_nodes"]:
        out.append({"severity": "error", "problem": f"{alloc.partition} allows at most {part['max_nodes']} nodes, {alloc.nodes_count} asked",
                    "fix": "reduce nodes_count"})

    limit = to_seconds(part.get("max_time", ""))
    ask_sec = to_seconds(alloc.time)
    if limit > 0 and ask_sec > limit:
        out.append({"severity": "error", "problem": f"time {alloc.time} exceeds the {part['max_time']} ceiling of {alloc.partition}",
                    "fix": "shorten time; checkpoint + requeue or chain_depth>1 handles long trainings"})
    if 0 < ask_sec < env_variables.SLURM_MIN_SAFE_WALLTIME:
        out.append({"severity": "warning", "problem": f"time {alloc.time} is very short ({ask_sec}s) for checkpointing",
                    "fix": "allow enough time for startup + at least one checkpoint"})

    usable = [n for n in present if n["usable"] and n["gpus_free"] >= alloc.gpus_per_node]
    if part and present and len(usable) < alloc.nodes_count:
        reserved_n = sum(1 for n in up_nodes if n["reserved"])
        note = f" ({reserved_n} node(s) reserved)" if reserved_n else ""
        out.append({"severity": "warning",
                    "problem": f"only {len(usable)} of {len(present)} nodes in {alloc.partition} can take {alloc.gpus_per_node} GPU(s) right now{note}",
                    "fix": "the job will wait for capacity (`slurm gres`, `slurm shapes`)"})
    if part.get("exclusive") and alloc.gpus_per_node and present and alloc.gpus_per_node < max(n["gpus"] for n in present):
        out.append({"severity": "info", "problem": f"{alloc.partition} books whole nodes, whatever the GPU count",
                    "fix": f"fill the node: gpus_per_node={max(n['gpus'] for n in present)}"})
    if alloc.nodes_count > 1 and present:
        fits = [g for g in shapes(alloc.partition) if len(g["usable"]) >= alloc.nodes_count]
        if not fits:
            out.append({"severity": "warning", "problem": f"no set of {alloc.nodes_count} interchangeable free nodes in {alloc.partition}",
                        "fix": "`slurm shapes` shows homogeneous node groups"})

    target = _venv_for_alloc(alloc)
    if not target.get("path") or not target.get("exists"):
        out.append({"severity": "error", "problem": "no virtualenv available",
                    "fix": f"create one with `slurm create_venv` or set venv.by_arch in slurm.ini"})
    else:
        if archs and target["arch"] and target["arch"] not in archs:
            out.append({"severity": "error",
                        "problem": f"venv {target['name']} is {target['arch']} but {alloc.partition} is {'/'.join(archs)}",
                        "fix": "pick a venv matching the partition architecture (`slurm venvs`)"})
        if not target.get("torch"):
            out.append({"severity": "warning", "problem": f"venv {target['name']} has no torch",
                        "fix": "this venv cannot run PyTorch training"})

    for path in (spec or {}).get("config") or ():
        expanded = matformer_assets.expand(path)
        if not Path(expanded).is_file():
            out.append({"severity": "error", "problem": f"config not found: {expanded}",
                        "fix": "check the path or $*_ASSETS tokens"})

    if not alloc.allow_overlap and spec:
        dep_ids = set(_resolve_dependencies(alloc.depends_on))
        if overlaps := overlapping_jobs(spec, exclude_ids=dep_ids):
            hit = overlaps[0]
            out.append({
                "severity": "error",
                "problem": f"overlapping active job '{hit['matformer_id']}' (slurm {hit['slurm_id']}, {hit['state']}) already targets the same run {hit['identity'][:2]}",
                "fix": "cancel the active job, chain with depends_on=, change run_name, or pass allow_overlap=True",
            })
    return out


def diagnose(job: str = "") -> list[dict]:
    if not available():
        return [{"severity": "error", "job": "", "problem": "slurm is not installed on this host",
                 "fix": "run the server on a submission host"}]
    out = []
    analyzed = {a["matformer_id"]: a for a in analyze(job)}
    for row in (status(job) if job else status()):
        mid, state = row["matformer_id"], row["state"]
        if state == "PENDING":
            info = analyzed.get(mid, {})
            sev = "error" if info.get("impossible") else "warning"
            hint = "; ".join([info.get("fix", ""), *info.get("suggestions", ())]).strip("; ")
            out.append({"severity": sev, "job": mid, "problem": f"waiting ({info.get('category', 'pending')}): {row.get('reason', '')}",
                        "fix": hint or str(row.get("reason", ""))})
        elif state == "RUNNING":
            if row.get("step") is None:
                out.append({"severity": "info", "job": mid, "problem": "running, no training step reported yet",
                            "fix": "startup / data loading in progress; inspect `slurm tail " + mid + "`"})
            left = row.get("seconds_left", -1)
            if 0 <= left <= 2 * int(config()["submit"]["signal_warn"]):
                out.append({"severity": "warning", "job": mid, "problem": f"{from_seconds(left)} of walltime left",
                            "fix": "SIGUSR1 will trigger checkpoint save and clean requeue/handoff"})
        elif state not in ("DONE", "GONE", "COMPLETED", "CANCELLED"):
            found = problems_in(log_text(mid))
            if not found:
                found = [{"severity": "error", "problem": f"{state} ({row.get('reason', '')})",
                          "fix": f"read the end of the log: slurm tail {mid}"}]
            out += [dict(one, job=mid, state=state) for one in found]
    for one in out:
        one.setdefault("severity", "warning")
    return out


# ── Opt-in Active Auto-Tuner & Chain Maintenance ────────────────────────────────────────────────

def _alloc_budget_units(alloc: Allocation) -> float:
    psec = (config().get("partition") or {}).get(alloc.partition, {})
    weight = float(psec.get("cost_weight", 1.0) or 1.0)
    hours = max(to_seconds(alloc.time), 60) / 3600.0
    return float(max(alloc.nodes_count, 1) * max(alloc.gpus_per_node, 1)) * hours * weight


def _next_ladder_step(alloc: Allocation, policy: dict, analysis: dict) -> tuple[Allocation | None, str]:
    ladder = policy.get("ladder") or ["time", "nodes", "gpus"]
    min_time = to_seconds(policy.get("min_time", "00:30:00"))
    min_nodes = max(1, int(policy.get("min_nodes", 1)))
    min_gpus = max(1, int(policy.get("min_gpus", 1)))
    cur_time = to_seconds(alloc.time)
    part = next((p for p in partitions() if p["name"] == alloc.partition), {})
    part_max_time = to_seconds(part.get("max_time", ""))

    for dim in ladder:
        if dim == "time":
            steps = sorted((to_seconds(t) for t in (policy.get("time_steps") or ()) if to_seconds(t) >= min_time), reverse=True)
            if part_max_time > 0 and cur_time > part_max_time:
                cand = Allocation(**alloc.as_dict())
                cand.time = from_seconds(max(min_time, part_max_time))
                return cand, f"time {alloc.time} -> {cand.time} (partition ceiling)"
            smaller = next((t for t in steps if t < cur_time), 0)
            if not smaller and cur_time > min_time * 2:
                smaller = max(min_time, cur_time // 2)
            if smaller and smaller < cur_time:
                cand = Allocation(**alloc.as_dict())
                cand.time = from_seconds(smaller)
                return cand, f"time {alloc.time} -> {cand.time}"
        elif dim == "nodes" and alloc.nodes_count > min_nodes:
            free_shapes = shapes(alloc.partition, only_free=True)
            fit_now = max((len(g["usable"]) for g in free_shapes if g["gpus_per_node"] >= alloc.gpus_per_node), default=0)
            target_n = fit_now if (min_nodes <= fit_now < alloc.nodes_count) else max(min_nodes, alloc.nodes_count // 2)
            if target_n < alloc.nodes_count:
                cand = Allocation(**alloc.as_dict())
                cand.nodes_count = target_n
                return cand, f"nodes {alloc.nodes_count} -> {target_n}"
        elif dim == "gpus" and alloc.gpus_per_node > min_gpus and not part.get("exclusive"):
            target_g = max(min_gpus, alloc.gpus_per_node // 2)
            if target_g < alloc.gpus_per_node:
                cand = Allocation(**alloc.as_dict())
                cand.gpus_per_node = target_g
                return cand, f"gpus_per_node {alloc.gpus_per_node} -> {target_g}"
    return None, "ladder_exhausted"


def _log_tuning(mid: str, record: dict) -> None:
    path = job_dir(mid) / "tuning_log.jsonl"
    record = {"at": datetime_now(), "matformer_id": mid, **record}
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass


def autotune_report(job: str = "") -> list[dict]:
    mids = [resolve(job)["matformer_id"]] if job else list(_registry().keys())
    records = []
    for mid in mids:
        if not mid:
            continue
        p = jobs_dir() / mid / "tuning_log.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text("utf-8", errors="replace").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
    return records


def autotune_step(mid: str, *, dry_run: bool = False) -> dict:
    """Evaluate one pending job against the opt-in fallback ladder with strict cost/race guardrails."""
    entry = _registry().get(mid)
    if not entry:
        return {"matformer_id": mid, "action": "skip_unknown"}
    policy = preferences.merge(config().get("autotune") or {}, (entry.get("allocation") or {}).get("autotune_config") or {})
    if not (entry.get("autotune") or policy.get("enabled")):
        return {"matformer_id": mid, "action": "disabled"}

    max_adj = int(policy.get("max_adjustments", 3))
    if int(entry.get("autotune_adjustments", 0)) >= max_adj:
        return {"matformer_id": mid, "action": "exhausted", "reason": "max_adjustments reached"}

    analyzed = analyze(mid)
    if not analyzed or analyzed[0]["state"] != "PENDING":
        return {"matformer_id": mid, "action": "skip_not_pending"}
    info = analyzed[0]
    wait_sec = int(info.get("wait_seconds", 0))
    threshold = int(policy.get("max_wait_sec", env_variables.SLURM_AUTOTUNE_WAIT_SEC))
    if not info.get("impossible") and wait_sec < threshold:
        return {"matformer_id": mid, "action": "keep", "wait_seconds": wait_sec, "threshold": threshold}
    if info.get("category") in ("blocked_dependency", "held"):
        return {"matformer_id": mid, "action": "skip_category", "category": info["category"]}

    cur_alloc = Allocation(**entry["allocation"])
    orig_alloc = Allocation(**(entry.get("original_allocation") or entry["allocation"]))
    cand, desc = _next_ladder_step(cur_alloc, policy, info)
    if cand is None:
        rec = {"action": "exhausted", "reason": desc, "wait_seconds": wait_sec, "sprio": info.get("sprio", {})}
        if not dry_run:
            _log_tuning(mid, rec)
        return {"matformer_id": mid, **rec}

    auto_spend = bool(policy.get("auto_spend", False))
    orig_budget, new_budget = _alloc_budget_units(orig_alloc), _alloc_budget_units(cand)
    if not auto_spend and (new_budget > orig_budget * 1.001 or cand.partition != orig_alloc.partition):
        rec = {"action": "skip_budget", "desc": desc, "orig_budget": orig_budget, "new_budget": new_budget}
        if not dry_run:
            _log_tuning(mid, rec)
        return {"matformer_id": mid, **rec}

    if dry_run:
        return {
            "matformer_id": mid, "action": "would_shrink", "desc": desc, "wait_seconds": wait_sec,
            "reason": info["reason"], "old_alloc": cur_alloc.as_dict(), "new_alloc": cand.as_dict(),
            "orig_budget": round(orig_budget, 2), "new_budget": round(new_budget, 2),
        }

    # Race check right before swap: NEVER cancel a job that transitioned to RUNNING!
    fresh_q = {str(r["JobID"]): r["State"] for r in queue()}
    sid = str(entry.get("slurm_id") or "")
    if fresh_q.get(sid) != "PENDING":
        rec = {"action": "skip_running", "slurm_id": sid, "state": fresh_q.get(sid, "GONE")}
        _log_tuning(mid, rec)
        return {"matformer_id": mid, **rec}

    runtime = job_dir(mid)
    spec = read_json(runtime / "spec.json") or {}
    options = dict(spec.get("options") or {})
    options.update({"num_nodes": cand.nodes_count, "device_count": max(cand.gpus_per_node, 1)})
    spec["options"] = options
    write_atomic_json(runtime / "spec.json", spec)

    script_path = runtime / f"job_tuned_{int(entry.get('autotune_adjustments', 0)) + 1}.sh"
    script_path.write_text(script_text(cand, mid, name=spec.get("name", mid), chained=cand.chain_depth > 1), encoding="utf-8")

    cancel(mid, cancel_chain=True)
    (runtime / "cancelled.json").unlink(missing_ok=True)
    new_sid = _sbatch_script(script_path)
    entry.update(
        slurm_id=new_sid, chain_jobs=[new_sid], nodes=cand.nodes_count, gpus=cand.gpus_per_node,
        time=cand.time, partition=cand.partition, allocation=cand.as_dict(),
        script=str(script_path), autotune_adjustments=int(entry.get("autotune_adjustments", 0)) + 1,
        state="PENDING",
    )
    _store(entry)
    rec = {
        "action": "shrink", "desc": desc, "old_slurm_id": sid, "new_slurm_id": new_sid,
        "wait_seconds": wait_sec, "reason": info["reason"], "sprio": info.get("sprio", {}),
        "old_alloc": cur_alloc.as_dict(), "new_alloc": cand.as_dict(), "budget_ok": True,
    }
    _log_tuning(mid, rec)
    return {"matformer_id": mid, **rec}


def maintain(*, apply_chains: bool = True, apply_autotune: bool | None = None, dry_run: bool = False) -> dict:
    """Top up active sequential chains, clean finished chains, and run opt-in auto-tuner ticks."""
    live = {str(r["JobID"]): r["State"] for r in queue() if r.get("State") in ACTIVE_SLURM_STATES}
    chain_actions, tune_actions = [], []
    reg = _registry()
    do_tune = bool(config().get("autotune", {}).get("enabled", False)) if apply_autotune is None else bool(apply_autotune)

    for mid, entry in list(reg.items()):
        runtime = jobs_dir() / mid
        if not runtime.is_dir():
            continue
        terminated = any((runtime / f).is_file() for f in ("done.json", "fatal.json", "cancelled.json"))
        chain_path = runtime / "chain.json"
        if apply_chains and chain_path.is_file():
            cdata = read_json(chain_path) or {}
            cjobs = [str(j) for j in cdata.get("jobs", []) if j]
            active_cjobs = [j for j in cjobs if j in live]
            if terminated:
                if active_cjobs:
                    if not dry_run:
                        _run(["scancel"] + active_cjobs)
                    chain_actions.append({"matformer_id": mid, "action": "cancel_trailing", "jobs": active_cjobs, "dry_run": dry_run})
            else:
                depth = max(1, int(cdata.get("depth", 1)))
                max_jobs = max(depth, int(cdata.get("max_jobs", depth)))
                submitted = int(cdata.get("submitted", len(cjobs)))
                need = min(depth - len(active_cjobs), max_jobs - submitted)
                if need > 0 and active_cjobs:
                    if dry_run:
                        chain_actions.append({"matformer_id": mid, "action": "would_top_up", "add": need})
                    else:
                        prev = active_cjobs[-1]
                        base_alloc = Allocation(**cdata["allocation"])
                        added = []
                        for _ in range(need):
                            submitted += 1
                            seg_alloc = Allocation(**base_alloc.as_dict())
                            seg_alloc.depends_on = [prev]
                            seg_alloc.dependency_type = "afterany"
                            seg_script = runtime / f"job_seg{submitted}.sh"
                            seg_script.write_text(
                                script_text(seg_alloc, mid, name=f"{cdata.get('name', mid)}-s{submitted}", chained=True),
                                encoding="utf-8",
                            )
                            prev = _sbatch_script(seg_script)
                            cjobs.append(prev)
                            added.append(prev)
                        cdata["jobs"], cdata["submitted"] = cjobs, submitted
                        write_atomic_json(chain_path, cdata)
                        entry["chain_jobs"] = cjobs
                        _store(entry)
                        chain_actions.append({"matformer_id": mid, "action": "top_up", "added": added})

        if not terminated and (do_tune or entry.get("autotune")):
            res = autotune_step(mid, dry_run=dry_run)
            if res.get("action") not in ("disabled", "skip_not_pending", "keep"):
                tune_actions.append(res)

    return {"chains": chain_actions, "autotune": tune_actions, "dry_run": dry_run}


# ── Execution inside the compute allocation ─────────────────────────────────────────────────────

def _sanitize_resume_spec(spec: dict, *, has_saved_checkpoint: bool) -> dict:
    """Ensure a requeued or chained segment resumes from its checkpoint instead of restarting from scratch."""
    out = dict(spec)
    opts = dict(out.get("options") or {})
    opts["start_from_scratch"] = False
    if has_saved_checkpoint:
        opts.pop("checkpoint", None)
    out["options"] = opts

    cleaned = []
    for ov in (out.get("overrides") or ()):
        key = str(ov).partition("=")[0].strip()
        if key == "training.start_from_scratch":
            continue
        if has_saved_checkpoint and key == "training.checkpoint":
            continue
        cleaned.append(ov)
    cleaned.append("training.start_from_scratch=false")
    out["overrides"] = cleaned
    return out


def run_spec(spec_path: str) -> None:
    spec = read_json(Path(spec_path)) or {}
    runtime = Path(os.environ.get("MATFORMER_STATUS", STATUS_FILE)).parent
    rerun_n = _num(os.environ.get("MATFORMER_SLURM_RERUN"), 1)
    restart_n = _num(os.environ.get("SLURM_RESTART_COUNT"), 0)
    has_saved = (runtime / SAVED_FILE).is_file()
    if rerun_n > 1 or restart_n > 0 or has_saved:
        spec = _sanitize_resume_spec(spec, has_saved_checkpoint=has_saved)

    entry = spec.get("_entry") or "matformer.training.launch:execute"
    module_name, _, fn_name = entry.partition(":")
    execute = getattr(__import__(module_name, fromlist=[fn_name]), fn_name)
    print(
        f"[matformer] rank={os.environ.get('SLURM_PROCID', '-')} node={socket.gethostname()} "
        f"arch={platform.machine()} python={platform.python_version()} rerun={rerun_n}",
        flush=True,
    )
    execute(spec)
    if os.environ.get("SLURM_PROCID", "0") == "0":
        st = read_json(runtime / STATUS_FILE) or {}
        if st.get("stop"):
            reason = str(st.get("reason") or "stop")
            allow_requeue = reason.lower() not in ("manual", "manual_stop", "stop", "cancel")
            write_atomic_json(runtime / "stopped.json", {
                "at": datetime_now(), "reason": reason, "step": st.get("step"),
                "requeue": allow_requeue, "saved": (runtime / SAVED_FILE).is_file(),
            })
        else:
            write_atomic_json(runtime / "done.json", {
                "at": datetime_now(), "reason": "completed", "step": st.get("step"),
            })


def probe(
    partition: str,
    nodes_count: int = 1,
    gpus: int = 0,
    gpu_model: str = "",
    venv_name: str = "",
    script: str = "",
    time_limit: str = "00:05:00",
    cpus: int = 4,
    exclusive: bool | None = None,
    timeout: int | None = None,
) -> dict:
    from matformer.interface.server.ssh import wait_until

    use_excl = (gpus > 0) if exclusive is None else bool(exclusive)
    alloc = Allocation.from_flat({
        "partition": partition, "nodes": nodes_count, "gpus": gpus, "gpu_model": gpu_model,
        "venv": venv_name, "time": time_limit, "cpus": cpus, "exclusive": use_excl,
        "requeue": False, "restarts": 0, "chain_depth": 1, "autotune": False,
    })
    mid = _unique_id("probe")
    runtime = job_dir(mid)
    body = script or DEFAULT_PROBE
    vpath = _venv_for_alloc(alloc).get("path", "")
    (runtime / "probe.sh").write_text("#!/bin/bash\n" + environment_block(alloc, vpath, runtime, mid) + body, encoding="utf-8")
    (runtime / "job.sh").write_text(
        "#!/bin/bash\n" + directives(alloc, mid, runtime / "job.out", requeue_capable=False)
        + f"# probe of {partition}\nbash {shlex.quote(str(runtime / 'probe.sh'))}\n",
        encoding="utf-8",
    )
    code, out, err = _run(["sbatch", str(runtime / "job.sh")])
    if code != 0:
        return {"code": code, "error": err or out, "script": str(runtime / "job.sh")}
    slurm_id = next(iter(re.findall(r"\d+", out)), "")
    wait = env_variables.SLURM_PROBE_TIMEOUT if timeout is None else timeout
    finished = wait_until(
        lambda: not queue() or not any(str(r["JobID"]) == slurm_id for r in queue()),
        wait, interval=env_variables.SLURM_PROBE_POLL_INTERVAL,
    )
    timed_out = finished is None
    if timed_out and slurm_id:
        _run(["scancel", slurm_id])
    log = runtime / "job.out"
    text = log.read_text(errors="replace") if log.is_file() else f"(no output at {log})"
    lim = env_variables.SLURM_PROBE_OUTPUT_CHARS
    return {
        "slurm_id": slurm_id, "log": str(log), "code": 124 if timed_out else 0,
        "timed_out": timed_out, "text": text[-lim:], "problems": problems_in(text),
    }


def names() -> list[str]:
    from matformer.interface.commands.slurm import SlurmCommands
    return sorted(SlurmCommands.command_methods())


def line(text: str):
    from matformer.interface.commands.slurm import SlurmCommands
    return SlurmCommands().dispatch_line(text)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        run_spec(argv[1])
        return 0
    if argv and argv[0] == "setup":
        apply = "--apply" in argv
        import_legacy = "--import-legacy" in argv
        res = configure(apply=apply, import_legacy=import_legacy)
        print(f"# Target: {res['path']} ({'WRITTEN' if apply else 'DRY-RUN; pass --apply to write'})")
        print(res["toml"])
        for h in res["hints"]:
            print(f"# HINT: {h}")
        return 0
    if not argv:
        print("usage: python -m matformer.utils.slurm run <spec.json> | setup [--apply] [--import-legacy] | <command> [args]")
        print("commands:", ", ".join(names()))
        return 1
    print(line(" ".join(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
