"""Lean Cloudflare Quick Tunnel helper for exposing the MCP HTTP server safely.

Downloads the official cloudflared binary on demand (including Linux/Windows x86/i386!),
starts a quick tunnel against localhost:<port>, and tears it down cleanly on exit.
"""
from __future__ import annotations

import atexit
import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

RELEASE_BASE = "https://github.com/cloudflare/cloudflared/releases/latest/download"
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com(?=[^a-zA-Z0-9.-]|$)")


def _norm_arch(machine: str) -> str:
    m = (machine or "").lower().strip()
    if m in ("x86_64", "amd64", "x64"):
        return "amd64"
    if m in ("aarch64", "arm64"):
        return "arm64"
    if m in ("i386", "i486", "i586", "i686", "x86", "386", "ia32"):
        return "386"
    if m.startswith("armv7") or m == "armhf":
        return "armhf"
    if m.startswith("arm"):
        return "arm"
    return m


def release_spec(system: Optional[str] = None, machine: Optional[str] = None) -> dict[str, str]:
    """Return {asset, exe, format, url} for cloudflared on (system, machine)."""
    sys_name = (system or platform.system()).lower()
    arch = _norm_arch(machine or platform.machine())

    if sys_name.startswith("linux"):
        table = {
            "amd64": "cloudflared-linux-amd64",
            "arm64": "cloudflared-linux-arm64",
            "386": "cloudflared-linux-386",
            "armhf": "cloudflared-linux-armhf",
            "arm": "cloudflared-linux-arm",
        }
        if arch not in table:
            raise RuntimeError(f"Unsupported Linux architecture for cloudflared: {arch}")
        asset, exe, fmt = table[arch], "cloudflared", "binary"
    elif sys_name == "darwin":
        table = {"arm64": "cloudflared-darwin-arm64.tgz", "amd64": "cloudflared-darwin-amd64.tgz"}
        if arch not in table:
            raise RuntimeError(f"Unsupported macOS architecture for cloudflared: {arch}")
        asset, exe, fmt = table[arch], "cloudflared", "tgz"
    elif sys_name.startswith(("win", "cygwin", "msys")):
        table = {"amd64": "cloudflared-windows-amd64.exe", "386": "cloudflared-windows-386.exe"}
        if arch not in table:
            raise RuntimeError(f"Unsupported Windows architecture for cloudflared: {arch}")
        asset, exe, fmt = table[arch], "cloudflared.exe", "binary"
    else:
        raise RuntimeError(f"Unsupported platform for cloudflared: {sys_name} ({arch})")

    return {"asset": asset, "exe": exe, "format": fmt, "url": f"{RELEASE_BASE}/{asset}"}


def ensure_binary(cache_dir: Optional[Path] = None) -> Path:
    """Locate cloudflared on PATH / cache, or download it atomically from GitHub."""
    spec = release_spec()
    exe = spec["exe"]
    found = shutil.which(exe)
    if found:
        return Path(found)

    target_dir = Path(cache_dir or (Path.home() / ".matformer" / "bin"))
    cached = target_dir / exe
    if cached.is_file() and cached.stat().st_size > 0:
        return cached

    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_dir, prefix=".cloudflared-") as tmp:
        raw = Path(tmp) / spec["asset"]
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "matformer-mcp"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(raw, "wb") as out:
            shutil.copyfileobj(resp, out)

        staged = Path(tmp) / exe
        if spec["format"] == "tgz":
            with tarfile.open(raw, "r:gz") as tf:
                member = next((m for m in tf.getmembers() if Path(m.name).name == exe), None)
                if member is None:
                    raise RuntimeError(f"{exe} not found inside {spec['asset']}")
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimeError(f"Cannot extract {exe} from {spec['asset']}")
                staged.write_bytes(src.read())
        elif raw != staged:
            os.replace(raw, staged)

        if os.name != "nt":
            staged.chmod(staged.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(staged, cached)
    return cached


class CloudflareTunnel:
    """Quick trycloudflare.com tunnel bound to a local HTTP port."""

    def __init__(self, port: int, host: str = "127.0.0.1", cache_dir: Optional[Path] = None):
        self.port, self.host = int(port), host
        self.cache_dir = cache_dir
        self.proc: Optional[subprocess.Popen] = None
        self.url: Optional[str] = None
        self._ready = threading.Event()
        self._last_lines: list[str] = []

    def start(self, timeout: float = 25.0) -> str:
        binary = ensure_binary(self.cache_dir)
        env = {k: v for k, v in os.environ.items() if k not in ("TUNNEL_TOKEN", "TUNNEL_TOKEN_FILE")}
        self.proc = subprocess.Popen(
            [str(binary), "tunnel", "--no-autoupdate", "--url", f"http://{self.host}:{self.port}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        atexit.register(self.stop)

        def _reader():
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                self._last_lines.append(line.rstrip())
                if len(self._last_lines) > 30:
                    self._last_lines.pop(0)
                match = TRYCLOUDFLARE_RE.search(line)
                if match and not self.url:
                    self.url = match.group(0)
                    self._ready.set()

        threading.Thread(target=_reader, name="cloudflared-reader", daemon=True).start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._ready.wait(timeout=0.25):
                assert self.url
                return self.url
            if self.proc.poll() is not None:
                break
        self.stop()
        tail = "\n".join(self._last_lines[-8:])
        raise RuntimeError(f"Failed to obtain trycloudflare.com URL:\n{tail}")

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
