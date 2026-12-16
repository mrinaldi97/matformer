"""Compact, live terminal & optional file request logger for Matformer MCP."""
from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from matformer.utils import matformer_assets

_MAX_PREVIEW = 120


def default_log_path() -> Path:
    assets = matformer_assets.assets_root()
    if assets is not None and assets.is_dir():
        return assets / "logs" / "mcp.log"
    return Path.home() / ".matformer" / "logs" / "mcp.log"


def _compact_preview(obj: Any, limit: int = _MAX_PREVIEW) -> str:
    if obj is None or obj == {}:
        return ""
    try:
        text = json.dumps(obj, default=str, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        text = str(obj)
    text = " ".join(text.splitlines()).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_rpc_message(msg: Any) -> tuple[str, str]:
    """Return (kind_label, compact_preview) for an incoming MCP JSON-RPC message."""
    if not isinstance(msg, dict):
        return ("invalid", _compact_preview(msg))
    method = str(msg.get("method") or "?")
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        return (method, _compact_preview(params))
    if method == "tools/call":
        name = params.get("name") or "?"
        tag = f"tool:{name}" + (" [task]" if params.get("task") is not None else "")
        return (tag, _compact_preview(params.get("arguments")))
    if method == "resources/read":
        return ("resource", str(params.get("uri") or ""))
    if method == "prompts/get":
        return (f"prompt:{params.get('name') or '?'}", _compact_preview(params.get("arguments")))
    if method.startswith("tasks/"):
        return (method, _compact_preview(params))
    return (method, _compact_preview(params))


class MCPLogger:
    """Thread-safe formatted shell logger with optional persistent file sink."""

    def __init__(
        self,
        *,
        console: bool = True,
        persist: bool = False,
        log_path: Optional[Path | str] = None,
        stream=None,
    ):
        self.console_enabled = console
        self.persist = persist
        self.log_path: Optional[Path] = (
            Path(log_path) if log_path is not None else (default_log_path() if persist else None)
        )
        self._stream = stream if stream is not None else sys.stderr
        self._lock = threading.Lock()
        self._rich = None
        if self.console_enabled and stream is None:
            try:
                from rich.console import Console
                self._rich = Console(file=self._stream, highlight=False, soft_wrap=True)
            except Exception:
                self._rich = None

    def _write_file(self, line: str) -> None:
        if not self.persist or self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def _emit(self, symbol: str, style: str, source: str, kind: str, detail: str = "") -> None:
        now = datetime.now()
        t_short = now.strftime("%H:%M:%S")
        t_iso = now.isoformat(timespec="seconds")
        plain_body = f"{symbol} [{source}] {kind}" + (f"  {detail}" if detail else "")

        with self._lock:
            if self.console_enabled:
                if self._rich is not None:
                    from rich.text import Text
                    txt = Text()
                    txt.append(f"{t_short} ", style="dim")
                    txt.append(f"{symbol} ", style=style)
                    txt.append(f"[{source}] ", style="cyan")
                    txt.append(kind, style="bold")
                    if detail:
                        txt.append(f"  {detail}", style="dim" if symbol == "→" else "")
                    self._rich.print(txt)
                else:
                    self._stream.write(f"{t_short} {plain_body}\n")
                    self._stream.flush()
            self._write_file(f"{t_iso} {plain_body}")

    def request_start(self, source: str, msg: Any) -> tuple[float, str]:
        kind, preview = describe_rpc_message(msg)
        self._emit("→", "bold blue", source, kind, preview)
        return time.monotonic(), kind

    def request_end(self, source: str, kind: str, started: float, resp: Any) -> None:
        ms = int((time.monotonic() - started) * 1000)
        is_err = False
        summary = "ok"
        if isinstance(resp, dict):
            if "error" in resp:
                is_err = True
                err = resp["error"]
                summary = f"ERR {err.get('code', '')}: {str(err.get('message', ''))[:100]}"
            else:
                res = resp.get("result")
                if isinstance(res, dict) and res.get("isError"):
                    is_err = True
                    txt = ((res.get("content") or [{}])[0]).get("text", "tool error")
                    summary = f"TOOL_ERR: {str(txt).splitlines()[0][:100]}"
                elif isinstance(res, dict) and isinstance(res.get("content"), list):
                    chars = sum(len(str(c.get("text", ""))) for c in res["content"] if c.get("type") == "text")
                    n_img = sum(1 for c in res["content"] if c.get("type") == "image")
                    summary = f"ok ({chars} chars" + (f", {n_img} image" + ("s" if n_img > 1 else "") if n_img else "") + ")"
        elif resp is None:
            summary = "accepted"
        symbol, style = ("✗", "bold red") if is_err else ("✓", "bold green")
        self._emit(symbol, style, source, kind, f"({ms}ms) {summary}")

    def http_event(self, source: str, method: str, path: str, status: int, note: str = "") -> None:
        ok = status < 400
        symbol, style = ("•", "dim") if ok else ("!", "bold yellow")
        detail = f"{status}" + (f" {note}" if note else "")
        self._emit(symbol, style, source, f"HTTP {method} {path}", detail)
