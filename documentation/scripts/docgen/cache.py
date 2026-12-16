"""Lightweight on-disk build cache to make per-commit doc builds near-instant."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from .config import CACHE_DIR

CACHE_VERSION = 2


class BuildCache:
    """Stores parsed AST metadata, Pygments HTML, registry snapshots, and command/wizard exports.

    All entries are invalidated automatically whenever underlying file mtime/size changes
    or when `--no-cache` / `--clean` is passed.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.root = CACHE_DIR
        self._file_index: dict[str, dict[str, Any]] = {}
        self._file_dirty = False
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
            self._load_file_index()

    def _index_path(self) -> Path:
        return self.root / f"file_meta_v{CACHE_VERSION}.json"

    def _load_file_index(self) -> None:
        p = self._index_path()
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._file_index = data
            except Exception:
                self._file_index = {}

    def save(self) -> None:
        if not self.enabled or not self._file_dirty:
            return
        try:
            self._index_path().write_text(
                json.dumps(self._file_index, separators=(",", ":")),
                encoding="utf-8",
            )
            self._file_dirty = False
        except OSError:
            pass

    @staticmethod
    def file_stat_key(path: Path) -> list[int]:
        st = path.stat()
        return [st.st_mtime_ns, st.st_size]

    @staticmethod
    def fingerprint_files(paths: list[Path]) -> str:
        h = hashlib.sha256()
        h.update(f"v{CACHE_VERSION}:".encode())
        for path in sorted(paths):
            try:
                st = path.stat()
                h.update(f"{path.as_posix()}:{st.st_mtime_ns}:{st.st_size}\n".encode())
            except OSError:
                continue
        return h.hexdigest()

    # ------------------------------------------------------------------ JSON snapshots

    def load_snapshot(self, name: str, fingerprint: str) -> Optional[Any]:
        if not self.enabled:
            return None
        path = self.root / f"{name}_v{CACHE_VERSION}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") == fingerprint:
                return payload.get("data")
        except Exception:
            return None
        return None

    def save_snapshot(self, name: str, fingerprint: str, data: Any) -> None:
        if not self.enabled:
            return
        path = self.root / f"{name}_v{CACHE_VERSION}.json"
        try:
            path.write_text(
                json.dumps({"fingerprint": fingerprint, "data": data}, separators=(",", ":"), default=str),
                encoding="utf-8",
            )
        except OSError:
            pass

    # ------------------------------------------------------------------ per-file AST + Pygments

    def get_file_ast(self, relpath: str, stat_key: list[int]) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        entry = self._file_index.get(relpath)
        if entry and entry.get("stat") == stat_key and "ast" in entry:
            return entry["ast"]
        return None

    def set_file_ast(self, relpath: str, stat_key: list[int], ast_data: dict[str, Any]) -> None:
        if not self.enabled:
            return
        entry = self._file_index.setdefault(relpath, {})
        entry["stat"] = stat_key
        entry["ast"] = ast_data
        self._file_dirty = True

    def _highlight_path(self, relpath: str) -> Path:
        digest = hashlib.sha1(relpath.encode("utf-8")).hexdigest()
        return self.root / "hl" / f"{digest}.html"

    def get_highlight(self, relpath: str, stat_key: list[int]) -> Optional[str]:
        if not self.enabled:
            return None
        entry = self._file_index.get(relpath)
        if entry and entry.get("hl_stat") == stat_key:
            hp = self._highlight_path(relpath)
            if hp.exists():
                try:
                    return hp.read_text(encoding="utf-8")
                except OSError:
                    return None
        return None

    def set_highlight(self, relpath: str, stat_key: list[int], html_text: str) -> None:
        if not self.enabled:
            return
        hp = self._highlight_path(relpath)
        try:
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(html_text, encoding="utf-8")
            entry = self._file_index.setdefault(relpath, {})
            entry["hl_stat"] = stat_key
            self._file_dirty = True
        except OSError:
            pass
