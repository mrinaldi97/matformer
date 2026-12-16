"""Agent memory store managed by the MCP server.

By default memory is ephemeral (in-process only, lasting for the lifetime of the MCP
server). Pass ``persistent=True`` (CLI: ``--persistent-memory``) to persist atomic JSON
notebooks under ``$MATFORMER_ASSETS/agent_memory`` (falling back to
``~/.matformer/agent_memory``) so stateless agents can track multi-day training runs.
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from matformer.utils import matformer_assets

_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def default_memory_root() -> Path:
    assets = matformer_assets.assets_root()
    if assets is not None and assets.is_dir():
        return assets / "agent_memory"
    return Path.home() / ".matformer" / "agent_memory"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _blank(namespace: str) -> dict[str, Any]:
    return {"namespace": namespace, "status": "active",
            "updated_at": None, "state": {}, "notes": []}


class AgentMemory:
    """Thread-safe notebook store keyed by namespace (in-memory or atomic JSON on disk)."""

    def __init__(self, root: Optional[Path | str] = None, *, persistent: Optional[bool] = None):
        if persistent is None:
            persistent = root is not None
        self.persistent = bool(persistent)
        self.root: Optional[Path] = (
            Path(root) if root is not None else (default_memory_root() if self.persistent else None)
        )
        self._lock = threading.RLock()
        self._store: dict[str, dict[str, Any]] = {}

    def _slug(self, namespace: str) -> str:
        return _SLUG_RE.sub("__", str(namespace or "default").strip()).strip("._") or "default"

    def _path(self, namespace: str) -> Path:
        assert self.root is not None
        return self.root / f"{self._slug(namespace)}.json"

    def _load(self, namespace: str) -> dict[str, Any]:
        if not self.persistent:
            key = self._slug(namespace)
            doc = self._store.get(key)
            return copy.deepcopy(doc) if doc is not None else _blank(namespace)
        path = self._path(namespace)
        if not path.is_file():
            return _blank(namespace)
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("namespace", namespace)
        data.setdefault("status", "active")
        data.setdefault("state", {})
        data.setdefault("notes", [])
        return data

    def _save(self, namespace: str, doc: dict[str, Any]) -> dict[str, Any]:
        doc["updated_at"] = _now()
        if not self.persistent:
            self._store[self._slug(namespace)] = copy.deepcopy(doc)
            return copy.deepcopy(doc)
        path = self._path(namespace)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(doc, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return doc

    def _all_docs(self) -> list[dict[str, Any]]:
        if not self.persistent:
            return [copy.deepcopy(d) for d in self._store.values()]
        if self.root is None or not self.root.is_dir():
            return []
        docs = []
        for path in sorted(self.root.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                doc.setdefault("namespace", path.stem)
                docs.append(doc)
            except Exception:
                continue
        return docs

    def info(self) -> dict[str, Any]:
        return {
            "persistent": self.persistent,
            "path": str(self.root) if self.root is not None else None,
        }

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = [{
                "namespace": doc.get("namespace"),
                "status": doc.get("status", "active"),
                "updated_at": doc.get("updated_at"),
                "keys": sorted((doc.get("state") or {}).keys()),
                "notes_count": len(doc.get("notes") or []),
                "persistent": self.persistent,
            } for doc in self._all_docs()]
        return sorted(rows, key=lambda r: r.get("updated_at") or "", reverse=True)

    def read(self, namespace: str = "default", key: Optional[str] = None,
             last_notes: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            doc = self._load(namespace)
        if key is not None:
            return {"namespace": namespace, "key": key, "persistent": self.persistent,
                    "exists": key in doc["state"], "value": doc["state"].get(key)}
        if last_notes is not None and last_notes > 0:
            doc = {**doc, "notes": doc["notes"][-int(last_notes):]}
        doc["persistent"] = self.persistent
        return doc

    def write(self, namespace: str = "default", *, key: Optional[str] = None,
              value: Any = None, state: Optional[dict] = None,
              status: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            doc = self._load(namespace)
            if isinstance(state, dict):
                doc["state"].update(state)
            if key is not None:
                doc["state"][key] = value
            if status is not None:
                doc["status"] = str(status)
            out = self._save(namespace, doc)
            out["persistent"] = self.persistent
            return out

    def append(self, namespace: str = "default", *, note: str,
               tags: Optional[list[str]] = None,
               status: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            doc = self._load(namespace)
            next_id = (doc["notes"][-1]["id"] + 1) if doc["notes"] else 1
            entry = {"id": next_id, "at": _now(), "tags": list(tags or []), "text": str(note)}
            doc["notes"].append(entry)
            if status is not None:
                doc["status"] = str(status)
            self._save(namespace, doc)
            return {"namespace": namespace, "entry": entry,
                    "notes_count": len(doc["notes"]), "persistent": self.persistent}

    def delete(self, namespace: str = "default", *, key: Optional[str] = None,
               note_id: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            if key is None and note_id is None:
                if not self.persistent:
                    removed = self._store.pop(self._slug(namespace), None) is not None
                else:
                    path = self._path(namespace)
                    removed = path.exists()
                    if removed:
                        path.unlink()
                return {"namespace": namespace, "removed": removed}
            doc = self._load(namespace)
            removed = False
            if key is not None and key in doc["state"]:
                del doc["state"][key]
                removed = True
            if note_id is not None:
                before = len(doc["notes"])
                doc["notes"] = [n for n in doc["notes"] if n.get("id") != int(note_id)]
                removed = removed or len(doc["notes"]) < before
            if removed:
                self._save(namespace, doc)
            return {"namespace": namespace, "removed": removed}

    def search(self, query: str, namespace: Optional[str] = None) -> list[dict[str, Any]]:
        needle = str(query or "").lower().strip()
        if not needle:
            return []
        with self._lock:
            docs = [self._load(namespace)] if namespace else self._all_docs()
        hits = []
        for doc in docs:
            ns = doc.get("namespace") or "default"
            for k, v in (doc.get("state") or {}).items():
                text = f"{k}: {json.dumps(v, default=str)}"
                if needle in text.lower():
                    hits.append({"namespace": ns, "kind": "state", "key": k, "value": v})
            for note in doc.get("notes") or []:
                hay = f"{' '.join(note.get('tags') or [])} {note.get('text', '')}".lower()
                if needle in hay:
                    hits.append({"namespace": ns, "kind": "note", **note})
        return hits
