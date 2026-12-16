"""Matformer MCP backend: compact tools, resources, prompts, and job-backed MCP Tasks.

Every heavy capability delegates directly to Matformer's existing NDJSON-RPC server,
AST registry, wizards, Control mailbox, RunDB, and docs — keeping LOC minimal and DRY.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from matformer.interface.mcp.memory import AgentMemory
from matformer.interface.mcp.rpc_client import RPCClient
from matformer.interface.mcp.shaping import (
    clean_terminal_log,
    compact_control_result,
    group_metric_keys,
    is_stale_heartbeat,
    parse_ast_default,
    pick_key_params,
    project_result,
    summarize_task_runs,
)
from matformer.interface.server import fleet as servers_mod
from matformer.interface.server import REPO
from matformer.utils import matformer_assets

_COMPACT_JOB_FIELDS = (
    "id", "kind", "status", "name", "project", "folder", "progress",
    "step", "started", "ended", "elapsed", "eta", "exit", "failure_reason",
    "machine", "run", "group",
)
_CORE_SNAPSHOT_KEYS = ("train/*", "lr*", "speed/*", "val/*", "eval/*")

_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache",
    ".mypy_cache", ".matformer_server", ".crush", ".crush_backup", ".crush_backups",
    "wandb", ".cache", "site",
})

_JOB_TO_MCP_STATUS = {
    "queued": "working",
    "starting": "working",
    "running": "working",
    "cancelling": "working",
    "done": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
    "interrupted": "cancelled",
}

_TERMINAL_MCP_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _tool_def(name: str, description: str, properties: dict[str, Any],
              required: Optional[list[str]] = None, *,
              read_only: bool = False, destructive: bool = False,
              task_support: Optional[str] = None,
              protocol_version: str = "2025-11-25") -> dict[str, Any]:
    props = dict(properties)
    if "max_chars" not in props:
        props["max_chars"] = {
            "type": "integer",
            "description": "Max output size in chars (default 32000; pass 0 for full untruncated payload).",
        }
    spec: dict[str, Any] = {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": required or [],
        },
    }
    if protocol_version >= "2025-03-26":
        spec["annotations"] = {
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
        }
    if task_support and protocol_version == "2025-11-25":
        spec["execution"] = {"taskSupport": task_support}
    return spec


def _yaml_skeleton(category: str, variant: Optional[str], fields: list[dict],
                   is_multi: bool = False) -> str:
    body: dict[str, Any] = {}
    if is_multi:
        body["name"] = f"my_{category}"
    if variant and variant != "default":
        body["type"] = variant
    for f in fields:
        if f["name"].startswith("_") or f["name"] in ("name", "type"):
            continue
        body[f["name"]] = parse_ast_default(f.get("default"))
    doc = {category: [body] if is_multi else body}
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


class MatformerMCPBackend:
    """Unified provider of MCP tools, resources, prompts, and Tasks for Matformer."""

    def __init__(self, rpc: Optional[RPCClient] = None,
                 memory: Optional[AgentMemory] = None,
                 repo_root: Optional[Path] = None,
                 include_welcome: bool = True):
        self.rpc = rpc or RPCClient()
        self.memory = memory or AgentMemory()
        self.repo = Path(repo_root or REPO).resolve()
        self.include_welcome = include_welcome
        self._registry = None

    def _get_registry(self):
        if self._registry is None:
            from matformer.matformer_registry import registry
            self._registry = registry
        return self._registry

    def _allowed_roots(self) -> list[Path]:
        roots = [self.repo]
        assets = matformer_assets.assets_root()
        if assets is not None and assets.is_dir():
            resolved = assets.resolve()
            if resolved not in roots:
                roots.append(resolved)
        return roots

    def _resolve_repo_path(self, raw_path: str = ".") -> Path:
        text = matformer_assets.expand(raw_path or ".")
        p = Path(text).expanduser()
        cand = (p if p.is_absolute() else (self.repo / p)).resolve()
        for root in self._allowed_roots():
            try:
                cand.relative_to(root)
                return cand
            except ValueError:
                continue
        raise PermissionError(f"Path '{raw_path}' is outside allowed roots {[str(r) for r in self._allowed_roots()]}")

    # ── Instructions ───────────────────────────────────────────────────────────

    def instructions(self) -> Optional[str]:
        if not self.include_welcome:
            return None
        for name in ("agents_new.md", "AGENTS.md"):
            p = self.repo / name
            if p.is_file():
                return p.read_text(encoding="utf-8", errors="replace")
        return "Matformer MCP server. Use `server`, `commands`, `registry`, `definition`, `wizard`, `jobs`, `monitor`, `docs`, `repo`, and `memory`."

    # ── Tool catalog (compact: 12 orthogonal tools, zero prompt spam) ──────────

    def tools_schema(self, protocol_version: str = "2025-11-25") -> list[dict[str, Any]]:
        pv = protocol_version
        return [
            _tool_def(
                "server",
                "Manage the Matformer RPC server: start (returns port if already running), restart (after code edits), stop, status/info, or inspect recent RPC failures/tracebacks.",
                {
                    "action": {"type": "string", "enum": ["status", "start", "restart", "stop", "info", "failures"]},
                    "clear_failures": {"type": "boolean", "description": "Clear failure buffer when action='failures'."},
                    "failure_index": {"type": "integer", "description": "Fetch full traceback for failure N (0 = newest)."},
                },
                required=["action"],
                protocol_version=pv,
            ),
            _tool_def(
                "servers",
                "Manage configured local/remote/SLURM servers outside the RPC server (no torch needed): list, configure, connect MCP target, detect/spawn/kill/respawn, or install/sync Matformer remotely. Call action='help' for full parameter docs.",
                {
                    "action": {
                        "type": "string",
                        "enum": [
                            "help", "list", "get", "save", "delete",
                            "status", "connect", "disconnect",
                            "spawn", "kill", "respawn", "install", "sync",
                        ],
                    },
                    "name": {"type": "string", "description": "Configured server name (optional for help/list/status/spawn/kill/respawn)."},
                    "params": {"type": "object", "description": "Action-specific options; call action='help' for schema."},
                },
                required=["action"],
                task_support="optional",
                protocol_version=pv,
            ),
            _tool_def(
                "commands",
                "Hierarchically discover and execute ANY Matformer RPC command (train, runs, jobs, mdat, data, config, task, model, plugin, param, steer, sae, store, vectors, collect, checkpoints, tokenizer, slurm, fs, wizard, sys, reg). Supports select/prefix/fields/limit/offset/max_chars/render_plots. Note: mdat.open defaults to readonly=True via MCP unless readonly=False is explicitly passed.",
                {
                    "action": {"type": "string", "enum": ["namespaces", "list", "inspect", "call"]},
                    "namespace": {"type": "string", "description": "Command namespace, e.g. 'train', 'runs', 'mdat', 'sae', 'steer'."},
                    "method": {"type": "string", "description": "Method name ('list' or full 'runs.list')."},
                    "params": {"type": "object", "description": "Keyword arguments dict for action='call'."},
                    "query": {"type": "string", "description": "Substring filter for action='list'."},
                    "select": {"type": "string", "description": "Optional slash-path projection on call result (e.g. 'run' or 'metrics/train/loss')."},
                    "prefix": {"type": "string", "description": "Optional key prefix or glob filter on dict call results."},
                    "fields": {"type": "array", "items": {"type": "string"}, "description": "Optional list of fields to keep from dicts/rows."},
                    "limit": {"type": "integer", "description": "Max items to return for list/call results (default 40 for action='list')."},
                    "offset": {"type": "integer", "description": "Pagination offset for list/call results."},
                    "render_plots": {"type": "boolean", "description": "Render Plot/Plot3D/histogram results as PNG image blocks (default true; pass false for raw coordinates)."},
                    "timeout": {"type": "number", "description": "Timeout in seconds for action='call' (default 120)."},
                },
                required=["action"],
                task_support="optional",
                protocol_version=pv,
            ),
            _tool_def(
                "registry",
                "Inspect or search MatformerRegistry (models, plugins, tasks, learning_signals, sequence_mixers, optimizers, loggers, savers, activation_store, mdat_splitter) with Python filepath + line-range pointers.",
                {
                    "action": {"type": "string", "enum": ["categories", "inspect", "search", "rescan"]},
                    "category": {"type": "string"},
                    "variant": {"type": "string"},
                    "query": {"type": "string", "description": "Keyword filter for action='search'."},
                },
                required=["action"],
                read_only=True,
                protocol_version=pv,
            ),
            _tool_def(
                "definition",
                "Inspect any Matformer YAML config dataclass schema (fields, types, defaults, sections, docs) BEFORE writing a config. Pure AST — zero torch/heavy imports.",
                {
                    "category": {"type": "string", "description": "Config section / registry category (e.g. 'model', 'training', 'data', 'task', 'plugin')."},
                    "variant": {"type": "string", "description": "Variant name (omit for category default)."},
                    "yaml_skeleton": {"type": "boolean", "description": "Also return a ready-to-edit YAML skeleton."},
                },
                required=["category"],
                read_only=True,
                protocol_version=pv,
            ),
            _tool_def(
                "config",
                "Read, create, edit (preserving includes), derive, validate, or preview sweeps on Matformer YAML configs via the framework's own config engine.",
                {
                    "action": {"type": "string", "enum": ["read", "new", "save", "write", "derive", "sweep_preview", "sections"]},
                    "path": {"type": "string"},
                    "target": {"type": "string", "description": "Target path for derive/save."},
                    "overrides": {"type": "array", "items": {"type": "string"}, "description": "Override strings like 'training.lr=1e-4'."},
                    "sections": {"type": "array", "items": {"type": "string"}, "description": "Sections for action='new'."},
                    "base": {"type": "string", "description": "Base YAML to include for action='new'."},
                    "text": {"type": "string", "description": "Full YAML text for action='write'."},
                    "configs": {"type": "array", "items": {"type": "string"}, "description": "Config file list for action='sweep_preview'."},
                    "sweep": {"type": "string", "description": "Optional sweep expression for action='sweep_preview'."},
                },
                required=["action"],
                protocol_version=pv,
            ),
            _tool_def(
                "wizard",
                "Interactively discover, validate, preview, save YAML, or submit any Matformer guided wizard (training, SAE, multiprobe, MDAT, evaluation, steering, etc.).",
                {
                    "action": {"type": "string", "enum": ["list", "context", "schema", "next", "plan", "save_yaml", "submit"]},
                    "id": {"type": "string", "description": "Wizard id (e.g. 'train', 'train_sae', 'eval_benchmark')."},
                    "category": {"type": "string", "description": "Optional category filter for action='list'."},
                    "step_id": {"type": "string", "description": "Step id for action='next'."},
                    "answers": {"type": "object", "description": "Current wizard answers dict."},
                    "path": {"type": "string", "description": "Destination YAML path for action='save_yaml'."},
                },
                required=["action"],
                task_support="optional",
                protocol_version=pv,
            ),
            _tool_def(
                "jobs",
                "Live job queue & training supervision: compact/paginated job list, status+heartbeat, cleaned tail/error-extracted logs (strips tqdm \\r frames), SSE watch with progress, live Control commands (pause/resume/save/stop/set/flush), and ad-hoc mid-training tasks (activation_analysis, static_model_analysis, evaluation).",
                {
                    "action": {"type": "string", "enum": ["list", "status", "log", "watch", "control", "launch_task", "kill", "retry"]},
                    "id": {"type": "string", "description": "Job ID."},
                    "folder": {"type": "string", "description": "Optional job folder filter for action='list'."},
                    "status": {"type": "string", "description": "Optional status filter for action='list' (e.g. 'running', 'failed', 'done', 'queued')."},
                    "kind": {"type": "string", "description": "Optional kind filter for action='list' (e.g. 'training', 'task', 'mdat')."},
                    "compact": {"type": "boolean", "description": "Return compact job summaries for action='list' (default true; false includes wizard_answers)."},
                    "limit": {"type": "integer", "description": "Max jobs to return for action='list' (default 20)."},
                    "offset": {"type": "integer", "description": "Pagination offset for action='list'."},
                    "cmd": {"type": "string", "enum": ["pause", "resume", "save", "stop", "save_and_stop", "set", "flush"], "description": "Live Control command for action='control'."},
                    "field": {"type": "string", "description": "Field for cmd='set' (e.g. 'lr', 'weight_decay', 'max_steps')."},
                    "value": {"type": "string", "description": "Value for cmd='set'."},
                    "task_type": {"type": "string", "description": "Registered task type for action='launch_task' (e.g. 'activation_analysis', 'static_model_analysis', 'evaluation')."},
                    "task_name": {"type": "string", "description": "Optional task name for action='launch_task'."},
                    "task_fields": {"type": "object", "description": "Task config fields dict for action='launch_task'."},
                    "yaml_path": {"type": "string", "description": "Optional task YAML file for action='launch_task'."},
                    "bytes": {"type": "integer", "description": "Raw log tail bytes to read from server (default 32000)."},
                    "tail_lines": {"type": "integer", "description": "Max cleaned log lines to return for action='log' (default 120)."},
                    "errors_only": {"type": "boolean", "description": "Extract only tracebacks and Error/Exception/FATAL lines + context for action='log'."},
                    "grep": {"type": "string", "description": "Case-insensitive regex filter for action='log'."},
                    "clean": {"type": "boolean", "description": "Collapse tqdm \\r frames and strip ANSI codes in action='log' (default true)."},
                    "prefix": {"type": "string", "description": "For action='status': filter live control_result summary keys by prefix/glob (e.g. 'weights/all/*')."},
                    "metric": {"type": "string", "description": "For action='status': filter live control_result summary to one metric suffix (e.g. 'condition_number', 'rms')."},
                    "collapse": {"type": "boolean", "description": "For action='status': N-collapse per-layer keys in live control_result summaries (default true)."},
                    "timeout": {"type": "number", "description": "Watch duration in seconds (default 30)."},
                    "poll_interval": {"type": "number", "description": "Polling interval in seconds for action='watch' (default 2)."},
                },
                required=["action"],
                task_support="optional",
                protocol_version=pv,
            ),
            _tool_def(
                "monitor",
                "RunDB training run & evaluation inspection + run annotations + multimodal metric plots: list runs (flags stale heartbeats), compact snapshots, prefix-filtered/key-grouped metric series, N-collapsed task summaries, run comparisons, PNG plots, memory probes, and reading/writing run annotations.",
                {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list", "snapshot", "metrics", "tasks", "compare", "plot", "probes",
                            "annotate", "annotations", "delete_annotation",
                        ],
                    },
                    "run": {"type": "string", "description": "Run ref (e.g. 'project/run' or 'project/run@v2')."},
                    "runs": {"type": "array", "items": {"type": "string"}, "description": "Run refs for action='compare' or action='plot'."},
                    "keys": {"type": "array", "items": {"type": "string"}, "description": "Metric keys or glob patterns to fetch/plot (e.g. ['train/loss', 'val/*'])."},
                    "prefix": {"type": "string", "description": "Metric or task-summary key prefix/glob filter (e.g. 'train/' or 'weights/all/*')."},
                    "metric": {"type": "string", "description": "For action='tasks': filter summary keys to one stat suffix (e.g. 'condition_number', 'spectral_norm', 'rms'). For action='plot': single metric key shorthand."},
                    "collapse": {"type": "boolean", "description": "N-collapse per-layer keys in action='tasks' and action='metrics' (list_keys=true) into min/max/mean/argmax groups (default true)."},
                    "list_keys": {"type": "boolean", "description": "For action='metrics': return only grouped metric key names & counts (no series values)."},
                    "task": {"type": "string", "description": "Filter action='tasks' to one task name."},
                    "phase": {"type": "string", "description": "Filter action='tasks' by phase ('training' or 'standalone')."},
                    "last_only": {"type": "boolean", "description": "For action='tasks': return only the most recent task execution."},
                    "compact": {"type": "boolean", "description": "Compact large task summaries with prefix counts (default true)."},
                    "include_config": {"type": "boolean", "description": "For action='snapshot': include all flattened config parameters (default false; returns key_params summary instead)."},
                    "status": {"type": "string", "description": "Filter action='list' by status ('running', 'finished', 'failed', 'stale')."},
                    "limit": {"type": "integer", "description": "Max items for action='list' (default 25), action='tasks' (default 10), or action='annotations' (default 100)."},
                    "offset": {"type": "integer", "description": "Pagination offset for action='list'."},
                    "project": {"type": "string"},
                    "max_points": {"type": "integer", "description": "Downsample series to at most N points (default 60; 200 for action='plot')."},
                    "smooth": {"type": "number", "description": "Optional EMA smoothing in [0, 1)."},
                    "log_y": {"type": "boolean", "description": "For action='plot': use logarithmic y-axis."},
                    "render_plots": {"type": "boolean", "description": "For action='plot': attach rendered PNG image block (default true)."},
                    "kind": {"type": "string", "description": "Annotation type for action='annotate'/'annotations': special types 'before_training', 'after_training', 'intervention', 'anomaly', or general 'note'."},
                    "text": {"type": "string", "description": "Annotation body for action='annotate'."},
                    "author": {"type": "string"},
                    "author_kind": {"type": "string", "enum": ["human", "agent", "program"], "description": "Author category for action='annotate' (default 'agent') or filter for action='annotations'."},
                    "step": {"type": "integer", "description": "Optional training step the annotation refers to."},
                    "epoch": {"type": "integer", "description": "Optional training epoch the annotation refers to."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags for action='annotate'."},
                    "annotation_id": {"type": "integer", "description": "Annotation ID for action='delete_annotation'."},
                    "db": {"type": "string", "description": "Optional explicit SQLite run DB path."},
                },
                required=["action"],
                read_only=False,
                protocol_version=pv,
            ),
            _tool_def(
                "memory",
                "Agent scratchpad & cross-session memory stored by the MCP server (in-memory by default, or persisted under $MATFORMER_ASSETS/agent_memory with --persistent-memory). Store structured state and timestamped investigation notes per run/project namespace.",
                {
                    "action": {"type": "string", "enum": ["list", "read", "write", "append", "delete", "search"]},
                    "namespace": {"type": "string", "description": "Memory namespace (e.g. 'project/run' or 'global')."},
                    "key": {"type": "string"},
                    "value": {"type": "string", "description": "Value to store under 'key' for action='write' (plain text or JSON-encoded)."},
                    "state": {"type": "object", "description": "Bulk key-value updates for action='write'."},
                    "note": {"type": "string", "description": "Note text for action='append'."},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "status": {"type": "string", "description": "Optional namespace status (e.g. 'watching', 'intervened', 'done')."},
                    "last_notes": {"type": "integer", "description": "Return only the last N notes on read."},
                    "note_id": {"type": "integer", "description": "Note id to delete."},
                    "query": {"type": "string", "description": "Search text for action='search'."},
                },
                required=["action"],
                protocol_version=pv,
            ),
            _tool_def(
                "docs",
                "Browse, read, and search Matformer's documentation (documentation/src) and agent guides/skills (agents/).",
                {
                    "action": {"type": "string", "enum": ["index", "read", "search", "agents"]},
                    "path": {"type": "string", "description": "Doc key (e.g. 'components/plugins') or relative path (e.g. 'agents/develop/agents.md')."},
                    "query": {"type": "string", "description": "Search substring/regex for action='search'."},
                },
                required=["action"],
                read_only=True,
                protocol_version=pv,
            ),
            _tool_def(
                "repo",
                "Fast, jailed read-only codebase inspection (ls, line-sliced read, grep, glob) across the Matformer repo and MATFORMER_ASSETS.",
                {
                    "action": {"type": "string", "enum": ["ls", "read", "grep", "glob"]},
                    "path": {"type": "string", "description": "File or directory path (default '.')."},
                    "start_line": {"type": "integer", "description": "1-based start line for action='read'."},
                    "end_line": {"type": "integer", "description": "1-based end line for action='read'."},
                    "pattern": {"type": "string", "description": "Regex or text pattern for action='grep', or glob pattern for action='glob'."},
                    "file_glob": {"type": "string", "description": "Filename filter for action='grep' (e.g. '*.py')."},
                    "max_results": {"type": "integer", "description": "Max matches/entries to return (default 80)."},
                },
                required=["action"],
                read_only=True,
                protocol_version=pv,
            ),
            _tool_def(
                "convert_adapter_prompt",
                "Check whether a HuggingFace model_id already has a Matformer adapter; if not, generate the model-specific adapter conversion prompt.",
                {
                    "model_id": {"type": "string", "description": "HuggingFace repo id (e.g. 'Qwen/Qwen3-0.6B')."},
                },
                required=["model_id"],
                read_only=True,
                protocol_version=pv,
            ),
        ]

    # ── Tool dispatch ──────────────────────────────────────────────────────────

    def call_tool(self, name: str, args: Optional[dict[str, Any]] = None,
                  progress_cb: Optional[Callable[[float, Optional[float], str], None]] = None) -> Any:
        params = dict(args or {})
        fn = getattr(self, f"_tool_{name}", None)
        if fn is None:
            raise ValueError(f"Unknown MCP tool '{name}'")
        return fn(params, progress_cb=progress_cb)

    def _tool_server(self, p: dict, **_kw) -> Any:
        action = p["action"]
        if action == "start":
            return self.rpc.ensure_server()
        if action == "restart":
            return self.rpc.restart_server()
        if action == "stop":
            return self.rpc.call("sys.stop", auto_start=False) if self.rpc.is_listening() else {"running": False}
        if action == "status":
            up = self.rpc.is_listening()
            out: dict[str, Any] = {"running": up, "host": self.rpc.host, "port": self.rpc.port}
            if up:
                out["version"] = self.rpc.call("sys.version", auto_start=False)
                out["usage"] = self.rpc.call("jobs.usage", auto_start=False)
            return out
        if action == "info":
            return {
                "address": self.rpc.address,
                "info": self.rpc.call("sys.info"),
                "version": self.rpc.call("sys.version"),
            }
        if action == "failures":
            rpc_p = {}
            if p.get("clear_failures"):
                rpc_p["clear"] = True
            if p.get("failure_index") is not None:
                rpc_p["index"] = int(p["failure_index"])
            return self.rpc.call("rpc.failures", rpc_p)
        raise ValueError(f"Unknown server action '{action}'")

    def _tool_servers(self, p: dict, progress_cb=None) -> Any:
        action = p["action"]
        name = (p.get("name") or "").strip()
        opt = dict(p.get("params") or {})

        if action == "help":
            return servers_mod.help_spec()

        if action == "list":
            active = self.rpc.target_info() if hasattr(self.rpc, "target_info") else {
                "name": getattr(self.rpc, "server_name", "local"),
                "host": self.rpc.host,
                "port": self.rpc.port,
                "address": self.rpc.address,
            }
            return {
                "active": active,
                "servers_file": str(servers_mod.servers_file()),
                "servers": servers_mod.list_servers(),
            }

        if action == "get":
            if not name:
                raise ValueError("action='get' requires 'name'.")
            spec = servers_mod.get_server(name)
            if spec is None:
                raise KeyError(f"Unknown server '{name}'. Configured: {[s['name'] for s in servers_mod.list_servers()]}")
            return spec

        if action == "save":
            old_name = opt.pop("old_name", None)
            if isinstance(opt.get("spec"), dict):
                spec = dict(opt["spec"])
                if name and not spec.get("name"):
                    spec["name"] = name
            else:
                spec_name = name or str(opt.pop("name", "")).strip()
                if not spec_name:
                    raise ValueError("action='save' requires 'name'.")
                opt.pop("name", None)
                spec = servers_mod.build_server_spec(name=spec_name, **opt)
            saved = servers_mod.upsert_server(spec, old_name=old_name)
            return {"saved": True, "servers_file": str(servers_mod.servers_file()), "server": saved}

        if action == "delete":
            if not name:
                raise ValueError("action='delete' requires 'name'.")
            removed = servers_mod.delete_server(name)
            return {"deleted": removed, "name": name}

        def _active_kwargs() -> tuple[Any, dict[str, Any]]:
            if name:
                return name, {}
            spec = getattr(self.rpc, "_server_spec", None)
            if spec is not None:
                return spec, {}
            return None, {
                "host": self.rpc.host,
                "port": self.rpc.port,
                "api_key": getattr(self.rpc, "api_key", ""),
            }

        if action == "status":
            target, kw = _active_kwargs()
            return servers_mod.server_status(
                target, timeout=float(opt.get("timeout", 3.0)), **kw,
            )

        if action == "connect":
            if not name:
                raise ValueError("action='connect' requires 'name'.")
            auto_start = bool(opt.get("auto_start", True))
            if hasattr(self.rpc, "use_server"):
                return self.rpc.use_server(name, auto_start=auto_start)
            conn = servers_mod.connect_server(name, auto_start=auto_start)
            self.rpc.host = conn["host"]
            self.rpc.port = int(conn["port"])
            if hasattr(self.rpc, "api_key"):
                self.rpc.api_key = conn.get("api_key", "")
            return {"connected": True, "name": conn["name"], "host": conn["host"], "port": conn["port"]}

        if action == "disconnect":
            target_name = name or getattr(self.rpc, "server_name", "local")
            return servers_mod.disconnect_server(target_name)

        if action == "spawn":
            target, kw = _active_kwargs()
            return servers_mod.spawn_server(
                target,
                python=str(opt.get("python") or ""),
                assets=str(opt.get("assets") or ""),
                force_respawn=bool(opt.get("force_respawn", False)),
                timeout=float(opt.get("timeout", 20.0)),
                **kw,
            )

        if action == "kill":
            target, kw = _active_kwargs()
            return servers_mod.kill_server(
                target,
                force=bool(opt.get("force", False)),
                timeout=float(opt.get("timeout", 8.0)),
                **kw,
            )

        if action == "respawn":
            target, kw = _active_kwargs()
            return servers_mod.respawn_server(
                target,
                force=bool(opt.get("force", True)),
                python=str(opt.get("python") or ""),
                assets=str(opt.get("assets") or ""),
                timeout=float(opt.get("timeout", 20.0)),
                **kw,
            )

        if action in ("install", "sync"):
            if not name:
                raise ValueError(f"action='{action}' requires 'name'.")
            def _on_step(idx: int, total: int, label: str, _cmd: list[str]):
                if progress_cb is not None:
                    progress_cb(float(idx), float(total), label)
            if action == "install":
                return servers_mod.install_remote(
                    name,
                    method=opt.get("method"),
                    create_venv=opt.get("create_venv"),
                    python_path=opt.get("python_path"),
                    pip_install=opt.get("pip_install"),
                    extras=opt.get("extras"),
                    git_url=opt.get("git_url"),
                    on_step=_on_step if progress_cb else None,
                    timeout=float(opt.get("timeout", 900.0)),
                )
            return servers_mod.sync_remote(
                name,
                method=str(opt.get("method") or "rsync"),
                on_step=_on_step if progress_cb else None,
                timeout=float(opt.get("timeout", 300.0)),
            )

        raise ValueError(f"Unknown servers action '{action}'")

    def _tool_commands(self, p: dict, progress_cb=None) -> Any:
        action = p["action"]
        if action == "namespaces":
            if self.rpc.is_listening():
                entries = self.rpc.call("rpc.list", auto_start=False)
                grouped: dict[str, int] = {}
                for e in entries:
                    ns = e["name"].split(".", 1)[0]
                    grouped[ns] = grouped.get(ns, 0) + 1
                reg_meta = self._get_registry().list_commands()
                return [
                    {"namespace": ns, "methods": count,
                     "description": (reg_meta.get(ns) or {}).get("description", "")}
                    for ns, count in sorted(grouped.items())
                ]
            reg_meta = self._get_registry().list_commands()
            return [{"namespace": ns, "description": info.get("description", ""),
                     "filepath": info.get("filepath")} for ns, info in sorted(reg_meta.items())]

        if action == "list":
            ns = p.get("namespace")
            needle = (p.get("query") or "").lower().strip()
            entries = self.rpc.call("rpc.list")
            out = []
            for e in entries:
                ename = e["name"]
                if ns and not (ename == ns or ename.startswith(f"{ns}.")):
                    continue
                if needle and needle not in ename.lower() and needle not in (e.get("doc") or "").lower():
                    continue
                out.append(e)
            total = len(out)
            offset = max(0, int(p.get("offset") or 0))
            limit = int(p.get("limit") if p.get("limit") is not None else 40)
            sliced = out[offset : offset + limit] if limit > 0 else out[offset:]
            if total > len(sliced) or offset > 0:
                return {"total": total, "offset": offset, "shown": len(sliced), "commands": sliced,
                        "hint": "Pass `query` to filter or `offset`/`limit` to page."}
            return sliced

        if action == "inspect":
            raw_method = p.get("method") or ""
            ns = p.get("namespace")
            if "." in raw_method and not ns:
                ns, raw_method = raw_method.split(".", 1)
            if not ns:
                raise ValueError("Provide 'namespace' or 'namespace.method'")
            cmd_cls = self._get_registry().get_commands(ns)
            if raw_method:
                resolved = cmd_cls.aliases.get(raw_method, raw_method)
                return {"namespace": ns, **cmd_cls.method_spec(resolved)}
            return {"namespace": ns, "description": cmd_cls.description, "methods": cmd_cls.methods_schema()}

        if action == "call":
            raw_method = p.get("method") or ""
            ns = p.get("namespace")
            full = raw_method if "." in raw_method else (f"{ns}.{raw_method}" if ns else raw_method)
            if not full:
                raise ValueError("action='call' requires 'method' (e.g. 'runs.list')")
            call_params = dict(p.get("params") or {})
            defaulted_ro = False
            if full == "mdat.open" and "readonly" not in call_params and not call_params.get("create"):
                call_params["readonly"] = True
                defaulted_ro = True
            events: list[dict] = []

            def _on_event(ev: str, data: Any):
                events.append({"event": ev, "data": data})
                if progress_cb is not None:
                    progress_cb(float(len(events)), None, f"{ev}: {str(data)[:160]}")

            res = self.rpc.call(
                full, call_params,
                timeout=float(p.get("timeout") or 120.0),
                on_event=_on_event if progress_cb else None,
            )
            if defaulted_ro:
                res = {"result": res, "note": "MCP defaulted readonly=True for mdat.open; pass readonly=False for write access."}
            if any(p.get(k) is not None for k in ("select", "prefix", "fields", "limit")) or p.get("offset"):
                res = project_result(
                    res,
                    select=p.get("select"),
                    prefix=p.get("prefix"),
                    fields=p.get("fields"),
                    limit=p.get("limit"),
                    offset=int(p.get("offset") or 0),
                )
            return res
        raise ValueError(f"Unknown commands action '{action}'")

    def _tool_registry(self, p: dict, **_kw) -> Any:
        action = p["action"]
        reg = self._get_registry()
        if action == "rescan":
            reg.populate_registry()
            return {"rescanned": True, "categories": sorted(reg.registry.keys())}
        if action == "categories":
            if self.rpc.is_listening():
                return self.rpc.call("reg.categories", auto_start=False)
            info = reg.get_registry_info(include_implementations=False)
            return [{"category": k, "default": v["default_variant"],
                     "variants": sorted(v["variants"])} for k, v in sorted(info.items())]
        if action == "inspect":
            return reg.get_registry_info(
                category=p.get("category"), variant=p.get("variant"), relative_filepath=True,
            )
        if action == "search":
            needle = (p.get("query") or "").lower().strip()
            info = reg.get_registry_info(category=p.get("category"), relative_filepath=True)
            hits = []
            for cat, cdata in sorted(info.items()):
                for var, vdata in sorted(cdata.get("variants", {}).items()):
                    impls = vdata.get("implementations") or {}
                    defn = vdata.get("definition")
                    hay = f"{cat} {var} {' '.join(impls.keys())} {(defn or {}).get('pkgname', '')}".lower()
                    if not needle or needle in hay:
                        hits.append({
                            "category": cat, "variant": var,
                            "definition": defn, "implementations": impls,
                        })
            return hits
        raise ValueError(f"Unknown registry action '{action}'")

    def _tool_definition(self, p: dict, **_kw) -> Any:
        reg = self._get_registry()
        category = p["category"]
        cat = reg.registry.get(category)
        if cat is None:
            raise ValueError(f"Unknown category '{category}'. Available: {sorted(reg.registry.keys())}")
        variant = p.get("variant") or cat.default_variant
        vobj = cat.variants.get(variant) if variant else None
        if vobj is None or not vobj.definition:
            avail = sorted(k for k, v in cat.variants.items() if v.definition)
            raise ValueError(f"No dataclass for {category}.{variant}. Available variants: {avail}")
        ast_info = reg.ast_dataclass_fields(vobj.definition)
        if ast_info is None:
            raise RuntimeError(f"Could not parse AST fields for {vobj.definition}")
        filepath = reg._get_filepath(vobj.definition, relative=True)
        lines = reg.class_lines.get(vobj.definition) or (None, None)
        out: dict[str, Any] = {
            "category": category,
            "variant": variant,
            "is_multi": bool(cat.is_multi),
            "dataclass": vobj.definition,
            "filepath": str(filepath) if filepath else None,
            "line_start": lines[0],
            "line_end": lines[1],
            "doc": ast_info["doc"],
            "fields": ast_info["fields"],
        }
        if p.get("yaml_skeleton"):
            out["yaml_skeleton"] = _yaml_skeleton(category, variant, ast_info["fields"], bool(cat.is_multi))
        return out

    def _tool_config(self, p: dict, **_kw) -> Any:
        action = p["action"]
        if action == "read":
            return self.rpc.call("config.read", {"path": p["path"]})
        if action == "sections":
            return self.rpc.call("config.sections")
        if action == "new":
            return self.rpc.call("config.new", {
                "path": p["path"], "sections": p.get("sections"), "base": p.get("base"),
            })
        if action == "save":
            return self.rpc.call("config.save", {
                "path": p["path"], "overrides": p.get("overrides") or [], "target": p.get("target"),
            })
        if action == "write":
            return self.rpc.call("config.write", {"path": p["path"], "text": p["text"]})
        if action == "derive":
            return self.rpc.call("config.derive", {
                "source": p["path"], "target": p["target"], "overrides": p.get("overrides") or [],
            })
        if action == "sweep_preview":
            cfgs = p.get("configs") or ([p["path"]] if p.get("path") else [])
            return self.rpc.call("train.sweep", {
                "config": cfgs, "overrides": p.get("overrides"), "sweep": p.get("sweep"),
            })
        raise ValueError(f"Unknown config action '{action}'")

    def _tool_wizard(self, p: dict, **_kw) -> Any:
        action = p["action"]
        if action == "list":
            return self.rpc.call("wizard.list", {"category": p.get("category")})
        if action == "context":
            return self.rpc.call("wizard.context")
        if action == "schema":
            return self.rpc.call("wizard.schema", {"id": p["id"], "answers": p.get("answers") or {}})
        if action == "next":
            return self.rpc.call("wizard.next", {
                "id": p["id"], "step_id": p["step_id"], "answers": p.get("answers") or {},
            })
        if action == "plan":
            return self.rpc.call("wizard.plan", {"id": p["id"], "answers": p.get("answers") or {}})
        if action == "save_yaml":
            return self.rpc.call("wizard.save_yaml", {
                "id": p["id"], "answers": p.get("answers") or {}, "path": p.get("path"),
            })
        if action == "submit":
            return self.rpc.call("wizard.submit", {"id": p["id"], "answers": p.get("answers") or {}})
        raise ValueError(f"Unknown wizard action '{action}'")

    def _job_snapshot(
        self,
        job_id: str,
        *,
        prefix: Optional[str] = None,
        metric: Optional[str] = None,
        collapse: bool = True,
    ) -> dict[str, Any]:
        job = self.rpc.call("jobs.get", {"id": job_id})
        hb_raw = None
        try:
            hb_raw = self.rpc.call("train.heartbeat", {"id": job_id})
        except Exception:
            hb_raw = None
        if not isinstance(hb_raw, dict):
            return {"job": job, "heartbeat": hb_raw}
        hb_inner = hb_raw.get("heartbeat") if "heartbeat" in hb_raw else hb_raw
        out: dict[str, Any] = {"job": job, "heartbeat": hb_inner}
        if hb_raw.get("saved"):
            out["saved"] = hb_raw["saved"]
        if hb_raw.get("control"):
            out["control"] = hb_raw["control"]
        if hb_raw.get("result"):
            out["control_result"] = compact_control_result(
                hb_raw["result"], prefix=prefix, metric=metric, collapse=collapse,
            )
        return out

    def _tool_jobs(self, p: dict, progress_cb=None) -> Any:
        action = p["action"]
        if action == "list":
            rows = self.rpc.call("jobs.list", {"folder": p.get("folder")}) or []
            if p.get("status"):
                st = str(p["status"]).lower()
                rows = [r for r in rows if str(r.get("status", "")).lower() == st]
            if p.get("kind"):
                kd = str(p["kind"]).lower()
                rows = [r for r in rows if str(r.get("kind", "")).lower() == kd]
            total = len(rows)
            offset = max(0, int(p.get("offset") or 0))
            limit = int(p.get("limit") if p.get("limit") is not None else 20)
            sliced = rows[offset : offset + limit] if limit > 0 else rows[offset:]
            compact = True if p.get("compact") is None else bool(p["compact"])
            if compact:
                sliced = [{k: r.get(k) for k in _COMPACT_JOB_FIELDS if k in r and r.get(k) not in (None, "")}
                          for r in sliced]
            return {
                "total": total, "offset": offset, "shown": len(sliced),
                "jobs": sliced,
                "usage": self.rpc.call("jobs.usage"),
            }
        job_id = p.get("id")
        if not job_id:
            raise ValueError(f"jobs action='{action}' requires 'id'")
        if action == "status":
            collapse = True if p.get("collapse") is None else bool(p["collapse"])
            return self._job_snapshot(
                job_id, prefix=p.get("prefix"), metric=p.get("metric"), collapse=collapse,
            )
        if action == "log":
            raw = self.rpc.call("jobs.log", {"id": job_id, "bytes": int(p.get("bytes") or 32_000)})
            clean = True if p.get("clean") is None else bool(p["clean"])
            raw_text = raw.get("text", "") if isinstance(raw, dict) else str(raw or "")
            if not clean and not p.get("errors_only") and not p.get("grep"):
                return raw
            cleaned = clean_terminal_log(
                raw_text,
                tail_lines=int(p.get("tail_lines") if p.get("tail_lines") is not None else 120),
                errors_only=bool(p.get("errors_only")),
                grep=p.get("grep"),
            )
            return {"id": job_id, **cleaned}
        if action == "kill":
            return self.rpc.call("jobs.kill", {"id": job_id})
        if action == "retry":
            return self.rpc.call("jobs.retry", {"id": job_id})
        if action == "control":
            cmd = p.get("cmd")
            if not cmd:
                raise ValueError("jobs action='control' requires 'cmd'")
            payload: dict[str, Any] = {"id": job_id, "cmd": cmd}
            if cmd == "set":
                payload["field"] = p["field"]
                payload["value"] = p["value"]
            return self.rpc.call("train.command", payload)
        if action == "launch_task":
            return self.rpc.call("train.task", {
                "id": job_id,
                "name": p.get("task_name"),
                "type": p.get("task_type"),
                "fields": p.get("task_fields"),
                "yaml_path": p.get("yaml_path"),
            })
        if action == "watch":
            timeout = max(1.0, float(p.get("timeout") or 30.0))
            interval = max(0.25, float(p.get("poll_interval") or 2.0))
            deadline = time.monotonic() + timeout
            snap = self._job_snapshot(job_id)
            while True:
                job = snap["job"]
                hb = (snap.get("heartbeat") or {}).get("heartbeat") or snap.get("heartbeat") or {}
                if progress_cb is not None:
                    prog_n = job.get("progress_n") if job.get("progress_n") is not None else (job.get("step") or 0)
                    prog_tot = job.get("progress_total")
                    loss = hb.get("loss", job.get("loss"))
                    msg = f"{job.get('status')} {job.get('progress') or ''}".strip()
                    if loss is not None:
                        msg += f" loss={loss:.4f}" if isinstance(loss, (int, float)) else f" loss={loss}"
                    if job.get("eta"):
                        msg += f" eta={job['eta']}"
                    progress_cb(float(prog_n or 0), float(prog_tot) if prog_tot else None, msg)
                if job.get("status") in ("done", "failed", "cancelled", "interrupted"):
                    return {**snap, "terminal": True}
                if time.monotonic() >= deadline:
                    return {**snap, "terminal": False}
                time.sleep(min(interval, max(0.05, deadline - time.monotonic())))
                snap = self._job_snapshot(job_id)
        raise ValueError(f"Unknown jobs action '{action}'")

    def _match_jobs_for_run(self, run_ref: str) -> list[dict[str, Any]]:
        try:
            rows = self.rpc.call("jobs.list") or []
        except Exception:
            return []
        proj, _, rname = run_ref.partition("/")
        base_rname = rname.split("@", 1)[0] if rname else run_ref
        hits = []
        for row in rows:
            if row.get("run") == run_ref or (
                row.get("name") == base_rname and (not proj or row.get("project") == proj)
            ):
                hits.append({k: row.get(k) for k in ("id", "status", "started", "ended", "exit", "failure_reason")
                             if row.get(k) not in (None, "")})
        return hits[:5]

    def _live_heartbeat_for_run(self, run_ref: str, db: Optional[str] = None,
                                matched_jobs: Optional[list[dict[str, Any]]] = None) -> tuple[Any, bool, Optional[float]]:
        """Resolve live heartbeat from runs.status, falling back to an active matched job's heartbeat."""
        try:
            live = self.rpc.call("runs.status", {"run": run_ref, "db": db})
        except Exception:
            live = None
        stale, age = is_stale_heartbeat(live)
        if not stale:
            return live, False, age

        jobs_list = matched_jobs if matched_jobs is not None else self._match_jobs_for_run(run_ref)
        active = next((j for j in jobs_list if str(j.get("status", "")).lower() in ("running", "starting")), None)
        if active:
            try:
                jhb = self.rpc.call("train.heartbeat", {"id": active["id"]})
                inner = jhb.get("heartbeat") if isinstance(jhb, dict) and "heartbeat" in jhb else jhb
                j_stale, j_age = is_stale_heartbeat(inner)
                if not j_stale:
                    return {"source": f"job:{active['id']}", "status": inner}, False, j_age
                if j_age is not None:
                    return {"source": f"job:{active['id']}", "status": inner}, j_stale, j_age
            except Exception:
                pass
        return live, stale, age

    def _annotate_stale_run(self, row: dict[str, Any]) -> dict[str, Any]:
        if str(row.get("status", "")).lower() != "running":
            return row
        out = dict(row)
        _, stale, age = self._live_heartbeat_for_run(row["id"], row.get("db"))
        out["stale_heartbeat"] = stale
        if age is not None:
            out["heartbeat_age_sec"] = age
        return out

    def _tool_monitor(self, p: dict, **_kw) -> Any:
        action = p["action"]
        db = p.get("db")
        if action == "list":
            rows = self.rpc.call("runs.list", {"project": p.get("project"), "run": p.get("run"), "db": db}) or []
            status_f = str(p["status"]).lower() if p.get("status") else None
            if status_f and status_f != "stale":
                rows = [r for r in rows if str(r.get("status", "")).lower() == status_f]
            total = len(rows)
            offset = max(0, int(p.get("offset") or 0))
            limit = int(p.get("limit") if p.get("limit") is not None else 25)
            sliced = rows[offset : offset + limit] if limit > 0 else rows[offset:]
            annotated = [self._annotate_stale_run(r) for r in sliced]
            if status_f == "stale":
                annotated = [r for r in annotated if r.get("stale_heartbeat")]
            return {"total": total, "offset": offset, "shown": len(annotated), "runs": annotated}

        if action == "probes":
            return self.rpc.call("memory.reports", {"root": p.get("project")})

        keys_arg = list(p["keys"]) if p.get("keys") else None
        if p.get("prefix"):
            pref = str(p["prefix"])
            pat = pref if any(c in pref for c in "*?[") else f"{pref}*"
            keys_arg = (keys_arg or []) + [pat]

        if action == "compare":
            runs = p.get("runs") or ([p["run"]] if p.get("run") else [])
            return self.rpc.call("runs.series", {
                "runs": runs, "keys": keys_arg,
                "max_points": int(p.get("max_points") or 60),
                "smooth": p.get("smooth"), "db": db,
            })

        if action == "plot":
            from matformer.utils.presentations.viz_objects import Plot, PlotSeries

            runs = p.get("runs") or ([p["run"]] if p.get("run") else [])
            if not runs:
                raise ValueError("monitor action='plot' requires 'run' or 'runs'")
            plot_keys = list(keys_arg) if keys_arg else []
            if p.get("metric"):
                plot_keys.append(str(p["metric"]))
            if not plot_keys:
                plot_keys = ["train/loss"]
            res = self.rpc.call("runs.series", {
                "runs": runs, "keys": plot_keys,
                "max_points": int(p.get("max_points") or 200),
                "smooth": p.get("smooth"), "db": db,
            }) or {}
            series_map = res.get("series") or {}
            matched_keys = res.get("keys") or []
            single_run = len(series_map) == 1
            single_key = len(matched_keys) == 1
            title = (
                f"{matched_keys[0]} ({next(iter(series_map))})"
                if single_run and single_key
                else (matched_keys[0] if single_key else ", ".join(runs[:3]))
            )
            plot = Plot(
                kind="line",
                title=title,
                x_label=str(res.get("x_axis") or "step"),
                y_label=(matched_keys[0] if single_key else "value"),
                options=({"log_y": True} if p.get("log_y") else {}),
            )
            for run_lbl, kmap in series_map.items():
                for k, pts in (kmap or {}).items():
                    if not pts:
                        continue
                    curve_name = k if single_run else (run_lbl if single_key else f"{run_lbl} · {k}")
                    plot.series.append(PlotSeries(
                        name=curve_name,
                        x=[float(pt[0]) for pt in pts],
                        y=[float(pt[1]) for pt in pts],
                        kind="line",
                    ))
            if not plot.series:
                raise ValueError(f"No series points found for runs={runs} keys={plot_keys}")
            return {
                "plot": plot,
                "runs": list(series_map.keys()),
                "keys": matched_keys,
                "summary": res.get("summary"),
            }

        run = p.get("run")
        if not run:
            raise ValueError(f"monitor action='{action}' requires 'run'")

        if action == "annotate":
            if not p.get("text"):
                raise ValueError("monitor action='annotate' requires 'text'")
            return self.rpc.call("runs.annotate", {
                "run": run,
                "text": p["text"],
                "kind": p.get("kind") or "note",
                "author": p.get("author"),
                "author_kind": p.get("author_kind") or "agent",
                "step": p.get("step"),
                "epoch": p.get("epoch"),
                "tags": p.get("tags"),
                "db": db,
            })

        if action == "annotations":
            rows = self.rpc.call("runs.annotations", {
                "run": run,
                "kind": p.get("kind"),
                "author_kind": p.get("author_kind"),
                "limit": int(p.get("limit") if p.get("limit") is not None else 100),
                "db": db,
            }) or []
            return {"run": run, "count": len(rows), "annotations": rows}

        if action == "delete_annotation":
            if p.get("annotation_id") is None:
                raise ValueError("monitor action='delete_annotation' requires 'annotation_id'")
            return self.rpc.call("runs.delete_annotation", {
                "run": run, "annotation_id": int(p["annotation_id"]), "db": db,
            })

        if action == "metrics":
            if p.get("list_keys"):
                res = self.rpc.call("runs.series", {"runs": [run], "keys": keys_arg, "max_points": 1, "db": db})
                all_keys = res.get("keys") if isinstance(res, dict) else []
                collapse = True if p.get("collapse") is None else bool(p["collapse"])
                return {"run": run, **group_metric_keys(all_keys or [], collapse=collapse)}
            return self.rpc.call("runs.series", {
                "runs": [run], "keys": keys_arg,
                "max_points": int(p.get("max_points") or 60),
                "smooth": p.get("smooth"), "db": db,
            })

        if action == "tasks":
            raw_tasks = self.rpc.call("runs.tasks", {
                "run": run, "task": p.get("task"), "phase": p.get("phase"), "db": db,
            }) or []
            compact = True if p.get("compact") is None else bool(p["compact"])
            collapse = True if p.get("collapse") is None else bool(p["collapse"])
            return summarize_task_runs(
                raw_tasks,
                limit=int(p.get("limit") if p.get("limit") is not None else 10),
                last_only=bool(p.get("last_only")),
                prefix=p.get("prefix"),
                metric=p.get("metric"),
                compact=compact,
                collapse=collapse,
            )

        if action == "snapshot":
            run_row = None
            try:
                candidates = self.rpc.call("runs.list", {"db": db}) or []
                run_row = next((r for r in candidates if r.get("id") == run), None)
            except Exception:
                run_row = None

            cfg = self.rpc.call("runs.config", {"run": run, "db": db})
            series_keys = keys_arg or list(_CORE_SNAPSHOT_KEYS)
            series = self.rpc.call("runs.series", {
                "runs": [run], "keys": series_keys,
                "max_points": int(p.get("max_points") or 40), "db": db,
            })
            raw_tasks = self.rpc.call("runs.tasks", {"run": run, "db": db}) or []
            matched_jobs = self._match_jobs_for_run(run)

            run_status = str((run_row or {}).get("status") or "").lower()
            has_active_job = any(str(j.get("status", "")).lower() in ("running", "starting") for j in matched_jobs)
            if run_status == "running" or (not run_status and has_active_job):
                live, stale, age = self._live_heartbeat_for_run(run, db, matched_jobs=matched_jobs)
            else:
                try:
                    live = self.rpc.call("runs.status", {"run": run, "db": db})
                except Exception:
                    live = None
                stale, age = False, None

            # Detect silent step deduplication (merged executions sharing project/name/version)
            dup_warning = None
            matched_keys = (series.get("keys") or []) if isinstance(series, dict) else []
            probe_key = next((k for k in ("train/loss", "lr0") if k in matched_keys),
                             matched_keys[0] if matched_keys else None)
            if probe_key:
                try:
                    raw_m = self.rpc.call("runs.metrics", {"run": run, "keys": [probe_key], "db": db})
                    raw_pts = (raw_m or {}).get(probe_key) or []
                    unique_steps = len({pt[0] for pt in raw_pts if isinstance(pt, (list, tuple)) and pt})
                    if len(raw_pts) > unique_steps > 0:
                        dup_warning = (
                            f"Detected {len(raw_pts)} raw metric rows for {unique_steps} unique steps "
                            f"on '{probe_key}' — multiple executions likely merged into one RunDB row. "
                            "Series values keep the latest value per step; elapsed may span across executions."
                        )
                except Exception:
                    pass

            # Compact series on wide multiprobe runs when caller did not request specific keys
            series_out: Any = series
            if not keys_arg and isinstance(series, dict) and len(matched_keys) > 12:
                raw_sum = (series.get("summary") or {}).get(run, series.get("summary"))
                if isinstance(raw_sum, dict) and len(raw_sum) > 20:
                    shown_keys = sorted(raw_sum.keys())[:20]
                    raw_sum = {k: raw_sum[k] for k in shown_keys}
                series_out = {
                    "compacted": True,
                    "key_groups": group_metric_keys(matched_keys),
                    "summary_sample": raw_sum,
                    "hint": f"{len(matched_keys)} keys matched core patterns; pass `keys` or `prefix` to monitor(action='metrics') for full series.",
                }

            anns = []
            try:
                anns = self.rpc.call("runs.annotations", {"run": run, "limit": 50, "db": db}) or []
            except Exception:
                anns = []
            if anns:
                key_anns = [a for a in anns if a.get("kind") in ("before_training", "after_training")]
                tail_anns = [a for a in anns[-6:] if a not in key_anns]
                shown_anns = key_anns + tail_anns
            else:
                shown_anns = []

            out: dict[str, Any] = {
                "run": run_row or {"id": run},
                "live_status": live,
                "stale_heartbeat": stale,
                "heartbeat_age_sec": age,
                "matched_jobs": matched_jobs,
                "annotations": {"total": len(anns), "items": shown_anns},
                "tasks": summarize_task_runs(raw_tasks, limit=3, compact=True, max_summary_keys=25),
                "series": series_out,
            }
            if p.get("include_config"):
                out["config"] = cfg
            else:
                out["key_params"] = pick_key_params(cfg)
                out["config_total_keys"] = len(cfg) if isinstance(cfg, dict) else 0
            if dup_warning:
                out["duplicate_steps_warning"] = dup_warning
            out["note"] = (
                f"Series filtered to {series_keys}. Pass include_config=true for all parameters, "
                f"or use monitor(action='metrics', run='{run}', list_keys=true) for all metric key groups."
            )
            return out
        raise ValueError(f"Unknown monitor action '{action}'")

    def _tool_memory(self, p: dict, **_kw) -> Any:
        action = p["action"]
        ns = p.get("namespace") or "default"
        if action == "list":
            return self.memory.list()
        if action == "read":
            return self.memory.read(ns, key=p.get("key"), last_notes=p.get("last_notes"))
        if action == "write":
            return self.memory.write(ns, key=p.get("key"), value=p.get("value"),
                                     state=p.get("state"), status=p.get("status"))
        if action == "append":
            return self.memory.append(ns, note=p["note"], tags=p.get("tags"), status=p.get("status"))
        if action == "delete":
            return self.memory.delete(ns, key=p.get("key"), note_id=p.get("note_id"))
        if action == "search":
            return self.memory.search(p["query"], namespace=p.get("namespace"))
        raise ValueError(f"Unknown memory action '{action}'")

    def _tool_docs(self, p: dict, **_kw) -> Any:
        action = p["action"]
        docs_root = self.repo / "documentation" / "src"
        if action == "index":
            nav_path = self.repo / "documentation" / "nav.yaml"
            nav = yaml.safe_load(nav_path.read_text(encoding="utf-8")) if nav_path.is_file() else {}
            pages = [str(f.relative_to(docs_root)) for f in sorted(docs_root.rglob("*.md"))
                     if f.stat().st_size > 0] if docs_root.is_dir() else []
            return {"nav": nav, "non_empty_pages": pages}
        if action == "agents":
            agents_dir = self.repo / "agents"
            files = []
            for base in (self.repo / "agents_new.md",):
                if base.is_file():
                    files.append({"path": base.name, "bytes": base.stat().st_size})
            if agents_dir.is_dir():
                for f in sorted(agents_dir.rglob("*.md")):
                    files.append({"path": str(f.relative_to(self.repo)), "bytes": f.stat().st_size})
            return {"files": files}
        if action == "read":
            raw = (p.get("path") or "").strip()
            candidates = [
                docs_root / raw,
                docs_root / f"{raw}.md",
                self.repo / raw,
                self.repo / "agents" / raw,
            ]
            for c in candidates:
                resolved = c.resolve()
                try:
                    resolved.relative_to(self.repo)
                except ValueError:
                    continue
                if resolved.is_file():
                    return {"path": str(resolved.relative_to(self.repo)),
                            "content": resolved.read_text(encoding="utf-8", errors="replace")}
            raise FileNotFoundError(f"Doc/agent file not found: '{raw}'")
        if action == "search":
            pat = re.compile(p["query"], re.IGNORECASE)
            hits = []
            for folder in (docs_root, self.repo / "agents"):
                if not folder.is_dir():
                    continue
                for f in sorted(folder.rglob("*.md")):
                    for idx, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if pat.search(line):
                            hits.append({"file": str(f.relative_to(self.repo)), "line": idx, "text": line[:200]})
                            if len(hits) >= 60:
                                return hits
            return hits
        raise ValueError(f"Unknown docs action '{action}'")

    def _tool_repo(self, p: dict, **_kw) -> Any:
        action = p["action"]
        limit = max(1, min(500, int(p.get("max_results") or 80)))
        target = self._resolve_repo_path(p.get("path") or ".")

        if action == "ls":
            if not target.is_dir():
                raise NotADirectoryError(str(target))
            rows = []
            for entry in sorted(target.iterdir(), key=lambda e: (not e.is_dir(), e.name)):
                if entry.name in _SKIP_DIRS:
                    continue
                rows.append({
                    "name": entry.name,
                    "kind": "dir" if entry.is_dir() else "file",
                    "size": entry.stat().st_size if entry.is_file() else None,
                })
                if len(rows) >= limit:
                    break
            return {"path": str(target), "entries": rows}

        if action == "read":
            if not target.is_file():
                raise FileNotFoundError(str(target))
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(p.get("start_line") or 1))
            end = min(len(lines), int(p.get("end_line") or (start + 249)))
            numbered = "\n".join(f"{i:4d} | {lines[i - 1]}" for i in range(start, end + 1))
            return {"path": str(target), "total_lines": len(lines),
                    "start_line": start, "end_line": end, "content": numbered}

        if action == "glob":
            pat = p.get("pattern") or "*"
            out = []
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
                for fname in sorted(files):
                    rel = str((Path(root) / fname).relative_to(target))
                    if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fname, pat):
                        out.append(rel)
                        if len(out) >= limit:
                            return out
            return out

        if action == "grep":
            pat = re.compile(p["pattern"])
            file_glob = p.get("file_glob")
            hits = []
            files_iter = [target] if target.is_file() else (
                Path(root) / f
                for root, dirs, files in os.walk(target)
                for _ in (dirs.__setitem__(slice(None), sorted(d for d in dirs if d not in _SKIP_DIRS)),)
                for f in sorted(files)
                if not file_glob or fnmatch.fnmatch(f, file_glob)
            )
            for fp in files_iter:
                try:
                    if fp.stat().st_size > 2 * 1024 * 1024:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if pat.search(line):
                        rel = str(fp.relative_to(self.repo)) if fp.is_relative_to(self.repo) else str(fp)
                        hits.append({"file": rel, "line": idx, "text": line[:200]})
                        if len(hits) >= limit:
                            return hits
            return hits
        raise ValueError(f"Unknown repo action '{action}'")

    def _tool_convert_adapter_prompt(self, p: dict, **_kw) -> Any:
        import importlib.util
        mod_path = self.repo / "tests" / "external_model_loading" / "convertion_prompt_generator.py"
        if not mod_path.is_file():
            raise FileNotFoundError(f"Missing {mod_path}")
        spec = importlib.util.spec_from_file_location("_mf_conv_prompt", mod_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        model_id = p["model_id"]
        result = mod.build_prompt(model_id)
        if result is None:
            return {"model_id": model_id, "status": "already_exists",
                    "msg": "Adapter YAML already exists in matformer/loading/adapters/huggingface/."}
        return {"model_id": model_id, "status": "generated", "prompt": result}

    # ── MCP Resources ──────────────────────────────────────────────────────────

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {"uri": "matformer://instructions", "name": "Agent Onboarding Guide",
             "description": "agents_new.md scope & usage instructions", "mimeType": "text/markdown"},
            {"uri": "matformer://docs/index", "name": "Documentation Index",
             "description": "Navigation index of documentation/src", "mimeType": "application/json"},
            {"uri": "matformer://registry", "name": "Registry Categories",
             "description": "All registered Matformer categories and variants", "mimeType": "application/json"},
            {"uri": "matformer://jobs", "name": "Job Queue",
             "description": "Live job queue and GPU/CPU usage", "mimeType": "application/json"},
            {"uri": "matformer://memory", "name": "Agent Memory Index",
             "description": "All persistent agent memory namespaces", "mimeType": "application/json"},
        ]

    def list_resource_templates(self) -> list[dict[str, Any]]:
        return [
            {"uriTemplate": "matformer://docs/{path}", "name": "Documentation Page", "mimeType": "text/markdown"},
            {"uriTemplate": "matformer://agents/{path}", "name": "Agent Guide / Skill", "mimeType": "text/markdown"},
            {"uriTemplate": "matformer://registry/{category}", "name": "Registry Category", "mimeType": "application/json"},
            {"uriTemplate": "matformer://definition/{category}/{variant}", "name": "Config Dataclass", "mimeType": "application/json"},
            {"uriTemplate": "matformer://jobs/{job_id}", "name": "Job Status & Heartbeat", "mimeType": "application/json"},
            {"uriTemplate": "matformer://runs/{run_id}", "name": "Run Snapshot", "mimeType": "application/json"},
            {"uriTemplate": "matformer://memory/{namespace}", "name": "Agent Memory Notebook", "mimeType": "application/json"},
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if not uri.startswith("matformer://"):
            raise ValueError(f"Unsupported resource URI: {uri}")
        path = uri[len("matformer://"):].strip("/")
        head, _, tail = path.partition("/")
        if head == "instructions":
            text = self.instructions() or (self.repo / "agents_new.md").read_text(encoding="utf-8")
            return {"uri": uri, "mimeType": "text/markdown", "text": text}
        if head == "docs":
            if not tail or tail == "index":
                data = self._tool_docs({"action": "index"})
                return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
            data = self._tool_docs({"action": "read", "path": tail})
            return {"uri": uri, "mimeType": "text/markdown", "text": data["content"]}
        if head == "agents":
            data = self._tool_docs({"action": "read", "path": f"agents/{tail}"})
            return {"uri": uri, "mimeType": "text/markdown", "text": data["content"]}
        if head == "registry":
            data = (self._tool_registry({"action": "inspect", "category": tail})
                    if tail else self._tool_registry({"action": "categories"}))
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2, default=str)}
        if head == "definition":
            cat, _, var = tail.partition("/")
            data = self._tool_definition({"category": cat, "variant": var or None, "yaml_skeleton": True})
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2, default=str)}
        if head == "jobs":
            data = (self._tool_jobs({"action": "status", "id": tail})
                    if tail else self._tool_jobs({"action": "list"}))
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2, default=str)}
        if head == "runs":
            data = (self._tool_monitor({"action": "snapshot", "run": tail})
                    if tail else self._tool_monitor({"action": "list"}))
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2, default=str)}
        if head == "memory":
            data = (self.memory.read(tail) if tail else self.memory.list())
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2, default=str)}
        raise ValueError(f"Unknown resource URI: {uri}")

    # ── MCP Prompts ────────────────────────────────────────────────────────────

    def list_prompts(self) -> list[dict[str, Any]]:
        return [
            {"name": "welcome", "description": "Matformer agent onboarding guide (agents_new.md).", "arguments": []},
            {"name": "monitor-training",
             "description": "Stateless training supervisor loop: check memory, inspect heartbeat & RunDB metrics, optionally trigger diagnostic tasks or Control interventions, persist notes.",
             "arguments": [{"name": "job_id", "description": "Job ID to supervise", "required": True},
                           {"name": "run", "description": "Optional RunDB run ref (project/run)", "required": False}]},
            {"name": "configure-experiment",
             "description": "Build a valid Matformer YAML config by inspecting dataclasses first and verifying sweeps.",
             "arguments": [{"name": "goal", "description": "What you want to train or evaluate", "required": True}]},
            {"name": "interpretability-study",
             "description": "Plan an interpretability experiment using Sockets, Plugins, VirtualModels, SAEs, Steering, or Vectors.",
             "arguments": [{"name": "goal", "description": "Interpretability research question", "required": True}]},
        ]

    def get_prompt(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "welcome":
            text = self.instructions() or (self.repo / "agents_new.md").read_text(encoding="utf-8")
        elif name == "monitor-training":
            jid = args.get("job_id", "<job_id>")
            run = args.get("run", "")
            text = (
                f"Supervise Matformer training job `{jid}` (stateless check-in):\n"
                f"1. Call `memory(action='read', namespace='{run or jid}')` to recall prior baselines, thresholds, and notes.\n"
                f"2. Call `jobs(action='status', id='{jid}')` to inspect step, progress, loss, LR, GPU memory, and last control_result.\n"
                f"3. Call `monitor(action='snapshot', run='{run or '<run_ref>'}')` for downsampled metric curves and task summaries.\n"
                f"4. If anomalies appear (loss spike, plateau, NaN, grad explosion), trigger a live diagnostic without stopping training:\n"
                f"   `jobs(action='launch_task', id='{jid}', task_type='static_model_analysis')` or `activation_analysis`.\n"
                f"5. Intervene only if justified via `jobs(action='control', id='{jid}', cmd='set'|'pause'|'save_and_stop', ...)`.\n"
                f"6. Persist your updated observations & next check criteria with `memory(action='append', ...)`."
            )
        elif name == "configure-experiment":
            text = (
                f"Configure a Matformer experiment for: {args.get('goal', '')}\n"
                "1. Call `definition(category=..., yaml_skeleton=True)` for every section you plan to write (never guess field names).\n"
                "2. Check `wizard(action='list')` to see if an existing wizard already covers the workflow.\n"
                "3. Write/save the YAML with `config(action='write'|'save')` and verify with `config(action='sweep_preview')` before launching."
            )
        elif name == "interpretability-study":
            text = (
                f"Design a Matformer interpretability study for: {args.get('goal', '')}\n"
                "1. Inspect existing plugins/tasks via `registry(action='inspect', category='plugin')` and `commands(action='namespaces')`.\n"
                "2. Prefer Matformer sockets/plugins, VirtualModel activation stores (`store.*`, `collect.*`), `vectors.*`, `steer.*`, and `sae.*` over raw PyTorch hooks.\n"
                "3. Use `docs(action='read', path='components/plugins')` and `components/virtual-models` when designing custom modules."
            )
        else:
            raise ValueError(f"Unknown prompt '{name}'")
        return {"description": name, "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}

    # ── MCP Tasks mapped onto Matformer's Job Queue (2025-11-25 & 2026-07-28) ─

    def _job_to_mcp_task(self, job: dict[str, Any], hb: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        raw_status = str(job.get("status") or "queued")
        hb_inner = (hb or {}).get("heartbeat") if isinstance(hb, dict) else None
        if not isinstance(hb_inner, dict):
            hb_inner = hb if isinstance(hb, dict) else {}
        mcp_status = _JOB_TO_MCP_STATUS.get(raw_status, "working")
        if mcp_status == "working" and hb_inner.get("paused"):
            mcp_status = "input_required"

        parts = [f"{job.get('kind', 'job')} '{job.get('name', job.get('id'))}' [{raw_status}]"]
        if job.get("progress"):
            parts.append(str(job["progress"]))
        if hb_inner.get("loss") is not None:
            parts.append(f"loss={hb_inner['loss']:.4f}" if isinstance(hb_inner["loss"], (int, float)) else f"loss={hb_inner['loss']}")
        if job.get("eta"):
            parts.append(f"eta={job['eta']}")
        if job.get("failure_reason"):
            parts.append(f"error={job['failure_reason']}")

        now = datetime.now().isoformat(timespec="seconds") + "Z"
        return {
            "taskId": job["id"],
            "status": mcp_status,
            "statusMessage": " | ".join(parts),
            "createdAt": job.get("created") or now,
            "lastUpdatedAt": job.get("updated") or now,
            "ttl": None,
            "pollInterval": 5000 if mcp_status not in _TERMINAL_MCP_STATUSES else None,
        }

    def create_task(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a job-spawning tool as an MCP Task and return CreateTaskResult."""
        res = self.call_tool(tool_name, args)
        job_id = None
        if isinstance(res, dict):
            job_id = res.get("run") or res.get("id") or (res.get("jobs") or [None])[0]
        if not job_id:
            raise ValueError(f"Tool '{tool_name}' did not queue a Matformer job (returned: {res})")
        snap = self._job_snapshot(str(job_id))
        task = self._job_to_mcp_task(snap["job"], snap.get("heartbeat"))
        return {
            "task": task,
            "_meta": {
                "io.modelcontextprotocol/model-immediate-response": (
                    f"Queued Matformer job '{job_id}' ({task['statusMessage']}). "
                    "Poll with tasks/get or jobs(action='status'), send live Control commands via tasks/update or jobs(action='control')."
                )
            },
        }

    def get_task(self, task_id: str) -> dict[str, Any]:
        snap = self._job_snapshot(task_id)
        return self._job_to_mcp_task(snap["job"], snap.get("heartbeat"))

    def list_tasks(self) -> dict[str, Any]:
        rows = self.rpc.call("jobs.list")
        return {"tasks": [self._job_to_mcp_task(row) for row in rows]}

    def cancel_task(self, task_id: str) -> dict[str, Any]:
        self.rpc.call("jobs.kill", {"id": task_id})
        return self.get_task(task_id)

    def update_task(self, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """MCP 2026-07-28 tasks/update -> forward live Control command or ad-hoc task."""
        cmd = payload.get("cmd") or payload.get("action")
        if cmd == "task":
            self._tool_jobs({
                "action": "launch_task", "id": task_id,
                "task_type": payload.get("type") or payload.get("task_type"),
                "task_name": payload.get("name") or payload.get("task_name"),
                "task_fields": payload.get("fields") or payload.get("task_fields"),
                "yaml_path": payload.get("yaml_path"),
            })
        elif cmd:
            self._tool_jobs({
                "action": "control", "id": task_id, "cmd": cmd,
                "field": payload.get("field"), "value": payload.get("value"),
            })
        return self.get_task(task_id)

    def task_result(self, task_id: str) -> dict[str, Any]:
        snap = self._job_snapshot(task_id)
        log = None
        try:
            log = self.rpc.call("jobs.log", {"id": task_id, "bytes": 8000})
        except Exception:
            pass
        is_err = snap["job"].get("status") == "failed"
        payload = {**snap, "log_tail": log}
        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}],
            "isError": is_err,
            "_meta": {"io.modelcontextprotocol/related-task": {"taskId": task_id}},
        }
