import csv
import inspect
import itertools
import json
import os
import queue
import random
import re
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator as AbcIterator
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from matformer.data.streaming_dataset import StreamingIterableDataset
from matformer.dataclasses.data_dataclasses import DataConfig
from matformer.utils.env_variables import GENERATIVE_THREAD_QUEUE
from matformer.matformer_tokenizers import MatformerTokenizer


_UNSET = object()
GENERATIVE_ENGINES: Dict[str, Callable] = {}
_PROLOG_LOCK = threading.RLock()


class _PrologThread:
    """Single persistent thread owning the SWI-Prolog / janus_swi engine for this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._janus: Any = None

    def _ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="matformer-prolog", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            fn, reply = self._queue.get()
            try:
                if self._janus is None:
                    import janus_swi as janus
                    self._janus = janus
                res = fn(self._janus)
                reply.put((True, res))
            except BaseException as exc:
                reply.put((False, exc))

    def call(self, fn: Callable[[Any], Any]) -> Any:
        self._ensure_started()
        if threading.current_thread() is self._thread:
            if self._janus is None:
                import janus_swi as janus
                self._janus = janus
            return fn(self._janus)
        reply: "queue.Queue" = queue.Queue(maxsize=1)
        self._queue.put((fn, reply))
        ok, val = reply.get()
        if not ok:
            raise val
        return val


_PROLOG_THREAD = _PrologThread()


def _prolog_exec(fn: Callable[[Any], Any]) -> Any:
    return _PROLOG_THREAD.call(fn)


class _IsolatedPrologProcess:
    """Persistent auto-restarting child process for server-side Prolog RPCs.
    Keeps SWI-Prolog warm across GUI calls while preventing native crashes from killing the server."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

    def _kill_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _ensure_locked(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._kill_locked()
        env = dict(os.environ)
        env["MATFORMER_SERVER"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "matformer.data.generative_dataset", "--prolog-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        return self._proc

    def call(self, op: str, payload: Dict[str, Any]) -> Any:
        with self._lock:
            proc = self._ensure_locked()
            req = json.dumps({"op": op, "payload": payload}, ensure_ascii=False)
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(req + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except (BrokenPipeError, OSError):
                line = ""
            if not line:
                rc = proc.poll()
                if rc is None:
                    try:
                        rc = proc.wait(timeout=1.0)
                    except Exception:
                        rc = None
                err_tail = ""
                try:
                    if proc.stderr is not None:
                        err_tail = proc.stderr.read().strip()[-800:]
                except Exception:
                    pass
                self._kill_locked()
                detail = f": {err_tail}" if err_tail else ""
                raise RuntimeError(f"Prolog backend worker terminated unexpectedly (exit code {rc}){detail}")
            resp = json.loads(line)
            if not resp.get("ok"):
                err_type = resp.get("error_type") or "RuntimeError"
                msg = resp.get("error") or "Prolog worker error"
                if err_type == "ValueError":
                    raise ValueError(msg)
                if err_type == "FileNotFoundError":
                    raise FileNotFoundError(msg)
                if err_type == "ImportError":
                    raise ImportError(msg)
                raise RuntimeError(msg)
            return resp.get("result")


_ISOLATED_PROLOG = _IsolatedPrologProcess()


def run_prolog_isolated(op: str, payload: Dict[str, Any]) -> Any:
    return _ISOLATED_PROLOG.call(op, payload)


def register_generative_engine(name: str):
    def _decorator(fn: Callable) -> Callable:
        GENERATIVE_ENGINES[name] = fn
        return fn
    return _decorator


def _load_external_data(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not spec:
        return {}
    loaded: Dict[str, Any] = {}
    for name, value in spec.items():
        if isinstance(value, str) and os.path.isfile(value):
            ext = os.path.splitext(value)[1].lower()
            if ext == ".json":
                with open(value, "r", encoding="utf-8") as f:
                    loaded[name] = json.load(f)
            elif ext == ".jsonl":
                with open(value, "r", encoding="utf-8") as f:
                    loaded[name] = [json.loads(line) for line in f if line.strip()]
            elif ext == ".txt":
                with open(value, "r", encoding="utf-8") as f:
                    loaded[name] = [line.strip() for line in f if line.strip()]
            elif ext == ".csv":
                with open(value, "r", encoding="utf-8") as f:
                    loaded[name] = list(csv.DictReader(f))
            else:
                loaded[name] = value
        else:
            loaded[name] = value
    return loaded


def _normalize_record(val: Any, text_column: Optional[str]) -> Dict[str, Any]:
    if isinstance(val, dict):
        return val
    return {text_column or "text": str(val)}


def _read_source(config: DataConfig) -> str:
    if isinstance(config.program, str):
        return config.program
    if config.data_root:
        with open(config.data_root, "r", encoding="utf-8") as f:
            return f.read()
    raise ValueError("GenerativeDataset requires either 'program' or 'data_root'.")


def _coerce_schema_value(raw: str, kind: str, step: Any = None) -> Any:
    if kind in ("multi", "dual_list"):
        return [p.strip() for p in raw.split(",") if p.strip()]
    if kind == "bool":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if kind == "int":
        return int(float(raw))
    if kind == "float":
        return float(raw)
    if kind == "slider":
        is_float = (isinstance(step, float) and not step.is_integer()) or ("." in raw)
        return float(raw) if is_float else int(float(raw))
    if kind == "json":
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def parse_generative_schema(source: str) -> Dict[str, Any]:
    """Parse `% @var` / `# @var` (plus `@title`, `@description`, `@entry`, `@pack`, `@env`) comment annotations."""
    title = ""
    description = ""
    entry = ""
    fields: List[Dict[str, Any]] = []
    defaults: Dict[str, Any] = {}
    packs: List[Dict[str, Any]] = []
    envs: List[Dict[str, Any]] = []
    directive_re = re.compile(r"^\s*(?:%|#)\s*@(\w+)\s*(.*)$")

    def _split_attrs(rest: str):
        try:
            tokens = shlex.split(rest)
        except ValueError:
            tokens = rest.split()
        if not tokens:
            return None, {}
        name = tokens[0]
        attrs: Dict[str, str] = {}
        for tok in tokens[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                attrs[k.strip().lower()] = v
        return name, attrs

    for line in (source or "").splitlines():
        m = directive_re.match(line)
        if not m:
            continue
        tag, rest = m.group(1).lower(), m.group(2).strip()
        if tag == "title":
            title = rest
        elif tag == "description":
            description = rest
        elif tag == "entry":
            entry = rest.split()[0] if rest else ""
        elif tag == "pack" and rest:
            name, attrs = _split_attrs(rest)
            if name:
                packs.append({
                    "name": name,
                    "source": attrs.get("source") or name,
                    "library": attrs.get("library") or name,
                    "doc": attrs.get("doc") or "",
                })
        elif tag == "env" and rest:
            name, attrs = _split_attrs(rest)
            if name:
                envs.append({
                    "var": name,
                    "default": attrs.get("default") or "",
                    "asset_subdir": attrs.get("asset_subdir") or "",
                    "file": attrs.get("file") or "",
                    "doc": attrs.get("doc") or "",
                })
        elif tag == "var" and rest:
            name, attrs = _split_attrs(rest)
            if not name:
                continue
            options = [o.strip() for o in attrs["options"].split(",") if o.strip()] if "options" in attrs else None
            kind = attrs.get("kind") or ("choice" if options else "text")
            field_spec: Dict[str, Any] = {
                "name": name,
                "kind": kind,
                "label": attrs.get("label") or name.replace("_", " ").capitalize(),
            }
            if options is not None:
                field_spec["options"] = options
            if "doc" in attrs:
                field_spec["doc"] = attrs["doc"]
            step_val: Any = None
            for bound in ("min", "max", "step"):
                if bound in attrs:
                    raw_b = attrs[bound]
                    num = float(raw_b) if "." in raw_b else int(raw_b)
                    field_spec[bound] = num
                    if bound == "step":
                        step_val = num
            if "default" in attrs:
                val = _coerce_schema_value(attrs["default"], kind, step=step_val)
                field_spec["default"] = val
                defaults[name] = val
            fields.append(field_spec)

    return {
        "title": title,
        "description": description,
        "entry": entry or "generate",
        "fields": fields,
        "defaults": defaults,
        "packs": packs,
        "envs": envs,
    }


def _prolog_env_store_path() -> str:
    from matformer.utils import env_variables as env
    root = env.assets_root()
    if root:
        return os.path.join(root, "prolog_env.json")
    return os.path.expanduser("~/.config/matformer/prolog_env.json")


def load_prolog_env_overrides() -> Dict[str, str]:
    path = _prolog_env_store_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_prolog_env_override(env_var: str, raw_path: str) -> str:
    from matformer.utils import matformer_assets
    var = (env_var or "").strip()
    if not var:
        raise ValueError("Environment variable name is required.")
    expanded = os.path.abspath(os.path.expanduser(matformer_assets.expand(str(raw_path or "").strip())))
    if not expanded or not os.path.exists(expanded):
        raise FileNotFoundError(f"Path for {var} does not exist: '{expanded}'.")
    os.environ[var] = expanded
    store_path = _prolog_env_store_path()
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    current = load_prolog_env_overrides()
    current[var] = expanded
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)
    return expanded


def _env_path_ready(path: str, required_file: str = "") -> bool:
    if not path or not os.path.exists(path):
        return False
    if required_file:
        return os.path.isfile(os.path.join(path, required_file))
    return True


def apply_prolog_env_directives(envs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from matformer.utils import env_variables as env
    saved = load_prolog_env_overrides()
    assets = env.assets_root() or ""
    results: List[Dict[str, Any]] = []
    for item in envs or []:
        var = item["var"]
        default_path = item.get("default") or ""
        subdir = item.get("asset_subdir") or ""
        req_file = item.get("file") or ""
        asset_candidate = os.path.join(assets, subdir) if (assets and subdir) else ""
        chosen, source, incomplete_dir = "", "missing", ""

        candidates = [
            (os.environ.get(var, "").strip(), "env", False),
            (saved.get(var, ""), "saved", True),
            (asset_candidate, "assets", True),
            (default_path, "default", False),
        ]
        for cand, src_kind, export_env in candidates:
            if not cand:
                continue
            if _env_path_ready(cand, req_file):
                chosen, source = cand, src_kind
                if export_env:
                    os.environ[var] = chosen
                break
            if req_file and os.path.isdir(cand) and not incomplete_dir:
                incomplete_dir = cand

        exists = bool(chosen)
        hint = asset_candidate or default_path
        warning = ""
        if not exists:
            if incomplete_dir and req_file:
                source = "incomplete"
                doc_hint = f" ({item['doc']})" if item.get("doc") else ""
                warning = (
                    f"{var} directory '{incomplete_dir}' exists but is missing required file "
                    f"'{req_file}'{doc_hint}."
                )
            else:
                locs = [p for p in (default_path, asset_candidate) if p]
                warning = (
                    f"Missing {var} ({' / '.join(locs) or 'unset'}). "
                    f"Set {var} via Packs/Env to any readable folder"
                    + (f" (e.g. {asset_candidate} without root)." if asset_candidate else ".")
                )
        results.append({
            "var": var,
            "path": chosen or incomplete_dir or default_path,
            "exists": exists,
            "source": source,
            "default": default_path,
            "asset_hint": hint,
            "file": req_file,
            "doc": item.get("doc") or "",
            "warning": warning,
        })
    return results


def list_installed_prolog_packs(*, isolated: bool = False) -> List[Dict[str, str]]:
    if isolated:
        return run_prolog_isolated("list_packs", {})

    def _run(janus):
        janus.query_once("attach_packs")
        return list(janus.query("pack_property(P, directory(D))"))
    try:
        rows = _prolog_exec(_run)
    except Exception:
        return []
    out, seen = [], set()
    for r in rows:
        name, directory = str(r.get("P", "")), str(r.get("D", ""))
        if name and name not in seen:
            seen.add(name)
            out.append({"name": name, "directory": directory})
    return out


def check_prolog_dependencies(source: str, *, isolated: bool = False) -> Dict[str, Any]:
    if isolated:
        return run_prolog_isolated("check_deps", {"source": source})
    schema = parse_generative_schema(source)
    env_statuses = apply_prolog_env_directives(schema.get("envs") or [])
    pack_statuses: List[Dict[str, Any]] = []
    warnings: List[str] = [e["warning"] for e in env_statuses if e.get("warning")]
    packs = schema.get("packs") or []
    if not packs:
        return {"packs": pack_statuses, "envs": env_statuses, "warnings": warnings}

    def _run(janus):
        janus.query_once("attach_packs")
        found = {}
        for p in packs:
            name = p["name"]
            lib_name = p.get("library") or name
            installed = False
            for cand in dict.fromkeys((lib_name, name)):
                r1 = janus.query_once("atom_string(A, N), exists_source(library(A))", {"N": cand}) or {}
                if r1.get("truth"):
                    installed = True
                    break
            if not installed:
                r2 = janus.query_once("atom_string(A, N), pack_property(A, directory(_))", {"N": name}) or {}
                installed = bool(r2.get("truth"))
            found[name] = installed
        return found

    try:
        installed_map = _prolog_exec(_run)
    except Exception:
        installed_map = {}

    for p in packs:
        name = p["name"]
        installed = bool(installed_map.get(name, False))
        if not installed:
            warnings.append(
                f"Missing Prolog pack '{name}'. Install via Packs/Env dialog or "
                f"data.prolog_pack_install(source='{p['source']}')."
            )
        pack_statuses.append({**p, "installed": installed})

    return {"packs": pack_statuses, "envs": env_statuses, "warnings": warnings}


def install_prolog_pack(source: str, upgrade: bool = False, *, isolated: bool = False) -> str:
    """Install a SWI-Prolog pack by name, URL, .zip/.tgz archive, or standalone .pl file."""
    from matformer.utils import matformer_assets
    raw = (source or "").strip()
    if not raw:
        raise ValueError("Pack name, URL, or local .zip/.pl path is required.")
    if isolated:
        return run_prolog_isolated("pack_install", {"source": raw, "upgrade": bool(upgrade)})

    candidate = os.path.expanduser(matformer_assets.expand(raw))
    if os.path.isfile(candidate):
        candidate = os.path.abspath(candidate)
        if candidate.lower().endswith(".pl"):
            stem = os.path.splitext(os.path.basename(candidate))[0]
            dest_dir = os.path.expanduser(f"~/.local/share/swi-prolog/pack/{stem}/prolog")
            os.makedirs(dest_dir, exist_ok=True)
            dest_file = os.path.join(dest_dir, os.path.basename(candidate))
            shutil.copy2(candidate, dest_file)
            pack_root = os.path.dirname(dest_dir)
            meta_file = os.path.join(pack_root, "pack.pl")
            if not os.path.exists(meta_file):
                with open(meta_file, "w", encoding="utf-8") as mf:
                    mf.write(f"name('{stem}').\ntitle('Local pack {stem}').\nversion('0.1').\n")
            _prolog_exec(lambda janus: janus.query_once("attach_packs"))
            return f"Installed local Prolog module '{stem}' -> {dest_file}"
        raw = candidate

    opts = "[interactive(false), upgrade(true)]" if upgrade else "[interactive(false)]"

    def _run(janus):
        res = janus.query_once(f"atom_string(A, Src), pack_install(A, {opts})", {"Src": raw})
        if not res or not res.get("truth"):
            raise RuntimeError(f"SWI-Prolog pack_install failed for '{raw}'.")
        janus.query_once("attach_packs")

    try:
        _prolog_exec(_run)
    except ImportError as exc:
        raise ImportError("Installing Prolog packs requires 'janus_swi'.") from exc
    return f"Installed SWI-Prolog pack '{raw}'"


def list_generative_examples() -> List[Dict[str, Any]]:
    from matformer.utils import env_variables as env
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    roots: List[Tuple[str, str]] = []
    assets = env.assets_root() or ""
    if assets:
        roots.append((os.path.join(assets, "programs"), "assets"))
    roots.append((os.path.join(repo_root, "matformer", "data", "generative_programs"), "examples"))

    out: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for folder, origin in roots:
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".pl", ".py"):
                continue
            full = os.path.abspath(os.path.join(folder, fname))
            if full in seen_paths or not os.path.isfile(full):
                continue
            seen_paths.add(full)
            try:
                with open(full, "r", encoding="utf-8") as f:
                    src = f.read()
            except OSError:
                continue
            meta = parse_generative_schema(src)
            out.append({
                "name": fname if origin == "examples" else f"programs/{fname}",
                "engine": "prolog" if ext == ".pl" else "python",
                "entry": meta["entry"],
                "title": meta["title"] or os.path.splitext(fname)[0],
                "description": meta["description"],
                "origin": origin,
                "path": full,
            })
    return out


def inspect_generative_script(
    engine: str = "prolog",
    program: Optional[str] = None,
    path: Optional[str] = None,
    *,
    isolated: bool = False,
    candidate_path: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_engine = (engine or "prolog").strip().lower()
    if isinstance(program, str) and program.strip():
        resolved_path, src = "", program
    else:
        from matformer.utils import matformer_assets
        raw_path = str(path or "").strip()
        if not raw_path:
            raise ValueError("Provide either 'program' source or 'path' / program name.")
        candidate = (
            candidate_path
            if candidate_path is not None
            else os.path.abspath(os.path.expanduser(matformer_assets.expand(raw_path)))
        )
        if not candidate or not os.path.isfile(candidate):
            candidate = {ex["name"]: ex["path"] for ex in list_generative_examples()}.get(raw_path, candidate)
        if not candidate or not os.path.isfile(candidate):
            raise FileNotFoundError(f"Generative script not found: '{raw_path}'.")
        resolved_path = candidate
        resolved_engine = {".pl": "prolog", ".py": "python"}.get(
            os.path.splitext(candidate)[1].lower(), resolved_engine
        )
        with open(candidate, "r", encoding="utf-8") as f:
            src = f.read()
    schema = parse_generative_schema(src)
    deps = (
        check_prolog_dependencies(src, isolated=isolated)
        if resolved_engine == "prolog"
        else {"packs": [], "envs": [], "warnings": []}
    )
    return {
        "engine": resolved_engine,
        "path": resolved_path,
        "program": src,
        **schema,
        "packs": deps["packs"],
        "envs": deps["envs"],
        "warnings": deps["warnings"],
    }


@register_generative_engine("prolog")
def _prolog_engine(
    *,
    dataset: "GenerativeDataset",
    config: DataConfig,
    seed: Optional[int],
    rank: int,
    variables: Dict[str, Any],
    external_data: Dict[str, Any],
    limit: Optional[int],
) -> Iterator[Dict[str, Any]]:
    if limit is not None and limit <= 0:
        return

    engine_args = config.engine_args or {}
    module = engine_args.get("module") or f"mf_gen_{id(dataset)}"
    source = _read_source(config)
    schema = parse_generative_schema(source)
    if schema.get("envs"):
        apply_prolog_env_directives(schema["envs"])

    merged = {**external_data, **variables}
    entry = config.entry or "generate"
    backtrack = bool(engine_args.get("backtrack", False))
    use_apply = "(" not in entry and not backtrack
    if use_apply:
        apply_mod, apply_pred = entry.split(":", 1) if ":" in entry else (module, entry)
        query, inputs, out_vars = "", {}, []
    elif "(" in entry:
        head = entry.split("(", 1)[0]
        query = entry if ":" in head else f"{module}:{entry}"
        stripped = re.sub(r"'[^']*'|\"[^\"]*\"", "", entry)
        var_names = list(dict.fromkeys(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", stripped)))
        inputs = {v: merged[v] for v in var_names if v in merged}
        out_vars = [v for v in var_names if v not in inputs]
        apply_mod, apply_pred = "", ""
    else:
        query = f"{module}:{entry}(X)"
        inputs = {}
        out_vars = ["X"]
        apply_mod, apply_pred = "", ""

    def _extract(res: Dict[str, Any]) -> Dict[str, Any]:
        if len(out_vars) == 1 and out_vars[0] in res:
            val = res[out_vars[0]]
        else:
            payload = {k: v for k, v in res.items() if k != "truth"}
            val = next(iter(payload.values())) if len(payload) == 1 else payload
        return _normalize_record(val, config.text_column)

    def _setup(janus):
        janus.query_once("set_prolog_flag(debug_on_error, false)")
        if schema.get("packs"):
            janus.query_once("attach_packs")
        janus.consult(f"{module}.pl", source, module=module)
        if seed is not None:
            janus.query_once(f"set_random(seed({int(seed) + rank}))")
        janus.query_once(f"retractall({module}:mf_var(_, _))")
        for k, v in merged.items():
            janus.query_once(f"assertz({module}:mf_var(K, V))", {"K": str(k), "V": v})

    try:
        _prolog_exec(_setup)
    except ImportError as exc:
        raise ImportError("The 'prolog' generative engine requires 'janus_swi'.") from exc

    chunk_size = max(1, int(GENERATIVE_THREAD_QUEUE or 64))
    text_col = config.text_column

    if backtrack:
        state: Dict[str, Any] = {"q": None, "it": None}

        def _open_bt(janus):
            q = janus.query(query, inputs) if inputs else janus.query(query)
            state["q"] = q
            state["it"] = iter(q.__enter__())

        def _pull_bt(_janus, n_want: int):
            it = state["it"]
            batch = []
            done = False
            for _ in range(n_want):
                res = next(it, None)
                if res is None or not res.get("truth", True):
                    done = True
                    break
                batch.append(_extract(res))
            return batch, done

        def _close_bt(_janus):
            q = state["q"]
            state["q"] = None
            state["it"] = None
            if q is not None:
                q.__exit__(None, None, None)

        _prolog_exec(_open_bt)
        count = 0
        try:
            while limit is None or count < limit:
                want = chunk_size if limit is None else min(chunk_size, limit - count)
                batch, done = _prolog_exec(lambda j, w=want: _pull_bt(j, w))
                for rec in batch:
                    yield rec
                    count += 1
                if done or not batch:
                    break
        finally:
            try:
                _prolog_exec(_close_bt)
            except Exception:
                pass
        return

    count = 0
    while limit is None or count < limit:
        want = chunk_size if limit is None else min(chunk_size, limit - count)

        def _pull(janus, n_want=want):
            batch = []
            done = False
            if use_apply:
                apply_once = janus.apply_once
                for _ in range(n_want):
                    val = apply_once(apply_mod, apply_pred, fail=_UNSET)
                    if val is _UNSET:
                        done = True
                        break
                    batch.append(_normalize_record(val, text_col))
            else:
                for _ in range(n_want):
                    res = janus.query_once(query, inputs) if inputs else janus.query_once(query)
                    if not res or not res.get("truth"):
                        done = True
                        break
                    batch.append(_extract(res))
            return batch, done

        batch, done = _prolog_exec(_pull)
        for rec in batch:
            yield rec
            count += 1
        if done or not batch:
            break


@register_generative_engine("python")
def _python_engine(
    *,
    dataset: "GenerativeDataset",
    config: DataConfig,
    seed: Optional[int],
    rank: int,
    variables: Dict[str, Any],
    external_data: Dict[str, Any],
    limit: Optional[int],
) -> Iterator[Dict[str, Any]]:
    if limit is not None and limit <= 0:
        return
    entry = config.entry or "generate"
    if callable(config.program):
        fn = config.program
    else:
        source = _read_source(config)
        ns: Dict[str, Any] = {}
        exec(compile(source, config.data_root or "<generative>", "exec"), ns)
        fn = ns.get(entry) if callable(ns.get(entry)) else None
        if fn is None and entry == "generate":
            funcs = [v for k, v in ns.items() if not k.startswith("_") and inspect.isfunction(v)]
            if len(funcs) == 1:
                fn = funcs[0]
        if fn is None:
            raise ValueError(f"Python generator entry '{entry}' not found.")

    eff_seed = (int(seed) + rank) if seed is not None else None
    rng = random.Random(eff_seed)
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _kwargs_for(index: int) -> Dict[str, Any]:
        pool = {
            "rng": rng,
            "seed": eff_seed,
            "variables": variables,
            "vars": variables,
            "data": external_data,
            "external_data": external_data,
            "index": index,
            "i": index,
            "n": limit,
            "num_samples": limit,
            **external_data,
            **variables,
        }
        if has_varkw:
            return pool
        return {name: pool[name] for name in params if name in pool}

    def _drain(iterator: AbcIterator) -> Iterator[Dict[str, Any]]:
        count = 0
        for item in iterator:
            if limit is not None and count >= limit:
                break
            yield _normalize_record(item, config.text_column)
            count += 1

    if inspect.isgeneratorfunction(fn):
        yield from _drain(fn(**_kwargs_for(0)))
        return

    first = fn(**_kwargs_for(0))
    if isinstance(first, AbcIterator):
        yield from _drain(first)
        return
    if first is None:
        return
    yield _normalize_record(first, config.text_column)
    count = 1
    while limit is None or count < limit:
        val = fn(**_kwargs_for(count))
        if val is None:
            break
        yield _normalize_record(val, config.text_column)
        count += 1


class GenerativeDataset(StreamingIterableDataset):
    def __init__(
        self,
        config: DataConfig,
        tokenizer: Optional[MatformerTokenizer] = None,
        rank: int = 0,
        world_size: int = 1,
        skip_global: int = 0,
    ) -> None:
        super().__init__(config=config, tokenizer=tokenizer, rank=rank, world_size=world_size, skip_global=skip_global)
        self._resolved_external_data: Optional[Dict[str, Any]] = None
        self._external_data_source: Any = None

    def _partition_end(self) -> Optional[int]:
        end = super()._partition_end()
        num_samples = getattr(self.data_config, "num_samples", None)
        if num_samples is not None:
            n = int(num_samples)
            end = n if end is None else min(end, n)
        return end

    def _get_external_data(self) -> Dict[str, Any]:
        spec = self.data_config.external_data
        if self._resolved_external_data is None or self._external_data_source is not spec:
            self._resolved_external_data = _load_external_data(spec)
            self._external_data_source = spec
        return self._resolved_external_data

    def schema(self) -> Dict[str, Any]:
        return parse_generative_schema(_read_source(self.data_config))

    def set_seed(self, seed: Optional[int]) -> "GenerativeDataset":
        self.data_config.seed = None if seed is None else int(seed)
        return self

    def set_variables(self, **kwargs: Any) -> "GenerativeDataset":
        self.data_config.variables = {**(self.data_config.variables or {}), **kwargs}
        return self

    def set_external_data(self, **kwargs: Any) -> "GenerativeDataset":
        self.data_config.external_data = {**(self.data_config.external_data or {}), **kwargs}
        self._resolved_external_data = None
        self._external_data_source = None
        return self

    def _iter_engine(
        self,
        start: int = 0,
        seed: Any = _UNSET,
        variables: Optional[Dict[str, Any]] = None,
        external_data: Optional[Dict[str, Any]] = None,
        limit: Any = _UNSET,
    ) -> Iterator[Dict[str, Any]]:
        cfg = self.data_config
        engine_fn = GENERATIVE_ENGINES.get(cfg.engine)
        if engine_fn is None:
            raise ValueError(
                f"Unknown generative engine '{cfg.engine}'. Available: {sorted(GENERATIVE_ENGINES)}."
            )
        gen = engine_fn(
            dataset=self,
            config=cfg,
            seed=cfg.seed if seed is _UNSET else seed,
            rank=self.rank,
            variables=dict(cfg.variables or {}) if variables is None else variables,
            external_data=self._get_external_data() if external_data is None else external_data,
            limit=self._partition_end() if limit is _UNSET else limit,
        )
        return itertools.islice(gen, start, None) if start > 0 else gen

    def _raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        return self._iter_engine(start=start)

    def _label_scan_iter(self):
        cfg = self.data_config
        start_idx = self._partition_start()
        end_idx = self._partition_end()
        if end_idx is None:
            end_idx = start_idx + 256
            print(
                f"WARNING: GenerativeDataset has no num_samples/head_samples; inferring labels "
                f"from the first 256 samples. Set num_samples or label2id for exact label counts."
            )
        for global_idx, raw_item in enumerate(
            self._iter_engine(start=start_idx, limit=end_idx), start=start_idx
        ):
            if global_idx >= end_idx:
                break
            yield global_idx, (raw_item.get(cfg.label_column) if isinstance(raw_item, dict) else None)

    def sample(
        self,
        n: int = 5,
        start: int = 0,
        seed: Optional[int] = None,
        variables: Optional[Dict[str, Any]] = None,
        external_data: Optional[Dict[str, Any]] = None,
        isolated: bool = False,
    ) -> List[Dict[str, Any]]:
        if n <= 0:
            return []
        eff_seed = self.data_config.seed if seed is None else seed
        eff_vars = {**(self.data_config.variables or {}), **(variables or {})}
        bound = self._partition_end()
        eff_limit = start + n if bound is None else min(bound, start + n)
        if isolated and self.data_config.engine == "prolog":
            cfg = self.data_config
            raw_ext = (
                cfg.external_data
                if external_data is None
                else {**(cfg.external_data or {}), **external_data}
            )
            return run_prolog_isolated("sample", {
                "data_root": cfg.data_root or "",
                "program": cfg.program if isinstance(cfg.program, str) else None,
                "entry": cfg.entry or "generate",
                "num_samples": eff_limit,
                "seed": eff_seed,
                "variables": eff_vars,
                "external_data": raw_ext,
                "text_column": cfg.text_column or "text",
                "n": int(n),
                "start": int(start),
            })
        if external_data is None:
            eff_ext = self._get_external_data()
        else:
            eff_ext = _load_external_data({**(self.data_config.external_data or {}), **external_data})
        gen = self._iter_engine(
            start=start, seed=eff_seed, variables=eff_vars, external_data=eff_ext, limit=eff_limit
        )
        try:
            return list(itertools.islice(gen, n))
        finally:
            close = getattr(gen, "close", None)
            if callable(close):
                close()

    def export_samples(
        self,
        output_path: Optional[str] = None,
        *,
        n: int = 100,
        start: int = 0,
        seed: Optional[int] = None,
        variables: Optional[Dict[str, Any]] = None,
        external_data: Optional[Dict[str, Any]] = None,
        format: str = "jsonl",
        isolated: bool = False,
    ) -> Dict[str, Any]:
        if format not in ("jsonl", "txt"):
            raise ValueError(f"Unsupported export format {format!r}; choose 'jsonl' or 'txt'.")
        samples = self.sample(
            n=max(int(n or 100), 1),
            start=max(int(start or 0), 0),
            seed=seed,
            variables=variables,
            external_data=external_data,
            isolated=isolated,
        )
        tcol = self.data_config.text_column or "text"
        lines = (
            [str(r.get(tcol, r) if isinstance(r, dict) else r).replace("\n", " ") for r in samples]
            if format == "txt"
            else [json.dumps(r, ensure_ascii=False, default=str) for r in samples]
        )
        payload = "\n".join(lines) + ("\n" if lines else "")
        if output_path:
            parent = os.path.dirname(os.path.abspath(output_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(payload)
        return {"records": len(samples), "format": format, "output_path": output_path or "", "content": payload}

    def preview(
        self,
        n: int = 5,
        start: int = 0,
        seed: Optional[int] = None,
        variables: Optional[Dict[str, Any]] = None,
        external_data: Optional[Dict[str, Any]] = None,
        printer=print,
    ) -> List[Dict[str, Any]]:
        rows = self.sample(n=n, start=start, seed=seed, variables=variables, external_data=external_data)
        for i, row in enumerate(rows, start=start):
            printer(f"[{i}] {row}")
        return rows


GenerativeIterableDataset = GenerativeDataset


def _prolog_worker_loop() -> None:
    from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
            op = req.get("op")
            p = req.get("payload") or {}
            if op == "check_deps":
                result = check_prolog_dependencies(p.get("source") or "")
            elif op == "list_packs":
                result = list_installed_prolog_packs()
            elif op == "prolog_packs":
                src = p.get("source")
                result = {
                    "deps": check_prolog_dependencies(src) if src else None,
                    "installed": list_installed_prolog_packs(),
                }
            elif op == "pack_install":
                result = install_prolog_pack(p.get("source") or "", upgrade=bool(p.get("upgrade", False)))
            elif op == "sample":
                cfg = GenerativeDataModuleConfig(
                    data_root=p.get("data_root") or "",
                    engine="prolog",
                    program=p.get("program"),
                    entry=p.get("entry") or "generate",
                    num_samples=p.get("num_samples"),
                    seed=p.get("seed"),
                    variables=p.get("variables") or {},
                    external_data=p.get("external_data"),
                    text_column=p.get("text_column") or "text",
                    engine_args={"module": "mf_gen_worker"},
                    tokenize=False,
                    precompute_len=False,
                )
                ds = GenerativeDataset(cfg)
                result = ds.sample(n=int(p.get("n", 5)), start=int(p.get("start", 0)))
            else:
                raise ValueError(f"Unknown Prolog worker op '{op}'")
            resp = {"ok": True, "result": result}
        except BaseException as exc:
            resp = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False, default=str) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if "--prolog-worker" in sys.argv:
        _prolog_worker_loop()

