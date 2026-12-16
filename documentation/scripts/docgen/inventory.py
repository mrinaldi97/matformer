"""Repository inventory, AST indexing, git sync timestamps, and framework loaders."""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import io
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

from .cache import BuildCache
from .config import (
    HIDDEN_DIRS,
    IGNORED_DIRS,
    LINKS_FILE,
    NAV_FILE,
    REPO_FILE,
    REPO_ROOT,
    SRC,
    TEXT_SUFFIXES,
    SourcePage,
)
from .utils import is_ignored, read_text, repo_relative, slugify

_LINK_PAT = re.compile(r"\[\[([^\]]+)\]\]")
_ENV_HEADING = re.compile(r"^\s*#\s*---+\s*(.+?)\s*---+\s*$")
_ENV_DOC = re.compile(r"^\s*#\s*([A-Z][A-Z0-9_<>{}-]*)\s*:\s*(.+?)\s*$")
_ENV_USAGE = re.compile(
    r"""(?:os\.environ(?:\.get)?\s*[\(\[]|os\.getenv\s*\()\s*['"]([A-Z][A-Z0-9_]*)['"]"""
)


def walk_repo_files(
    root: Path,
    *,
    suffixes: Optional[set[str]] = None,
    ignore_dirs: set[str] = IGNORED_DIRS,
    hidden_dirs: set[str] = HIDDEN_DIRS,
) -> tuple[list[Path], list[Path]]:
    """Fast pruned os.walk returning (files, dirs) under `root`."""
    files: list[Path] = []
    dirs: list[Path] = []
    if not root.is_dir():
        return files, dirs
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        current = Path(dirpath)
        try:
            rel_current = current.relative_to(REPO_ROOT)
        except ValueError:
            rel_current = Path(".")
        pruned: list[str] = []
        for d in sorted(dirnames):
            if d.startswith(".") or d in ignore_dirs or d in hidden_dirs:
                continue
            if rel_current == Path("documentation") and d == "site":
                continue
            pruned.append(d)
        dirnames[:] = pruned
        dirs.append(current)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = current / fname
            if suffixes is None or fpath.suffix in suffixes:
                files.append(fpath)
    return files, dirs


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            meta = yaml.safe_load(text[4:end]) or {}
            return (meta if isinstance(meta, dict) else {}), text[end + 5:]
    return {}, text


class DocInventory:
    """Loads and caches all metadata needed to render the documentation site."""

    def __init__(self, cache: BuildCache) -> None:
        self.cache = cache
        self.warnings: list[str] = []

        self.repo: dict[str, Any] = {}
        self.alias: dict[str, str] = {}
        self.nav: list[dict[str, Any]] = []
        self.pages: dict[str, SourcePage] = {}
        self.out_to_key: dict[Path, str] = {}
        self.title_to_out: dict[str, Path] = {}
        self.variant_docs: dict[str, str] = {}
        self.category_docs: dict[str, str] = {}

        # Auto-generated section/group index pages
        self.index_keys: dict[str, Path] = {}
        self.index_key_of_out: dict[Path, str] = {}
        self.auto_section_indexes: set[str] = set()

        # Registry & dataclasses
        self.registry_info: dict[str, Any] = {}
        self.registry_categories: list[str] = []
        self.category_multi: dict[str, bool] = {}
        self.dataclass_fields: dict[str, dict[str, Any]] = {}
        self.config_pages_map: dict[str, tuple[str, str]] = {}
        self.command_groups: dict[str, Any] = {}

        # Commands & wizards
        self.rpc_commands: list[dict[str, Any]] = []
        self.cli_commands: list[dict[str, Any]] = []
        self.wizard_groups: list[dict[str, Any]] = []
        self.wizard_by_id: dict[str, dict[str, Any]] = {}
        self.wizard_bundles: dict[str, dict[str, Any]] = {}
        self.wizard_default_plans: dict[str, dict[str, Any]] = {}
        self.wizard_category_docs: dict[str, str] = {}

        # Repository source browser & AST symbols
        self.file_pages: dict[str, Path] = {}
        self.dir_pages: dict[str, Path] = {}
        self.symbols: dict[str, dict[str, int]] = {}
        self.class_info: dict[str, dict[str, tuple[int, list[str]]]] = {}
        self.file_imports: dict[str, list[dict[str, Any]]] = {}
        self.import_map: dict[str, dict[str, tuple[str, Optional[str]]]] = {}
        self.class_locations: dict[str, list[tuple[str, int, list[str]]]] = {}

        # Environment variables
        self._env_entries: Optional[list[dict[str, Any]]] = None

    # ------------------------------------------------------------------ config files

    def load_all(self) -> None:
        self.load_repo()
        self.load_aliases()
        self.load_sources()
        self.load_nav()
        self.map_variant_docs()
        self.load_registry()
        self.load_commands()
        self.load_wizards()
        self.build_file_inventory()

    def load_repo(self) -> None:
        raw = yaml.safe_load(read_text(REPO_FILE)) if REPO_FILE.exists() else {}
        self.repo = raw if isinstance(raw, dict) else {}

    def load_aliases(self) -> None:
        raw = yaml.safe_load(read_text(LINKS_FILE)) if LINKS_FILE.exists() else {}
        self.alias = {str(k): str(v) for k, v in (raw or {}).items()}

    def load_sources(self) -> None:
        for path in sorted(SRC.rglob("*.md")):
            key = path.relative_to(SRC).with_suffix("").as_posix()
            meta, body = split_front_matter(read_text(path))
            title = meta.get("title")
            if title is None:
                match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
                title = match.group(1).strip() if match else key.split("/")[-1].replace("-", " ").title()
            out = Path("index.html") if key == "index" else Path(f"{key}.html")
            page = SourcePage(path, out, key, meta, body, str(title))
            self.pages[key] = page
            self.out_to_key[out] = key
            self.title_to_out[page.title] = out

    def map_variant_docs(self) -> None:
        for page in self.pages.values():
            for field_name, target_map in (("registry_docs", self.variant_docs),
                                           ("category_docs", self.category_docs)):
                values = page.meta.get(field_name) or []
                if isinstance(values, str):
                    values = [values]
                for target in values:
                    target_map[str(target)] = page.key

    # ------------------------------------------------------------------ nav.yaml + section indexes

    @staticmethod
    def _nav_page(one: Any) -> dict[str, Any]:
        if isinstance(one, str):
            return {"key": one, "title": None}
        return {"key": one["page"], "title": one.get("title")}

    @staticmethod
    def _section_folder(section: dict[str, Any], pages: list[dict[str, Any]]) -> str:
        for page in pages:
            if "/" in page["key"]:
                return page["key"].rsplit("/", 1)[0]
        return slugify(section["title"])

    def _nav_group(self, section: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
        pages = [self._nav_page(one) for one in group.get("pages", []) or []]
        folder = self._section_folder(section, pages)
        slug = slugify(group["title"])
        return {
            "title": group["title"],
            "pages": pages,
            "folder": folder,
            "index_key": f"{folder}/{slug}",
            "index_out": Path(folder) / slug / "index.html",
        }

    def load_nav(self) -> None:
        raw = yaml.safe_load(read_text(NAV_FILE)) if NAV_FILE.exists() else None
        if not raw:
            self.nav = []
            return
        for section in raw.get("sections", []):
            pages = [self._nav_page(one) for one in section.get("pages", []) or []]
            groups = [self._nav_group(section, one) for one in section.get("groups", []) or []]
            entry: dict[str, Any] = {
                "title": section["title"],
                "pages": pages,
                "groups": groups,
            }
            self.nav.append(entry)
        self._register_nav_indexes()

    def _register_nav_indexes(self) -> None:
        """Give EVERY section (and every group inside grouped sections) a navigable index page.

        If a section already includes an explicit non-empty index page (such as `index` or
        `tasks/index`), link directly to it. Otherwise reserve an automatic `<folder>/index.html`
        listing all pages/groups in that section.
        """
        for section in self.nav:
            all_pages = list(section["pages"]) + [p for g in section["groups"] for p in g["pages"]]
            folder = next((g["folder"] for g in section["groups"]), self._section_folder(section, all_pages))

            # Check if section already explicitly contains a non-empty index page
            existing_index_key: Optional[str] = None
            for entry in section["pages"]:
                key = entry["key"]
                if key == "index" or key.endswith("/index"):
                    sp = self.pages.get(key)
                    if sp is not None and (sp.body.strip() or sp.meta.get("readme")):
                        existing_index_key = key
                        break

            if existing_index_key:
                sp = self.pages[existing_index_key]
                section["index_key"] = existing_index_key
                section["index_out"] = sp.out
                section["auto_index"] = False
            else:
                idx_key = f"{folder}/index"
                idx_out = Path(folder) / "index.html"
                # If an empty placeholder `<folder>/index.md` exists, let the auto-index replace it.
                existing_sp = self.pages.get(idx_key)
                if existing_sp is not None and not existing_sp.body.strip() and not existing_sp.meta.get("readme"):
                    self.pages.pop(idx_key, None)
                    self.out_to_key.pop(existing_sp.out, None)
                section["index_key"] = idx_key
                section["index_out"] = idx_out
                section["auto_index"] = True
                self.auto_section_indexes.add(idx_key)
                self.index_keys[idx_key] = idx_out
                self.index_key_of_out[idx_out] = idx_key
                self.out_to_key[idx_out] = idx_key

            for group in section["groups"]:
                self.index_keys[group["index_key"]] = group["index_out"]
                self.index_key_of_out[group["index_out"]] = group["index_key"]
                self.out_to_key[group["index_out"]] = group["index_key"]

    def section_of(self, key: str) -> Optional[str]:
        for section in self.nav:
            if key == section.get("index_key") or any(key == g["index_key"] for g in section["groups"]):
                return section["title"]
            entries = list(section["pages"]) + [one for g in section["groups"] for one in g["pages"]]
            if any(e["key"] == key for e in entries):
                return section["title"]
        return key.split("/")[0].capitalize() if "/" in key else None

    def section_entry(self, title: Optional[str]) -> Optional[dict[str, Any]]:
        if not title:
            return None
        for section in self.nav:
            if section["title"] == title:
                return section
        return None

    # ------------------------------------------------------------------ registry & dataclasses

    def _matformer_py_files(self) -> list[Path]:
        files, _ = walk_repo_files(REPO_ROOT / "matformer", suffixes={".py"}, ignore_dirs={"__pycache__", ".git", ".venv"})
        return files

    def load_registry(self) -> None:
        py_files = self._matformer_py_files()
        fp = self.cache.fingerprint_files(py_files)
        cached = self.cache.load_snapshot("registry", fp)

        if cached is not None:
            self.registry_info = cached["registry_info"]
            self.category_multi = cached["category_multi"]
            self.command_groups = cached["command_groups"]
            self.dataclass_fields = cached["dataclass_fields"]
        else:
            os.environ.setdefault("MATFORMER_SERVER", "0")
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                from matformer.utils import matformer_assets
                matformer_assets.bootstrap()
                from matformer.utils.matformer_registry_implementation import MatformerRegistry

                reg = MatformerRegistry()
                reg.populate_registry()
                info = reg.get_registry_info(relative_filepath=True)
                info.pop("hooks", None)
                cat_multi = {
                    cat: bool(getattr(reg.registry.get(cat), "is_multi", False))
                    for cat in info
                }
                cmd_groups = reg.list_commands()
                dc_fields: dict[str, dict[str, Any]] = {}
                for cat_info in info.values():
                    for var_info in cat_info["variants"].values():
                        defn = var_info.get("definition")
                        if defn and defn.get("pkgname") and defn["pkgname"] not in dc_fields:
                            parsed = reg.ast_dataclass_fields(defn["pkgname"])
                            if parsed is not None:
                                dc_fields[defn["pkgname"]] = parsed

            for line in buffer.getvalue().splitlines():
                if line.strip() and "not loaded" not in line:
                    self.warnings.append(f"registry: {line.strip()}")

            self.registry_info = info
            self.category_multi = cat_multi
            self.command_groups = cmd_groups
            self.dataclass_fields = dc_fields
            self.cache.save_snapshot(
                "registry",
                fp,
                {
                    "registry_info": info,
                    "category_multi": cat_multi,
                    "command_groups": cmd_groups,
                    "dataclass_fields": dc_fields,
                },
            )

        self.registry_categories = sorted(self.registry_info, key=str.lower)
        # Precompute dataclass class-name -> (category, variant) map once
        pages: dict[str, tuple[str, str]] = {}
        for cat, info in self.registry_info.items():
            default = info.get("default_variant")
            for var, vi in info["variants"].items():
                defn = vi.get("definition")
                name = (defn or {}).get("pkgname")
                if name and (name not in pages or var == default):
                    pages[name] = (cat, var)
        self.config_pages_map = pages

    def single_dataclass_variant(self, category: str) -> Optional[str]:
        """Return the unique variant name if `category` has exactly one variant with a dataclass."""
        info = self.registry_info.get(category)
        if not info:
            return None
        variants = [v for v, vi in info["variants"].items() if vi.get("definition")]
        return variants[0] if len(variants) == 1 else None

    def single_registry_variant(self, category: str) -> Optional[str]:
        info = self.registry_info.get(category)
        if not info:
            return None
        variants = list(info["variants"].keys())
        return variants[0] if len(variants) == 1 else None

    # ------------------------------------------------------------------ commands & wizards

    def load_commands(self) -> None:
        cmd_files: list[Path] = []
        for name in ("run_task.py", "train_model.py", "cli.py"):
            p = REPO_ROOT / name
            if p.is_file():
                cmd_files.append(p)
        for p in self._matformer_py_files():
            if "command" in p.name or "cmd" in p.name or p.name in ("core.py", "spec_fields.py"):
                cmd_files.append(p)
        fp = self.cache.fingerprint_files(cmd_files)
        cached = self.cache.load_snapshot("commands", fp)
        if cached is not None:
            self.rpc_commands = cached["rpc_commands"]
            self.cli_commands = cached["cli_commands"]
            return

        os.environ.setdefault("MATFORMER_SERVER", "0")
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        rpc_commands: list[dict[str, Any]] = []
        cli_commands: list[dict[str, Any]] = []

        try:
            from matformer.interface.server import core
            core.mount_registered_commands()
            for name, handler in sorted(core.RPC.items()):
                source = inspect.getsourcefile(handler)
                line = inspect.getsourcelines(handler)[1] if source else None
                doc_first = (handler.__doc__ or "").strip().splitlines()[0] if handler.__doc__ else ""
                rpc_commands.append({
                    "name": name,
                    "doc": doc_first,
                    "file": repo_relative(Path(source)) if source else None,
                    "line": line,
                })
        except Exception as problem:
            self.warnings.append(f"command reference: server RPC introspection failed: {problem}")

        for module, label in (("run_task", "run_task"), ("train_model", "train_model")):
            try:
                mod = importlib.import_module(module)
                parser = getattr(mod, "parser")()
                options = []
                for action in parser._actions:
                    if action.dest in ("help", "version"):
                        continue
                    options.append({
                        "flags": ", ".join(action.option_strings) or action.dest,
                        "help": action.help or "",
                        "default": None if action.default in (None, False, "==SUPPRESS==") else str(action.default),
                    })
                doc_lines = [ln.strip() for ln in (mod.__doc__ or "").strip().splitlines() if ln.strip()]
                cli_commands.append({
                    "name": label,
                    "file": f"{label}.py",
                    "summary": doc_lines[0] if doc_lines else "",
                    "usage": parser.format_usage().strip(),
                    "options": options,
                })
            except Exception as problem:
                self.warnings.append(f"command reference: {label} CLI introspection failed: {problem}")

        self.rpc_commands = rpc_commands
        self.cli_commands = cli_commands
        if rpc_commands or cli_commands:
            self.cache.save_snapshot(
                "commands",
                fp,
                {"rpc_commands": rpc_commands, "cli_commands": cli_commands},
            )

    def load_wizards(self) -> None:
        wiz_root = REPO_ROOT / "matformer" / "wizards"
        wiz_files, _ = walk_repo_files(wiz_root, suffixes={".py", ".toml"}, ignore_dirs={"__pycache__"})
        fp = self.cache.fingerprint_files(wiz_files)
        cached = self.cache.load_snapshot("wizards", fp)
        if cached is not None:
            self.wizard_groups = cached["groups"]
            self.wizard_category_docs = cached["category_docs"]
            self.wizard_bundles = cached["bundles"]
            self.wizard_default_plans = cached["default_plans"]
            for g in self.wizard_groups:
                for row in g["wizards"]:
                    self.wizard_by_id[row["id"]] = row
            return

        os.environ.setdefault("MATFORMER_SERVER", "0")
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        try:
            from matformer import wizards

            self.wizard_groups = wizards.categories()
            self.wizard_category_docs = wizards.category_docs()
            for group in self.wizard_groups:
                for row in group["wizards"]:
                    wid = row["id"]
                    self.wizard_by_id[wid] = row
                    self.wizard_bundles[wid] = wizards.export_bundle(wid)
                    self.wizard_default_plans[wid] = wizards.plan(wizards.load(wid), {})
            self.cache.save_snapshot(
                "wizards",
                fp,
                {
                    "groups": self.wizard_groups,
                    "category_docs": self.wizard_category_docs,
                    "bundles": self.wizard_bundles,
                    "default_plans": self.wizard_default_plans,
                },
            )
        except Exception as problem:
            self.warnings.append(f"wizard introspection failed: {problem}")

    # ------------------------------------------------------------------ file/dir/AST inventory

    def readme_page(self) -> SourcePage:
        body = read_text(REPO_ROOT / "readme.md")
        return SourcePage(REPO_ROOT / "readme.md", Path("index.html"), "index", {}, body, "Matformer")

    def _collect_linked_paths(self) -> tuple[set[str], set[str]]:
        files: set[str] = set()
        dirs: set[str] = set()
        for page in list(self.pages.values()) + [self.readme_page()]:
            for raw_target in _LINK_PAT.findall(page.body):
                target = raw_target.split("|", 1)[0].strip()
                if target.startswith(("file:", "file://", "py_file:")):
                    value = re.sub(r"^(file://|file:|py_file:)", "", target).lstrip("/")
                    files.add(value.split(":", 1)[0])
                elif target.startswith("dir:"):
                    dirs.add(target[4:].strip("/"))
        return files, dirs

    def _candidate_files(self) -> list[Path]:
        found: list[Path] = []
        for folder in ("matformer", "configs", "scripts", "tests"):
            f_list, _ = walk_repo_files(REPO_ROOT / folder, suffixes=TEXT_SUFFIXES)
            found.extend(f_list)
        for name in ("configuration.yaml", "pyproject.toml", "train_model.py", "run_task.py", "cli.py", "readme.md"):
            p = REPO_ROOT / name
            if p.is_file():
                found.append(p)
        return sorted(set(found))

    def build_file_inventory(self) -> None:
        linked_files, linked_dirs = self._collect_linked_paths()
        for page in self.pages.values():
            sources = page.meta.get("sources") or []
            if isinstance(sources, str):
                sources = [sources]
            linked_files.update(str(s) for s in sources)

        files = {repo_relative(p) for p in self._candidate_files()}
        files.update(linked_files)
        for relative in sorted(files):
            if (REPO_ROOT / relative).is_file():
                self.file_pages[relative] = Path("file") / (relative + ".html")

        directories = {"."}
        for relative in self.file_pages:
            parts = Path(relative).parts[:-1]
            for i in range(len(parts) + 1):
                directories.add(Path(*parts[:i]).as_posix() if i else ".")
        for relative in linked_dirs:
            _, subdirs = walk_repo_files(REPO_ROOT / relative)
            for sd in subdirs:
                directories.add(repo_relative(sd))

        _, repo_dirs = walk_repo_files(REPO_ROOT)
        for d in repo_dirs:
            rel = repo_relative(d)
            if rel != ".":
                directories.add(rel)

        for relative in sorted(directories):
            self.dir_pages[relative] = (
                Path("file/index.html") if relative == "." else Path("file") / relative / "index.html"
            )

        for relative in self.file_pages:
            symbols, classes, imports = self._index_python_file(relative)
            self.symbols[relative] = symbols
            self.class_info[relative] = classes
            self.file_imports[relative] = imports
            for name, (line, bases) in classes.items():
                self.class_locations.setdefault(name.split(".")[-1], []).append((relative, line, bases))

        for relative, imports in self.file_imports.items():
            resolved: dict[str, tuple[str, Optional[str]]] = {}
            for item in imports:
                target = self.resolve_module(item["module"])
                if target is None:
                    continue
                for name in item["names"]:
                    resolved[name] = (target, name if name != "*" else None)
            self.import_map[relative] = resolved

    def _index_python_file(
        self, relative: str
    ) -> tuple[dict[str, int], dict[str, tuple[int, list[str]]], list[dict[str, Any]]]:
        path = REPO_ROOT / relative
        if path.suffix != ".py":
            return {}, {}, []
        try:
            stat_key = self.cache.file_stat_key(path)
        except OSError:
            return {}, {}, []
        cached = self.cache.get_file_ast(relative, stat_key)
        if cached is not None:
            classes = {k: (v[0], v[1]) for k, v in cached["classes"].items()}
            return cached["symbols"], classes, cached["imports"]

        try:
            tree = ast.parse(read_text(path))
        except (SyntaxError, UnicodeDecodeError, OSError):
            return {}, {}, []

        symbols: dict[str, int] = {}
        classes: dict[str, tuple[int, list[str]]] = {}
        imports: list[dict[str, Any]] = []

        def walk(node: ast.AST, prefix: str = "") -> None:
            for child in getattr(node, "body", []):
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{prefix}.{child.name}" if prefix else child.name
                    symbols[name] = child.lineno
                    if isinstance(child, ast.ClassDef):
                        bases = [ast.unparse(base).split(".")[-1] for base in child.bases]
                        classes[name] = (child.lineno, bases)
                        walk(child, name)

        walk(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("matformer"):
                imports.append({
                    "module": node.module,
                    "names": [alias.name for alias in node.names],
                    "line": node.lineno,
                })
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("matformer"):
                        imports.append({
                            "module": alias.name,
                            "names": [alias.asname or alias.name.rsplit(".", 1)[-1]],
                            "line": node.lineno,
                        })

        self.cache.set_file_ast(
            relative,
            stat_key,
            {
                "symbols": symbols,
                "classes": {k: [v[0], v[1]] for k, v in classes.items()},
                "imports": imports,
            },
        )
        return symbols, classes, imports

    def resolve_module(self, module: str) -> Optional[str]:
        base = module.replace(".", "/")
        for candidate in (base + ".py", base + "/__init__.py"):
            if candidate in self.file_pages:
                return candidate
        return None

    def class_location(self, name: str, current: str) -> Optional[tuple[str, int, list[str]]]:
        local = self.class_info.get(current, {}).get(name)
        if local is not None:
            return current, local[0], local[1]
        imported = self.import_map.get(current, {}).get(name)
        if imported:
            target, symbol = imported
            if symbol and symbol in self.class_info.get(target, {}):
                line, bases = self.class_info[target][symbol]
                return target, line, bases
            for qualified, (line, bases) in self.class_info.get(target, {}).items():
                if qualified.split(".")[-1] == name:
                    return target, line, bases
        candidates = self.class_locations.get(name, [])
        return candidates[0] if len(candidates) == 1 else None

    def mro_chain(self, name: str, current: str, seen: Optional[set] = None) -> list[tuple[str, str, int]]:
        seen = seen or set()
        location = self.class_location(name, current)
        if location is None:
            return []
        file, line, bases = location
        key = (file, name)
        if key in seen:
            return []
        seen.add(key)
        chain = [(file, name, line)]
        for base in bases:
            chain.extend(self.mro_chain(base, file, seen))
        return chain

    # ------------------------------------------------------------------ env vars

    def env_entries(self) -> list[dict[str, Any]]:
        if self._env_entries is not None:
            return self._env_entries
        path = REPO_ROOT / "matformer" / "utils" / "env_variables.py"
        entries: list[dict[str, Any]] = []
        group = "General"
        if path.exists():
            for line in read_text(path).splitlines():
                heading = _ENV_HEADING.match(line)
                if heading:
                    group = heading.group(1)
                    continue
                match = _ENV_DOC.match(line)
                if match:
                    entries.append({"name": match.group(1), "doc": match.group(2), "group": group, "files": set()})

        known = {e["name"]: e for e in entries}
        for source in self._matformer_py_files():
            if is_ignored(source.relative_to(REPO_ROOT)):
                continue
            try:
                text = read_text(source)
            except (UnicodeDecodeError, OSError):
                continue
            if "environ" not in text and "getenv" not in text:
                continue
            for name in _ENV_USAGE.findall(text):
                entry = known.get(name)
                if entry is None:
                    entry = {"name": name, "doc": "", "group": "Used in the code", "files": set()}
                    entries.append(entry)
                    known[name] = entry
                entry["files"].add(repo_relative(source))

        self._env_entries = entries
        return entries

