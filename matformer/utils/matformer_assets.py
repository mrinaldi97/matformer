import os
import re
from pathlib import Path

CONFIG_FILENAME = "configuration.yaml"
_SPEC = (
    ("configs", "$CONFIG_ASSETS", ("CONFIG", "CONFIGS")),
    ("checkpoints", "$CHECKPOINT_ASSETS", ("CHECKPOINT", "CHECKPOINTS")),
    ("venvs", "$VENV_ASSETS", ("VENV", "VENVS")),
    ("logs", "$LOG_ASSETS", ("LOG", "LOGS")),
    ("dataset", "$DATA_ASSETS", ("DATA", "DATASET", "DATASETS")),
    ("experiments", "$EXPERIMENT_ASSETS", ("EXPERIMENT", "EXPERIMENTS")),
    ("extra_plugins", "$PLUGIN_ASSETS", ("PLUGIN", "PLUGINS", "EXTRA_PLUGIN", "EXTRA_PLUGINS")),
    ("stores", "$STORE_ASSETS", ("STORE", "STORES")),
    ("preferences", "$PREFERENCES_ASSETS", ("PREFERENCES", "PREFERENCE")),
)
AREAS = tuple(name for name, _, _ in _SPEC)
CANONICAL = tuple((tok, name) for name, tok, _ in _SPEC) + (("$ASSETS", None),)
TOKENS = {"ASSETS": None, **{f"{a}_ASSETS": name for name, _, aliases in _SPEC for a in aliases}}
_TOKEN_RE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")
_ROOT_KEYS = ("assets", "matformer_assets", "MATFORMER_ASSETS", "root")
_cache = {}

_expand_path = lambda v: Path(os.path.expandvars(v)).expanduser()
_need_root = lambda p: f"{p}: add '{_ROOT_KEYS[0]}: /absolute/path' to {config_file()} or export MATFORMER_ASSETS."
repo_root = lambda: Path(__file__).resolve().parents[2]
config_file = lambda: repo_root() / CONFIG_FILENAME
enabled = lambda: assets_root() is not None
reload = lambda: _cache.clear()


def _abs_path(value: str | Path) -> Path:
    dst = Path(value).expanduser()
    if not dst.is_absolute():
        raise ValueError(f"The assets folder must be an absolute path, got '{dst}'.")
    return dst


def configured_root() -> Path | None:
    if env := os.environ.get("MATFORMER_ASSETS", "").strip():
        return _expand_path(env)
    file = config_file()
    if not file.is_file():
        return None
    try:
        import yaml
        declared = yaml.safe_load(file.read_text("utf-8")) or {}
    except Exception as err:
        return print(f"WARNING: {file} cannot be read ({type(err).__name__}: {err}); MATFORMER_ASSETS is disabled.")
    if isinstance(declared, str):
        return _expand_path(declared)
    if not isinstance(declared, dict):
        return print(f"WARNING: {file} must hold a mapping (assets: /absolute/path); MATFORMER_ASSETS is disabled.")
    for key in _ROOT_KEYS:
        if isinstance(value := declared.get(key), str) and value.strip():
            return _expand_path(value)
    return print(f"WARNING: {file} declares no assets path (expected '{_ROOT_KEYS[0]}: /absolute/path').")


def assets_root(create: bool = False) -> Path | None:
    if "root" not in _cache:
        _cache["root"] = configured_root()
    if _cache["root"] is not None and create:
        ensure_layout(_cache["root"])
    return _cache["root"]


def area(name: str) -> Path | None:
    if (root := assets_root()) is None:
        return None
    if name not in AREAS:
        raise ValueError(f"Unknown assets area '{name}'. Available: {', '.join(AREAS)}")
    return root / name


def resolve_area(name: str) -> str:
    key = str(name or "").strip().lower()
    if key in AREAS:
        return key
    if (target := TOKENS.get(f"{key.upper()}_ASSETS")) is not None:
        return target
    raise ValueError(f"unknown asset category '{name}'")


def path(*parts: str) -> Path:
    if (root := assets_root()) is None:
        raise ValueError(_need_root("MATFORMER_ASSETS is not configured"))
    return root.joinpath(*parts)


def expand(value):
    if not isinstance(value, str) or "$" not in value:
        return value
    def sub(m):
        token = m.group(1).upper()
        if token in TOKENS:
            if (root := assets_root(create=False)) is None:
                raise ValueError(_need_root(f"'${m.group(1)}' needs an assets folder"))
            target = TOKENS[token]
            return str(root if target is None else root / target)
        if token.endswith("ASSETS"):
            raise ValueError(f"Unknown assets token '${m.group(1)}'. Available: {', '.join(sorted(TOKENS))}")
        return m.group(0)
    return _TOKEN_RE.sub(sub, value)


def shrink(value):
    if not isinstance(value, str) or not value or (root := assets_root()) is None:
        return value
    prefixes = [(str(base if a is None else base / a), tok)
                for tok, a in CANONICAL for base in (root, root.resolve())]
    for folder, tok in sorted(prefixes, key=lambda pair: -len(pair[0])):
        if value == folder or value.startswith(folder + os.sep):
            return tok + value[len(folder):]
    return value


def expand_tree(node):
    if isinstance(node, str): return expand(node)
    if isinstance(node, dict): return {k: expand_tree(v) for k, v in node.items()}
    if isinstance(node, list): return [expand_tree(x) for x in node]
    if isinstance(node, tuple): return tuple(expand_tree(x) for x in node)
    return node


def ensure_layout(root: Path | None = None) -> list:
    if (root := Path(root) if root is not None else assets_root()) is None:
        return []
    missing = [f for f in (root, *(root / sub for sub in AREAS)) if not f.is_dir()]
    for folder in missing:
        folder.mkdir(parents=True, exist_ok=True)
    return missing


def bootstrap() -> Path | None:
    try:
        if (root := assets_root()) is None:
            return None
        if created := ensure_layout(root):
            print(f"MATFORMER_ASSETS: created {len(created)} folder(s) under {root}")
        return root
    except Exception as err:
        return print(f"WARNING: MATFORMER_ASSETS bootstrap failed ({type(err).__name__}: {err}); continuing without it.")


def configured_source() -> str:
    if os.environ.get("MATFORMER_ASSETS", "").strip():
        return "env:MATFORMER_ASSETS"
    return str(config_file()) if config_file().is_file() and configured_root() is not None else "unset"


def relocate(new_root: str | Path, *, move_files: bool = True) -> dict:
    import shutil
    dst = _abs_path(new_root)
    old, moved = assets_root(), 0
    if move_files and old is not None and old.is_dir() and old.resolve() != dst.resolve():
        if dst.resolve().is_relative_to(old.resolve()):
            raise ValueError(f"Destination '{dst}' cannot be inside current assets folder '{old}'.")
        dst.mkdir(parents=True, exist_ok=True)
        for entry in list(old.iterdir()):
            target = dst / entry.name
            if not target.exists():
                shutil.move(str(entry), str(target))
                moved += 1
            elif entry.is_dir() and target.is_dir():
                for child in list(entry.iterdir()):
                    if not (c_dst := target / child.name).exists():
                        shutil.move(str(child), str(c_dst))
                        moved += 1
                try:
                    entry.rmdir()
                except OSError:
                    pass
    if os.environ.get("MATFORMER_ASSETS", "").strip():
        os.environ["MATFORMER_ASSETS"] = str(dst)
    return {"old_root": str(old) if old else None, "new_root": str(dst), "moved": moved, "config": str(write_config(dst))}


def write_config(root: str | Path) -> Path:
    folder = _abs_path(root)
    file = config_file()
    file.write_text(f"{_ROOT_KEYS[0]}: {folder}\n", encoding="utf-8")
    reload()
    ensure_layout(assets_root())
    return file


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m matformer.utils.matformer_assets")
    p.add_argument("root", nargs="?", help="absolute path of the assets folder")
    if (args := p.parse_args(argv)).root:
        write_config(args.root)
    if (root := assets_root(create=True)) is None:
        print(f"No assets folder configured. Run: python -m matformer.utils.matformer_assets /abs/path (writes {CONFIG_FILENAME}).")
        return 1
    print(f"MATFORMER_ASSETS: {root}")
    for name in AREAS:
        print(f"  {name:<14} {root / name}{'' if (root / name).is_dir() else ' MISSING'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
