# matformer/interface/commands/config.py
"""Structured config access, built on the framework itself:

  • config.read   parses through MatformerConfigs (includes resolved, references linked, defaults
                  applied exactly as a real run would see them) and pairs every resulting
                  dataclass with its field schema (kinds, docs, Literal options, path detection).
                  A blank file still yields the full skeleton of default sections: the wizard
                  starts from what Matformer *can* be configured, not from an empty page.
  • config.save   minimal document surgery on the file itself: override strings are parsed by
                  the framework's yaml literals and set as nested keys. Includes are preserved:
                  editing a child config keeps the base linked, only what you touched is written.
  • config.new /  wizard primitives: blank or inherit-from-base ({includes: [base]}).
  • config.sections / config.add_entry   live registry view for the Add-entry picker.
No raw config parsing is duplicated anywhere: understanding configs stays MatformerConfigs' job."""
from __future__ import annotations

import dataclasses
from pathlib import Path

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import config_home_dir, write_text_file
from matformer.interface.commands.fs import resolve
from matformer.matformer_configs import MatformerConfigs, ensure_multi_entry, set_in_doc
from matformer.matformer_registry import registry
from matformer.utils import matformer_assets
from matformer.utils.schema import default_of, fields_schema, to_yamlable

SECTION_ORDER = ("model", "masking", "tokenizer", "data", "training", "validation",
                 "task", "checkpoint", "weights", "plugin", "activation_store")
_NESTED_ONLY_CATEGORIES = frozenset({"layer", "sequence_mixer"})
_set_in_doc = set_in_doc


def _is_multi(section: str) -> bool:
    return section in registry.list_categories(multi_only=True)


def _require_definition(section: str, variant: str | None) -> tuple[str | None, dict, type]:
    resolved_var, extra = registry.resolve_variant(section, variant)
    definition = registry.get_definition(section, resolved_var)
    if not (isinstance(definition, type) and dataclasses.is_dataclass(definition)):
        raise ValueError(f"no config dataclass for section '{section}', variant '{variant}'")
    return resolved_var, extra, definition


def _iter_config_categories(*, include_multi: bool = True):
    multi_cats = set(registry.list_categories(multi_only=True))
    for category, cat in sorted(registry.registry.items()):
        if category in _NESTED_ONLY_CATEGORIES:
            continue
        multi = category in multi_cats
        if not include_multi and multi:
            continue
        variants = registry.dataclass_variants(category, include_aliases=True)
        if not variants:
            continue
        default_var = cat.default_variant if cat.default_variant in variants else variants[0]
        yield category, variants, default_var, multi


def _section_rank(section: str) -> tuple:
    try:
        return (0, SECTION_ORDER.index(section), section)
    except ValueError:
        return (1, 0, section)


def _expand_instance(inst) -> list:
    return fields_schema(type(inst), skip=("name",), instance=inst, flatten_nested=True, json_as_str=True)


def _default_skeleton():
    """Every single-entry config dataclass the registry knows, with expanded defaults."""
    out = []
    for category, variants, default_var, _multi in _iter_config_categories(include_multi=False):
        try:
            _resolved, _extra, definition = _require_definition(category, default_var)
            inst = definition()
            fields = _expand_instance(inst)
        except Exception:
            continue
        out.append({
            "section": category, "name": None,
            "variant": registry.variant_of(category, inst), "variants": variants,
            "multi": False, "fields": fields,
        })
    return out


def _raw_doc(path) -> dict:
    import yaml
    file = resolve(path)
    if not file.exists():
        return {}
    loaded = yaml.safe_load(file.read_text("utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _write_yaml(path, doc: dict) -> Path:
    import yaml
    return write_text_file(resolve(path, write=True), yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))


def _section_defaults(section, variant=None):
    """A section as a plain mapping of its declared defaults, None values aside."""
    cat = registry.registry.get(section)
    if cat is None:
        return {}
    try:
        _resolved, extra, definition = _require_definition(section, variant or cat.default_variant)
    except Exception:
        return {}
    result = {f.name: to_yamlable(default_of(f)) for f in dataclasses.fields(definition)
              if not f.name.startswith("_") and default_of(f) is not None}
    result.update(extra)
    return result


@registry.register_commands("config", description="Structured config files: read, edit, derive")
class ConfigCommands(MatformerCommands):
    namespace = "config"
    positionals = {"read": ("path",), "write": ("path",), "new": ("path",),
                   "derive": ("source", "target"), "add_entry": ("path",), "save": ("path",)}

    def read(self, path: str) -> dict:
        """Load a YAML config via MatformerConfigs and return expanded per-section field schemas."""
        file = str(resolve(path))
        configs, warnings_list = MatformerConfigs.soft_load(file)
        if configs is None:
            sections = _default_skeleton()
        else:
            multi_cats = set(registry.list_categories(multi_only=True))
            sections = []
            for section, name, inst in configs.iter_entries():
                try:
                    fields = _expand_instance(inst)
                except Exception as exc:
                    warnings_list.append(f"{section}{'.' + name if name else ''}: {exc}")
                    continue
                sections.append({
                    "section": section, "name": name,
                    "variant": registry.variant_of(section, inst),
                    "variants": registry.dataclass_variants(section, include_aliases=True),
                    "multi": section in multi_cats, "fields": fields,
                })
        sections.sort(key=lambda s: (_section_rank(s["section"]), s.get("name") or ""))
        out = {"path": file, "sections": sections}
        if warnings_list:
            out["warnings"] = warnings_list
        return out

    def set_variant(self, path: str, section: str, variant: str, name: str = None) -> dict:
        """Switch the registered variant of a config section (or named multi-entry) and reload."""
        resolved_var, extra, _defn = _require_definition(section, variant)
        doc = _raw_doc(path)
        if _is_multi(section):
            node = ensure_multi_entry(doc, section, name, create=True)
        else:
            node = doc.setdefault(section, {})
            if not isinstance(node, dict):
                raise ValueError(f"section '{section}' must be a mapping, got {type(node).__name__}")
        node["type"] = resolved_var
        if section == "model" and variant == "default":
            node.pop("model_class", None)
        else:
            node.update(extra)
        _write_yaml(path, doc)
        return self.read(path)

    def variant_schema(self, category: str, variant: str) -> dict:
        """Return the expanded dataclass field schema for a registered category variant."""
        _resolved, extra, definition = _require_definition(category, variant)
        inst = definition(**extra) if extra else definition()
        return {
            "category": category, "variant": variant, "class": definition.__name__,
            "multi": _is_multi(category),
            "fields": _expand_instance(inst),
        }

    def explore_data(self, path: str, entry: str = None, n: int = 5) -> dict:
        """Query MatformerDataModule from a config file and preview sample records."""
        from matformer.utils.presentations.table import Table
        cfgs = MatformerConfigs.create_configs([str(resolve(path))])
        if not hasattr(cfgs, "data"):
            raise ValueError("This config has no 'data' section.")
        data_group = cfgs.data
        entry = entry or next(iter(data_group.objects))
        data_cfg = data_group[entry]
        tok = cfgs.tokenizer.instantiate() if hasattr(cfgs, "tokenizer") else None
        dm = data_cfg.instantiate(tokenizer=tok, configs=cfgs)
        dm.setup("fit")
        limit = max(1, min(int(n or 5), 25))
        rows = []
        for idx, item in zip(range(limit), dm.train_dataloader()):
            if hasattr(item, "tensor"):
                t = item.tensor
                meta = getattr(item, "attributes", {}) or {}
                rows.append({"idx": idx, "type": type(item).__name__, "shape": str(tuple(t.shape)),
                             "dtype": str(t.dtype).replace("torch.", ""),
                             "meta_keys": ", ".join(sorted(meta.keys()))})
            elif isinstance(item, dict):
                rows.append({"idx": idx, "keys": ", ".join(sorted(item.keys())),
                             "preview": str({k: str(v)[:60] for k, v in list(item.items())[:4]})})
            else:
                rows.append({"idx": idx, "preview": str(item)[:140]})
        cols = list(rows[0].keys()) if rows else ["idx", "preview"]
        return {"entry": entry, "variant": registry.variant_of("data", data_cfg),
                "samples": Table(cols, rows, empty_text="(no samples)").asdict()}

    def save(self, path: str, overrides: list = None, target: str = None) -> dict:
        """Apply override strings to the file's own document (includes stay linked)."""
        doc = _raw_doc(path)
        for o in overrides or []:
            set_in_doc(doc, o)
        _write_yaml(target or path, doc)
        return {"msg": f"saved {target or path}"}

    def home(self) -> dict:
        """Default folder for new configs: assets configs area when configured, else repo configs/."""
        return {"path": str(config_home_dir())}

    def new(self, path: str, sections: list = None, base: str = None) -> dict:
        """Create a new config file from registry section defaults and/or an inherited base config."""
        target = resolve(path, write=True)
        if target.is_dir():
            raise ValueError(f"'{path}' is a directory; include a .yaml filename (e.g. {target / 'config.yaml'}).")
        if target.suffix.lower() not in (".yaml", ".yml"):
            target = target.with_suffix(".yaml")
        doc = {"includes": [matformer_assets.shrink(str(resolve(base)))]} if base else {}
        for section in sections or []:
            sec = str(section).strip()
            if not sec:
                continue
            if "." in sec:
                cat, entry_name = sec.split(".", 1)
                doc.setdefault(cat, []).append({"name": entry_name, **_section_defaults(cat)})
            elif _is_multi(sec):
                doc.setdefault(sec, []).append({"name": "default", **_section_defaults(sec)})
            else:
                doc[sec] = _section_defaults(sec)
        _write_yaml(str(target), doc)
        return {"msg": f"created {target}", "path": str(target)}

    def write(self, path: str, text: str) -> dict:
        """Validate YAML syntax and write raw config text to disk."""
        import yaml
        try:
            yaml.safe_load(text)
        except yaml.YAMLError as problem:
            raise ValueError(f"not valid YAML: {problem}")
        write_text_file(resolve(path, write=True), text)
        return {"msg": f"written {path}"}

    def derive(self, source: str, target: str, overrides: list = None) -> dict:
        """'Duplicate to inherit': the child keeps {includes: [source]} + only the overrides."""
        doc = {"includes": [matformer_assets.shrink(str(resolve(source)))]}
        for o in overrides or []:
            set_in_doc(doc, o)
        _write_yaml(target, doc)
        return {"msg": f"derived {target} from {source}"}

    def sections(self) -> list:
        """List all top-level configurable registry sections, their variants, and default variant."""
        out = [
            {"category": cat, "default": default_var, "variants": variants, "multi": multi}
            for cat, variants, default_var, multi in _iter_config_categories(include_multi=True)
        ]
        out.sort(key=lambda item: _section_rank(item["category"]))
        return out

    def add_entry(self, path: str, section: str, name: str = None, variant: str = None) -> dict:
        """Add a new section (or named multi-section entry) with the chosen variant to a config file."""
        if not registry.dataclass_variants(section, include_aliases=True):
            raise ValueError(f"unknown or non-config section '{section}'")
        chosen_var = variant or (registry.registry[section].default_variant if section in registry.registry else None)
        resolved_var, extra, _defn = _require_definition(section, chosen_var)
        doc = _raw_doc(path)
        if _is_multi(section):
            entry_name = (name or "").strip() or "default"
            if ensure_multi_entry(doc, section, entry_name, create=False) is not None:
                raise ValueError(f"entry '{section}.{entry_name}' already exists")
            entry = ensure_multi_entry(doc, section, entry_name, create=True)
            if resolved_var:
                entry["type"] = resolved_var
            entry.update(extra)
            _write_yaml(path, doc)
            return {"msg": f"added {section}.{entry_name}"}
        existing = doc.get(section)
        if isinstance(existing, dict) and existing:
            if variant:
                existing["type"] = resolved_var
                existing.update(extra)
                _write_yaml(path, doc)
                return {"msg": f"updated {section} ({variant})"}
            raise ValueError(f"section '{section}' already exists")
        doc[section] = {**({"type": resolved_var} if resolved_var else {}), **extra}
        _write_yaml(path, doc)
        return {"msg": f"added {section}"}

    def fields_catalog(self) -> list:
        """Return a flat catalog of every registered config dataclass field across all categories."""
        out = []
        for category in sorted(registry.registry):
            for variant in registry.dataclass_variants(category):
                try:
                    definition = registry.get_definition(category, variant)
                except Exception:
                    continue
                if not (isinstance(definition, type) and dataclasses.is_dataclass(definition)):
                    continue
                try:
                    expanded = _expand_instance(definition())
                except Exception:
                    expanded = fields_schema(definition, skip=("name",), json_as_str=True)
                out.extend(
                    {"path": f"{category}.{f['name']}", "section": category, "variant": variant,
                     "kind": f["kind"], "default": f["default"], "doc": f["doc"],
                     "options": f.get("options", [])}
                    for f in expanded
                )
        return out

    def delete_section(self, path: str, section: str, name: str = None) -> dict:
        """Drop a whole section (or one named entry of a listed section) from the file."""
        doc = _raw_doc(path)
        if name and isinstance(doc.get(section), list):
            doc[section] = [e for e in doc[section]
                            if not (isinstance(e, dict) and e.get("name") == name)]
            if not doc[section]:
                doc.pop(section)
        else:
            doc.pop(section, None)
        _write_yaml(path, doc)
        return {"msg": f"removed {section}" + (f".{name}" if name else "")}
