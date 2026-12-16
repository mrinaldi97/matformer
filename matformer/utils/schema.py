# matformer/utils/schema.py
import ast
import dataclasses
import functools
import inspect
import json
import re
import textwrap
from pathlib import Path

from matformer.logging.run_db import jsonable as to_yamlable
from matformer.utils import env_variables

_LITERAL = re.compile(r"Literal\[(.+?)\]")
_SCHEMA_FILE = Path(__file__).with_name("schema.yaml")


@functools.lru_cache(maxsize=1)
def _spec() -> dict:
    import yaml
    data = yaml.safe_load(_SCHEMA_FILE.read_text("utf-8")) or {}
    return {
        "basic_fields": data.get("basic_fields") or {},
        "registry_fields": data.get("registry_fields") or {},
        "allow_nope": frozenset(data.get("allow_nope") or ()),
        "scientific_fields": frozenset(data.get("scientific_fields") or ()),
        "radio_options": data.get("radio_options") or {},
        "path_hints": tuple(data.get("path_hints") or ()),
    }


def format_float_value(name: str, value):
    if isinstance(value, float) and not isinstance(value, bool):
        if name in _spec()["scientific_fields"] or (0 < abs(value) < env_variables.SCHEMA_SCIENTIFIC_THRESHOLD):
            return f"{value:.6g}"
    return value


def registry_options_for(field_name: str) -> list:
    spec = _spec()
    if not (category := spec["registry_fields"].get(field_name)):
        return []
    try:
        from matformer.matformer_registry import registry
        cat = registry.registry.get(category)
        if cat is None or not cat.variants:
            return []
        opts = sorted(cat.variants.keys())
        if field_name in spec["allow_nope"] and "nope" not in opts:
            opts.append("nope")
        return opts
    except Exception:
        return []


@functools.lru_cache(maxsize=128)
def _class_comments(config_class) -> tuple[dict, dict]:
    docs, sections = {}, {}
    for klass in reversed(inspect.getmro(config_class)):
        try:
            source = textwrap.dedent(inspect.getsource(klass))
            node = next((c for c in ast.parse(source).body if isinstance(c, ast.ClassDef)), None)
        except (OSError, TypeError, SyntaxError):
            continue
        if node is None:
            continue
        lines, body_indent, current = source.splitlines(), (node.body[0].col_offset if node.body else 4), None
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                ann = ast.unparse(stmt.annotation) if stmt.annotation else ""
                if stmt.target.id.startswith("_") or ann.startswith("ClassVar"):
                    continue
                if "#" in (line := lines[stmt.end_lineno - 1]) and (trailing := line.split("#", 1)[1].strip()):
                    docs[stmt.target.id] = trailing
                comments, idx = [], stmt.lineno - 2
                while idx >= 0:
                    s, ind = lines[idx].strip(), len(lines[idx]) - len(lines[idx].lstrip())
                    if not s and not comments:
                        idx -= 1
                    elif s.startswith("#") and ind == body_indent:
                        comments.append(s.lstrip("#").strip())
                        idx -= 1
                    else:
                        break
                current = comments[0] if len(comments) == 1 else (None if len(comments) > 1 else current)
                if current:
                    sections[stmt.target.id] = current
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                current = None
    return docs, sections


def field_docs(config_class) -> dict: return _class_comments(config_class)[0]
def field_sections(config_class) -> dict: return _class_comments(config_class)[1]


def is_path_name(name: str) -> bool:
    low = str(name).lower()
    return any(h in low for h in _spec()["path_hints"]) and not low.endswith("class")


def is_path_field(field) -> bool:
    tl = str(field.type).lower()
    return "str" in tl and not any(k in tl for k in ("list", "dict", "tuple")) and is_path_name(field.name)


def kind_of(field) -> str:
    t, tl = str(field.type), str(field.type).lower()
    if "Literal" in t: return "choice"
    if "bool" in tl: return "bool"
    if any(k in tl for k in ("list", "dict", "tuple")): return "json"
    if "float" in tl: return "float"
    if "int" in tl: return "int"
    if is_path_field(field): return "path"
    return "text" if "str" in tl else "json"


def literal_options(field) -> list:
    m = _LITERAL.search(str(field.type))
    return [o.strip().strip("'\"") for o in m.group(1).split(",")] if m else []


def default_of(field):
    if field.default is not dataclasses.MISSING:
        return field.default
    if field.default_factory is not dataclasses.MISSING:
        try:
            return field.default_factory()
        except Exception:
            return None
    return None


def fields_schema(config_class, skip=(), *, instance=None, flatten_nested=False, prefix: str = "",
                  json_as_str: bool = False, _nested_prefix: str = "", _inherited_adv: bool = False) -> list:
    spec = _spec()
    docs, sections = _class_comments(config_class)
    basic_order = getattr(config_class, "_basic_fields", None) or spec["basic_fields"].get(config_class.__name__)
    basic_set = set(basic_order or ())
    live_fields = getattr(config_class, "_live_fields", None)
    non_live = set(getattr(config_class, "_non_live_fields", ()) or ())
    fields_list = list(dataclasses.fields(config_class))
    if basic_order is not None:
        rank = {n: i for i, n in enumerate(basic_order)}
        fields_list.sort(key=lambda f: (0, rank[f.name]) if f.name in rank else (1, 0))
    flatten_all = flatten_nested is True
    flatten_names = flatten_nested if isinstance(flatten_nested, (tuple, list, set, frozenset)) else ()
    radio_opts, out = spec["radio_options"], []
    for f in fields_list:
        if f.name in skip or f.name.startswith("_"):
            continue
        meta, kind, default = f.metadata or {}, kind_of(f), default_of(f)
        val = getattr(instance, f.name, default) if instance is not None else default
        full = f"{prefix}.{f.name}" if prefix else f.name
        is_adv = (meta["level"] != "basic") if "level" in meta else ((f.name not in basic_set) if basic_order is not None else None)
        if (flatten_all or f.name in flatten_names) and dataclasses.is_dataclass(val) and not isinstance(val, type):
            sub = f"{_nested_prefix}.{f.name}" if _nested_prefix else f.name
            out.extend(fields_schema(type(val), skip=skip if flatten_names else (), instance=val,
                                     flatten_nested=flatten_nested, prefix=full, json_as_str=json_as_str,
                                     _nested_prefix=sub, _inherited_adv=bool(is_adv) or _inherited_adv))
            continue
        raw_type = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
        label = f.name.replace("_", " ").capitalize()
        entry = {
            "name": full, "label": f"{_nested_prefix.replace('_', ' ')} · {label}" if (_nested_prefix and flatten_all) else label,
            "type": raw_type.removeprefix("typing."), "kind": kind,
            "doc": docs.get(f.name, ""), "section": sections.get(f.name, ""),
            "live": bool(meta["live"]) if "live" in meta else (f.name in live_fields if live_fields is not None else f.name not in non_live),
        }
        if is_adv is not None:
            entry["advanced"] = is_adv
        if _nested_prefix and flatten_all:
            entry["group"], entry["advanced"] = _nested_prefix, bool(entry.get("advanced")) or _inherited_adv
        if f.name in radio_opts:
            entry.update(kind="radio", options=list(radio_opts[f.name]))
        elif reg_opts := registry_options_for(f.name):
            entry.update(kind="choice", options=reg_opts, editable=True)
        elif kind == "choice":
            entry["options"] = literal_options(f)
        if isinstance(val, (tuple, set, list, dict)) and entry["kind"] not in ("choice", "radio"):
            entry["kind"] = "json"
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            yv = to_yamlable(val)
            if flatten_names:
                entry.update(kind="json", default=json.dumps(yv, default=str) if json_as_str else yv)
            else:
                entry.update(kind="nested", children=fields_schema(type(val)), default=yv)
        elif entry["kind"] == "json":
            yv = to_yamlable(val)
            entry["default"] = json.dumps(yv, default=str) if (json_as_str and yv is not None) else yv
        else:
            entry["default"] = to_yamlable(val) if isinstance(val, (tuple, set)) else format_float_value(f.name, val)
        out.append(entry)
    return out
