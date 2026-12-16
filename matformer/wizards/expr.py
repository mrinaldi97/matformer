"""Pure expression, filter, condition, and dotted-path evaluator for TOML wizards.

Zero framework dependencies: handles ``${expr ?? fallback | filter(arg)}`` templates,
declarative ``when`` condition trees, value coercion, and dotted-path document mutations.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

_REF = re.compile(r"\$\{([^}]+)\}")
_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?\d+\.\d+")
UNSET = object()


def parse_string_list(value) -> list[str]:
    """Normalize a list, JSON/Python list literal, or comma/newline string to ``list[str]``."""
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw[0] in "[(" and raw[-1] in "])":
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(raw)
                    if isinstance(parsed, (list, tuple)):
                        return parse_string_list(list(parsed))
                except (ValueError, SyntaxError):
                    pass
            raw = raw[1:-1]
        return [p.strip().strip("'\"") for p in re.split(r"[,\n]+", raw) if p.strip().strip("'\"")]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, (list, tuple)):
                out.extend(parse_string_list(item))
            else:
                text = str(item).strip()
                if text and text[0] in "[(" and text[-1] in "])":
                    out.extend(parse_string_list(text))
                elif text:
                    out.append(text)
        return out
    text = str(value).strip()
    return [text] if text else []


def coerce(kind: str, value):
    if value is None or not isinstance(value, str):
        return value
    raw = value.strip()
    if not raw:
        return None if kind in ("int", "float", "json", "bool") else ""
    if kind == "int":
        try:
            return int(float(raw))
        except ValueError:
            return value
    if kind == "float":
        try:
            return float(raw)
        except ValueError:
            return value
    if kind == "bool":
        low = raw.lower()
        return True if low in ("true", "1", "yes", "y") else (False if low in ("false", "0", "no", "n") else None)
    if kind == "json":
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return value
    if kind == "choice" and raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    return value


def get_path(mapping: dict, path: str):
    if not isinstance(mapping, dict):
        return UNSET
    if path in mapping:
        return mapping[path]
    node: Any = mapping
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and _INT_RE.fullmatch(part):
            idx = int(part)
            if -len(node) <= idx < len(node):
                node = node[idx]
            else:
                return UNSET
        else:
            return UNSET
    return node


def set_path(root: dict, path: str, value) -> None:
    parts = path.split(".")
    node: Any = root
    for idx, part in enumerate(parts[:-1]):
        if isinstance(node, list) and _INT_RE.fullmatch(part):
            node = node[int(part)]
        elif part in node and isinstance(node[part], (dict, list)):
            node = node[part]
        else:
            node[part] = [] if parts[idx + 1].isdigit() else {}
            node = node[part]
    last = parts[-1]
    if isinstance(node, list) and _INT_RE.fullmatch(last):
        node[int(last)] = value
    elif isinstance(node, dict):
        node[last] = value


def del_path(root: dict, path: str) -> None:
    parts = path.split(".")
    node: Any = root
    for part in parts[:-1]:
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and _INT_RE.fullmatch(part) and -len(node) <= int(part) < len(node):
            node = node[int(part)]
        else:
            return
    if isinstance(node, dict):
        node.pop(parts[-1], None)


def clean_dict(obj, *, omit_empty: bool = True):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            cleaned = clean_dict(v, omit_empty=omit_empty)
            if omit_empty and (cleaned is None or (isinstance(cleaned, str) and not cleaned.strip())):
                continue
            out[k] = cleaned
        return out
    if isinstance(obj, list):
        return [clean_dict(v, omit_empty=omit_empty) for v in obj]
    return obj


def _parse_literal(arg: str):
    s = arg.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    if s in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[s]
    if _INT_RE.fullmatch(s):
        return int(s)
    if _FLOAT_RE.fullmatch(s):
        return float(s)
    return s


def resolve_atom(atom: str, ctx: dict):
    s = atom.strip()
    if (len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"')) or s in ("true", "false", "null") or _INT_RE.fullmatch(s) or _FLOAT_RE.fullmatch(s):
        return _parse_literal(s)
    key = s[8:] if s.startswith("answers.") else s
    doc = ctx.get("__doc__")
    if isinstance(doc, dict):
        got = get_path(doc, key)
        if got is not UNSET:
            return got
    return get_path(ctx, key)


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v in (None, ""):
        return False
    return bool(coerce("bool", v) if isinstance(v, str) else v)


def _to_positive(v):
    n = coerce("int", v) if isinstance(v, str) else v
    return n if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0 else None


def _to_int_list(v):
    if v in (None, ""):
        return None
    if isinstance(v, list):
        return v
    parsed = coerce("json", v)
    return parsed if isinstance(parsed, list) else [int(p) for p in parse_string_list(v)]


def _map_filter(v, arg: str):
    table = {k.strip(): _parse_literal(val.strip()) for p in arg.split(",") for k, sep, val in [p.partition("=")] if sep}
    return table.get(str(v), v)


_FILTERS: dict[str, Any] = {
    "default": lambda v, a: _parse_literal(a) if v in (None, "", []) else v,
    "nonempty": lambda v, _: None if v in (None, "", [], {}) else v,
    "list": lambda v, _: parse_string_list(v),
    "int": lambda v, _: (n if isinstance(n := coerce("int", v), int) and not isinstance(n, bool) else None),
    "float": lambda v, _: (float(n) if isinstance(n := coerce("float", v), (int, float)) and not isinstance(n, bool) else None),
    "bool": lambda v, _: _to_bool(v),
    "flag": lambda v, _: True if _to_bool(v) else None,
    "positive": lambda v, _: _to_positive(v),
    "json": lambda v, _: coerce("json", v),
    "int_list": lambda v, _: _to_int_list(v),
    "len": lambda v, _: len(v) if v is not None else 0,
    "join": lambda v, a: str(_parse_literal(a) if a else ", ").join(str(x) for x in (v or [])),
    "trim": lambda v, _: str(v).strip() if v is not None else "",
    "lower": lambda v, _: str(v).lower() if v is not None else "",
    "ext": lambda v, _: (t.rsplit(".", 1)[-1].lower() if "." in (t := str(v or "").strip()) else ""),
    "add": lambda v, a: (int(v) + int(_parse_literal(a))) if v not in (None, "") else None,
    "min": lambda v, a: min(int(v), int(_parse_literal(a))) if v not in (None, "") else None,
    "map": _map_filter,
}


def eval_expr(expr: str, ctx: dict):
    base, *filters = [p.strip() for p in expr.split("|")]
    val = UNSET
    for alt in base.split("??"):
        cand = resolve_atom(alt, ctx)
        if cand is not UNSET and cand not in (None, ""):
            val = cand
            break
        if val is UNSET and cand is not UNSET:
            val = cand
    if val is UNSET:
        if not filters:
            return UNSET
        val = None
    for spec in filters:
        name, has_arg, rest = spec.partition("(")
        arg = rest[:-1] if has_arg and rest.endswith(")") else rest
        fn = _FILTERS.get(name.strip())
        if fn:
            val = fn(val, arg)
    return val


def substitute(value, ctx: dict):
    """Recursive ``${expr}`` substitution preserving scalar/container types on full matches."""
    if isinstance(value, str):
        m = _REF.fullmatch(value.strip())
        if m:
            got = eval_expr(m.group(1), ctx)
            return value if got is UNSET else got
        return _REF.sub(lambda m: m.group(0) if (g := eval_expr(m.group(1), ctx)) is UNSET else ("" if g is None else str(g)), value)
    if isinstance(value, list):
        return [substitute(one, ctx) for one in value]
    if isinstance(value, dict):
        return {k: substitute(v, ctx) for k, v in value.items()}
    return value


def resolved(value, ctx: dict):
    res = substitute(value, ctx)
    return None if isinstance(res, str) and "${" in res else res


def _num_cmp(v, target, op) -> bool:
    n = coerce("float", v) if isinstance(v, str) else v
    return isinstance(n, (int, float)) and not isinstance(n, bool) and op(n, target)


_COND_OPS: dict[str, Any] = {
    "is": lambda v, t: v == t,
    "in": lambda v, t: v in t,
    "not_in": lambda v, t: v not in t,
    "truthy": lambda v, t: bool(v) if t else True,
    "contains": lambda v, t: (t in v if isinstance(v, (list, tuple, set)) else str(t) in str(v or "")),
    "not_contains": lambda v, t: (t not in v if isinstance(v, (list, tuple, set)) else str(t) not in str(v or "")),
    "exists": lambda v, t: (v is not None) == bool(t),
    "gt": lambda v, t: _num_cmp(v, t, lambda a, b: a > b),
    "lt": lambda v, t: _num_cmp(v, t, lambda a, b: a < b),
    "startswith": lambda v, t: str(v or "").startswith(str(t)),
    "not_startswith": lambda v, t: not str(v or "").startswith(str(t)),
    "endswith": lambda v, t: str(v or "").lower().endswith(tuple(s.lower() for s in (t if isinstance(t, list) else [str(t)]))),
}


def test_condition(condition, ctx: dict) -> bool:
    if not condition:
        return True
    if isinstance(condition, list):
        return all(test_condition(one, ctx) for one in condition)
    if "any" in condition:
        return any(test_condition(one, ctx) for one in condition["any"])
    if "all" in condition:
        return all(test_condition(one, ctx) for one in condition["all"])
    if "not" in condition:
        return not test_condition(condition["not"], ctx)
    raw = resolve_atom(condition.get("field", ""), ctx)
    val = None if raw is UNSET else raw
    for op, fn in _COND_OPS.items():
        if op in condition:
            return fn(val, condition[op])
    return True
