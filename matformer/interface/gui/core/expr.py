"""The page expression language: templating, value filters, row transforms, conditions.

This is the part of the interpreter a backend never sees: it turns what a spec wrote
(``"{row.path}"``, ``{ type = "kv" }``, ``{ when = { loaded = true } }``) into plain Python
values and row lists. A Tk, curses or web renderer all consume the same answers.
"""
import json

# ── templating ────────────────────────────────────────────────────────────────────────────────
def _lookup(context, dotted):
    found = context
    for part in str(dotted).split("."):
        if isinstance(found, dict):
            found = found.get(part)
        elif isinstance(found, (list, tuple)) and part.isdigit():
            found = found[int(part)] if int(part) < len(found) else None
        else:
            found = getattr(found, part, None)
        if found is None:
            return None
    return found


def _named(context, path):
    """A path as a page writes it: `row.path`, `state.loaded`, `value.filter`, `var.dark`.
    `data.` is implied. `a ?? b ?? c` takes the first that has a value."""
    if "??" in path:
        for alternative in path.split("??"):
            value = _named(context, alternative.strip())
            if value not in (None, ""):
                return value
        return None
    if "." not in path and path not in context:
        return _lookup(context.get("data", {}), path)
    head = path.split(".", 1)[0]
    if head in context:
        return _lookup(context, path)
    return _lookup(context.get("data", {}), path)


def _keys(argument):
    return [part.strip() for part in str(argument or "").split(",") if part.strip()]


def format_bytes(n) -> str:
    if n is None or isinstance(n, bool) or not isinstance(n, (int, float)):
        return "-"
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TiB"


FILTERS = {
    "yesno": lambda v, arg: "yes" if v else "no",
    "join": lambda v, arg: str(arg).join(str(one) for one in (v or [])),
    "trim": lambda v, arg: str(v or "").replace(arg, ""),
    "round": lambda v, arg: round(float(v), int(arg or 4)),
    "g": lambda v, arg: f"{float(v):.3g}",
    "pct": lambda v, arg: f"{float(v):.1%}",
    "lower": lambda v, arg: str(v or "").lower(),
    "text": lambda v, arg: as_text(v),
    "json": lambda v, arg: _parsed(v),
    "split": lambda v, arg: [one.strip() for one in str(v or "").split(arg) if one.strip()],
    "splitlines": lambda v, arg: [one.strip() for one in str(v or "").splitlines() if one.strip()],
    "lines": lambda v, arg: "\n".join(str(one) for one in (v or [])),
    "without": lambda v, arg: {k: value for k, value in v.items()
                               if k not in _keys(arg)} if isinstance(v, dict) else v,
    "only": lambda v, arg: {k: value for k, value in v.items()
                            if k in _keys(arg)} if isinstance(v, dict) else v,
    "int": lambda v, arg: int(float(v)) if str(v or "").strip() else 0,
    "float": lambda v, arg: float(v) if str(v or "").strip() else 0.0,
    "opt": lambda v, arg: (str(v).strip() or None) if v is not None else None,
    "opt_int": lambda v, arg: int(float(str(v).strip())) if str(v or "").strip() else None,
    "opt_float": lambda v, arg: float(str(v).strip()) if str(v or "").strip() else None,
    "csv": lambda v, arg: [x.strip() for x in str(v or "").split(",") if x.strip()] or None,
    "csv_int": lambda v, arg: [int(x.strip()) for x in str(v or "").split(",") if x.strip().lstrip("-").isdigit()] or None,
    "csv_id": lambda v, arg: [int(x.strip()) if x.strip().isdigit() else x.strip() for x in str(v or "").split(",") if x.strip()] or None,
    "slice": lambda v, arg: str(v or "")[slice(*(int(x) if x else None for x in str(arg).split(",")))],
    "pluck": lambda v, arg: [r.get(arg) for r in (v or []) if isinstance(r, dict) and arg in r],
    "pluck_if": lambda v, arg: [
        r.get(arg.split(",", 1)[0].strip())
        for r in (v or [])
        if isinstance(r, dict)
        and arg.split(",", 1)[0].strip() in r
        and r.get(arg.split(",", 1)[1].strip())
    ] if "," in str(arg) else [],
    "len": lambda v, arg: len(v) if v is not None else 0,
    "bytes": lambda v, arg: format_bytes(v),
}


def _parsed(text):
    try:
        return json.loads(str(text))
    except (json.JSONDecodeError, TypeError):
        return text


def _filtered(value, filters):
    for part in filters:
        name, _, argument = part.partition("(")
        if name not in FILTERS:
            return value
        value = FILTERS[name](value, argument.rstrip(")"))
    return value


def _token(body, context):
    path, sep, fallback = body.partition("|")
    parts = path.split(":")
    value = _named(context, parts[0].strip())
    value = _filtered(value, parts[1:])
    if value is None or value == "":
        return fallback if sep else value
    return value


def _substitute(text, context):
    """`{state.source|no model loaded}`; `{count.nodes#node#nodes}` picks singular/plural."""
    out = text
    while "{" in out and "}" in out:
        start, stop = out.index("{"), out.index("}", out.index("{"))
        body = out[start + 1:stop]
        if body.count("#") == 2:
            path, one, many = body.split("#")
            got = _named(context, path.strip())
            count = got if isinstance(got, int) else 0
            out = f"{count} {one if count == 1 else many}" + out[stop + 1:]
            continue
        got = _token(body, context)
        out = out[:start] + ("" if got is None else str(got)) + out[stop + 1:]
    return out


def resolve(value, context):
    """`"{row.path}"` becomes the object, `"server: {server}"` becomes a string. Dicts and lists
    recurse; a resolved None is dropped from params, which is how an unset optional stays unset."""
    if isinstance(value, str):
        if value.startswith("{") and value.endswith("}") and value.count("{") == 1 \
                and "#" not in value:
            return _token(value[1:-1], context)
        return _substitute(value, context)
    if isinstance(value, dict):
        return {k: resolve(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, context) for v in value]
    return value


def params_of(node, context, method=None):
    out = {}
    for key, value in (node.get("params") or {}).items():
        got = resolve(value, context)
        if got is not None and got != "":
            out[key] = got
        elif key in (node.get("keep") or []):
            out[key] = got
    if method is not None:
        out["cmd"] = method
    return out


def transport(node, context, via=None):
    """Either a bare method and params, or one operation of a command interpreter the page names
    as `via` (slurm.call, mdat.call): the envelope stays out of the spec."""
    if node.get("cmd"):
        method = resolve(node["cmd"], context)
        if node.get("args") is not None:
            return via, {"cmd": method, "args": resolve(node["args"], context)}
        return via, params_of(node, context, method)
    params = params_of(node, context)
    if node.get("args") is not None:
        params = {**params, "args": resolve(node["args"], context)}
    return node.get("rpc"), params or None


def via_of(page):
    return getattr(page, "spec", {}).get("page", {}).get("via")


# ── transforms: payload -> rows ──────────────────────────────────────────────────────────────
def as_text(value):
    """Any value, readable in one cell: a dict of small things beats a truncated repr."""
    if value in (None, "", {}, []):
        return "-"
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return ", ".join(f"{key}={as_text(one)}" for key, one in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(as_text(one) for one in value)
    return str(value)


def rows_of(payload):
    if isinstance(payload, dict) and payload.get("__table__"):
        return payload.get("rows") or []
    if isinstance(payload, dict):
        return payload.get("rows") or payload.get("list") or []
    return payload if isinstance(payload, (list, tuple)) else []


def _info(payload, node):
    if not isinstance(payload, dict):
        return []
    rows = _kv(payload.get(node.get("info_from", "entry")) or {},
               {"format": node.get("format", "text")})
    if node.get("info_extra"):
        rows += _pairs(payload, {"pairs": node["info_extra"]})
    return rows


def _kv(payload, node):
    if not isinstance(payload, dict):
        return []
    rows = []
    for key in (node.get("keys") or sorted(payload)):
        value = payload.get(key)
        if key in (node.get("drop") or []):
            continue
        if value in (None, "", []) and node.get("skip_empty", True):
            continue
        if node.get("format") == "text":
            value = as_text(value)
        rows.append({"property": key, "value": _human_bytes(key, value, node.get("humanize", []),
                                                          node.get("unit", "GiB"),
                                                          node.get("shift", 2 ** 30))})
    if node.get("extra"):
        rows += _pairs(payload, {"pairs": node["extra"]})
    return rows


def _human_bytes(key, value, prefixes, unit, shift):
    if any(str(key).startswith(p) for p in prefixes) and isinstance(value, (int, float)) \
            and not isinstance(value, bool):
        return f"{value / shift:.1f} {unit}"
    return value


def _pairs(payload, node):
    if not isinstance(payload, dict):
        return []
    rows = []
    for pair in node.get("pairs", []):
        value = _lookup(payload, pair.get("from", pair["property"]))
        if pair.get("join") and isinstance(value, (list, tuple)):
            value = pair["join"].join(str(one) for one in value)
        if pair.get("format") == "text":
            value = as_text(value)
        if value in (None, "", []) and pair.get("fallback"):
            value = pair["fallback"]
        if value in (None, "", []) and not pair.get("keep"):
            continue
        rows.append({"property": pair["property"], "value": value})
    return rows


def _rename(payload, node):
    rows = rows_of(payload)
    pairs = node.get("rename") or {}
    return [{pairs.get(k, k): v for k, v in row.items()} for row in rows]


def _pool(payload, node):
    if not isinstance(payload, dict):
        return []
    shift, unit = node.get("shift", 2 ** 20), node.get("unit", "MiB")
    column = node.get("column", "pool")
    return [{column: key, "value": f"{value / shift:,.0f} {unit}"}
            for key, value in payload.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)]


def _items(payload, node):
    column = node.get("column", "item")
    return [{column: one} for one in (payload or [])]


def _flattr(payload, node):
    wanted = node.get("only") or []
    rows = rows_of(payload)
    return [{k: r.get(k) for k in wanted} for r in rows] if wanted else rows


TRANSFORMS = {"info": _info, "kv": _kv, "pairs": _pairs, "rename": _rename, "pool": _pool,
              "items": _items, "flattr": _flattr}


# ── conditions (one implementation for the whole GUI) ────────────────────────────────────────
def test(condition, values):
    if not condition:
        return True
    if isinstance(condition, list):
        return all(test(one, values) for one in condition)
    if "any" in condition:
        return any(test(one, values) for one in condition["any"])
    if "all" in condition:
        return all(test(one, values) for one in condition["all"])
    if "not" in condition:
        return not test(condition["not"], values)
    value = _named(values, condition.get("field", ""))
    if "is" in condition:
        return value == resolve(condition["is"], values)
    if "equals" in condition:
        return value == resolve(condition["equals"], values)
    if "in" in condition:
        return value in resolve(condition["in"], values)
    if "not_in" in condition:
        return value not in resolve(condition["not_in"], values)
    if condition.get("truthy"):
        return bool(value)
    if "not_truthy" in condition:
        return not bool(value) if condition["not_truthy"] else bool(value)
    if "contains" in condition:
        return str(condition["contains"]) in str(value or "")
    if "not_contains" in condition:
        return str(condition["not_contains"]) not in str(value or "")
    if "exists" in condition:
        return (value is not None) == bool(condition["exists"])
    return True


def message(payload):
    for key in ("msg", "message", "text", "toast", "detail"):
        if isinstance(payload, dict) and payload.get(key):
            return str(payload[key])
    return ""
