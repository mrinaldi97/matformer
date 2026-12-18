"""Shared N-template expansion, collapse, and structured metric-summary grouping.

Pure stdlib (no torch/einx imports) so CheckpointHolder, plugin/param commands, GUI widgets,
and MCP result navigation all share one DRY implementation.
"""
from __future__ import annotations

import fnmatch
import math
import re
from typing import Any, Iterable, Optional

_LAYER_UNDERSCORE_RE = re.compile(r"\blayer_(\d+)\b")
_SEP_SPLIT_RE = re.compile(r"([./])")


_LAYER_N_RE = re.compile(r"\blayer_N\b")
_LAYERS_SEG_RE = re.compile(r"(?:^|[.*])layers\.([^.]+)(?:\.|$)")
_LAYER_IDX_RE = re.compile(r"(?:layers|blocks\.layers)\.(\d+)")
_COMPONENT_RULES = (
    ("rope", "rope", ("rope", "rotary"), ("rotary",)),
    ("embed", "embedding", ("embed", "wte", "wpe"), ()),
    ("attn_kernel", "attention_kernel", ("attn_kernel",), ("attentionkernel", "sdpakernel")),
    ("norm", "norm", ("norm", "ln_", "rmsnorm"), ("rmsnorm", "layernorm")),
    ("attn", "attention", ("attn", "attention", "mixer", "qkv", "q_proj", "k_proj", "v_proj", "o_proj"), ("attention",)),
    ("mlp", "mlp", ("mlp", "ffn", "gate_proj", "up_proj", "down_proj"), ("swiglu", "geglu", "mlp")),
    ("head", "head", ("head", "lm_head", "classifier"), ()),
    ("block", "block", ("block",), ("layer",)),
)


def classify_component(name: str, module: Any = None, *, include_block: bool = True) -> tuple[str, str]:
    lowered = str(name or "").lower()
    kind = type(module).__name__.lower() if module is not None else ""
    for comp, fam, name_toks, cls_toks in _COMPONENT_RULES:
        if not include_block and comp == "block":
            continue
        if any(t in lowered for t in name_toks) or (kind and any(t in kind for t in cls_toks)):
            return comp, fam
    return "other", "other"


def parameter_metadata(name: str, *, is_plugin: bool = False) -> dict:
    match = _LAYER_IDX_RE.search(name)
    layer = int(match.group(1)) if match else -1
    lowered = name.lower()
    component, family = ("plugin", "plugin") if is_plugin else classify_component(name, include_block=False)
    if layer >= 0:
        section_key, section = (1, layer, f"Layer {layer}"), f"Layer {layer}"
    elif is_plugin:
        section_key, section = (2, 1, "Plugins"), "Plugins"
    elif component == "embed":
        section_key, section = (0, 0, "Embeddings"), "Embeddings"
    elif component == "head":
        section_key, section = (2, 0, "Head"), "Head"
    else:
        section_key, section = (3, 0, "Other"), "Other"
    leaf = name.rsplit(".", 1)[-1]
    return {
        "layer": layer, "family": family, "component": component,
        "section": section, "section_key": section_key,
        "is_norm": "norm" in lowered or component == "norm",
        "is_bias": leaf not in ("weight", "scale", "gamma"),
    }


def matches_layer_pattern(layer_idx: int, pattern: str, num_layers: Optional[int] = None) -> bool:
    """Match `layer_idx` against a Matformer layer rule ('even', 'odd', 'every_N',
    'every_N_offset_K', 'even_start_S_end_E', 'range_S_E', 'S_E')."""
    p = str(pattern or "").strip()
    if not p:
        return False
    parts = p.split("_")
    if parts[0] == "range":
        parts = parts[1:]
    try:
        def kw(name: str, default: int) -> int:
            return next((int(parts[i + 1]) for i, tok in enumerate(parts) if tok == name and i + 1 < len(parts)), default)
        if parts[0] == "every" and len(parts) >= 2:
            n = int(parts[1])
            return n > 0 and (layer_idx % n == kw("offset", 0) % n)
        if parts[0] in ("odd", "even"):
            start, end = kw("start", 0), kw("end", num_layers if num_layers is not None else 10**9)
            return start <= layer_idx < end and (layer_idx % 2 == 1) == (parts[0] == "odd")
        if len(parts) == 2 and parts[0].lstrip("-").isdigit() and parts[1].isdigit():
            return int(parts[0]) <= layer_idx < int(parts[1])
    except ValueError:
        return False
    return False


def parse_layer_spec(spec: Any, num_layers: int, pattern_matcher=None) -> set[int]:
    """Resolve a layer selector ('all', int, negative idx, range, slice, 'even'/'odd'/'every_N',
    list, or comma-separated spec) to a set of layer indices in [0, num_layers)."""
    if spec is None or spec is False or spec == "" or num_layers <= 0:
        return set()
    if spec is True or spec in ("all", "*"):
        return set(range(num_layers))
    if isinstance(spec, int):
        idx = spec + num_layers if spec < 0 else spec
        return {idx} if 0 <= idx < num_layers else set()
    if isinstance(spec, (range, list, tuple, set, frozenset)):
        out: set[int] = set()
        for item in spec:
            out.update(parse_layer_spec(item, num_layers, pattern_matcher))
        return out
    if isinstance(spec, str):
        matcher = pattern_matcher or (lambda i, tok: matches_layer_pattern(i, tok, num_layers))
        out = set()
        for raw in spec.split(","):
            tok = raw.strip()
            if not tok:
                continue
            if tok in ("all", "*"):
                return set(range(num_layers))
            if ":" in tok:
                parts = [int(p) if p else None for p in tok.split(":")]
                out.update(range(*slice(*parts).indices(num_layers)))
            elif "-" in tok and not tok.startswith("-"):
                a, b = (int(p.strip()) for p in tok.split("-", 1))
                out.update(i for i in range(a, b + 1) if 0 <= i < num_layers)
            elif tok.lstrip("-").isdigit():
                out.update(parse_layer_spec(int(tok), num_layers, pattern_matcher))
            else:
                out.update(i for i in range(num_layers) if matcher(i, tok))
        return out
    raise ValueError(f"Unsupported layer specification: {spec!r}")


def match_key_patterns(
    keys: Iterable[str],
    pattern: Any = "*",
    *,
    case_sensitive: bool = False,
    prefix_match: bool = False,
) -> list[str]:
    """Match keys against a glob/substring/dot-prefix pattern or list of patterns (preserving order)."""
    patterns = [pattern] if isinstance(pattern, str) else list(pattern or ["*"])
    key_list = list(keys)
    key_set = set(key_list)
    matched: dict[str, None] = {}
    for raw_pat in patterns:
        pat = (raw_pat or "*").strip()
        if not pat or pat == "*":
            for k in key_list:
                matched[k] = None
            continue
        if pat in key_set:
            matched[pat] = None
            continue
        has_glob = any(ch in pat for ch in "*?[")
        pat_cmp = pat if case_sensitive else pat.lower()
        for k in key_list:
            k_cmp = k if case_sensitive else k.lower()
            if has_glob:
                hit = fnmatch.fnmatchcase(k_cmp, pat_cmp) if case_sensitive else fnmatch.fnmatch(k_cmp, pat_cmp)
            elif prefix_match:
                hit = (k_cmp == pat_cmp) or k_cmp.startswith(pat_cmp + ".")
            else:
                hit = pat_cmp in k_cmp
            if hit:
                matched[k] = None
    return list(matched.keys())


def sub_n(item: str, i: int, sep: str = ".") -> str:
    """Replace exact 'N' delimiter-separated tokens and 'layer_N' with index `i`."""
    replaced = sep.join(str(i) if p == "N" else p for p in item.split(sep))
    return _LAYER_N_RE.sub(f"layer_{i}", replaced)


def expand_template(items: str | dict | Iterable[Any], n: Any, sep: str = ".") -> list[str]:
    """Expand 'N' / 'layer_N' templates, layer-rule tokens ('*layers.even.*', '*layers.0-11.*'),
    and '{layers, components}' dicts against layer count `n` (int or model/config)."""
    seq = [t for t in ([items] if isinstance(items, (str, dict)) else (items or [])) if t]
    cfg = None if isinstance(n, int) else getattr(n, "config", n)
    num_layers = n if isinstance(n, int) else int(getattr(cfg, "num_hidden_layers", 0) or 0)
    if num_layers <= 0:
        return [s for s in seq if isinstance(s, str)]

    out: list[str] = []
    for item in seq:
        if isinstance(item, dict):
            comps = item.get("components") or item.get("targets") or item.get("component") or ["*"]
            comps = [comps] if isinstance(comps, str) else list(comps)
            for i in sorted(parse_layer_spec(item.get("layers", item.get("layer", "all")), num_layers)):
                for c in comps:
                    c = str(c).strip()
                    out.append(f"*layers.{i}.{c.lstrip('*.')}" if any(ch in c for ch in "*?[.") else f"*layers.{i}.*{c}*")
        elif "N" in item.split(sep) or _LAYER_N_RE.search(item):
            out.extend(sub_n(item, i, sep=sep) for i in range(num_layers))
        elif (m := _LAYERS_SEG_RE.search(item)) and m.group(1) != "*" and not m.group(1).isdigit() and not any(ch in m.group(1) for ch in "*?["):
            out.extend(item[:m.start(1)] + str(i) + item[m.end(1):] for i in sorted(parse_layer_spec(m.group(1), num_layers)))
        else:
            out.append(item)
    return out


def collapse_template(items: Iterable[str], sep: str = ".") -> list[str]:
    """Inverse of expand_template (preserves CheckpointHolder semantics on dot/slash keys)."""
    return list({sep.join(re.sub(r"\d+", "N", p) for p in item.split(sep)) for item in items})


def collapse_key(key: str) -> tuple[str, Optional[str]]:
    """Collapse standalone numeric path indices across '.' and '/' to 'N'.

    Unlike naive digit replacement, preserves numeric suffixes inside metric names
    (e.g. 'sparsity_1e-6', 'top10_share', 'quantile_99pct', 'l2_norm').
    Returns (collapsed_key, extracted_index_label_or_None).
    """
    parts = _SEP_SPLIT_RE.split(str(key))
    indices: list[str] = []
    out: list[str] = []
    for tok in parts:
        if tok.isdigit():
            indices.append(tok)
            out.append("N")
        else:
            def _sub_layer(m: re.Match) -> str:
                indices.append(m.group(1))
                return "layer_N"
            out.append(_LAYER_UNDERSCORE_RE.sub(_sub_layer, tok))
    collapsed = "".join(out)
    label = "/".join(indices) if indices else None
    return collapsed, label


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def collapse_metrics(mapping: dict[str, Any], *, keep_values: bool = False) -> dict[str, Any]:
    """Collapse repetitive per-layer keys in a flat summary dict into compact N-templates.

    Singletons stay scalar; multi-layer numeric groups summarize as {count, min, max, mean, argmin, argmax}
    (or {count, values: {idx: val}} when keep_values=True).
    """
    buckets: dict[str, list[tuple[Optional[str], str, Any]]] = {}
    for k, v in mapping.items():
        tpl, idx = collapse_key(str(k))
        buckets.setdefault(tpl, []).append((idx, str(k), v))

    out: dict[str, Any] = {}
    for tpl, entries in buckets.items():
        if len(entries) == 1:
            out[entries[0][1]] = entries[0][2]
            continue
        if keep_values:
            out[tpl] = {
                "count": len(entries),
                "values": {(idx if idx is not None else orig): val for idx, orig, val in entries},
            }
            continue
        nums = [(idx if idx is not None else orig, float(val))
                for idx, orig, val in entries if _is_finite_num(val)]
        if len(nums) == len(entries):
            min_item = min(nums, key=lambda x: x[1])
            max_item = max(nums, key=lambda x: x[1])
            mean_val = sum(v for _, v in nums) / len(nums)
            out[tpl] = {
                "count": len(nums),
                "min": min_item[1],
                "max": max_item[1],
                "mean": mean_val,
                "argmin": min_item[0],
                "argmax": max_item[0],
            }
        else:
            out[tpl] = {"count": len(entries), "sample": entries[0][2]}
    return out


def _match_key_filter(key: str, pattern: str) -> bool:
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatch(key, pattern)
    return key.startswith(pattern)


def collapse_summary_view(
    summary: dict[str, Any],
    *,
    prefix: Optional[str] = None,
    metric: Optional[str] = None,
    collapse: bool = True,
    max_keys: int = 60,
) -> dict[str, Any]:
    """Produce a compact, navigable view of a large task summary (live Control or RunDB).

    Supports:
      - `prefix`: prefix or glob filter (e.g. 'weights/all/*' or 'weights/encoder/blocks/layers/3/*')
      - `metric`: suffix/stat filter (e.g. 'condition_number', 'spectral_norm', 'rms')
      - `collapse`: collapse per-layer indices via `collapse_metrics` (default True)
    """
    filtered = dict(summary)
    if prefix:
        filtered = {k: v for k, v in filtered.items() if _match_key_filter(str(k), prefix)}
    if metric:
        m_low = metric.strip().lower()
        filtered = {
            k: v for k, v in filtered.items()
            if str(k).lower().endswith(f"/{m_low}") or str(k).lower().endswith(f".{m_low}") or str(k).lower() == m_low
        }

    total_raw = len(filtered)
    view = collapse_metrics(filtered) if collapse else filtered

    if max_keys <= 0 or len(view) <= max_keys:
        return {
            "total_keys": total_raw,
            "shown_keys": len(view),
            "collapsed": collapse,
            "truncated": False,
            "summary": view,
        }

    # Prioritize aggregate/header keys (model/*, weights/all/*, family/layer aggregates) first,
    # then a sorted sample of remaining keys, plus prefix & metric-name indexes for drill-down.
    prefixes: dict[str, int] = {}
    metrics_seen: dict[str, int] = {}
    for k in filtered:
        s = str(k)
        head = s.split("/", 1)[0]
        prefixes[head] = prefixes.get(head, 0) + 1
        tail = s.rsplit("/", 1)[-1]
        metrics_seen[tail] = metrics_seen.get(tail, 0) + 1

    def _priority(k: str) -> tuple[int, str]:
        if k.startswith(("model/", "project_", "run_", "step", "epoch")):
            return (0, k)
        if k.startswith(("weights/all/", "activations/all/", "gradients/all/")):
            return (1, k)
        if k.count("/") <= 3:
            return (2, k)
        return (3, k)

    ordered = sorted(view.keys(), key=_priority)
    kept = ordered[:max_keys]
    return {
        "total_keys": total_raw,
        "collapsed_keys": len(view),
        "shown_keys": len(kept),
        "collapsed": collapse,
        "truncated": True,
        "prefixes": prefixes,
        "available_metrics": sorted(metrics_seen.keys())[:40],
        "hint": "Narrow with `metric='condition_number'` (or 'rms', 'spectral_norm', 'effective_rank'), `prefix='weights/all/*'`, or `collapse=false`.",
        "summary": {k: view[k] for k in kept},
    }
