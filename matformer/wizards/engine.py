"""Renderer-independent TOML wizard engine.

Every domain detail (categories, fields, presets, config assembly rules, validations,
actions, and plan summaries) lives in ``definitions/*.toml`` and ``definitions/_fragments/*.toml``.
This module is strictly generic: it loads and composes definitions, generates schema fields
from the registry, assembles config documents via declarative rules, plans actions, and
exports self-contained JSON bundles for static/JS documentation.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import tempfile
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

from .expr import (
    UNSET,
    clean_dict,
    coerce,
    del_path,
    get_path,
    parse_string_list,
    resolve_atom,
    resolved,
    set_path,
    substitute,
    test_condition,
)

DEFINITIONS = Path(__file__).resolve().parent / "definitions"
_SKIP_CONFIG_FIELDS = frozenset({
    "name", "type", "hooks", "custom_layers",
    "selector_config", "head_config", "missing_label_values",
})
_test = test_condition


# ── Catalog metadata (loaded from _catalog.toml) ──────────────────────────────────────────────
def _catalog_meta() -> dict:
    path = DEFINITIONS / "_catalog.toml"
    return tomllib.loads(path.read_text("utf-8")) if path.is_file() else {}


_META = _catalog_meta()
CATEGORY_ORDER: tuple[str, ...] = tuple(_META.get("categories") or ())
SECTIONS: tuple[str, ...] = tuple(_META.get("sections") or ())
_DEFAULT_NAMES: dict[str, str] = dict(_META.get("default_names") or {})
_EXT_VARIANTS: dict[str, dict] = dict(_META.get("file_extension_variants") or {})


def category_docs() -> dict[str, str]:
    return dict(_catalog_meta().get("category_docs") or {})


def definitions() -> list[Path]:
    return sorted(p for p in DEFINITIONS.glob("*.toml") if not p.stem.startswith("_"))


# ── Fragment loading & composition ────────────────────────────────────────────────────────────
def _combine_when(first, second):
    return second if not first else (first if not second else {"all": [first, second]})


def _load_fragment(rel_path: str) -> dict:
    target = (DEFINITIONS / rel_path).resolve()
    if DEFINITIONS.resolve() not in target.parents or not target.is_file():
        raise ValueError(f"invalid wizard fragment '{rel_path}'")
    return tomllib.loads(target.read_text("utf-8"))


def _rewrite_cond(cond, rename: dict[str, str]):
    if not cond or not rename:
        return cond
    if isinstance(cond, list):
        return [_rewrite_cond(c, rename) for c in cond]
    if isinstance(cond, dict):
        return {k: (rename.get(v, v) if k == "field" else (_rewrite_cond(v, rename) if k in ("all", "any", "not") else v))
                for k, v in cond.items()}
    return cond


def _merge_fields(base: list[dict], extra: list[dict]) -> list[dict]:
    by_name = {f["name"]: i for i, f in enumerate(base)}
    before, after = [], []
    for raw in extra:
        item = dict(raw)
        name = item["name"]
        if name in by_name:
            base[by_name[name]] = {**base[by_name[name]], **item}
        elif item.get("position") == "before":
            before.append(item)
        elif item.get("position") == "after":
            after.append(item)
        else:
            by_name[name] = len(base)
            base.append(item)
    return before + base + after


def _scope_rules(rules: list[dict], when) -> list[dict]:
    return [{**copy.deepcopy(r), **({"when": _combine_when(when, r.get("when"))} if when else {})} for r in rules or []]


def _apply_field_spec(frag_fields: list[dict], spec: dict) -> list[dict]:
    prefix = spec.get("prefix") or ""
    explicit = dict(spec.get("rename") or {})
    exclude = set(spec.get("exclude") or [])
    rename = {f["name"]: explicit.get(f["name"], f"{prefix}{f['name']}" if prefix else f["name"])
              for f in frag_fields if f["name"] not in exclude}
    rename = {k: v for k, v in rename.items() if k != v}
    focus, required = set(spec.get("focus") or []), set(spec.get("required") or [])
    adv = spec.get("advanced")
    adv_all, adv_set = adv is True, (set(adv) if isinstance(adv, list) else set())
    inc_when = spec.get("when")

    out = []
    for raw in frag_fields:
        orig = raw["name"]
        if orig in exclude:
            continue
        item = copy.deepcopy(raw)
        name = item["name"] = rename.get(orig, orig)
        for ck in ("when", "required_when"):
            if item.get(ck):
                item[ck] = _rewrite_cond(item[ck], rename)
        if inc_when:
            item["when"] = _combine_when(inc_when, item.get("when"))
        for key, prop in (("default", "defaults"), ("label", "labels"), ("doc", "docs")):
            tbl = spec.get(prop) or {}
            if name in tbl or orig in tbl:
                item[key] = tbl.get(name, tbl.get(orig))
        if name in focus or orig in focus:
            item["advanced"] = False
        if adv_all or name in adv_set or orig in adv_set:
            item["advanced"] = True
        if name in required or orig in required:
            item["required"] = True
        out.append(item)
    return out


def _expand_step(step: dict, sources: list[str]) -> tuple[dict, list[dict]]:
    out = copy.deepcopy(step)
    fields: list[dict] = []
    dyn_fields: list[dict] = []
    validations: list[dict] = []
    rules: list[dict] = []

    def absorb(path: str, spec: dict, merge_meta: bool = False):
        nonlocal out, fields
        if path not in sources:
            sources.append(path)
        frag = _load_fragment(path)
        if merge_meta:
            skip = {"fields", "dynamic_fields", "validations", "config_rules", "include_fields"}
            out = {**{k: v for k, v in frag.items() if k not in skip}, **out}
            for nested in frag.get("include_fields") or []:
                nspec = {"path": nested} if isinstance(nested, str) else dict(nested)
                if spec.get("when"):
                    nspec["when"] = _combine_when(spec["when"], nspec.get("when"))
                absorb(nspec["path"], nspec)
        fields = _merge_fields(fields, _apply_field_spec(frag.get("fields") or [], spec))
        inc_when = spec.get("when")
        dyn_fields.extend(_scope_rules(frag.get("dynamic_fields") or [], inc_when))
        validations.extend(_scope_rules(frag.get("validations") or [], inc_when))
        rules.extend(_scope_rules(frag.get("config_rules") or [], inc_when))

    if out.get("include"):
        inc = out.pop("include")
        absorb(inc if isinstance(inc, str) else inc["path"], {} if isinstance(inc, str) else dict(inc), merge_meta=True)
    for raw_spec in out.pop("include_fields", None) or []:
        spec = {"path": raw_spec} if isinstance(raw_spec, str) else dict(raw_spec)
        absorb(spec["path"], spec)

    own = [copy.deepcopy(f) for f in out.get("fields") or []]
    out["fields"] = _merge_fields(fields, own) if fields else own
    dyn_fields.extend(copy.deepcopy(out.get("dynamic_fields") or []))
    validations.extend(copy.deepcopy(out.get("validations") or []))
    if dyn_fields:
        out["dynamic_fields"] = dyn_fields
    if validations:
        out["validations"] = validations
    return out, _scope_rules(rules + copy.deepcopy(out.pop("config_rules", None) or []), out.get("when"))


def _resolve_preset(presets: dict, name: str, seen: set[str] | None = None) -> dict:
    if name not in presets:
        raise ValueError(f"unknown preset '{name}'")
    if name in (seen or set()):
        raise ValueError(f"cyclic preset inheritance on '{name}'")
    preset = copy.deepcopy(presets[name])
    parent = preset.pop("extends", None)
    if not parent:
        return preset
    base = _resolve_preset(presets, parent, (seen or set()) | {name})
    for k, v in preset.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        elif isinstance(v, list) and isinstance(base.get(k), list):
            base[k] = list(dict.fromkeys(base[k] + v))
        else:
            base[k] = v
    return base


def load(name: str) -> dict:
    path = DEFINITIONS / f"{name}.toml"
    if not path.exists():
        raise ValueError(f"no wizard '{name}' (available: {', '.join(p.stem for p in definitions())})")
    raw = tomllib.loads(path.read_text("utf-8"))
    sources = [f"{name}.toml"]
    presets, config_rules, validations, plan_spec = {}, [], [], {}

    for rel in raw.pop("includes", None) or []:
        if rel not in sources:
            sources.append(rel)
        frag = _load_fragment(rel)
        presets.update(copy.deepcopy(frag.get("presets") or {}))
        config_rules.extend(copy.deepcopy(frag.get("config_rules") or []))
        validations.extend(copy.deepcopy(frag.get("validations") or []))
        plan_spec.update(copy.deepcopy(frag.get("plan") or {}))

    presets.update(copy.deepcopy(raw.get("presets") or {}))
    steps = []
    for step in raw.get("steps") or []:
        expanded, step_rules = _expand_step(step, sources)
        steps.append(expanded)
        config_rules.extend(step_rules)

    config_rules.extend(copy.deepcopy(raw.get("config_rules") or []))
    config_rules.sort(key=lambda r: r.get("priority", 0))
    validations.extend(copy.deepcopy(raw.get("validations") or []))
    plan_spec.update(copy.deepcopy(raw.get("plan") or {}))

    return {
        **raw,
        "id": raw.get("id") or name,
        "steps": steps,
        "presets": {k: _resolve_preset(presets, k) for k in presets},
        "config_rules": config_rules,
        "validations": validations,
        "plan": plan_spec,
        "_sources": sources,
    }


def catalog(category: str | None = None) -> list[dict]:
    order = tuple(_catalog_meta().get("categories") or CATEGORY_ORDER)
    wanted = category.lower() if isinstance(category, str) and category.strip() else None
    rows = []
    for path in definitions():
        try:
            w = load(path.stem)
        except Exception:
            continue
        cat = w.get("category", "General")
        if wanted is not None and cat.lower() != wanted:
            continue
        rows.append({"id": w["id"], "title": w.get("title", w["id"]), "description": w.get("description", ""),
                     "category": cat, "steps": len(w["steps"]), "order": w.get("order", 100)})
    rows.sort(key=lambda r: (order.index(r["category"]) if r["category"] in order else len(order),
                             r["category"].lower(), r["order"], r["title"]))
    return rows


def categories() -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in catalog():
        grouped.setdefault(row["category"], []).append(row)
    return [{"category": cat, "count": len(items), "wizards": items} for cat, items in grouped.items()]


# ── Schema, registry config fields & validation ───────────────────────────────────────────────
def is_required(field: dict, values: dict) -> bool:
    return bool(field.get("required")) or (bool(field.get("required_when")) and test_condition(field["required_when"], values))


_is_required = is_required


def _values(wizard: dict, answers: dict | None) -> dict:
    values = {f["name"]: f.get("default") for s in wizard["steps"] for f in s.get("fields", [])}
    values.update({k: v for k, v in (answers or {}).items() if v is not None})
    return values


def _flatten(mapping, prefix: str = "") -> dict:
    out = {}
    for k, v in (mapping or {}).items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, p))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out.update(_flatten(v[0], p))
            out[p] = v
        else:
            out[p] = v
    return out


def _config_fields(section: str, variant: str, preset: dict | None = None) -> list[dict]:
    from matformer.matformer_registry import registry
    from matformer.utils import schema as schema_mod

    preset = preset or {}
    definition = registry.get_definition(section, variant)
    preset_vals = _flatten(preset.get("values"))
    focus_list = list(preset.get("focus") or [])
    focus, focus_rank = set(focus_list), {p: i for i, p in enumerate(focus_list)}
    required, positive = set(preset.get("required") or []), set(preset.get("positive") or [])
    try:
        inst = definition.from_dict({})
    except Exception:
        inst = None
    raw = schema_mod.fields_schema(
        definition, skip=_SKIP_CONFIG_FIELDS, instance=inst,
        flatten_nested=("default_layer", "sequence_mixer_config"), prefix=section,
    )
    entries: list[dict] = []
    for entry in raw:
        path = entry["name"]
        default = preset_vals.get(path, entry.get("default"))
        if entry["kind"] == "json":
            default = schema_mod.to_yamlable(default)
        opt_num = entry["kind"] in ("int", "float") and default is None
        entry["default"] = "" if opt_num else default
        entry["section"] = entry.get("section") or path.rsplit(".", 1)[0]
        entry["advanced"] = not (path in focus or any(path.startswith(p + ".") for p in focus))
        entry["required"] = path in required
        if opt_num:
            entry["optional"] = True
        if path in positive:
            entry["positive"] = True
        entries.append(entry)
    entries.sort(key=lambda e: (0, focus_rank.get(e["name"], len(focus_list))) if not e["advanced"] else (1, 0))
    return entries


def _valid_fields(section: str, variant: str | None) -> set[str] | None:
    if not variant:
        return None
    try:
        from matformer.matformer_registry import registry
        cls = registry.get_definition(section, variant)
    except Exception:
        return None
    return {f.name for f in dataclasses.fields(cls) if not f.name.startswith("_")} | {"name", "type"}


def _prune(entry: dict, section: str, variant: str | None) -> dict:
    allowed = _valid_fields(section, variant)
    return {k: v for k, v in entry.items() if k in allowed} if allowed and isinstance(entry, dict) else entry


def _variants(step: dict, preset: dict, values: dict) -> dict[str, str]:
    variants = dict(preset.get("variants") or {})
    for sec, rule in (step.get("variant_by") or {}).items():
        ref = rule.get("field")
        val = values.get(ref) if isinstance(ref, str) and not ref.startswith("${") else resolved(ref, values)
        if isinstance(val, str) and val.strip():
            tbl = rule.get("map") or {}
            variants[sec] = tbl.get(val, tbl.get(val.strip().lower(), val.strip()))
    return variants


def _step_preset(step: dict, wizard: dict, values: dict) -> dict:
    name = resolved(step.get("preset"), values)
    return wizard["presets"].get(name, {}) if name else {}


def _apply_preset(fields: list[dict], preset: dict) -> list[dict]:
    if not preset:
        return fields
    pvals = _flatten(preset.get("values"))
    focus, req, pos = set(preset.get("focus") or []), set(preset.get("required") or []), set(preset.get("positive") or [])
    focused_secs = {p.split(".", 1)[0] for p in focus if "." in p}
    out = []
    for raw in fields:
        f = dict(raw)
        name = f["name"]
        if name in pvals:
            f["default"] = pvals[name]
        if "." in name:
            if name in focus:
                f["advanced"] = False
            elif name.split(".", 1)[0] in focused_secs and not (f.get("when") and not f.get("advanced")):
                f["advanced"] = True
        if name in req and not f.get("required_when"):
            f["required"] = True
        if name in pos:
            f["positive"] = True
        out.append(f)
    return out


def _step_fields(step: dict, wizard: dict, values: dict, provider=None) -> list[dict]:
    preset = _step_preset(step, wizard, values)
    static = _apply_preset([dict(f) for f in step.get("fields") or []], preset)

    if provider is not None:
        for spec in step.get("dynamic_fields") or []:
            if not test_condition(spec.get("when"), values):
                continue
            try:
                dyn = provider(spec["provider"], values, spec) or []
            except Exception:
                dyn = []
            if dyn:
                after = spec.get("after")
                idx = next((i + 1 for i, f in enumerate(static) if f["name"] == after), len(static)) if after else len(static)
                seen = {f["name"] for f in static}
                static = static[:idx] + [dict(f) for f in dyn if f["name"] not in seen] + static[idx:]

    if step.get("generator") != "config" or not preset:
        return static
    variants = _variants(step, preset, values)
    sections = step.get("sections") or preset.get("sections") or []
    generated: list[dict] = []
    for sec in sections:
        var = variants.get(sec)
        if var is None:
            from matformer.matformer_registry import registry
            var = (registry.get_registry_info(include_implementations=False).get(sec) or {}).get("default_variant")
        try:
            generated.extend(_config_fields(sec, var, preset))
        except Exception:
            continue
    seen = {f["name"] for f in static}
    before = [f for f in static if f.get("position") != "after"]
    after = [f for f in static if f.get("position") == "after"]
    return before + [f for f in generated if f["name"] not in seen] + after


def _visible_steps(wizard: dict, values: dict, provider=None):
    for step in wizard["steps"]:
        if test_condition(step.get("when"), values):
            yield step, _step_fields(step, wizard, values, provider=provider)


def schema(wizard: dict, answers: dict | None = None, provider=None) -> dict:
    values = _values(wizard, answers)
    steps = []
    for step, fields in _visible_steps(wizard, values, provider=provider):
        for f in fields:
            if f.get("source") and provider is not None:
                try:
                    f["options"] = provider(f["source"], values, f)
                except Exception as exc:
                    f["options"], f["source_error"] = [], str(exc)
            if f.get("required_when") and (is_required(f, values) or f["required_when"] == f.get("when")):
                f["required"] = True
        steps.append({"id": step["id"], "title": step.get("title", step["id"]),
                      "description": step.get("description", ""), "fields": fields})
    return {"id": wizard["id"], "title": wizard.get("title", wizard["id"]),
            "description": wizard.get("description", ""), "category": wizard.get("category", "General"),
            "steps": steps, "values": values}


def _check_validations(rules: list[dict], values: dict) -> list[str]:
    return [r.get("message") or f"One of {', '.join(r['require_any'])} is required"
            for r in rules or []
            if test_condition(r.get("when"), values) and r.get("require_any")
            and not any(str(values.get(k) or "").strip() for k in r["require_any"])]


def _validate_step_fields(step: dict, fields: list[dict], answers: dict, values: dict) -> list[str]:
    errs = [f"{f.get('label', f['name'])} is required"
            for f in fields
            if test_condition(f.get("when"), values) and is_required(f, values)
            and ((val := answers.get(f["name"], f.get("default"))) is None or (isinstance(val, str) and not val.strip()))]
    return errs + _check_validations(step.get("validations") or [], values)


def validate_step(wizard: dict, step_id: str, answers: dict | None) -> list[str]:
    ans = answers or {}
    values = _values(wizard, ans)
    for step, fields in _visible_steps(wizard, values):
        if step["id"] == step_id:
            return _validate_step_fields(step, fields, ans, values)
    return []


def validate(wizard: dict, answers: dict | None) -> list[str]:
    ans = answers or {}
    values = _values(wizard, ans)
    errs = [e for step, fields in _visible_steps(wizard, values) for e in _validate_step_fields(step, fields, ans, values)]
    return errs + _check_validations(wizard.get("validations") or [], values)


# ── Declarative config document assembly ──────────────────────────────────────────────────────
def _unique(base: str, taken: set[str]) -> str:
    cand, i = base or "item", 2
    while cand in taken:
        cand, i = f"{base}_{i}", i + 1
    taken.add(cand)
    return cand


def _run_rule(rule: dict, doc: dict, ctx: dict) -> None:
    if not test_condition(rule.get("when"), ctx):
        return
    if "for_each" in rule:
        items = resolve_atom(rule["for_each"], ctx)
        if not isinstance(items, list):
            return
        sub = {k: v for k, v in rule.items() if k not in ("for_each", "when")}
        for item in items:
            ctx["_item"] = item
            _run_rule(sub, doc, ctx)
        ctx.pop("_item", None)
        return

    omit = rule.get("omit_empty", True)
    for var_name, expr in (rule.get("set_var") or {}).items():
        ctx[var_name] = substitute(expr, ctx)

    if "ensure_ref" in rule:
        spec = rule["ensure_ref"]
        raw = resolve_atom(spec["source_field"], ctx)
        raw_ref = "" if raw is UNSET or raw is None else str(raw).strip()
        entries = list(get_path(doc, spec["list_path"]) or [])
        names = {e.get("name") for e in entries if isinstance(e, dict) and e.get("name")}
        if not raw_ref or not entries:
            chosen = str(substitute(spec.get("fallback", ""), ctx) or "")
        elif raw_ref in names:
            chosen = raw_ref
        else:
            chosen = _unique(f"{spec.get('name_prefix', 'item')}_{len(entries)}", names)
            base = {**copy.deepcopy(entries[0]), "name": chosen, spec.get("target_field", "data_root"): raw_ref}
            ext = raw_ref.rsplit(".", 1)[-1].lower() if "." in raw_ref else ""
            infer = _EXT_VARIANTS if spec.get("infer_variant") == "file_extensions" else (spec.get("infer_variant") or {})
            if ext in infer:
                info = infer[ext]
                vname = info["variant"] if isinstance(info, dict) else info
                if spec.get("prune_section"):
                    base = _prune(base, spec["prune_section"], vname)
                base["type"] = vname
                if isinstance(info, dict):
                    base.update(info.get("extra") or {})
            for drop_k in spec.get("drop") or []:
                base.pop(drop_k, None)
            entries.append(base)
            set_path(doc, spec["list_path"], entries)
        ctx[spec["set_var"]] = chosen

    for path, raw_val in (rule.get("set") or {}).items():
        val = clean_dict(substitute(raw_val, ctx), omit_empty=omit)
        if val is not None and not (omit and val == ""):
            set_path(doc, path, val)

    for path, raw_map in (rule.get("merge") or {}).items():
        val = clean_dict(substitute(raw_map, ctx), omit_empty=omit)
        if isinstance(val, dict):
            existing = get_path(doc, path)
            existing.update(val) if isinstance(existing, dict) else set_path(doc, path, val)

    if "append" in rule:
        spec = rule["append"]
        item = clean_dict(substitute(spec["item"], ctx), omit_empty=spec.get("omit_empty", True))
        if isinstance(item, dict) and spec.get("prune_section"):
            item = _prune(item, spec["prune_section"], resolved(spec.get("prune_variant"), ctx) if spec.get("prune_variant") else item.get("type"))
        lst = list(get_path(doc, spec["path"]) if isinstance(get_path(doc, spec["path"]), list) else [])
        if isinstance(item, dict) and spec.get("unique_name"):
            item["name"] = _unique(item.get("name") or "item", {e.get("name") for e in lst if isinstance(e, dict) and e.get("name")})
        lst.append(item)
        set_path(doc, spec["path"], lst)

    if "clone" in rule:
        spec = rule["clone"]
        src = get_path(doc, spec["from"])
        if isinstance(src, dict):
            lst = list(get_path(doc, spec["to"]) if isinstance(get_path(doc, spec["to"]), list) else [])
            overrides = clean_dict(substitute(spec.get("overrides") or {}, ctx), omit_empty=True)
            name = overrides.get("name")
            if not (spec.get("skip_if_name_exists") and name and any(isinstance(e, dict) and e.get("name") == name for e in lst)):
                entry = {**copy.deepcopy(src), **overrides}
                variant = resolved(spec.get("variant"), ctx) if spec.get("variant") else entry.get("type")
                if spec.get("prune_section") and variant:
                    entry = {**_prune(entry, spec["prune_section"], variant), "type": variant}
                for drop_k in spec.get("drop") or []:
                    entry.pop(drop_k, None)
                lst.append(entry)
                set_path(doc, spec["to"], lst)

    for path in rule.get("unset") or []:
        del_path(doc, path)
    for path in rule.get("unset_if_empty") or []:
        if (val := get_path(doc, path)) is not UNSET and not val:
            del_path(doc, path)


def config_document(wizard: dict, answers: dict | None) -> dict:
    """Assemble the YAML configuration document described by the wizard and answers."""
    from matformer.matformer_registry import registry

    raw_answers = dict(answers or {})
    values = _values(wizard, raw_answers)
    multi = set(registry.list_categories(multi_only=True))
    sections_set = set(SECTIONS) | multi
    doc, variants, inherited = {}, {}, set()

    for step in wizard["steps"]:
        if not test_condition(step.get("when"), values):
            continue
        preset = _step_preset(step, wizard, values)
        step_inherit = set(preset.get("inherit_sections") or [])
        inherited.update(step_inherit)
        pvals = _flatten(preset.get("values"))
        if preset or step.get("variant_by"):
            sv = _variants(step, preset, values)
            for sec in (step.get("sections") or preset.get("sections") or list(sv)):
                if sec in sv:
                    variants[sec] = sv[sec]

        for f in _step_fields(step, wizard, values):
            fname = f["name"]
            if "." not in fname:
                continue
            sec = fname.split(".", 1)[0]
            if sec not in sections_set or not test_condition(f.get("when"), values):
                continue
            if sec in step_inherit:
                raw_val = raw_answers[fname] if raw_answers.get(fname) not in (None, "") else pvals.get(fname)
                if raw_val in (None, ""):
                    continue
            else:
                raw_val = raw_answers.get(fname, f.get("default"))
            val = coerce(f.get("kind", "text"), raw_val)
            if f.get("positive") and (not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0):
                continue
            if val is None or (isinstance(val, str) and not val.strip()):
                continue
            if isinstance(val, dict) and isinstance(prev := get_path(doc, fname), dict):
                val = {**prev, **val}
            set_path(doc, fname, val)

    for sec, var in variants.items():
        if sec in doc and var and isinstance(doc[sec], dict):
            doc[sec] = _prune(doc[sec], sec, var)

    for sec in list(doc):
        if sec in multi:
            entry = doc[sec] if isinstance(doc[sec], dict) else {}
            entry.setdefault("name", values.get(f"{sec}_name") or _DEFAULT_NAMES.get(sec, sec))
            doc[sec] = [entry]

    for sec, var in variants.items():
        if sec in doc and var:
            target = doc[sec][0] if sec in multi else doc[sec]
            if isinstance(target, dict):
                target["type"] = var

    ctx: dict[str, Any] = {**values, "__doc__": doc}
    for rule in wizard.get("config_rules") or []:
        _run_rule(rule, doc, ctx)

    for sec in inherited:
        if isinstance(doc.get(sec), dict) and not {k: v for k, v in doc[sec].items() if k != "type" and v not in (None, "")}:
            doc.pop(sec, None)
    return doc


# ── Action resolution, planning & documentation bundle export ─────────────────────────────────
def _build_ctx(wizard: dict, answers: dict | None, doc: dict | None = None) -> dict:
    values = _values(wizard, answers)
    has_cfg = bool((wizard.get("plan") or {}).get("yaml") or wizard.get("config_rules")
                   or any(s.get("generator") == "config" or s.get("preset") for s in wizard.get("steps") or []))
    if doc is None and has_cfg:
        try:
            doc = config_document(wizard, answers)
        except Exception:
            doc = {}
    return {**values, **({"__doc__": doc, **_flatten(doc)} if isinstance(doc, dict) else {})}


def _resolve_action(wizard: dict, ctx: dict) -> dict:
    out: dict[str, Any] = {}
    for k, v in (wizard.get("action") or {}).items():
        if k in ("commands", "files"):
            kept = []
            for entry in v or []:
                if not test_condition(entry.get("when"), ctx):
                    continue
                item = substitute(entry, ctx)
                item.pop("when", None)
                if k == "commands" and isinstance(item.get("args"), dict):
                    item["args"] = {ak: av for ak, av in item["args"].items()
                                    if av is not None and not (isinstance(av, str) and not av.strip())}
                kept.append(item)
            out[k] = kept
        else:
            out[k] = substitute(v, ctx)
    return out


def action(wizard: dict, answers: dict | None) -> dict:
    return _resolve_action(wizard, _build_ctx(wizard, answers))


def plan(wizard: dict, answers: dict | None) -> dict:
    pspec = wizard.get("plan") or {}
    wants_yaml = bool(pspec.get("yaml"))
    doc = config_document(wizard, answers) if wants_yaml else None
    ctx = _build_ctx(wizard, answers, doc=doc)
    resolved_act = _resolve_action(wizard, ctx)

    yaml_text = ""
    if wants_yaml and doc is not None:
        import yaml
        yaml_text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
        ctx["_yaml_lines"] = len(yaml_text.splitlines())

    cmds = [c for c in (resolved_act.get("commands") or []) if c.get("cmd")]
    ctx["_command_names"] = ", ".join(c["cmd"] for c in cmds)
    ctx["_action"] = resolved_act

    lines = [
        str(substitute(e.get("text", ""), ctx)) if isinstance(e, dict) else str(substitute(e, ctx))
        for e in (pspec.get("lines") or [])
        if not isinstance(e, dict) or test_condition(e.get("when"), ctx)
    ] or ["No action declared by this wizard"]

    result: dict[str, Any] = {
        "id": wizard["id"], "title": wizard.get("title", wizard["id"]),
        "action": resolved_act.get("kind"), "lines": lines, "errors": validate(wizard, answers),
    }
    if wants_yaml:
        result.update(config=doc, yaml=yaml_text)
    for k in ("name", "project"):
        if pspec.get(k):
            result[k] = substitute(pspec[k], ctx)
    if "commands" in resolved_act:
        result.update(commands=cmds, files=resolved_act.get("files") or [])
    if "container" in resolved_act:
        result["container"] = resolved_act["container"]
    for k, expr in (pspec.get("extra") or {}).items():
        if isinstance(expr, dict) and "when" in expr and "value" in expr:
            result[k] = substitute(expr["value"], ctx) if test_condition(expr["when"], ctx) else None
        else:
            result[k] = substitute(expr, ctx)
    return result


def export_bundle(wizard_or_id: str | dict) -> dict:
    """Export a self-contained JSON-serializable bundle for the JS documentation explorer."""
    from matformer.matformer_registry import registry

    wizard = load(wizard_or_id) if isinstance(wizard_or_id, str) else wizard_or_id
    multi = sorted(registry.list_categories(multi_only=True))
    reg_info = registry.get_registry_info(include_implementations=False)

    gen_sections: set[str] = set()
    needed: set[tuple[str, str]] = set()
    for step in wizard.get("steps") or []:
        if step.get("generator") == "config":
            gen_sections.update(step.get("sections") or [])
        for sec in (step.get("variant_by") or {}):
            for var in ((reg_info.get(sec) or {}).get("variants") or {}):
                needed.add((sec, var))
    for preset in (wizard.get("presets") or {}).values():
        pvars = preset.get("variants") or {}
        for sec in preset.get("sections") or list(pvars):
            var = pvars.get(sec) or (reg_info.get(sec) or {}).get("default_variant")
            if var:
                needed.add((sec, var))
    for rule in wizard.get("config_rules") or []:
        for key in ("clone", "ensure_ref"):
            sec = (rule.get(key) or {}).get("prune_section")
            if sec:
                for var in ((reg_info.get(sec) or {}).get("variants") or {}):
                    needed.add((sec, var))

    schemas = {}
    for sec, var in sorted(needed):
        try:
            entry: dict[str, Any] = {"valid_fields": sorted(_valid_fields(sec, var) or ())}
            if sec in gen_sections:
                entry["fields"] = _config_fields(sec, var)
            schemas[f"{sec}:{var}"] = entry
        except Exception:
            continue

    return {
        **{k: wizard.get(k) for k in ("id", "title", "description", "category", "order",
                                       "steps", "presets", "config_rules", "validations", "action", "plan")},
        "sources": wizard.get("_sources") or [],
        "registry_meta": {
            "sections": list(SECTIONS),
            "multi_sections": multi,
            "default_names": _DEFAULT_NAMES,
            "file_extension_variants": _EXT_VARIANTS,
            "default_variants": {s: reg_info[s]["default_variant"] for s in SECTIONS
                                 if (reg_info.get(s) or {}).get("default_variant")},
            "schemas": schemas,
        },
    }


def to_json(value) -> str:
    return json.dumps(value, default=str)


def check_resolved(value, path: str = "action") -> None:
    if isinstance(value, str):
        match = re.search(r"\$\{([^}]+)\}", value)
        if match and not match.group(1).startswith("files."):
            raise ValueError(f"unresolved '{match.group(1)}' in {path}")
    elif isinstance(value, list):
        for i, one in enumerate(value):
            check_resolved(one, f"{path}[{i}]")
    elif isinstance(value, dict):
        for key, one in value.items():
            check_resolved(one, f"{path}.{key}")


def materialize_files(action_spec: dict) -> dict[str, str]:
    files = {}
    for entry in action_spec.get("files") or []:
        suffix = entry.get("suffix", "json")
        path = (
            Path(entry["path"]) if entry.get("path")
            else Path(tempfile.mkdtemp(prefix="matformer-wizard-")) / f"{entry['id']}.{suffix}"
        )
        content = entry.get("content")
        text = (
            json.dumps(content, indent=2, default=str)
            if (suffix == "json" or isinstance(content, (dict, list)))
            else str(content)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        files[entry["id"]] = str(path)
    return files


def write_wizard_yaml(name: str, fallback: str, config: dict, directory: Path | str) -> Path:
    import yaml
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", (name or fallback).strip()).strip("-") or fallback
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}-{datetime.now():%Y%m%d-%H%M%S}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
