"""Interactive terminal runner for Matformer TOML wizards.

Works over any ``call_fn(method, params)`` dispatcher, so the same code drives
local ``WizardCommands`` in-process and remote servers over RPC.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from matformer.wizards.engine import _is_required, _test

_NAV_COMMANDS = {":adv", ":back", ":skip", ":quit", ":load", ":lookup"}


def _ask(input_fn: Callable[[str], str], prompt: str) -> str | None:
    try:
        return input_fn(prompt)
    except (EOFError, KeyboardInterrupt):
        return None


def _normalize_options(field: dict) -> list[tuple[Any, str, str]]:
    out = []
    for opt in field.get("options") or []:
        if isinstance(opt, dict):
            val = opt.get("value")
            out.append((val, str(opt.get("label", val)), str(opt.get("doc", ""))))
        else:
            out.append((opt, str(opt), ""))
    return out


def _pick_wizard(call_fn, input_fn, output_fn) -> str | None:
    rows = call_fn("wizard.list", {}) or []
    if not rows:
        output_fn("No wizards available.")
        return None

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row.get("category", "General"), []).append(row)

    ordered: list[dict] = []
    by_id: dict[str, str] = {}
    output_fn("Available wizards:")
    for category, items in grouped.items():
        output_fn(f"\n[{category}]")
        for item in items:
            ordered.append(item)
            by_id[item["id"]] = item["id"]
            idx = len(ordered)
            output_fn(f"  {idx}. {item['id']}: {item.get('title', item['id'])}")
            if item.get("description"):
                output_fn(f"     {item['description']}")

    while True:
        raw = _ask(input_fn, "\nSelect wizard (number, id, or q to quit): ")
        if raw is None:
            return None
        choice = raw.strip()
        if not choice or choice.lower() in ("q", "quit", ":quit"):
            return None
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(ordered):
                return ordered[idx - 1]["id"]
        if choice in by_id:
            return by_id[choice]
        output_fn("Unknown selection. Enter a number, wizard id, or q.")


def _parse_value(field: dict, raw: str, options: list[tuple[Any, str, str]]) -> tuple[bool, Any, str]:
    kind = field.get("kind", "text")
    if kind in ("radio", "choice") and options:
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(options):
                return True, options[idx - 1][0], ""
        for val, label, _ in options:
            if raw == str(val) or raw.lower() == label.lower():
                return True, val, ""
        if kind == "choice" and field.get("editable"):
            return True, raw, ""
        return False, None, f"Choose 1..{len(options)} or a valid option."
    if kind == "bool":
        low = raw.lower()
        if low in ("y", "yes", "true", "1"):
            return True, True, ""
        if low in ("n", "no", "false", "0"):
            return True, False, ""
        return False, None, "Enter y or n."
    if kind == "int":
        try:
            return True, int(raw), ""
        except ValueError:
            return False, None, "Enter an integer."
    if kind == "float":
        try:
            return True, float(raw), ""
        except ValueError:
            return False, None, "Enter a number."
    if kind in ("json", "list", "paths", "mapping", "tasks"):
        try:
            return True, json.loads(raw), ""
        except json.JSONDecodeError:
            if kind in ("paths", "list"):
                return True, [p.strip() for p in raw.split(",") if p.strip()], ""
            if kind == "mapping":
                return True, raw, ""
            return False, None, "Enter valid JSON."
    return True, raw, ""


def _run_lookup(call_fn, field: dict, merged: dict, output_fn) -> list:
    spec = field.get("lookup") or {}
    rpc = spec.get("rpc")
    if not rpc:
        output_fn("  No lookup configured for this field.")
        return []
    params = {}
    for key, ref in (spec.get("args") or {}).items():
        if isinstance(ref, str) and ref in merged:
            params[key] = merged[ref]
        else:
            params[key] = ref
    try:
        res = call_fn(rpc, params) or {}
    except Exception as exc:
        output_fn(f"  Lookup failed ({rpc}): {exc}")
        return []
    opts = list(res.get("options") or []) if isinstance(res, dict) else list(res or [])
    if not opts:
        output_fn("  Lookup returned no options.")
    else:
        output_fn(f"  Loaded {len(opts)} option(s).")
    return opts


def _prompt_field(field: dict, current: Any, merged: dict, call_fn, input_fn, output_fn) -> tuple[str, Any]:
    kind = field.get("kind", "text")
    label = field.get("label") or field["name"]
    required = _is_required(field, merged)
    lookup = field.get("lookup")

    def show_header():
        options = _normalize_options(field)
        if field.get("doc"):
            output_fn(f"  # {field['doc']}")
        if lookup:
            output_fn(f"  (type :load to run {lookup.get('label') or lookup.get('rpc')})")
        if kind in ("radio", "choice") and options:
            for i, (val, opt_label, doc) in enumerate(options, 1):
                suffix = f" - {doc}" if doc else ""
                marker = "*" if current == val else " "
                text = opt_label if opt_label == str(val) else f"{opt_label} ({val})"
                output_fn(f"  {marker}{i}) {text}{suffix}")
        return options

    options = show_header()

    if kind == "bool":
        hint = "Y/n" if current else "y/N"
    elif current is None or current == "":
        hint = ""
    elif isinstance(current, (list, dict)):
        hint = json.dumps(current)
    else:
        hint = str(current)
    prompt = f"{label} [{hint}]: " if hint else f"{label}: "

    while True:
        raw = _ask(input_fn, prompt)
        if raw is None:
            return "_cmd", ":quit"
        text = raw.strip()
        if text in (":load", ":lookup"):
            if lookup and call_fn is not None:
                loaded = _run_lookup(call_fn, field, merged, output_fn)
                if loaded:
                    field["options"] = loaded
                    options = show_header()
            else:
                output_fn("  No lookup available on this field.")
            continue
        if text in _NAV_COMMANDS:
            return "_cmd", text
        if not text:
            if kind == "bool":
                return "_val", bool(current)
            if current is not None and (not isinstance(current, str) or current.strip()):
                return "_val", current
            if required:
                output_fn("  Required field. Enter a value (or :back / :skip / :quit).")
                continue
            return "_val", None if field.get("optional") else current
        ok, parsed, err = _parse_value(field, text, options)
        if ok:
            return "_val", parsed
        output_fn(f"  {err}")


def _apply_context(schema_payload: dict, answers: dict, context: dict) -> None:
    if not context:
        return
    for step in schema_payload.get("steps") or []:
        for field in step.get("fields") or []:
            key = field.get("prefill")
            if key and answers.get(field["name"]) in (None, ""):
                val = context.get(key)
                if val not in (None, ""):
                    answers[field["name"]] = val


def _run_step(step: dict, sch_values: dict, answers: dict, call_fn, input_fn, output_fn) -> str:
    merged = {**sch_values, **answers}
    fields = step.get("fields") or []
    basic = [f for f in fields if not f.get("advanced")]
    advanced = [f for f in fields if f.get("advanced")]
    want_adv = not basic

    if advanced and not want_adv:
        vis_adv = sum(1 for f in advanced if _test(f.get("when"), merged))
        if vis_adv:
            output_fn(f"  ({vis_adv} advanced options hidden; type :adv on any prompt to edit)")

    def run_group(group: list[dict]) -> str | None:
        nonlocal want_adv
        i = 0
        while i < len(group):
            field = group[i]
            if not _test(field.get("when"), merged):
                i += 1
                continue
            name = field["name"]
            current = answers.get(name, field.get("default"))
            tag, payload = _prompt_field(field, current, merged, call_fn, input_fn, output_fn)
            if tag == "_cmd":
                if payload == ":adv":
                    want_adv = True
                    output_fn("  Advanced options will be prompted at the end of this step.")
                    continue
                return payload
            if payload is not None:
                answers[name] = payload
                merged[name] = payload
            i += 1
        return None

    for group in (basic,):
        cmd = run_group(group)
        if cmd:
            return cmd
    if want_adv and advanced:
        output_fn("\n  -- Advanced options --")
        cmd = run_group(advanced)
        if cmd:
            return cmd
    return ":next"


def run_wizard_interactive(
    call_fn: Callable[[str, dict], Any],
    wizard_id: str | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
    prefill_from_context: bool = True,
) -> dict | None:
    if not wizard_id:
        wizard_id = _pick_wizard(call_fn, input_fn, output_fn)
        if not wizard_id:
            return None

    context: dict = {}
    if prefill_from_context:
        try:
            context = call_fn("wizard.context", {}) or {}
        except Exception:
            context = {}

    answers: dict[str, Any] = {}
    index = 0
    header_shown = False

    while True:
        sch = call_fn("wizard.schema", {"id": wizard_id, "answers": answers})
        _apply_context(sch, answers, context)
        steps = sch.get("steps") or []

        if not header_shown:
            output_fn(f"\n=== {sch.get('title', wizard_id)} ===")
            if sch.get("description"):
                output_fn(sch["description"])
            output_fn("(Commands: :adv, :load, :back, :skip, :quit)")
            header_shown = True

        if index < len(steps):
            step = steps[index]
            output_fn(f"\nStep {index + 1}/{len(steps)}: {step.get('title', step['id'])}")
            if step.get("description"):
                output_fn(step["description"])
            outcome = _run_step(step, sch.get("values") or {}, answers, call_fn, input_fn, output_fn)
            if outcome == ":quit":
                output_fn("Cancelled.")
                return None
            if outcome == ":back":
                if index > 0:
                    index -= 1
                else:
                    output_fn("Already at the first step.")
                continue
            index += 1
            continue

        plan_res = call_fn("wizard.plan", {"id": wizard_id, "answers": answers})
        output_fn(f"\n--- Plan: {plan_res.get('title', wizard_id)} ---")
        for line in plan_res.get("lines") or []:
            output_fn(f"  {line}")
        for cmd in plan_res.get("commands") or []:
            output_fn(f"  mdat> {cmd['cmd']} {json.dumps(cmd.get('args') or {}, default=str)}")

        errors = plan_res.get("errors") or []
        if errors:
            output_fn("\nValidation errors:")
            for err in errors:
                output_fn(f"  - {err}")
            raw = _ask(input_fn, "Enter :back to fix or :quit to cancel: ")
            if raw is None or raw.strip().lower() in ("q", "quit", ":quit"):
                output_fn("Cancelled.")
                return None
            index = max(0, len(steps) - 1)
            continue

        has_yaml = bool(plan_res.get("yaml"))
        prompt = "[y] Submit, [p] Preview YAML, [b] Back, [N] Cancel: " if has_yaml else "Submit? [y/N] (or :back): "
        while True:
            raw = _ask(input_fn, prompt)
            if raw is None:
                output_fn("Cancelled.")
                return None
            reply = raw.strip().lower()
            if has_yaml and reply in ("p", "preview"):
                output_fn("\n" + plan_res["yaml"])
                continue
            if reply in ("b", "back", ":back"):
                index = max(0, len(steps) - 1)
                break
            if reply in ("y", "yes"):
                res = call_fn("wizard.submit", {"id": wizard_id, "answers": answers})
                output_fn(f"Submitted ({res.get('kind', wizard_id)}): {res.get('run', '')}")
                return res
            output_fn("Cancelled.")
            return None
