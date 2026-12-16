"""Shared utilities: path/URL helpers, YAML formatting, and DRY HTML primitives."""
from __future__ import annotations

import ast
import html
import json
import os
import re
import types
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import IGNORED_DIRS, REPO_ROOT, SITE

_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")
_YAML_KEY = re.compile(r"^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)(\s+)(.*)$")
_YAML_BARE = re.compile(r"^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)\s*$")
_NUM_RE = re.compile(r"-?\d+(\.\d+)?")
_REL_URL_CACHE: dict[tuple[str, str], str] = {}


def slugify(text: str) -> str:
    return _SLUG_RE.sub("-", text.strip().lower()).strip("-") or "page"


def humanize_ident(name: str) -> str:
    """Display-friendly label for registry/category identifiers."""
    return name.replace("_", " ")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_if_changed(path: Path, content: str) -> bool:
    """Write UTF-8 text only when content differs from disk."""
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == content:
                return False
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def rel_url(from_out: Path, to_out: Path) -> str:
    parent_key = from_out.parent.as_posix()
    to_key = to_out.as_posix()
    cached = _REL_URL_CACHE.get((parent_key, to_key))
    if cached is not None:
        return cached
    start = SITE if parent_key == "." else (SITE / parent_key)
    target = SITE / to_key
    relative = os.path.relpath(target, start).replace(os.sep, "/")
    quoted = urllib.parse.quote(relative, safe="/#~:@!$&'()*+,;=-._")
    _REL_URL_CACHE[(parent_key, to_key)] = quoted
    return quoted


def is_ignored(path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.parts)


def repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def normalize_matformer_path(filepath: str) -> str:
    clean = filepath.lstrip("/")
    return clean if clean.startswith("matformer/") else f"matformer/{clean}"


# ---------------------------------------------------------------------- HTML primitives


def esc(value: Any) -> str:
    return html.escape(str(value))


def esc_attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def el_link(href: str, label: str, *, cls: Optional[str] = None,
            title: Optional[str] = None, raw_label: bool = False) -> str:
    attrs = [f'href="{esc_attr(href)}"']
    if cls:
        attrs.append(f'class="{esc_attr(cls)}"')
    if title:
        attrs.append(f'title="{esc_attr(title)}"')
    inner = label if raw_label else esc(label)
    return f'<a {" ".join(attrs)}>{inner}</a>'


def el_badge(text: str, *, cls: str = "badge") -> str:
    return f'<span class="{esc_attr(cls)}">{esc(text)}</span>'


def el_table(headers: Iterable[str], rows: Iterable[str], *, cls: str = "data-table",
             elem_id: Optional[str] = None) -> str:
    thead = "".join(f"<th>{esc(h)}</th>" for h in headers)
    id_attr = f' id="{esc_attr(elem_id)}"' if elem_id else ""
    return (
        f'<div class="table-wrap"><table class="{esc_attr(cls)}"{id_attr}>'
        f"<thead><tr>{thead}</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def el_filter_bar(
    target_id: str,
    placeholder: str,
    *,
    chips: Optional[list[tuple[str, str]]] = None,
) -> str:
    """Reusable client-side filter bar (hidden when JavaScript is disabled)."""
    chip_html = ""
    if chips:
        btns = []
        for idx, (tag, label) in enumerate(chips):
            cls = "filter-chip active" if idx == 0 else "filter-chip"
            btns.append(
                f'<button type="button" class="{cls}" data-filter-tag="{esc_attr(tag)}">'
                f"{esc(label)}</button>"
            )
        chip_html = f'<div class="filter-chips">{"".join(btns)}</div>'
    return (
        f'<div class="filter-bar" data-filter-for="{esc_attr(target_id)}">'
        f'<input type="search" class="filter-input" placeholder="{esc_attr(placeholder)}" '
        f'aria-label="{esc_attr(placeholder)}">'
        f"{chip_html}"
        '<span class="filter-status" aria-live="polite"></span>'
        "</div>"
    )


def el_collapsible(
    summary_html: str,
    body_html: str,
    *,
    cls: str = "collapsible",
    default_collapsed: bool = False,
    elem_id: Optional[str] = None,
    extra_attrs: str = "",
) -> str:
    """No-JS-safe collapsible container.

    Always rendered with `open` in HTML so readers without JavaScript see all content.
    When `default_collapsed=True`, `data-collapse="true"` instructs the small UI script
    to collapse it on load (unless a URL hash targets an element inside it).
    """
    attrs = [f'class="{esc_attr(cls)}"', "open"]
    if default_collapsed:
        attrs.append('data-collapse="true"')
    if elem_id:
        attrs.append(f'id="{esc_attr(elem_id)}"')
    if extra_attrs:
        attrs.append(extra_attrs.strip())
    return f'<details {" ".join(attrs)}><summary>{summary_html}</summary>{body_html}</details>'


def el_page_header(
    title: str,
    *,
    eyebrow: Optional[str] = None,
    raw_eyebrow: bool = False,
    subtitle: Optional[str] = None,
    raw_subtitle: bool = False,
    actions: Optional[list[str]] = None,
    mono_title: bool = False,
) -> str:
    """Structured page header for autogenerated pages."""
    parts = ['<header class="page-header">']
    if eyebrow:
        eyebrow_inner = eyebrow if raw_eyebrow else esc(eyebrow)
        parts.append(f'<div class="page-eyebrow">{eyebrow_inner}</div>')
    title_cls = ' class="title-mono"' if mono_title else ""
    parts.append(f"<h1{title_cls}>{esc(title)}</h1>")
    if subtitle:
        sub_inner = subtitle if raw_subtitle else esc(subtitle)
        parts.append(f'<p class="page-subtitle">{sub_inner}</p>')
    if actions:
        parts.append(f'<div class="page-actions">{"".join(actions)}</div>')
    parts.append("</header>")
    return "".join(parts)


# ---------------------------------------------------------------------- YAML helpers


def _yaml_value_html(value: str) -> str:
    gap = value[: len(value) - len(value.lstrip())]
    text = value.strip()
    if not text:
        return esc(value)
    if text in ("true", "false"):
        kind = "y-bool"
    elif text == "null":
        kind = "y-null"
    elif _NUM_RE.fullmatch(text):
        kind = "y-num"
    else:
        kind = "y-flow" if text[0] in "[{" else "y-str"
    return esc(gap) + f'<span class="{kind}">{esc(text)}</span>'


def highlight_yaml(text: str) -> str:
    """Line-oriented YAML coloring shared with the in-page YAML editor."""
    out = []
    for line in text.splitlines():
        code, comment = line, ""
        quote = None
        for pos, ch in enumerate(line):
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "#":
                code, comment = line[:pos].rstrip(), line[pos:]
                break
        match = _YAML_KEY.match(code)
        bare = _YAML_BARE.match(code)
        if match:
            indent, dash, key, colon, gap, value = match.groups()
            rendered = (
                esc(indent + dash)
                + f'<span class="y-key">{esc(key)}</span>'
                + esc(colon)
                + _yaml_value_html(gap + value)
            )
        elif bare:
            rendered = (
                esc(bare.group(1) + bare.group(2))
                + f'<span class="y-key">{esc(bare.group(3))}</span>'
                + esc(bare.group(4))
            )
        else:
            rendered = _yaml_value_html(code)
        if comment:
            rendered += f'<span class="y-com">{esc(comment)}</span>'
        out.append(rendered)
    return "\n".join(out)


def yaml_value(src: Optional[str]) -> Any:
    """Literal Python value of an AST default expression, or None."""
    if src is None or src == "None":
        return None
    if src in ("True", "False"):
        return src == "True"
    try:
        return ast.literal_eval(src)
    except (ValueError, SyntaxError):
        return None


def format_default(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, default=str)
    elif isinstance(value, str):
        text = repr(value)
    else:
        text = str(value)
    text = text.replace("typing.", "")
    return esc(text if len(text) <= 180 else text[:177] + "...")


def default_display(src: Optional[str]) -> str:
    if src is None:
        return "None"
    try:
        value = ast.literal_eval(src)
    except (ValueError, SyntaxError):
        text = src.replace("typing.", "")
        return esc(text if len(text) <= 180 else text[:177] + "...")
    return format_default(value)


def yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(yaml_scalar(item) for item in value) + "]"
    if isinstance(value, set):
        return "[" + ", ".join(yaml_scalar(item) for item in sorted(value, key=str)) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{yaml_scalar(k)}: {yaml_scalar(v)}" for k, v in value.items()) + "}"
    return json.dumps(str(value))


def field_kind(field: dict) -> tuple[str, list]:
    """GUI kind and literal options of a dataclass field from its AST annotation."""
    from matformer.utils.schema import kind_of, literal_options

    proxy = types.SimpleNamespace(type=field["type"], name=field["name"])
    kind = kind_of(proxy)
    options = literal_options(proxy)
    if kind != "choice":
        default = field.get("default")
        if default and default != "None":
            try:
                if isinstance(ast.literal_eval(default), (tuple, set, list, dict)):
                    kind = "json"
            except (ValueError, SyntaxError):
                pass
    return kind, options
