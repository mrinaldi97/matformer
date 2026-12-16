"""Markdown rendering, callout preprocessing, and no-JS-safe collapsible sections."""
from __future__ import annotations

import re
from typing import Optional

import markdown

from .config import MD_EXTENSION_CONFIGS, MD_EXTENSIONS
from .utils import slugify

_CALLOUT_RE = re.compile(r"^>?\s*\[!(\w+)\]\s*(.*)$")
_SECTION_ANCHOR_RE = re.compile(r"^!Section\s+(.+)$")

# Supported Markdown section collapse/expand instructions:
#   - Front matter:              `collapse_sections: true`
#   - Comment before heading:    `<!-- collapse -->` / `<!-- collapsed -->` / `<!-- expand -->` / `<!-- expanded -->`
#   - Mode switch for following: `<!-- collapse: default -->` / `<!-- expand: default -->`
#   - Inline heading attribute:  `## Heading {.collapsed}` / `## Heading {.expanded}`
_DIRECTIVE_COMMENT_RE = re.compile(
    r"^\s*<!--\s*(collapse|collapsed|expand|expanded)(?:\s*:\s*(default|all))?\s*-->\s*$",
    re.IGNORECASE,
)
_H2_MD_RE = re.compile(r"^(##\s+)(.+?)(?:\s*\{:?\s*\.(collapsed|collapse|expanded|expand)\s*\})?\s*$")
_H2_HTML_RE = re.compile(r"(<h2\b[^>]*>.*?</h2>)", re.DOTALL)
_ATTR_COLLAPSE_RE = re.compile(r'\s*data-md-collapse="(collapsed|expanded)"')


def preprocess_markdown(body: str, *, default_collapsed: bool = False) -> str:
    """Handle [!NOTE]/[!WARNING] callouts, !Section anchors, and section collapse directives."""
    lines = body.splitlines()
    out: list[str] = []
    open_callout = False
    in_fence = False
    fence_char = ""
    mode_collapsed = default_collapsed
    next_override: Optional[bool] = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            ch = stripped[:3]
            if not in_fence:
                in_fence, fence_char = True, ch
            elif ch == fence_char:
                in_fence, fence_char = False, ""
            out.append(line)
            continue

        if in_fence:
            out.append(line)
            continue

        dm = _DIRECTIVE_COMMENT_RE.match(line)
        if dm:
            action = dm.group(1).lower()
            scope = (dm.group(2) or "").lower()
            want_collapsed = action.startswith("collaps")
            if scope in ("default", "all"):
                mode_collapsed = want_collapsed
            else:
                next_override = want_collapsed
            continue

        if line.startswith("## ") and not line.startswith("### "):
            hm = _H2_MD_RE.match(line)
            if hm:
                prefix, title_text, inline_flag = hm.groups()
                if inline_flag:
                    state: Optional[bool] = inline_flag.startswith("collaps")
                elif next_override is not None:
                    state = next_override
                elif mode_collapsed:
                    state = True
                else:
                    state = None
                next_override = None
                if state is not None:
                    val = "collapsed" if state else "expanded"
                    out.append(f'{prefix}{title_text} {{: data-md-collapse="{val}" }}')
                else:
                    out.append(f"{prefix}{title_text}")
                continue

        cm = _CALLOUT_RE.match(line)
        if cm:
            if open_callout:
                out.append("</div>")
            kind = "warning" if "warn" in cm.group(1).lower() else "note"
            out.append(f'<div class="callout {kind}" markdown="1">{cm.group(2)}')
            open_callout = True
            continue
        if open_callout and not stripped:
            out.append("</div>")
            open_callout = False
            out.append("")
            continue

        sm = _SECTION_ANCHOR_RE.match(stripped)
        if sm:
            out.append(f'<a id="{slugify(sm.group(1))}"></a>')
            continue

        out.append(line)

    if open_callout:
        out.append("</div>")
    return "\n".join(out)


def _wrap_collapsible_h2_sections(html_body: str) -> str:
    """Wrap marked <h2>...</h2> blocks into native <details open> (no-JS safe)."""
    if 'data-md-collapse="' not in html_body:
        return html_body

    parts = _H2_HTML_RE.split(html_body)
    out: list[str] = [parts[0]]
    for i in range(1, len(parts), 2):
        h2_tag = parts[i]
        section_content = parts[i + 1] if i + 1 < len(parts) else ""
        m = _ATTR_COLLAPSE_RE.search(h2_tag)
        if not m:
            out.append(h2_tag)
            out.append(section_content)
            continue
        mode = m.group(1)
        clean_h2 = _ATTR_COLLAPSE_RE.sub("", h2_tag)
        collapse_attr = ' data-collapse="true"' if mode == "collapsed" else ""
        out.append(
            f'<details class="md-section collapsible" open{collapse_attr}>'
            f'<summary class="md-section-summary">{clean_h2}</summary>'
            f'<div class="md-section-body">{section_content}</div>'
            f"</details>"
        )
    return "".join(out)


class MarkdownRenderer:
    """Reusable Markdown instance (reset per render instead of re-instantiating extensions)."""

    def __init__(self) -> None:
        self._md = markdown.Markdown(
            extensions=MD_EXTENSIONS,
            extension_configs=MD_EXTENSION_CONFIGS,
        )

    def render(self, body: str, *, default_collapsed: bool = False) -> str:
        prepared = preprocess_markdown(body, default_collapsed=default_collapsed)
        self._md.reset()
        rendered = self._md.convert(prepared)
        return _wrap_collapsible_h2_sections(rendered)
