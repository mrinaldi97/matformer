"""Navigation Chrome: top bar, hierarchical sidebars, breadcrumbs, and right-rail TOC."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from .config import RenderedPage
from .inventory import DocInventory
from .links import LinkResolver
from .utils import esc, esc_attr, humanize_ident, rel_url, slugify

_H2_FIND_RE = re.compile(r'<h2[^>]*\bid="([^"]+)"[^>]*>(.*?)</h2>', re.DOTALL)
_HEADERLINK_RE = re.compile(r'<a class="headerlink".*?</a>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


class NavigationRenderer:
    """Builds top navigation, contextual sidebars, section indexes, and in-page TOCs."""

    def __init__(self, inv: DocInventory, links: LinkResolver) -> None:
        self.inv = inv
        self.links = links
        self._docs_sidebar_cache: dict[tuple[Optional[str], str], str] = {}

    # ------------------------------------------------------------------ top bar

    def top_nav(self, current_out: Path, active_key: str) -> str:
        commands_out = (
            self.inv.pages["tools/commands"].out
            if "tools/commands" in self.inv.pages
            else Path("tools/commands.html")
        )
        entries = [
            ("Docs", Path("index.html"), "docs"),
            ("Registry", Path("registry/index.html"), "registry"),
            ("Configuration", Path("configuration/index.html"), "configuration"),
            ("Commands", commands_out, "commands"),
            ("Wizards", Path("wizards/index.html"), "wizards"),
            ("Source", Path("file/index.html"), "source"),
        ]
        parts = []
        for label, target, key in entries:
            cls = "nav-tab current" if active_key == key else "nav-tab"
            parts.append(
                f'<a class="{cls}" href="{esc_attr(rel_url(current_out, target))}">{esc(label)}</a>'
            )
        return "".join(parts)

    def top_utilities(self) -> str:
        parts = []
        github = self.inv.repo.get("url") if self.inv.repo else None
        if github:
            parts.append(
                f'<a class="util-link" href="{esc_attr(github)}" target="_blank" rel="noopener">GitHub</a>'
            )
        parts.append(
            '<button type="button" class="theme-toggle" id="theme-toggle" '
            'aria-label="Switch color theme" title="Switch light / dark theme">'
            '<span class="theme-label">Dark</span></button>'
        )
        return "".join(parts)

    def infer_top_nav_key(self, page: RenderedPage) -> str:
        if page.top_nav_key:
            return page.top_nav_key
        out_str = page.out.as_posix()
        if out_str.startswith("registry/"):
            return "registry"
        if out_str.startswith("configuration/"):
            return "configuration"
        if out_str.startswith("wizards/") or out_str == "tools/wizards.html":
            return "wizards"
        if out_str.startswith("file/"):
            return "source"
        if out_str in ("tools/commands.html", "tools/cli-entry-points.html"):
            return "commands"
        return "docs"

    # ------------------------------------------------------------------ breadcrumbs

    def breadcrumbs(self, current_out: Path, parts: list[tuple[str, Optional[Path]]]) -> str:
        crumbs = [f'<a href="{esc_attr(rel_url(current_out, Path("index.html")))}">Docs</a>']
        for label, target in parts:
            if target is None:
                crumbs.append(f'<span class="crumb-current">{esc(label)}</span>')
            else:
                crumbs.append(f'<a href="{esc_attr(rel_url(current_out, target))}">{esc(label)}</a>')
        return ' <span class="sep" aria-hidden="true">/</span> '.join(crumbs)

    def breadcrumbs_for_source(self, page_key: str, page_title: str, page_out: Path) -> str:
        section_title = self.inv.section_of(page_key)
        parts: list[tuple[str, Optional[Path]]] = []
        if section_title:
            sec = self.inv.section_entry(section_title)
            sec_out = sec["index_out"] if sec and sec.get("index_out") != page_out else None
            parts.append((section_title, sec_out))
        if page_key != "index":
            parts.append((page_title, None))
        return self.breadcrumbs(page_out, parts)

    # ------------------------------------------------------------------ TOC (right rail)

    @staticmethod
    def ensure_heading_ids(body: str) -> str:
        def ensure(match: re.Match) -> str:
            inner = _TAG_RE.sub("", match.group(1)).strip()
            return f'<h2 id="{slugify(inner)}">{match.group(1)}</h2>'

        return re.sub(r"<h2>(.*?)</h2>", ensure, body, flags=re.DOTALL)

    @staticmethod
    def heading_toc(body: str) -> list[tuple[str, str]]:
        found = []
        for match in _H2_FIND_RE.finditer(body):
            text = _HEADERLINK_RE.sub("", match.group(2))
            text = _TAG_RE.sub("", text).strip()
            if text:
                found.append((match.group(1), text))
        return found

    @staticmethod
    def toc_rail_html(toc: list[tuple[str, str]]) -> str:
        if len(toc) < 2:
            return ""
        items = "".join(
            f'<li><a href="#{esc_attr(anchor)}">{esc(text)}</a></li>'
            for anchor, text in toc
        )
        return (
            '<div class="toc-card">'
            '<div class="toc-title">On this page</div>'
            f'<ul class="toc-list">{items}</ul>'
            "</div>"
        )

    # ------------------------------------------------------------------ main docs sidebar

    def docs_sidebar(self, current_key: Optional[str], current_out: Path) -> str:
        cache_key = (current_key, current_out.parent.as_posix())
        cached = self._docs_sidebar_cache.get(cache_key)
        if cached is not None:
            return cached
        blocks = []
        for section in self.inv.nav:
            open_section = current_key == section.get("index_key")
            items = []

            for entry in section["pages"]:
                page = self.inv.pages.get(entry["key"])
                if page is None:
                    continue
                label = entry["title"] or page.title
                is_current = entry["key"] == current_key
                open_section = open_section or is_current
                items.append(self._page_li(page.out, label, is_current, current_out))

            for group in section["groups"]:
                group_items = []
                open_group = current_key == group["index_key"]
                for entry in group["pages"]:
                    page = self.inv.pages.get(entry["key"])
                    if page is None:
                        continue
                    label = entry["title"] or page.title
                    is_current = entry["key"] == current_key
                    open_group = open_group or is_current
                    group_items.append(self._page_li(page.out, label, is_current, current_out))
                open_section = open_section or open_group
                g_cls = "nav-group-link current" if current_key == group["index_key"] else "nav-group-link"
                g_href = rel_url(current_out, group["index_out"])
                sub_ul = f'<ul class="nav-sublist">{"".join(group_items)}</ul>' if group_items else ""
                items.append(
                    f'<li class="nav-group"><a class="{g_cls}" href="{esc_attr(g_href)}">'
                    f'{esc(group["title"])}</a>{sub_ul}</li>'
                )

            idx_out = section.get("index_out")
            sec_is_current = current_key == section.get("index_key")
            if idx_out is not None:
                sec_href = rel_url(current_out, idx_out)
                sec_cls = "nav-section-link current" if sec_is_current else "nav-section-link"
                header_inner = (
                    f'<a class="{sec_cls}" href="{esc_attr(sec_href)}" '
                    f'title="Open {esc_attr(section["title"])} index">{esc(section["title"])}</a>'
                )
            else:
                header_inner = f'<span class="nav-section-title">{esc(section["title"])}</span>'

            open_attr = " open" if open_section else ""
            blocks.append(
                f'<details class="nav-section"{open_attr}>'
                f'<summary class="nav-section-summary">{header_inner}'
                f'<span class="nav-toggle" aria-hidden="true"></span></summary>'
                f'<ul class="nav-list">{"".join(items)}</ul>'
                f"</details>"
            )
        rendered = '<nav class="sidebar-nav" aria-label="Documentation">' + "".join(blocks) + "</nav>"
        self._docs_sidebar_cache[cache_key] = rendered
        return rendered

    @staticmethod
    def _page_li(target_out: Path, label: str, is_current: bool, current_out: Path) -> str:
        cls = "nav-link current" if is_current else "nav-link"
        aria = ' aria-current="page"' if is_current else ""
        href = rel_url(current_out, target_out)
        return f'<li><a class="{cls}" href="{esc_attr(href)}"{aria}>{esc(label)}</a></li>'

    # ------------------------------------------------------------------ contextual reference sidebars

    def _ref_context_header(self, current_out: Path, active_area: str) -> str:
        """Compact 4-button switcher across Documentation, Registry, Config, and Wizards."""
        tabs = [
            ("Documentation", Path("index.html"), "docs"),
            ("Registry", Path("registry/index.html"), "registry"),
            ("Config", Path("configuration/index.html"), "configuration"),
            ("Wizards", Path("wizards/index.html"), "wizards"),
        ]
        pills = []
        for label, out, key in tabs:
            cls = "ref-pill active" if key == active_area else "ref-pill"
            pills.append(f'<a class="{cls}" href="{esc_attr(rel_url(current_out, out))}">{esc(label)}</a>')
        return f'<div class="ref-context"><div class="ref-pills">{"".join(pills)}</div></div>'

    def registry_sidebar(
        self, current_cat: str, current_var: Optional[str], current_out: Path
    ) -> str:
        """Alphabetical Registry sidebar with bold categories, subordinate variants, and 1-click cfg links."""
        header = self._ref_context_header(current_out, "registry")
        overview_cls = "nav-cat-link current" if not current_cat else "nav-cat-link"
        overview_href = rel_url(current_out, Path("registry/index.html"))
        blocks = [
            header,
            '<div class="ref-overview">'
            f'<a class="{overview_cls}" href="{esc_attr(overview_href)}">Registry index</a>'
            "</div>",
        ]

        for cat in self.inv.registry_categories:
            info = self.inv.registry_info[cat]
            variants = sorted(info["variants"].keys(), key=str.lower)
            is_active_cat = cat == current_cat
            cat_href = self.links.category_url(cat, current_out)
            unique_dc = self.inv.single_dataclass_variant(cat)

            if len(variants) == 1:
                var = variants[0]
                cls = "nav-cat-link current" if is_active_cat else "nav-cat-link"
                cfg_chip = ""
                if unique_dc:
                    dc_href = self.links.dataclass_url(cat, unique_dc, current_out)
                    cfg_chip = (
                        f'<a class="side-chip" href="{esc_attr(dc_href)}" '
                        f'title="Open {esc_attr(cat)} configuration dataclass">cfg</a>'
                    )
                blocks.append(
                    '<div class="ref-leaf">'
                    f'<a class="{cls}" href="{esc_attr(self.links.variant_url(cat, var, current_out))}">'
                    f"{esc(humanize_ident(cat))}</a>{cfg_chip}</div>"
                )
            else:
                open_attr = " open" if is_active_cat else ""
                cat_cls = "nav-cat-link current" if (is_active_cat and not current_var) else "nav-cat-link"
                var_items = []
                for var in variants:
                    vi = info["variants"][var]
                    v_cls = "nav-var-link current" if (is_active_cat and var == current_var) else "nav-var-link"
                    v_href = self.links.variant_url(cat, var, current_out)
                    cfg_chip = ""
                    if vi.get("definition"):
                        dc_href = self.links.dataclass_url(cat, var, current_out)
                        cfg_chip = (
                            f'<a class="side-chip" href="{esc_attr(dc_href)}" '
                            f'title="Configuration dataclass">cfg</a>'
                        )
                    var_items.append(
                        f'<li class="ref-var-row"><a class="{v_cls}" href="{esc_attr(v_href)}">'
                        f"{esc(humanize_ident(var))}</a>{cfg_chip}</li>"
                    )
                blocks.append(
                    f'<details class="nav-section ref-section"{open_attr}>'
                    f'<summary class="nav-section-summary">'
                    f'<a class="{cat_cls}" href="{esc_attr(cat_href)}">{esc(humanize_ident(cat))}</a>'
                    f'<span class="nav-toggle" aria-hidden="true"></span></summary>'
                    f'<ul class="nav-list">{"".join(var_items)}</ul></details>'
                )

        return '<nav class="sidebar-nav" aria-label="Registry">' + "".join(blocks) + "</nav>"

    def configuration_sidebar(
        self, current_cat: str, current_var: Optional[str], current_out: Path
    ) -> str:
        """Alphabetical Configuration (Dataclasses) sidebar with bold categories and subordinate variants."""
        header = self._ref_context_header(current_out, "configuration")
        overview_cls = "nav-cat-link current" if not current_cat else "nav-cat-link"
        overview_href = rel_url(current_out, Path("configuration/index.html"))
        blocks = [
            header,
            '<div class="ref-overview">'
            f'<a class="{overview_cls}" href="{esc_attr(overview_href)}">All sections</a>'
            "</div>",
        ]

        for cat in self.inv.registry_categories:
            variants = sorted(
                (v for v, vi in self.inv.registry_info[cat]["variants"].items() if vi.get("definition")),
                key=str.lower,
            )
            if not variants:
                continue
            is_active_cat = cat == current_cat
            if len(variants) == 1:
                var = variants[0]
                cls = "nav-cat-link current" if is_active_cat else "nav-cat-link"
                href = self.links.dataclass_url(cat, var, current_out)
                blocks.append(
                    '<div class="ref-leaf">'
                    f'<a class="{cls}" href="{esc_attr(href)}" '
                    f'title="{esc_attr(cat)}.{esc_attr(var)}">{esc(humanize_ident(cat))}</a>'
                    "</div>"
                )
            else:
                open_attr = " open" if is_active_cat else ""
                cat_cls = "nav-cat-link current" if (is_active_cat and not current_var) else "nav-cat-link"
                cat_href = rel_url(current_out, Path("configuration") / f"{slugify(cat)}.html")
                var_items = []
                for var in variants:
                    v_cls = "nav-var-link current" if (is_active_cat and var == current_var) else "nav-var-link"
                    v_href = self.links.dataclass_url(cat, var, current_out)
                    var_items.append(
                        f'<li><a class="{v_cls}" href="{esc_attr(v_href)}">{esc(humanize_ident(var))}</a></li>'
                    )
                blocks.append(
                    f'<details class="nav-section ref-section"{open_attr}>'
                    f'<summary class="nav-section-summary">'
                    f'<a class="{cat_cls}" href="{esc_attr(cat_href)}">{esc(humanize_ident(cat))}</a>'
                    f'<span class="nav-toggle" aria-hidden="true"></span></summary>'
                    f'<ul class="nav-list">{"".join(var_items)}</ul></details>'
                )

        return '<nav class="sidebar-nav" aria-label="Configuration">' + "".join(blocks) + "</nav>"

    def wizard_sidebar(
        self, current_cat: Optional[str], current_id: Optional[str], current_out: Path
    ) -> str:
        header = self._ref_context_header(current_out, "wizards")
        all_cls = "nav-cat-link current" if not current_cat and not current_id else "nav-cat-link"
        all_href = rel_url(current_out, Path("wizards/index.html"))
        blocks = [
            header,
            '<div class="ref-overview">'
            f'<a class="{all_cls}" href="{esc_attr(all_href)}">All wizards</a>'
            "</div>",
        ]
        for group in self.inv.wizard_groups:
            cat = group["category"]
            is_open = current_cat is None or cat == current_cat
            cat_cls = "nav-cat-link current" if (cat == current_cat and not current_id) else "nav-cat-link"
            cat_href = self.links.wizard_category_url(cat, current_out)
            items = []
            for row in group["wizards"]:
                cls = "nav-var-link current" if row["id"] == current_id else "nav-var-link"
                href = self.links.wizard_url(row["id"], current_out)
                items.append(f'<li><a class="{cls}" href="{esc_attr(href)}">{esc(row["title"])}</a></li>')
            blocks.append(
                f'<details class="nav-section ref-section"{" open" if is_open else ""}>'
                f'<summary class="nav-section-summary">'
                f'<a class="{cat_cls}" href="{esc_attr(cat_href)}">{esc(cat)}</a>'
                f'<span class="nav-toggle" aria-hidden="true"></span></summary>'
                f'<ul class="nav-list">{"".join(items)}</ul></details>'
            )
        return '<nav class="sidebar-nav" aria-label="Wizards">' + "".join(blocks) + "</nav>"

    # ------------------------------------------------------------------ automatic section & group indexes

    def _page_excerpt(self, page_key: str) -> str:
        """Index card blurb: front-matter `description` (or `short_description`), falling back to opening text."""
        page = self.inv.pages.get(page_key)
        if page is None:
            return ""
        explicit = str(page.meta.get("description") or page.meta.get("short_description") or "").strip()
        if explicit:
            return explicit
        for para in page.body.split("\n\n"):
            line = para.strip()
            if not line or line.startswith(("#", "```", "~~~", "|", "-", "*", ">", "{{", "<!--")):
                continue
            cleaned = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", line)
            cleaned = re.sub(r"\[\[([^\]]+)\]\]", r"\1", cleaned)
            cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
            cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
            cleaned = " ".join(cleaned.split())
            if len(cleaned) > 150:
                cleaned = cleaned[:147].rsplit(" ", 1)[0] + "..."
            return cleaned
        return ""

    def category_list_html(self, pages: list[dict[str, Any]], from_out: Path) -> str:
        items = []
        for entry in pages:
            page = self.inv.pages.get(entry["key"])
            if page is None:
                continue
            label = entry["title"] or page.title
            href = rel_url(from_out, page.out)
            desc = self._page_excerpt(entry["key"])
            desc_html = f'<span class="index-card-desc">{esc(desc)}</span>' if desc else ""
            items.append(
                f'<li><a class="index-card" href="{esc_attr(href)}">'
                f'<span class="index-card-title">{esc(label)}</span>'
                f"{desc_html}</a></li>"
            )
        if not items:
            return '<p class="muted"><em>This category is empty for the moment.</em></p>'
        return f'<ul class="index-card-grid">{"".join(items)}</ul>'

    def render_nav_indexes(self) -> list[RenderedPage]:
        generated: list[RenderedPage] = []
        for section in self.inv.nav:
            for group in section["groups"]:
                out = group["index_out"]
                body = (
                    f'<header class="page-header"><div class="page-eyebrow">{esc(section["title"])}</div>'
                    f'<h1>{esc(group["title"])}</h1></header>'
                    + self.category_list_html(group["pages"], out)
                )
                parent = (section["title"], section.get("index_out"))
                generated.append(
                    RenderedPage(
                        out=out,
                        title=group["title"],
                        page_title=f'{group["title"]} · {section["title"]}',
                        body=body,
                        section=section["title"],
                        breadcrumbs=self.breadcrumbs(out, [parent, (group["title"], None)]),
                        body_class="doc-page index-page",
                        show_toc=False,
                    )
                )

            if section.get("auto_index"):
                out = section["index_out"]
                parts = [
                    f'<header class="page-header"><div class="page-eyebrow">Section index</div>'
                    f'<h1>{esc(section["title"])}</h1></header>'
                ]
                if section["pages"]:
                    parts.append(self.category_list_html(section["pages"], out))
                for group in section["groups"]:
                    g_href = rel_url(out, group["index_out"])
                    parts.append(
                        f'<h2 id="{slugify(group["title"])}">'
                        f'<a href="{esc_attr(g_href)}">{esc(group["title"])}</a></h2>'
                    )
                    parts.append(self.category_list_html(group["pages"], out))
                generated.append(
                    RenderedPage(
                        out=out,
                        title=section["title"],
                        page_title=f'{section["title"]} index',
                        body="".join(parts),
                        section=section["title"],
                        breadcrumbs=self.breadcrumbs(out, [(section["title"], None)]),
                        body_class="doc-page index-page",
                        show_toc=bool(section["groups"]),
                    )
                )
        return generated
