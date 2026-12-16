"""Main documentation build orchestrator, doc-sync checker, asset generator, and O(N) link verifier."""
from __future__ import annotations

import os
import re
import shutil
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pygments.formatters import HtmlFormatter

from .cache import BuildCache
from .config import REPO_ROOT, SITE, SRC, TEMPLATES, RenderedPage, SourcePage
from .inventory import DocInventory
from .links import LinkResolver
from .markdown_ext import MarkdownRenderer
from .nav import NavigationRenderer
from .render_files import FileBrowserRenderer
from .render_reference import ReferenceRenderer
from .utils import esc, esc_attr, read_text, rel_url, repo_relative, write_if_changed

_DIRECTIVE_RE = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
_HREF_RE = re.compile(r'href="(?!#|https?://|mailto:)([^"]+)"')
_ID_RE = re.compile(r'id="([^"]+)"')
_HEADING_TOP_RE = re.compile(r'(?<!<summary>)(?<!<summary class="md-section-summary">)(<h2[^>]*\bid="[^"]+"[^>]*>)')


class DocumentationBuilder:
    """Coordinates inventory loading, rendering, writing, asset copying, and link validation."""

    def __init__(self, *, use_cache: bool = True, profile: bool = False) -> None:
        self.cache = BuildCache(enabled=use_cache)
        self.profile = profile
        self.inv = DocInventory(self.cache)
        self.links = LinkResolver(self.inv)
        self.nav = NavigationRenderer(self.inv, self.links)
        self.md = MarkdownRenderer()
        self.ref = ReferenceRenderer(self.inv, self.links, self.nav, self.md)
        self.files = FileBrowserRenderer(self.inv, self.nav, self.cache)

        self.generated: list[RenderedPage] = []
        self._header_tpl: str = ""
        self._footer_tpl: str = ""
        self._build_time: str = datetime.now().strftime("%Y-%m-%d")
        self._site_root_str: str = str(SITE.resolve())
        self._page_html: dict[str, str] = {}
        self._page_ids: dict[str, set[str]] = {}
        self._page_hrefs: dict[str, set[str]] = {}
        self._timings: list[tuple[str, float]] = []
        self._written_count: int = 0

    def _step(self, label: str, fn) -> Any:
        t0 = time.perf_counter()
        result = fn()
        self._timings.append((label, time.perf_counter() - t0))
        return result

    # ------------------------------------------------------------------ source Markdown rendering

    def _source_block(self, paths: list[str], from_out: Path) -> str:
        if not paths:
            return ""
        links = []
        for path in paths:
            out = self.inv.file_pages.get(path)
            label = f"<code>{esc(path)}</code>"
            if out:
                links.append(f'<a href="{esc_attr(rel_url(from_out, out))}">{label}</a>')
            else:
                links.append(label)
        return '<div class="page-sources"><span class="label">Source</span>' + " ".join(links) + "</div>"

    def _tutorial_banner(self, value: Any, from_out: Path) -> str:
        if not value:
            return ""
        targets = value if isinstance(value, (list, tuple)) else [value]
        links = []
        for one in targets:
            target = str(one).strip()
            key = target if "/" in target else f"tutorials/{target.replace('_', '-')}"
            tut = self.inv.pages.get(key)
            if tut is None:
                self.inv.warnings.append(f"{from_out}: tutorial link '{target}' does not resolve to a page")
                continue
            href = rel_url(from_out, tut.out)
            links.append(f'<a class="tutorial-link" href="{esc_attr(href)}">{esc(tut.title)}</a>')
        if not links:
            return ""
        label = "Tutorial" if len(links) == 1 else "Tutorials"
        return f'<div class="page-tutorial"><span class="label">{label}</span>{" ".join(links)}</div>'

    def _sync_warning_html(self, page: SourcePage, sources: list[str]) -> str:
        """Show a notice only when explicitly marked `out_of_sync` or when listed `sources` no longer exist."""
        if page.meta.get("sync_ignore"):
            return ""

        manual = page.meta.get("out_of_sync")
        if manual:
            msg = str(manual) if isinstance(manual, str) else "This page is marked as out of sync with the current codebase."
            return f'<div class="sync-warning" role="note"><strong>Documentation notice:</strong> {esc(msg)}</div>'

        if not sources:
            return ""

        missing = [src for src in sources if not (REPO_ROOT / src).is_file()]
        if not missing:
            return ""

        shown = ", ".join(f"<code>{esc(s)}</code>" for s in missing[:3])
        if len(missing) > 3:
            shown += f" (+{len(missing) - 3} more)"
        return (
            '<div class="sync-warning" role="note">'
            f"<strong>Out of sync with repository:</strong> listed source file(s) no longer exist: {shown}."
            "</div>"
        )

    def _expand_directives(self, body: str, from_out: Path) -> str:
        def replace(match: re.Match) -> str:
            directive = match.group(1).strip()
            name, _, arg = directive.partition(":")
            arg = arg.strip()
            handlers = {
                "registry_index": lambda: self.ref.registry_index_html(from_out),
                "registry_category": lambda: self.ref.registry_category_html(arg, from_out),
                "dataclass_index": lambda: self.ref.dataclass_index_html(from_out),
                "env_vars": lambda: self.ref.env_vars_html(from_out),
                "file_tree": lambda: self.files.dir_listing_html(arg or ".", from_out),
                "command_reference": lambda: self.ref.command_reference_html(from_out),
                "rpc_commands": lambda: self.ref.rpc_commands_html(from_out),
                "cli_entry_points": lambda: self.ref.cli_entry_points_html(from_out),
                "wizard_catalog": lambda: self.ref.wizard_catalog_html(from_out),
            }
            fn = handlers.get(name)
            return fn() if fn else match.group(0)

        return _DIRECTIVE_RE.sub(replace, body)

    def render_source_page(self, page: SourcePage) -> RenderedPage:
        body = read_text(REPO_ROOT / "readme.md") if page.meta.get("readme") else page.body
        body = self.links.rewrite_links(body, page.out)
        body = self._expand_directives(body, page.out)
        collapse_default = bool(page.meta.get("collapse_sections", False))
        rendered = self.md.render(body, default_collapsed=collapse_default)

        sources = page.meta.get("sources") or []
        if isinstance(sources, str):
            sources = [sources]
        sources = [str(s) for s in sources]

        sync_html = self._sync_warning_html(page, sources)
        return RenderedPage(
            out=page.out,
            title=page.title,
            body=rendered,
            sources=sources,
            section=self.inv.section_of(page.key),
            breadcrumbs=self.nav.breadcrumbs_for_source(page.key, page.title, page.out),
            body_class="doc-page",
            tutorial_html=self._tutorial_banner(page.meta.get("tutorial"), page.out),
            sync_warning_html=sync_html,
        )

    # ------------------------------------------------------------------ page assembly & writing

    @staticmethod
    def _add_top_arrows(body: str) -> str:
        body = _HEADING_TOP_RE.sub(
            r'\1<a class="heading-top" href="#top" title="Back to top" aria-label="Back to top">&#8593;</a>',
            body,
        )
        if 'id="top"' not in body:
            body = '<a id="top"></a>' + body
        return body

    def write_page(self, page: RenderedPage) -> None:
        root = os.path.relpath(SITE, (SITE / page.out).parent).replace(os.sep, "/")
        root = "" if root == "." else root + "/"

        body = self.nav.ensure_heading_ids(page.body)
        toc = self.nav.heading_toc(body) if page.show_toc else []
        body = self._add_top_arrows(body)

        sidebar = (
            page.sidebar
            if page.sidebar is not None
            else self.nav.docs_sidebar(self.inv.out_to_key.get(page.out), page.out)
        )
        toc_html = self.nav.toc_rail_html(toc)
        active_nav = self.nav.infer_top_nav_key(page)

        raw_title = page.page_title or page.title
        shown_title = raw_title if raw_title == "Matformer" else f"{raw_title} · Matformer"
        body_cls = page.body_class + (" has-toc" if toc_html else " no-toc")

        values = {
            "title": esc(shown_title),
            "root": esc_attr(root),
            "nav": self.nav.top_nav(page.out, active_nav),
            "utilities": self.nav.top_utilities(),
            "sidebar": sidebar,
            "toc": toc_html,
            "breadcrumbs": page.breadcrumbs or "",
            "sync_warning": page.sync_warning_html,
            "sources": self._source_block(page.sources, page.out),
            "tutorial": page.tutorial_html,
            "body_class": body_cls.strip(),
            "build_time": self._build_time,
        }

        head = self._header_tpl
        foot = self._footer_tpl
        for k, v in values.items():
            token = "{{" + k + "}}"
            if token in head:
                head = head.replace(token, v)
            if token in foot:
                foot = foot.replace(token, v)

        full_html = head + body + foot
        target = SITE / page.out
        if write_if_changed(target, full_html):
            self._written_count += 1

        # Record rendered HTML & deduplicated external/local hrefs using normpath (zero syscalls).
        norm_target = os.path.normpath(os.path.join(self._site_root_str, page.out.as_posix()))
        self._page_html[norm_target] = full_html
        self._page_hrefs[norm_target] = set(_HREF_RE.findall(full_html))

    # ------------------------------------------------------------------ assets & O(N) link checker

    def write_assets(self) -> None:
        assets = SITE / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        for name in ("style.css", "themes.css", "yaml-editor.js", "wizard-explorer.js"):
            src = TEMPLATES / name
            if src.exists():
                write_if_changed(assets / name, read_text(src))

        # Light + soft Dark Pygments styles in one stylesheet
        light_css = HtmlFormatter(style="friendly").get_style_defs(".highlight")
        try:
            dark_css = HtmlFormatter(style="one-dark").get_style_defs('[data-theme="dark"] .highlight')
        except Exception:
            dark_css = HtmlFormatter(style="native").get_style_defs('[data-theme="dark"] .highlight')
        write_if_changed(assets / "pygments.css", light_css + "\n\n/* Dark theme */\n" + dark_css + "\n")

    def _ids_for(self, norm_target: str) -> set[str]:
        ids = self._page_ids.get(norm_target)
        if ids is None:
            html_text = self._page_html.get(norm_target)
            ids = set(_ID_RE.findall(html_text)) if html_text is not None else set()
            self._page_ids[norm_target] = ids
        return ids

    def check_links(self) -> None:
        """O(N) link & anchor verifier with zero per-link filesystem syscalls."""
        known_files = self._page_html
        exists_cache: dict[str, bool] = {}
        checked_per_dir: dict[str, set[str]] = {}

        for html_file, raw_hrefs in self._page_hrefs.items():
            parent = os.path.dirname(html_file)
            seen_in_dir = checked_per_dir.setdefault(parent, set())
            for raw in raw_hrefs:
                if raw in seen_in_dir:
                    continue
                seen_in_dir.add(raw)
                href = raw.replace("&amp;", "&").replace("&quot;", '"')
                if any(mark in href for mark in ("<", ">", "{", "}", "</span>", "&lt;", "&gt;", "(", "[")):
                    continue
                if href.startswith("...") or href == "...":
                    continue
                path, _, fragment = href.partition("#")
                if not path:
                    continue
                unquoted = urllib.parse.unquote(path) if "%" in path else path
                norm_target = os.path.normpath(os.path.join(parent, unquoted))
                if norm_target in known_files:
                    if fragment and fragment not in self._ids_for(norm_target):
                        rel_src = os.path.relpath(html_file, REPO_ROOT).replace(os.sep, "/")
                        self.inv.warnings.append(f"{rel_src}: missing anchor {href}")
                else:
                    exists = exists_cache.get(norm_target)
                    if exists is None:
                        exists = os.path.exists(norm_target)
                        exists_cache[norm_target] = exists
                    if not exists:
                        rel_src = os.path.relpath(html_file, REPO_ROOT).replace(os.sep, "/")
                        self.inv.warnings.append(f"{rel_src}: broken href {href}")

    # ------------------------------------------------------------------ main entry

    def build(self, *, clean: bool = False) -> None:
        t_start = time.perf_counter()
        if clean:
            if SITE.exists():
                shutil.rmtree(SITE)
            if self.cache.root.exists():
                shutil.rmtree(self.cache.root)
            self.cache = BuildCache(enabled=self.cache.enabled)
            self.inv.cache = self.cache
            self.files.cache = self.cache

        SITE.mkdir(parents=True, exist_ok=True)
        self._header_tpl = read_text(TEMPLATES / "header.html")
        self._footer_tpl = read_text(TEMPLATES / "footer.html")

        self._step("load_inventory", self.inv.load_all)

        def render_all() -> None:
            for page in self.inv.pages.values():
                self.generated.append(self.render_source_page(page))
            self.generated.extend(self.nav.render_nav_indexes())

            self.generated.append(self.ref.render_registry_index())
            for cat in self.inv.registry_categories:
                self.generated.append(self.ref.render_registry_category(cat))
                for var in sorted(self.inv.registry_info[cat]["variants"]):
                    self.generated.append(self.ref.render_registry_variant(cat, var))

            self.generated.append(self.ref.render_configuration_index())
            for cat in self.inv.registry_categories:
                if any(v.get("definition") for v in self.inv.registry_info[cat]["variants"].values()):
                    self.generated.append(self.ref.render_configuration_category(cat))
                    for var, info in sorted(self.inv.registry_info[cat]["variants"].items()):
                        if info.get("definition"):
                            self.generated.append(self.ref.render_configuration_variant(cat, var))

            if self.inv.wizard_groups:
                self.generated.append(self.ref.render_wizards_index())
                for group in self.inv.wizard_groups:
                    self.generated.append(self.ref.render_wizard_category(group))
                    for row in group["wizards"]:
                        self.generated.append(self.ref.render_wizard_page(row))

            for relative in self.inv.file_pages:
                self.generated.append(self.files.render_file_page(relative))
            for relative in self.inv.dir_pages:
                self.generated.append(self.files.render_dir_page(relative))

        self._step("render_pages", render_all)

        def write_all() -> None:
            seen: set[Path] = set()
            for page in self.generated:
                if page.out in seen:
                    self.inv.warnings.append(f"duplicate output page {page.out}")
                seen.add(page.out)
                self.write_page(page)

        self._step("write_pages", write_all)
        self._step("write_assets", self.write_assets)
        self._step("check_links", self.check_links)
        self.cache.save()

        total = time.perf_counter() - t_start
        self.report(total)

    def report(self, total_seconds: float) -> None:
        print(f"Documentation built in {repo_relative(SITE)} ({total_seconds:.2f}s)")
        print(
            f"  {len(self.inv.pages)} markdown pages, "
            f"{len(self.inv.file_pages)} file pages, {len(self.inv.dir_pages)} folder pages"
        )
        print(
            f"  {len(self.inv.registry_categories)} registry categories, "
            f"{len(self.generated)} total pages ({self._written_count} updated)"
        )
        if self.inv.wizard_groups:
            print(f"  {len(self.inv.wizard_by_id)} wizards across {len(self.inv.wizard_groups)} categories")
        if self.profile:
            print("  Timings:")
            for label, dt in self._timings:
                print(f"    {label:18s} {dt:.3f}s")
        if self.inv.warnings:
            print(f"  {len(self.inv.warnings)} warning(s):")
            for w in self.inv.warnings[:80]:
                print(f"    - {w}")
            if len(self.inv.warnings) > 80:
                print(f"    ... and {len(self.inv.warnings) - 80} more")
