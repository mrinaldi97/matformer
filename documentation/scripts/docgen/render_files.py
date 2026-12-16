"""Repository source-file and directory page renderer with cached Pygments highlighting."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name, get_lexer_for_filename

from .cache import BuildCache
from .config import REPO_ROOT, RenderedPage
from .inventory import DocInventory
from .nav import NavigationRenderer
from .utils import el_collapsible, el_link, el_page_header, el_table, esc, esc_attr, read_text, rel_url, repo_relative

_EXT_LEXERS = {
    ".py": "python",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".sh": "bash",
    ".html": "html",
    ".css": "css",
    ".js": "javascript",
    ".ini": "ini",
    ".cfg": "ini",
    ".jinja": "jinja",
    ".j2": "jinja",
}


class FileBrowserRenderer:
    """Renders highlighted source files and directory listings with per-file caching."""

    def __init__(self, inv: DocInventory, nav: NavigationRenderer, cache: BuildCache) -> None:
        self.inv = inv
        self.nav = nav
        self.cache = cache
        self._formatter = HtmlFormatter(linenos="table", lineanchors="L", cssclass="highlight", wrapcode=True)
        self._lexers: dict[str, object] = {}
        self._text_lexer = TextLexer()

    def _lexer_for(self, path: Path, text: str):
        ext = path.suffix.lower()
        if ext in self._lexers:
            return self._lexers[ext]
        if ext in _EXT_LEXERS:
            try:
                lex = get_lexer_by_name(_EXT_LEXERS[ext])
                self._lexers[ext] = lex
                return lex
            except Exception:
                pass
        if ext == ".txt":
            self._lexers[ext] = self._text_lexer
            return self._text_lexer
        try:
            return get_lexer_for_filename(path.name, text)
        except Exception:
            return self._text_lexer

    def _highlight_cached(self, relative: str, path: Path, text: str) -> str:
        stat_key = self.cache.file_stat_key(path)
        cached = self.cache.get_highlight(relative, stat_key)
        if cached is not None:
            return cached
        code = highlight(text, self._lexer_for(path, text), self._formatter)
        code = code.replace('id="L-', 'id="L').replace('name="L-', 'name="L')
        self.cache.set_highlight(relative, stat_key, code)
        return code

    def _github_url(self, relative: str, kind: str = "blob") -> Optional[str]:
        base = (self.inv.repo or {}).get("url")
        if not base:
            return None
        branch = (self.inv.repo or {}).get("branch", "main")
        return f"{base.rstrip('/')}/{kind}/{branch}/{relative}"

    def _path_eyebrow(self, relative: str, from_out: Path) -> str:
        parts = Path(relative).parts[:-1]
        crumbs = [el_link(rel_url(from_out, self.inv.dir_pages["."]), "repo")]
        for i in range(len(parts)):
            sub = Path(*parts[: i + 1]).as_posix()
            if sub in self.inv.dir_pages:
                crumbs.append(el_link(rel_url(from_out, self.inv.dir_pages[sub]), parts[i]))
            else:
                crumbs.append(esc(parts[i]))
        return ' <span class="sep">/</span> '.join(crumbs)

    def dir_listing_html(self, relative: str, from_out: Path) -> str:
        relative = relative.strip("/") or "."
        path = REPO_ROOT if relative == "." else REPO_ROOT / relative
        if not path.is_dir():
            return f'<p class="callout warning">No such folder: <code>{esc(relative)}</code></p>'
        rows = []
        for child in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            child_rel = repo_relative(child)
            if child.is_dir():
                if child_rel not in self.inv.dir_pages:
                    continue
                href = rel_url(from_out, self.inv.dir_pages[child_rel])
                label = f"{child.name}/"
                kind = "folder"
                cls = "dir-entry-link folder"
            else:
                if child_rel not in self.inv.file_pages:
                    continue
                href = rel_url(from_out, self.inv.file_pages[child_rel])
                label = child.name
                kind = child.suffix.lstrip(".") or "file"
                cls = "dir-entry-link"
            rows.append(
                f'<tr><td><a class="{cls}" href="{esc_attr(href)}">{esc(label)}</a></td>'
                f'<td class="muted">{esc(kind)}</td></tr>'
            )
        return el_table(["Name", "Kind"], rows, cls="data-table registry-table")

    def render_file_page(self, relative: str) -> RenderedPage:
        path = REPO_ROOT / relative
        out = self.inv.file_pages[relative]
        text = read_text(path)
        code = self._highlight_cached(relative, path, text)

        # Link internal imports inside highlighted code
        linked_modules: set[str] = set()
        for item in self.inv.file_imports.get(relative, []):
            mod = item["module"]
            if mod in linked_modules:
                continue
            target = self.inv.resolve_module(mod)
            if not target:
                continue
            linked_modules.add(mod)
            href = rel_url(out, self.inv.file_pages[target])
            module_html = f'<span class="nn">{esc(mod)}</span>'
            code = code.replace(module_html, f'<a href="{esc_attr(href)}">{module_html}</a>')

        # Link base classes on class declaration lines (fast single-line match, not full-file regex)
        classes = self.inv.class_info.get(relative, {})
        if classes:
            base_links: dict[tuple[str, str], str] = {}
            for cls_name, (_, bases) in classes.items():
                simple_cls = cls_name.split(".")[-1]
                for base in bases:
                    loc = self.inv.class_location(base, relative)
                    if not loc:
                        continue
                    base_file, base_line, _ = loc
                    target = self.inv.file_pages.get(base_file)
                    if not target:
                        continue
                    href = f"#L{base_line}" if base_file == relative else rel_url(out, target) + f"#L{base_line}"
                    base_links[(simple_cls, base)] = href
            if base_links:
                lines_html = code.splitlines(keepends=True)
                for idx, ln in enumerate(lines_html):
                    if '<span class="k">class</span>' not in ln:
                        continue
                    m = re.search(r'<span class="nc">([^<]+)</span>', ln)
                    if not m:
                        continue
                    cname = m.group(1)
                    for (sc, base), href in base_links.items():
                        if sc == cname:
                            tok = f'<span class="n">{esc(base)}</span>'
                            if tok in ln:
                                ln = ln.replace(tok, f'<a href="{esc_attr(href)}">{tok}</a>', 1)
                    lines_html[idx] = ln
                code = "".join(lines_html)

        # Symbol index
        symbols = self.inv.symbols.get(relative, {})
        index_html = ""
        if symbols:
            rows = []
            for name, line in sorted(symbols.items(), key=lambda item: (item[1], item[0])):
                depth = name.count(".")
                suffix = ""
                if name in classes:
                    bases = classes[name][1]
                    b_links = []
                    for base in bases:
                        loc = self.inv.class_location(base, relative)
                        if loc and loc[0] in self.inv.file_pages:
                            href = rel_url(out, self.inv.file_pages[loc[0]]) + f"#L{loc[1]}"
                            b_links.append(f'<a href="{esc_attr(href)}"><code>{esc(base)}</code></a>')
                        else:
                            b_links.append(f"<code>{esc(base)}</code>")
                    if b_links:
                        suffix = ' <span class="bases">(' + ", ".join(b_links) + ")</span>"
                    chain = self.inv.mro_chain(name, relative)
                    if len(chain) > 1:
                        mro = []
                        for fpath, cname, cline in chain:
                            target = self.inv.file_pages.get(fpath)
                            if target and fpath != relative:
                                href = rel_url(out, target) + f"#L{cline}"
                                mro.append(f'<a href="{esc_attr(href)}"><code>{esc(cname)}</code></a>')
                            else:
                                mro.append(f"<code>{esc(cname)}</code>")
                        suffix += '<div class="mro">MRO: ' + " &rarr; ".join(mro) + "</div>"
                rows.append(
                    f'<li class="depth-{depth}"><a href="#L{line}"><code>{esc(name)}</code></a>'
                    f'<span class="line">L{line}</span>{suffix}</li>'
                )
            index_html = el_collapsible(
                f"Classes and functions ({len(symbols)})",
                f'<ul>{"".join(rows)}</ul>',
                cls="symbol-index collapsible",
                default_collapsed=len(symbols) > 25,
            )

        # Internal imports panel
        imports_html = ""
        imports = self.inv.file_imports.get(relative, [])
        if imports:
            rows = []
            seen = set()
            for item in imports:
                target = self.inv.resolve_module(item["module"])
                if target is None:
                    continue
                key = (item["module"], tuple(item["names"]))
                if key in seen:
                    continue
                seen.add(key)
                href = rel_url(out, self.inv.file_pages[target])
                rows.append(
                    f'<li><a href="{esc_attr(href)}"><code>{esc(item["module"])}</code></a> '
                    f'<span class="muted">{esc(", ".join(item["names"]))}</span></li>'
                )
            if rows:
                imports_html = el_collapsible(
                    f"Internal imports ({len(rows)})",
                    f'<ul class="imports">{"".join(rows)}</ul>',
                    cls="symbol-index collapsible",
                    default_collapsed=True,
                )

        github = self._github_url(relative)
        actions = [el_link(github, "View on GitHub", cls="action-btn")] if github else []
        header = el_page_header(
            Path(relative).name,
            eyebrow=self._path_eyebrow(relative, out),
            raw_eyebrow=True,
            subtitle=f"{esc(relative)} · {len(text.splitlines())} lines",
            raw_subtitle=True,
            actions=actions,
        )
        body = header + index_html + imports_html + f'<div class="source-view">{code}</div>'

        return RenderedPage(
            out=out,
            title=Path(relative).name,
            page_title=f"{relative} · Source",
            body=body,
            sources=[],
            sidebar=None,
            breadcrumbs=self.nav.breadcrumbs(out, [("Source", Path("file/index.html")), (relative, None)]),
            body_class="file-page",
            top_nav_key="source",
            show_toc=False,
        )

    def render_dir_page(self, relative: str) -> RenderedPage:
        out = self.inv.dir_pages[relative]
        is_root = relative == "."
        title = "Repository" if is_root else Path(relative).name
        eyebrow = "Source browser" if is_root else self._path_eyebrow(relative, out)
        body = (
            el_page_header(
                title,
                eyebrow=eyebrow,
                raw_eyebrow=not is_root,
                subtitle=None if is_root else f"Folder <code>{esc(relative)}/</code>",
                raw_subtitle=not is_root,
            )
            + self.dir_listing_html(relative, out)
        )
        crumbs: list[tuple[str, Optional[Path]]] = [("Source", None if is_root else Path("file/index.html"))]
        if not is_root:
            crumbs.append((relative, None))
        return RenderedPage(
            out=out,
            title=title,
            page_title=("Source browser" if is_root else f"{relative}/ · Source"),
            body=body,
            sidebar=None,
            breadcrumbs=self.nav.breadcrumbs(out, crumbs),
            body_class="reference-page",
            top_nav_key="source",
            show_toc=False,
        )
