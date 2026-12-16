"""Internal [[...]] and Markdown link resolution plus URL builders."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .config import REPO_ROOT
from .inventory import DocInventory
from .utils import esc, esc_attr, rel_url, slugify

_FENCE_SPLIT = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)
_CODE_SPLIT = re.compile(r"(`[^`]*`)")
_WIKI_LINK = re.compile(r"\[\[([^\[\]]+?)\]\]")
_MD_LINK = re.compile(r"\]\(([^)\s]+?\.md)(#[^)]*)?\)")


class LinkResolver:
    """Resolves every documentation link scheme and generates consistent URLs."""

    def __init__(self, inv: DocInventory) -> None:
        self.inv = inv

    # ------------------------------------------------------------------ canonical URL helpers

    def category_url(self, category: str, from_out: Path) -> str:
        return rel_url(from_out, Path("registry") / f"{slugify(category)}.html")

    def variant_url(self, category: str, variant: str, from_out: Path) -> str:
        return rel_url(from_out, Path("registry") / slugify(category) / f"{slugify(variant)}.html")

    def dataclass_url(self, category: str, variant: str, from_out: Path) -> str:
        return rel_url(from_out, Path("configuration") / slugify(category) / f"{slugify(variant)}.html")

    def config_category_url(self, category: str, from_out: Path) -> str:
        """Direct shortcut: if a category has only one dataclass variant, jump straight to it."""
        unique = self.inv.single_dataclass_variant(category)
        if unique:
            return self.dataclass_url(category, unique, from_out)
        return rel_url(from_out, Path("configuration") / f"{slugify(category)}.html")

    def wizard_category_url(self, category: str, from_out: Path) -> str:
        return rel_url(from_out, Path("wizards") / f"{slugify(category)}.html")

    def wizard_url(self, wizard_id: str, from_out: Path) -> str:
        cat = (self.inv.wizard_by_id.get(wizard_id) or {}).get("category", "general")
        return rel_url(from_out, Path("wizards") / slugify(cat) / f"{slugify(wizard_id)}.html")

    def page_out(self, key: str) -> Optional[Path]:
        page = self.inv.pages.get(key)
        return page.out if page else self.inv.index_keys.get(key)

    def singular(self, value: str) -> str:
        if value in self.inv.registry_info:
            return value
        if value.endswith("s") and value[:-1] in self.inv.registry_info:
            return value[:-1]
        return value

    def resolve_dataclass(self, value: str) -> Optional[tuple[str, str]]:
        parts = value.split(".")
        if len(parts) == 2:
            cat = self.singular(parts[0])
            var = parts[1]
            if cat in self.inv.registry_info and var in self.inv.registry_info[cat]["variants"]:
                return cat, var
        if len(parts) == 1:
            cat = self.singular(value)
            if cat in self.inv.registry_info:
                default = self.inv.registry_info[cat].get("default_variant")
                if default:
                    return cat, default
                unique = self.inv.single_dataclass_variant(cat)
                if unique:
                    return cat, unique
            if value in self.inv.config_pages_map:
                return self.inv.config_pages_map[value]
        return None

    # ------------------------------------------------------------------ target resolution

    def resolve_target(self, target: str, from_out: Path) -> tuple[Optional[str], Optional[str]]:
        target = target.strip()
        if not target:
            return None, None
        if target.startswith(("http://", "https://", "mailto:")):
            return target, None
        if target in self.inv.alias:
            return self.resolve_target(self.inv.alias[target], from_out)

        for prefix, scheme in (
            ("registry.", "registry:"),
            ("dataclass.", "dataclass:"),
            ("configuration.", "configuration:"),
        ):
            if target.startswith(prefix):
                target = scheme + target[len(prefix):]
                break

        anchor = None
        if "#" in target and not target.startswith(("file:", "py_file:")):
            target, anchor = target.split("#", 1)
        if target.startswith(("http://", "https://", "mailto:")):
            return target, anchor

        if target.startswith("page:"):
            out = self.page_out(target[5:].strip("/"))
            return (rel_url(from_out, out), anchor) if out else (None, None)

        if target.startswith(("tutorial:", "tutorials:")):
            name = target.split(":", 1)[1].strip("/").replace("_", "-")
            out = self.page_out(f"tutorials/{name}")
            return (rel_url(from_out, out), anchor) if out else (None, None)

        if target.startswith(("file://", "file:", "py_file:")):
            value = re.sub(r"^(file://|file:|py_file:)", "", target).lstrip("/")
            if value.endswith("/") or (REPO_ROOT / value).is_dir():
                out = self.inv.dir_pages.get(value.rstrip("/") or ".")
                return (rel_url(from_out, out), None) if out else (None, None)
            symbol = None
            if ":" in value:
                value, symbol = value.rsplit(":", 1)
                symbol = symbol.rstrip("()")
            out = self.inv.file_pages.get(value)
            if out:
                if symbol:
                    syms = self.inv.symbols.get(value, {})
                    line = syms.get(symbol) or syms.get(symbol.split(".")[-1])
                    if line:
                        return rel_url(from_out, out) + f"#L{line}", None
                return rel_url(from_out, out), None
            return None, None

        if target.startswith("dir:"):
            out = self.inv.dir_pages.get(target[4:].strip("/") or ".")
            return (rel_url(from_out, out), None) if out else (None, None)

        if target.startswith("env_vars"):
            suffix = target[len("env_vars"):].lstrip(":").strip("/")
            out = self.page_out("intro/env-vars")
            if out:
                return rel_url(from_out, out) + (f"#{slugify(suffix)}" if suffix else ""), None
            return None, None

        if target in ("registry", "registry/index", "registry_index"):
            return rel_url(from_out, Path("registry/index.html")), anchor

        if target.startswith(("registry:", "registry_category:")):
            value = target.split(":", 1)[1].strip("/")
            parts = value.split(".")
            if len(parts) == 1:
                cat = self.singular(value)
                if cat in self.inv.registry_info:
                    return self.category_url(cat, from_out), anchor
            else:
                cat = self.singular(parts[0])
                var = ".".join(parts[1:])
                if cat in self.inv.registry_info and var in self.inv.registry_info[cat]["variants"]:
                    return self.variant_url(cat, var, from_out), anchor
            return None, None

        if target.startswith(("dataclass:", "configuration:", "config:")):
            resolved = self.resolve_dataclass(target.split(":", 1)[1].strip("/"))
            if resolved:
                return self.dataclass_url(resolved[0], resolved[1], from_out), anchor
            return None, None

        if target.startswith(("wizard:", "wizards:")):
            wid = target.split(":", 1)[1].strip("/")
            if wid in self.inv.wizard_by_id:
                return self.wizard_url(wid, from_out), anchor
            for group in self.inv.wizard_groups:
                if slugify(group["category"]) == slugify(wid):
                    return self.wizard_category_url(group["category"], from_out), anchor
            return None, None

        cleaned = target.strip("/")
        special = {
            "configuration/index": Path("configuration/index.html"),
            "configuration": Path("configuration/index.html"),
            "wizards/index": Path("wizards/index.html"),
            "wizards": Path("wizards/index.html"),
            "commands/cli_entry_points": Path("tools/cli-entry-points.html"),
            "cli_entry_points": Path("tools/cli-entry-points.html"),
        }.get(cleaned)
        if special:
            return rel_url(from_out, special), anchor

        direct = self.page_out(cleaned)
        if direct:
            return rel_url(from_out, direct), anchor

        by_title = self.inv.title_to_out.get(target)
        if by_title:
            return rel_url(from_out, by_title), anchor

        return None, None

    @staticmethod
    def default_label(target: str) -> str:
        for prefix in (
            "registry_category:", "registry:", "dataclass:", "configuration:",
            "config:", "page:", "tutorial:", "tutorials:", "env_vars:",
        ):
            if target.startswith(prefix):
                value = target.split(":", 1)[1].strip("/")
                return value.replace("_", " ") or target
        if target.startswith(("file://", "file:", "py_file:")):
            value = re.sub(r"^(file://|file:|py_file:)", "", target).lstrip("/")
            return Path(value.split(":", 1)[0]).name or value
        if target.startswith("dir:"):
            return target[4:].strip("/") or "."
        return target

    def link(self, target: str, text: Optional[str], from_out: Path) -> str:
        href, anchor = self.resolve_target(target, from_out)
        if href is None:
            self.inv.warnings.append(f"{from_out}: cannot resolve link target '{target}'")
            return f'<span class="broken-link" title="missing target: {esc_attr(target)}">{esc(text or target)}</span>'
        if anchor:
            href += "#" + anchor
        label = text or self.default_label(target)
        return f'<a href="{esc_attr(href)}">{label}</a>'

    def rewrite_links(self, body: str, from_out: Path) -> str:
        def replace(match: re.Match) -> str:
            target, _, text = match.group(1).partition("|")
            return self.link(target.strip(), text.strip() or None, from_out)

        parts = _FENCE_SPLIT.split(body)
        for i, part in enumerate(parts):
            if part.startswith(("```", "~~~")):
                continue
            chunks = _CODE_SPLIT.split(part)
            for j, chunk in enumerate(chunks):
                if chunk.startswith("`") and chunk.endswith("`"):
                    continue
                chunk = _WIKI_LINK.sub(replace, chunk)
                chunk = self._rewrite_markdown_links(chunk, from_out)
                chunks[j] = chunk
            parts[i] = "".join(chunks)
        return "".join(parts)

    def _rewrite_markdown_links(self, body: str, from_out: Path) -> str:
        def replace(match: re.Match) -> str:
            target, anchor = match.group(1), match.group(2) or ""
            cleaned = target[2:] if target.startswith("./") else target
            candidates = [
                cleaned,
                cleaned[3:] if cleaned.startswith("../") else cleaned,
                "about/" + Path(cleaned).name,
                Path(cleaned).name[:-3],
            ]
            if cleaned.startswith("documentation/src/"):
                candidates.insert(0, cleaned[len("documentation/src/"):])
            for candidate in candidates:
                key = candidate[:-3] if candidate.endswith(".md") else candidate
                if key in self.inv.pages:
                    return f"]({rel_url(from_out, self.inv.pages[key].out)}{anchor})"
            return match.group(0)

        return _MD_LINK.sub(replace, body)
