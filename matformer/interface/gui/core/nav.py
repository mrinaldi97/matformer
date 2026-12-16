from pathlib import Path

from matformer.interface.server.fleet import resolve_python_path  # noqa: F401
from .page import handler

DOCS_FALLBACK_URL = "https://github.com/mrinaldi97/matformer"


def docs_target() -> str:
    repo = Path(__file__).resolve().parents[4]
    local_index = repo / "documentation" / "site" / "index.html"
    if local_index.is_file():
        return local_index.resolve().as_uri()
    return DOCS_FALLBACK_URL


def parse_path_segments(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value]
    else:
        parts = [part.strip() for part in str(value).split("/")]
    return [p for p in parts if p]


def _section_meta(sections_cfg: dict | None, key: str, title: str) -> dict:
    if not isinstance(sections_cfg, dict):
        return {}
    return sections_cfg.get(key) or sections_cfg.get(title) or {}


def build_nav_tree(page_specs: list[dict], sections_cfg: dict | None = None) -> list[dict]:
    roots: list[dict] = []
    section_index: dict[str, dict] = {}

    for spec in page_specs or ():
        segs = parse_path_segments(spec.get("group"))
        page_node = {
            "kind": "page",
            "id": spec["id"],
            "title": spec.get("title", spec["id"]),
            "description": spec.get("description", ""),
            "spec": spec,
        }
        if not segs:
            roots.append(page_node)
            continue
        parent_children = roots
        prefix: list[str] = []
        for seg in segs:
            prefix.append(seg)
            key = "/".join(prefix)
            node = section_index.get(key)
            if node is None:
                meta = _section_meta(sections_cfg, key, seg)
                node = {
                    "kind": "section",
                    "key": key,
                    "title": meta.get("title") or seg,
                    "description": meta.get("description") or "",
                    "children": [],
                }
                section_index[key] = node
                parent_children.append(node)
            parent_children = node["children"]
        parent_children.append(page_node)
    return roots


def count_section_pages(section_node: dict) -> int:
    total = 0
    for child in section_node.get("children") or ():
        if child.get("kind") == "page":
            total += 1
        elif child.get("kind") == "section":
            total += count_section_pages(child)
    return total


def section_hub_spec(section_node: dict, sections_cfg: dict | None = None) -> dict:
    title = section_node.get("title") or section_node.get("key") or "Section"
    meta = _section_meta(sections_cfg, section_node.get("key", ""), title)
    subtitle = section_node.get("description") or meta.get("description") or f"Choose a workspace in {title}."
    cards = []
    for child in section_node.get("children") or ():
        if child.get("kind") == "page":
            cards.append({
                "title": child.get("title", child.get("id", "")),
                "subtitle": child.get("description") or "",
                "action_label": "Open",
                "primary": False,
                "do": [{"nav": child["id"]}],
                "ctx": {"page_id": child["id"]},
            })
        elif child.get("kind") == "section":
            n = count_section_pages(child)
            desc = child.get("description") or f"{n} {'item' if n == 1 else 'items'}"
            cards.append({
                "title": child.get("title", child.get("key", "")),
                "subtitle": desc,
                "action_label": "Explore",
                "primary": False,
                "do": [{"handler": "open_section"}],
                "ctx": {"section": child["key"]},
            })
    n_cards = len(cards)
    return {
        "title": title,
        "subtitle": subtitle,
        "cards": cards,
        "footer": [],
        "note": f"{n_cards} {'item' if n_cards == 1 else 'items'}",
    }


def local_server_summary(page) -> str:
    n = len(getattr(page.app, "server_specs", ()) or ())
    word = "server" if n == 1 else "servers"
    return f"{n} configured {word}"


@handler("open_section")
def open_section_handler(app, page, ctx):
    key = (ctx or {}).get("section")
    if key and hasattr(app, "show_section"):
        app.show_section(key)
