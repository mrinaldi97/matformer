"""Unit tests for Layer-2 declarative PanelManager & hierarchical View menu."""
from __future__ import annotations

from types import SimpleNamespace

from matformer.interface.gui.core import spec as specmod
from matformer.interface.gui.core.panel_manager import PanelManager, build_detached_spec


class _FakeHandle:
    def __init__(self, title, on_close):
        self.title = title
        self._on_close = on_close
        self.alive = True
        self.focused = 0
        self.page = SimpleNamespace(page_id=f"detached:{title}")

    def close(self):
        if self.alive:
            self.alive = False
            if self._on_close:
                cb, self._on_close = self._on_close, None
                cb()


class _FakeRenderer:
    def __init__(self):
        self.visibility: dict[tuple[str, str], bool] = {}
        self.opened: list[_FakeHandle] = []

    def set_panel_visible(self, page, panel_id: str, visible: bool) -> bool:
        self.visibility[(page.page_id, panel_id)] = visible
        return True

    def open_detached_panel(self, app, parent_page, spec, *, title: str, size=None,
                            mode: str = "detach", on_redock=None, on_close=None):
        h = _FakeHandle(title, on_close)
        h.mode = mode
        h.spec = spec
        self.opened.append(h)
        return h

    def focus_detached_panel(self, handle) -> bool:
        if handle and handle.alive:
            handle.focused += 1
            return True
        return False

    def close_detached_panel(self, handle):
        if handle:
            handle.close()


def _make_real_manager():
    cfg = specmod.app_cfg()
    page_specs = list(cfg["pages"])
    # Include two task pages just like the live shell does
    page_specs.extend([
        {"id": "task:generation", "group": "Tasks", "title": "Generation", "kind": "task", "task_type": "generation"},
        {"id": "task:masking", "group": "Tasks", "title": "Masking", "kind": "task", "task_type": "masking"},
    ])
    renderer = _FakeRenderer()
    pages = {}
    actions_run = []
    for nav in page_specs:
        raw = specmod.spec_for(nav["id"]) or specmod.spec_for(nav["kind"])
        declared = specmod.with_nav(raw, nav)
        pages[nav["id"]] = SimpleNamespace(
            page_id=nav["id"],
            spec=declared,
            data={},
            paint=lambda _n=None: None,
            run=lambda steps, ctx, pid=nav["id"]: actions_run.append((pid, steps, ctx)),
        )
    app = SimpleNamespace(pages=pages, renderer=renderer, server_name="gramsci")
    pm = PanelManager(app)
    pm.discover(page_specs, pages, cfg.get("sections"))
    return pm, app, renderer, actions_run


def test_discover_finds_declarative_panels_and_action_views():
    pm, _app, _renderer, _actions = _make_real_manager()

    # Model Inspector exposes Whole Model Cluster Map action-view + 3 detachable tabs
    internals_titles = [d.title for d in pm.detachable_for_page("internals")]
    assert "Whole Model Cluster Map" in internals_titles
    assert "Weights & Freeze" in internals_titles
    assert "Sockets & Plugins" in internals_titles
    assert "Plugin Panels" in internals_titles

    # Activations has closable sidebar + detachable graphic tabs
    assert any(d.title == "Stores & Summary" and d.closable for d in pm.panels_for_page("activations"))
    act_det = [d.title for d in pm.detachable_for_page("activations")]
    for expected in ("Scatter", "Dist", "Sequences", "Clusters", "Live", "Top Act."):
        assert expected in act_det

    # Task pages have closable/detachable inspector + Transcript/Table/Analysis/Prompts
    gen_panels = {d.title: d for d in pm.panels_for_page("task:generation")}
    assert gen_panels["Task Inspector"].closable and gen_panels["Task Inspector"].detachable
    assert gen_panels["Transcript"].detachable
    assert gen_panels["Analysis"].closable and gen_panels["Analysis"].detachable


def test_view_menu_is_compact_and_strictly_hierarchical():
    pm, _app, _renderer, _actions = _make_real_manager()

    menu = pm.build_view_menu_spec(
        "task:generation",
        sidebar_open=True,
        model_bar_open=True,
        dock_open=False,
    )
    # Top-level menu must stay compact (never a flat screen-filling list of all panels!)
    non_sep = [m for m in menu if m["kind"] != "sep"]
    assert len(non_sep) <= 16

    # No Detached Windows submenu when nothing is detached
    assert not any("Detached Windows" in m.get("label", "") for m in menu)

    # Open Panel in Window is a strict 2-level hierarchy: Section -> Page -> Panel
    cross = next(m for m in menu if m.get("label") == "Open Panel in Window")
    assert cross["kind"] == "cascade"
    sec_map = {s["label"]: s for s in cross["items"]}
    assert "Interpretability" in sec_map
    assert "Measure" in sec_map
    assert "Tasks" in sec_map

    # Current page (Generation) is excluded from Open Panel in Window (it's in Detach panel!)
    task_pages = {p["label"]: p for p in sec_map["Tasks"]["items"]}
    assert "Generation" not in task_pages
    assert "Masking" in task_pages

    # Can reach Whole Model Cluster Map and Weights & Freeze directly from Generation page
    interp_pages = {p["label"]: p for p in sec_map["Interpretability"]["items"]}
    mi_panels = [p["label"] for p in interp_pages["Model Inspector"]["items"]]
    assert "Whole Model Cluster Map" in mi_panels
    assert "Weights & Freeze" in mi_panels


def test_panel_visibility_detach_redock_and_action_view():
    pm, _app, renderer, actions_run = _make_real_manager()

    # 1. Close & restore a closable panel
    assert pm.toggle_visible("activations", "stores_summary") is True
    assert pm.get("activations", "stores_summary").visible is False
    assert renderer.visibility[("activations", "stores_summary")] is False
    assert pm.has_modified_layout("activations") is True

    # Reset restores visibility
    pm.reset_page_layout("activations")
    assert pm.get("activations", "stores_summary").visible is True
    assert renderer.visibility[("activations", "stores_summary")] is True
    assert pm.has_modified_layout("activations") is False

    # 2. Detach panel from current page hides docked slot, adds Detached Windows menu
    h = pm.open_detached("internals", "weights_freeze", hide_docked=True)
    assert h is not None
    assert pm.get("internals", "weights_freeze").detached is True
    assert renderer.visibility[("internals", "weights_freeze")] is False
    assert len(pm.detached_pages()) == 1

    # Opening again focuses existing window instead of spawning duplicate
    h2 = pm.open_detached("internals", "weights_freeze", hide_docked=True)
    assert h2 is h
    assert h.focused == 1

    menu = pm.build_view_menu_spec("task:generation", sidebar_open=True, model_bar_open=True, dock_open=False)
    assert any(m.get("label") == "Detached Windows (1)" for m in menu)

    # Re-dock restores docked slot & clears Detached Windows menu
    pm.redock("internals", "weights_freeze")
    assert pm.get("internals", "weights_freeze").detached is False
    assert renderer.visibility[("internals", "weights_freeze")] is True
    assert pm.detached_list() == []

    # 3. Action-view (Whole Model Cluster Map) executes its declarative steps against internals page
    pm.open_detached("internals", "cluster_map", hide_docked=False)
    assert len(actions_run) == 1
    assert actions_run[0][0] == "internals"
    assert actions_run[0][1] == [{"handler": "whole_model_cluster_map"}]


def test_build_detached_spec_strips_container_attrs_and_collects_sources():
    pm, app, _renderer, _actions = _make_real_manager()
    desc = pm.get("internals", "weights_freeze")
    dspec = build_detached_spec(app.pages["internals"].spec, desc)
    node = dspec["view"][0]
    assert "tab" not in node
    assert "closable" not in node
    assert "detachable" not in node
    assert dspec["page"]["embedded"] is True
    assert "params" in dspec["page"]["on_open"]
    assert "event" in dspec["on"]
    assert "open" not in dspec["on"]


def test_duplicate_panel_and_detach_controls_and_data_section():
    pm, app, _renderer, _actions = _make_real_manager()

    # Scatter declares detach_controls = ["act_controls"], so detached/duplicated specs include it!
    desc = pm.get("activations", "scatter")
    dspec = build_detached_spec(app.pages["activations"].spec, desc, mode="duplicate")
    assert len(dspec["view"]) == 2
    assert dspec["view"][0]["id"] == "act_controls"

    # Can open two independent duplicate windows without hiding the original docked panel
    h1 = pm.duplicate_panel("activations", "scatter")
    h2 = pm.duplicate_panel("activations", "scatter")
    assert h1 is not None and h2 is not None and h1 is not h2
    assert "#2" in h1.title and "#3" in h2.title
    assert pm.get("activations", "scatter").detached is False
    assert len(pm.detached_pages()) == 2

    # View menu lists both duplicates under Detached Windows (2) and includes Data section panels
    menu = pm.build_view_menu_spec("task:generation", sidebar_open=True, model_bar_open=True, dock_open=False)
    assert any(m.get("label") == "Detached Windows (2)" for m in menu)
    cross = next(m for m in menu if m.get("label") == "Open Panel in Window")
    sec_map = {s["label"]: s for s in cross["items"]}
    assert "Data" in sec_map
    data_pages = {p["label"]: p for p in sec_map["Data"]["items"]}
    assert "Data & MDAT" in data_pages
    assert "Generative Dataset" in data_pages
    assert "Activation Store" in data_pages
    assert "Favourites" in data_pages

    pm.redock_all()
    assert pm.detached_pages() == []
