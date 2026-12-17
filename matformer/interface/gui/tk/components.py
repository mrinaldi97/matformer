"""Component registry mapping declarative TOML `type` names to Tk Layer-3 widgets."""
from __future__ import annotations

from matformer.interface.gui.tk.analysis_view import DataAnalysisView, build_slider_list
from matformer.interface.gui.tk.explorer import Explorer
from matformer.interface.gui.tk.panel_host import LiveFormPanel, TabbedPanelHost, build_dynamic_menu
from matformer.interface.gui.tk.rich_stream import RichStreamView
from matformer.interface.gui.tk.workbook import build_schema_workbook

COMPONENTS: dict = {}


def component(name: str):
    def register(fn):
        COMPONENTS[name] = fn
        return fn
    return register


@component("file_manager")
def file_manager(app, parent, node, page):
    return Explorer(app, parent, root=node.get("root", ""), exts=tuple(node.get("exts") or ()),
                    server=None, win=node.get("win", True), page=page,
                    on_double=node.get("on_double"), menu=node.get("menu"),
                    blank_menu=node.get("blank_menu"))


@component("task_stream")
def task_stream(app, parent, node, page):
    return RichStreamView(app, parent, node, page)


@component("live_form")
def live_form(app, parent, node, page):
    return LiveFormPanel(app, parent, node, page)


@component("panel_slot")
def panel_slot(app, parent, node, page):
    return TabbedPanelHost(app, parent, node, page)


@component("dynamic_menu")
def dynamic_menu(app, parent, node, page):
    return build_dynamic_menu(app, parent, node, page)


@component("interactive_plot")
def interactive_plot(app, parent, node, page):
    from matformer.interface.gui.tk.scatter_viz import InteractivePlotCanvas

    def _run(key, extra):
        steps = node.get(key)
        if steps:
            page.run(steps, extra)

    ctx_menu_items = node.get("menu")

    def _post_plot_menu(event, hit, selected_ids):
        if ctx_menu_items:
            page.renderer.menu(app, page, ctx_menu_items, event,
                               {"point": hit or {}, "selected_ids": list(selected_ids or ())})
        elif node.get("on_context_menu"):
            _run("on_context_menu", {"event": event, "point": hit, "selected_ids": selected_ids})

    plot = InteractivePlotCanvas(
        app,
        parent,
        height=int(node.get("height", 340)),
        on_point_click=(lambda pt: _run("on_point_click", {"point": pt})) if node.get("on_point_click") else None,
        on_coord_click=(lambda coords: _run("on_coord_click", {"coords": coords})) if node.get("on_coord_click") else None,
        on_region_select=(lambda pts, bounds, centroid: _run(
            "on_region_select", {"points": pts, "bounds": bounds, "centroid": centroid}
        )) if node.get("on_region_select") else None,
        on_export_gif=(lambda: _run("on_export_gif", {})) if node.get("on_export_gif") else None,
        on_detach=(lambda: _run("on_detach", {})) if node.get("on_detach") else None,
        on_context_menu=_post_plot_menu if (ctx_menu_items or node.get("on_context_menu")) else None,
    )
    page.refs[node.get("id") or "plot"] = plot
    return plot


@component("section_tabs")
def section_tabs(app, parent, node, page):
    return build_schema_workbook(app, parent, node, page)


@component("slider_list")
def slider_list(app, parent, node, page):
    return build_slider_list(app, parent, node, page)


@component("analysis")
def analysis(app, parent, node, page):
    view = DataAnalysisView(app, parent)
    view.page = page
    view.node = node
    if node.get("source"):
        view.dsl_source = node["source"]
        page.refs[node.get("id") or "analysis"] = view
        page.analysis_views = getattr(page, "analysis_views", [])
        page.analysis_views.append(node.get("id") or "analysis")
    return view
