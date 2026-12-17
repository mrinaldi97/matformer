"""Abstract Renderer interface and reactive Var separating Layer 2 from any GUI toolkit."""


class Var:
    """A named page variable. Widgets watch it; the runtime reads it. No toolkit involved."""

    def __init__(self, value=None):
        self._value = value
        self._watchers = []

    def get(self):
        return self._value

    def set(self, value):
        self._value = value
        for watch in list(self._watchers):
            watch(value)

    def watch(self, fn):
        self._watchers.append(fn)
        return fn


class Renderer:
    # ── construction ───────────────────────────────────────────────────────────
    def create(self, node, page, parent, siblings=None):
        """Build one node (and, for containers, its children). Return the widget or None."""
        raise NotImplementedError

    def place(self, widget, node):
        """Attach a freshly built widget to its parent using the node's `pack`."""
        raise NotImplementedError

    def build(self, page, parent, nodes):
        """The one recursion: create, remember, tip, place. A backend overrides create/place."""
        from . import expr
        made = []
        for node in nodes or []:
            if not expr.test(node.get("when"), page.context()):
                continue
            widget = self.create(node, page, parent, made)
            if widget is None:
                continue
            if isinstance(node.get("tip"), str):
                self.tip(widget, node["tip"])
            if node.get("id"):
                page.refs.setdefault(node["id"], widget)
            self.place(widget, node)
            made.append(widget)
        return made

    # ── page shell ─────────────────────────────────────────────────────────────
    def make_page(self, page, parent, spec):
        """A view with `.body`, `.actions`, `.set_subtitle()` and `.set_server()`."""
        raise NotImplementedError

    def show_page(self, page):
        raise NotImplementedError

    def hide_page(self, page):
        raise NotImplementedError

    def set_page_server(self, page, name):
        raise NotImplementedError

    # ── panel docking & detachment ─────────────────────────────────────────────
    def set_panel_visible(self, page, panel_id: str, visible: bool) -> bool:
        return False

    def open_detached_panel(self, app, parent_page, spec, *, title: str, size=None,
                            mode: str = "detach", on_redock=None, on_close=None):
        return None

    def focus_detached_panel(self, handle) -> bool:
        return False

    def close_detached_panel(self, handle):
        pass

    # ── scheduling ─────────────────────────────────────────────────────────────
    def schedule(self, widget, ms, fn):
        raise NotImplementedError

    def cancel(self, widget, handle):
        raise NotImplementedError

    def alive(self, widget):
        raise NotImplementedError

    # ── widget interaction ─────────────────────────────────────────────────────
    def set_enabled(self, widget, enabled):
        raise NotImplementedError

    def set_text(self, widget, text):
        raise NotImplementedError

    def set_value(self, widget, text):
        raise NotImplementedError

    def loading(self, view, text):
        raise NotImplementedError

    def console_put(self, view, line, tag=None):
        raise NotImplementedError

    def console_set(self, view, text, tag=None):
        """Replace/incrementally update console contents without flickering when unchanged."""
        self.console_clear(view)
        if text:
            self.console_put(view, text, tag)

    def console_clear(self, view):
        raise NotImplementedError

    def console_text(self, view):
        raise NotImplementedError

    def select_row(self, view, column, value):
        raise NotImplementedError

    def select_tab(self, view, index):
        raise NotImplementedError

    # ── composed views (tables, choices, plots) ────────────────────────────────
    def set_rows(self, view, rows, empty="Nothing to show."):
        """Replace a table's rows."""
        raise NotImplementedError

    def selected_rows(self, view) -> list:
        """Return all selected row dicts of a (multi-select) table."""
        return []

    def set_options(self, view, values, auto=False):
        """Replace a choice's options; `auto` selects the first."""
        raise NotImplementedError

    def plot_bars(self, view, edges, counts, title=""):
        raise NotImplementedError

    def plot_points(self, view, points, title=""):
        raise NotImplementedError

    def plot_object(self, view, payload):
        """Render a structured Plot / Plot3D payload dict or object."""
        pass

    def plot_overlay(self, view, name, points, color="#111111", append=False):
        """Add or update named overlay markers (e.g. live black crosses) on a plot."""
        pass

    def plot_trajectory(self, view, steps):
        """Load a replayable generation trajectory onto a plot."""
        pass

    def clear_value(self, widget):
        raise NotImplementedError

    # ── dialogs, pickers, menus ────────────────────────────────────────────────
    def open_dialog(self, app, spec, ctx=None, on_done=None):
        raise NotImplementedError

    def open_wizard(self, app, wizard_id, initial=None):
        """Render a wizard: the steps and answers come from the server, the drawing is yours."""
        raise NotImplementedError

    def result_window(self, app, title, payload):
        raise NotImplementedError

    def properties_window(self, app, title, rows):
        self.result_window(app, title, rows)

    def tree_table_window(self, app, title, nodes, columns=("Key", "Value"),
                          actions=None, subtitle="", empty="(empty)"):
        self.result_window(app, title, nodes)

    def open_window(self, app, page, spec, ctx):
        raise NotImplementedError

    def confirm(self, app, message, parent):
        raise NotImplementedError

    def confirm_save(self, app, message, parent):
        """Yes/No/Cancel prompt for unsaved changes -> True (save), False (discard), None (cancel)."""
        return True if self.confirm(app, message, parent) else None

    def show_error(self, app, title, message, detail=None):
        """Show a non-blocking error dialog with optional expandable/copyable traceback detail."""
        raise NotImplementedError

    def show_warning(self, app, title, message):
        """Show a gentle warning/notice dialog."""
        self.result_window(app, title, message)

    def pick(self, app, parent, root, exts, server, title):
        raise NotImplementedError

    def ask(self, app, title, question, parent):
        raise NotImplementedError

    def menu(self, app, page, items, event, context):
        raise NotImplementedError

    def tip(self, widget, text):
        raise NotImplementedError

    def export_ask(self, title, filename, formats):
        raise NotImplementedError

    def import_ask(self, title, formats):
        return ""

    def action_dialog(self, app, title, body_text, actions=None):
        """Show a read-only summary text with a row of declarative action buttons."""
        self.result_window(app, title, body_text)

    def open_cluster_map(self, app, spec):
        """Open a generic scrollable colour-coded cluster/block map window."""
        pass

    def detach_table(self, app, title, rows, on_select=None, on_reload=None):
        self.result_window(app, title, rows)

    def detach_plot(self, app, title, plot_widget, controls=None):
        """Open a decorated floating window mirroring a live InteractivePlotCanvas."""
        pass
