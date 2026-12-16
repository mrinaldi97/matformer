"""Start a new frontend here.

Copy this class into your backend and fill the bodies. The runtime, the page specs and the data
verbs are shared; a backend only draws and reports events. `create` is the one big dispatch: the
component vocabulary below is the whole surface the TOML can name.

    from matformer.interface.gui.core.backend import Backend
    from matformer.interface.gui.tk.render import TkRenderer   # the reference implementation
"""
from .render import Renderer

# The primitives every backend must draw. `create` receives one of these in node["type"].
PRIMITIVES = (
    "box", "row", "paned", "tabs", "scrollbox", "labelframe", "separator", "spacer",
    "label", "head", "button", "menubutton", "check", "entry", "textarea", "pathentry",
    "combo", "table", "tree", "list", "console", "fields", "slider", "spin",
)

# Components a backend may provide when a page uses them. Implement the ones you need; the TOML
# only names what it uses. Each receives (app, parent, node, page) and returns one widget.
COMPOSED = (
    "file_manager", "task_stream", "section_tabs", "command_menus", "analysis",
    "miniplot", "plot", "chat_menu", "plot_grid",
)


class Backend(Renderer):
    """Fill these. `build` is already implemented in Renderer: it creates, remembers, tips and
    places each node, so a backend never repeats that bookkeeping."""

    # ── construction ───────────────────────────────────────────────────────────
    def create(self, node, page, parent, siblings=None):
        """Return the widget for `node`; containers call `page.build(widget, children)`."""
        ...

    def place(self, widget, node):
        """Attach using node["layout"]: side/stretch/grow/pad/align."""
        ...

    # ── page shell ─────────────────────────────────────────────────────────────
    def make_page(self, page, parent, spec):
        """A view with .body, .actions, .set_subtitle(), .set_server()."""
        ...

    def show_page(self, page):
        ...

    def hide_page(self, page):
        ...

    def set_page_server(self, page, name):
        ...

    # ── scheduling ─────────────────────────────────────────────────────────────
    def schedule(self, widget, ms, fn):
        """Call fn after ms; return a handle for cancel()."""
        ...

    def cancel(self, widget, handle):
        ...

    def alive(self, widget):
        """False once the page is gone or hidden: the runtime stops polling."""
        ...

    # ── widget interaction ─────────────────────────────────────────────────────
    def set_enabled(self, widget, enabled):
        ...

    def set_text(self, widget, text):
        ...

    def set_value(self, widget, text):
        ...

    def loading(self, view, text):
        """Show `text` in a table while a source is loading."""
        ...

    def console_put(self, view, line, tag=None):
        ...

    def console_set(self, view, text, tag=None):
        """Replace or incrementally update a console's text."""
        ...

    def console_clear(self, view):
        ...

    def console_text(self, view):
        ...

    def select_row(self, view, column, value):
        """Select the row whose `column` equals `value`; return True when found."""
        ...

    def select_tab(self, view, index):
        ...
        # ── composed views ─────────────────────────────────────────────────────
    def set_rows(self, view, rows, empty="Nothing to show."):
        ...

    def set_options(self, view, values, auto=False):
        ...

    def plot_bars(self, view, edges, counts, title=""):
        ...

    def plot_points(self, view, points, title=""):
        ...

    def clear_value(self, widget):
        ...

    # ── dialogs, pickers, menus ────────────────────────────────────────────────
    def open_dialog(self, app, spec, ctx=None, on_done=None):
        """A form from spec["fields"]; on accept run spec["do"] via PageHost."""
        ...

    def open_wizard(self, app, wizard_id, initial=None):
        """Render the wizard session from core/wizard.py."""
        ...

    def open_window(self, app, page, spec, ctx):
        """Build spec["view"] in a window and fetch spec["fetch"]."""
        ...

    def result_window(self, app, title, payload):
        ...

    def confirm(self, app, message, parent):
        """Ask yes/no; return the answer."""
        ...

    def show_error(self, app, title, message, detail=None):
        """Show a non-blocking error dialog with optional traceback detail."""
        ...

    def pick(self, app, parent, root, exts, server, title):
        """The one file picker; return the chosen path or None."""
        ...

    def ask(self, app, title, question, parent):
        ...

    def menu(self, app, page, items, event, context):
        """Post a context menu of the declarative items."""
        ...

    def tip(self, widget, text):
        ...

    def export_ask(self, title, filename, formats):
        """Ask for a path; return it or None."""
        ...
