"""Unit tests for gui3 GUI core fixes (strictly Tk-free, CPU-only)."""
from __future__ import annotations

from types import SimpleNamespace

from matformer.interface.gui.core import expr, page as pagemod, store as storemod, wizard as wizmod
from matformer.utils.presentations.viz_objects import Plot, Plot3D, Graph


class _FakeRenderer:
    def __init__(self):
        self.rows = {}
        self.options = {}
        self.values = {}
        self.plots = {}
        self.overlays = {}
        self.trajectories = {}
        self.windows = []
        self.wizards = []

    def build(self, page, parent, nodes):
        return []

    def make_page(self, page, parent, spec):
        return SimpleNamespace(body=None, actions=None, set_subtitle=lambda t: None, set_server=lambda n: None)

    def set_rows(self, view, rows, empty=""):
        self.rows[view] = list(rows)

    def set_options(self, view, values, auto=False):
        self.options[view] = list(values)

    def set_value(self, view, text):
        self.values[view] = text

    def plot_object(self, view, payload):
        self.plots[view] = payload

    def plot_overlay(self, view, name, points, color="#111111", append=False):
        self.overlays[(view, name)] = (points, color)

    def plot_trajectory(self, view, steps):
        self.trajectories[view] = steps

    def result_window(self, app, title, payload):
        self.windows.append((title, payload))

    def open_wizard(self, app, wizard_id, initial=None):
        self.wizards.append((wizard_id, initial))

    def set_text(self, view, text):
        pass


class _FakeServer:
    def __init__(self, responses=None, up=True):
        self.name = "local"
        self.up = up
        self.calls = []
        self.responses = dict(responses or {})

    def call(self, method, params=None, cb=None):
        self.calls.append((method, params))
        if cb and method in self.responses:
            val = self.responses[method]
            cb(val(params) if callable(val) else val)


def _fake_app(responses=None, model_loaded=False):
    srv = _FakeServer(responses=responses)
    toasts = []
    shown_runs = []
    selected_pages = []
    app = SimpleNamespace(
        server=srv,
        servers={"local": srv},
        server_name="local",
        server_of=lambda n=None: srv,
        _model_loaded=model_loaded,
        renderer=_FakeRenderer(),
        pages={},
        _detached_windows=[],
        toast=lambda m, error=False: toasts.append((m, error)),
        log=lambda *a: None,
        begin_request=lambda *a: None,
        end_request=lambda *a, **kw: None,
        record_error=lambda *a: None,
        show_run=lambda rid: shown_runs.append(rid),
        select_page=lambda pid: selected_pages.append(pid),
        status=lambda m: None,
        _toasts=toasts,
        _shown_runs=shown_runs,
        _selected_pages=selected_pages,
    )
    return app


def test_explicit_fetch_runs_after_sources_for_mdat_pagination():
    """Regression test for gui3:23: explicit fetch(['docs']) must NOT be skipped when after='datasets'."""
    app = _fake_app({"mdat.call": {"__table__": True, "columns": ["key"], "rows": [{"key": 25}]}})
    spec = {
        "page": {"id": "mdat", "title": "Data & MDAT", "via": "mdat.call"},
        "source": {
            "datasets": {"cmd": "ls_datasets"},
            "docs": {"cmd": "peek", "after": "datasets", "args": {"dataset": "{dataset}", "offset": "{offset|0}"}},
        },
        "view": [],
        "on": {},
    }
    pg = pagemod.DeclarativePage(app, app.renderer, None, spec)
    pg.data["dataset"] = "wiki"
    pg.data["offset"] = 25

    # Bulk fetch(None) skips `after` until datasets answers
    app.server.calls.clear()
    pg.fetch(None)
    assert [c[1]["cmd"] for c in app.server.calls] == ["ls_datasets", "peek"]

    # Explicit fetch(["docs"]) MUST fire peek directly!
    app.server.calls.clear()
    pg.data["offset"] = 50
    pg.fetch(["docs"])
    assert len(app.server.calls) == 1
    assert app.server.calls[0][1]["cmd"] == "peek"
    assert app.server.calls[0][1]["args"]["offset"] == 50


def test_when_model_and_quiet_no_model_loaded():
    """Regression test for gui3:41-47: no RPC spam or error toasts when no model is loaded."""
    app = _fake_app({"plugin.sockets": ("error", "RuntimeError: No model loaded: use task.load first.")}, model_loaded=False)
    spec = {
        "page": {"id": "internals", "title": "Model Inspector"},
        "source": {
            "sockets": {"rpc": "plugin.sockets", "when_model": True},
            "unprotected": {"rpc": "plugin.sockets"},
        },
        "view": [],
        "on": {},
    }
    pg = pagemod.DeclarativePage(app, app.renderer, None, spec)
    pg.fetch(["sockets"])
    assert app.server.calls == []
    assert app._toasts == []

    # Even if an RPC replies "No model loaded", got() clears quietly without error toast
    pg.fetch(["unprotected"])
    assert pg.data["unprotected"] == []
    assert app._toasts == []


def test_open_job_target_routes_by_kind():
    """Regression test for gui3:12: non-training jobs do not open Runs & Plots."""
    app = _fake_app({"jobs.get": {"id": "j2", "kind": "collect", "status": "done"}})
    pg = SimpleNamespace(row={})

    pagemod.open_job_target(app, pg, {"row": {"id": "j1", "kind": "train"}})
    assert app._shown_runs == ["j1"]

    pagemod.open_job_target(app, pg, {"row": {"id": "j2", "kind": "collect"}})
    assert app._shown_runs == ["j1"]  # unchanged!
    assert any("j2" in title for title, _ in app.renderer.windows)


def test_wizard_required_when_and_empty_id_guard():
    """Regression tests for gui3:7 and gui3:10."""
    step = {
        "fields": [
            {"name": "data_kind", "label": "Data kind"},
            {"name": "data.mdat_strategy", "label": "MDAT strategy",
             "when": {"field": "data_kind", "is": "mdat"},
             "required_when": {"field": "data_kind", "is": "mdat"}},
        ]
    }
    assert wizmod.missing(step, {"data_kind": "lazy"}) == []
    assert wizmod.missing(step, {"data_kind": "mdat"}) == ["MDAT strategy"]
    assert wizmod.missing(step, {"data_kind": "mdat", "data.mdat_strategy": "s1"}) == []

    # Empty/unresolved wizard id (e.g. clicking category header) must be a no-op
    app = _fake_app()
    pg = SimpleNamespace(app=app, renderer=app.renderer)
    pagemod._a_wizard(pg, {"wizard": "{row.id}"}, {"row": {}})
    assert app.renderer.wizards == []


def test_store_state_no_auto_summary_and_unified_reduce():
    """Regression tests for gui3:14, 16, 19 and live visualizer notifications."""
    plot_payload = Plot(kind="scatter", title="PCA").asdict()
    app = _fake_app({
        "store.reduce": {
            "reduction_id": "red-1",
            "plot": plot_payload,
            "metadata_columns": ["label", "lemma"],
            "shown_points": 5,
            "total_points": 5,
        },
        "store.project_live": {
            "points": [{"x": 0.1, "y": 0.2, "text": "hello", "id": "live:0"}]
        },
    })
    pg = SimpleNamespace(
        page_id="activations",
        app=app,
        renderer=app.renderer,
        data={},
        refs={"stores_table": "T", "address": "A", "scatter_plot": "P", "viz_color_by": "C"},
        getters={
            "store_filename": lambda: "/tmp/a.lmdb",
            "store_backend": lambda: "lmdb",
            "store_databank": lambda: "acts",
            "address": lambda: "layer.0.layer_output",
            "viz_method": lambda: "pca",
            "viz_dims": lambda: "2D",
            "viz_live": lambda: True,
        },
        fetch=lambda names=None: None,
        set_subtitle=lambda s: None,
        run_action=lambda name: (_ for _ in ()).throw(AssertionError(f"must not auto-run {name}")),
    )
    app.pages["activations"] = pg
    app.current = "activations"

    # store_state must NOT auto-run summary
    storemod.store_state(app, pg, {
        "result": {"stores": [{"store": "s0", "path": "/tmp/a.lmdb", "databank": "acts",
                               "databanks": ["acts", "vecs"], "addresses": ["layer.10", "layer.2"]}]}
    })
    assert app.renderer.options["A"] == ["layer.2", "layer.10"]

    # store_reduce renders Plot and sets reduction_id + metadata columns
    storemod.store_reduce(app, pg, {})
    assert pg.data["reduction_id"] == "red-1"
    assert app.renderer.plots["P"]["__plot__"] is True
    assert "lemma" in app.renderer.options["C"]

    # notify_live_visualizers pushes live black cross onto frozen space
    storemod.notify_live_visualizers(app, text="hello")
    assert ("P", "live") in app.renderer.overlays
    assert app.renderer.overlays[("P", "live")][1] == "#111111"


def test_viz_objects_roundtrip():
    p3 = Plot3D(title="3D PCA", x_label="PC1", y_label="PC2", z_label="PC3")
    p3.add_series("cat", [1.0, 2.0], [3.0, 4.0], z=[5.0, 6.0], ids=[0, 1], labels=["cat", "cat"])
    raw = p3.asdict()
    assert Plot3D.is_payload(raw)
    restored = Plot.from_dict(raw)
    assert isinstance(restored, Plot3D)
    assert restored.series[0].z == [5.0, 6.0]
    assert "PC3" in restored.z_label
    assert "z" in restored.to_csv().splitlines()[0]

    g = Graph(title="Transformer")
    g.add_node("embed", "Embed")
    g.add_node("l0", "Block 0")
    g.add_edge("embed", "l0", "stream")
    assert '"embed" -> "l0"' in g.to_dot()
