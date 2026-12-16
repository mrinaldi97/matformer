import json
import math
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from matformer.interface.gui.core import page as core_page
from matformer.interface.gui.core import runs as gui_runs
from matformer.interface.gui.tk import panels as tk_panels
from matformer.interface.gui.tk import render as tk_render
from matformer.interface.commands import runs as server_runs
from matformer.logging.run_db import RunDB


def _seed_db(db_path: Path):
    with RunDB(db_path) as store:
        r1 = store.start_run({
            "project": "alpha", "name": "exp1", "version": 1,
            "host": "node1", "save_dir": str(db_path.parent), "started": "2026-01-01T10:00:00",
        })
        store.add_parameters(r1, {"training/lr": 3e-4, "training/total_steps": 1000, "model/dim": 256})
        # Deliberately unsorted steps, duplicate step 2, NaN/Inf/None values, and epoch/time columns
        store.add_metrics([
            (r1, 3, 0, "train/loss", 1.5, 103.0),
            (r1, 1, 0, "train/loss", 2.5, 101.0),
            (r1, 2, 0, "train/loss", 2.2, 102.0),
            (r1, 2, 0, "train/loss", 2.0, 102.5),  # duplicate step 2 -> should keep latest (2.0)
            (r1, 4, 1, "train/loss", float("nan"), 104.0),
            (r1, 5, 1, "train/loss", float("inf"), 105.0),
            (r1, 6, 1, "train/loss", None, 106.0),
            (r1, 7, 1, "train/loss", 1.0, 107.0),
            (r1, 1, 0, "lr", 0.0, 101.0),
            (r1, 7, 1, "lr", 3e-4, 107.0),
        ])
        t1 = store.start_task(r1, "evaluation", phase="eval", step=7, epoch=1)
        store.add_summaries([(t1, "accuracy", json.dumps(0.875), 107.5)])
        store.add_records([(t1, 0, json.dumps({"prompt": "hi", "ok": True}), 107.6)])
        store.finish_task(t1)
        store.finish_run(r1, status="finished")

        r2 = store.start_run({
            "project": "alpha", "name": "exp2", "version": 1,
            "host": "node2", "save_dir": str(db_path.parent), "started": "2026-01-02T10:00:00",
        })
        store.add_parameters(r2, {"training/lr": 1e-4, "training/total_steps": 1000, "model/dim": 512})
        # Large series with spike and trough for downsampling test
        big_rows = []
        for step in range(2000):
            val = 2.0 - 0.0005 * step
            if step == 777:
                val = 99.5
            elif step == 1234:
                val = -42.0
            big_rows.append((r2, step, step // 500, "train/loss", val, 200.0 + step * 0.5))
        store.add_metrics(big_rows)

        r3 = store.start_run({
            "project": "beta", "name": "other", "version": 1,
            "host": "node1", "save_dir": str(db_path.parent), "started": "2026-01-03T10:00:00",
        })
        store.add_metrics([(r3, 0, 0, "train/loss", 5.0, 300.0)])
        store.finish_run(r3, status="failed")


@pytest.fixture
def runs_cmd(tmp_path, monkeypatch):
    db_path = tmp_path / "test_runs.db"
    _seed_db(db_path)
    monkeypatch.setattr(server_runs, "config", lambda: {"run_roots": [str(tmp_path)], "roots": [str(tmp_path)]})
    monkeypatch.setattr(server_runs.matformer_assets, "assets_root", lambda create=False: None)
    events = []
    ctx = SimpleNamespace(emit=lambda name, data: events.append((name, data)), extra={})
    cmd = server_runs.RunsCommands()
    cmd.ctx = ctx
    return cmd, db_path, tmp_path, events


# ── Server RPC: runs.series ──────────────────────────────────────────────────────────────────
def test_runs_series_sorts_dedups_drops_nonfinite_and_computes_summary(runs_cmd):
    cmd, _db, _tmp, _ev = runs_cmd
    res = cmd.series(runs=["alpha/exp1"], max_points=400, smooth=0.0, x_axis="step")
    pts = res["series"]["alpha/exp1"]["train/loss"]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert xs == [1.0, 2.0, 3.0, 7.0]
    assert ys == [2.5, 2.0, 1.5, 1.0]
    stats = res["summary"]["alpha/exp1"]["train/loss"]
    assert stats["last"] == pytest.approx(1.0)
    assert stats["min"] == pytest.approx(1.0)
    assert stats["max"] == pytest.approx(2.5)
    assert stats["mean"] == pytest.approx(1.75)
    assert stats["count"] == 4
    assert stats["last_step"] == pytest.approx(7.0)
    assert res["keys"] == ["lr", "train/loss"]


def test_runs_series_ema_and_downsampling_preserves_spikes_and_endpoints(runs_cmd):
    cmd, _db, _tmp, _ev = runs_cmd
    res = cmd.series(runs=["alpha/exp2"], keys=["train/*"], max_points=120, smooth=0.0)
    pts = res["series"]["alpha/exp2"]["train/loss"]
    assert len(pts) <= 120
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert xs == sorted(xs)
    assert xs[0] == 0.0 and xs[-1] == 1999.0
    assert max(ys) == pytest.approx(99.5)
    assert min(ys) == pytest.approx(-42.0)
    # Summary comes from FULL un-downsampled clean data
    stats = res["summary"]["alpha/exp2"]["train/loss"]
    assert stats["count"] == 2000
    assert stats["max"] == pytest.approx(99.5)
    assert stats["min"] == pytest.approx(-42.0)

    # EMA smoothing damps the spike while summary stays raw
    smoothed = cmd.series(runs=["alpha/exp2"], keys=["train/loss"], max_points=200, smooth=0.8)
    s_ys = [p[1] for p in smoothed["series"]["alpha/exp2"]["train/loss"]]
    assert max(s_ys) < 30.0
    assert smoothed["summary"]["alpha/exp2"]["train/loss"]["max"] == pytest.approx(99.5)


def test_runs_series_x_axis_and_validation(runs_cmd):
    cmd, _db, _tmp, _ev = runs_cmd
    res_time = cmd.series(runs=["alpha/exp1"], keys=["train/loss"], x_axis="time")
    t_xs = [p[0] for p in res_time["series"]["alpha/exp1"]["train/loss"]]
    assert t_xs[0] == pytest.approx(0.0)
    assert t_xs[-1] == pytest.approx(6.0)

    with pytest.raises(ValueError):
        cmd.series(runs=["alpha/exp1"], x_axis="bogus")
    with pytest.raises(ValueError):
        cmd.series(runs=["alpha/exp1"], smooth=1.5)


# ── Server RPC: runs.export_jsonl ────────────────────────────────────────────────────────────
def test_runs_export_jsonl_chunks_and_file_with_progress(runs_cmd):
    cmd, _db, tmp_path, events = runs_cmd
    res = cmd.export_jsonl(project="alpha", include_records=True)
    assert res["runs"] == 2
    assert res["lines"] > 0
    assert res["chunks"]
    text = "".join(res["chunks"])
    objs = [json.loads(line) for line in text.splitlines() if line.strip()]
    types = {obj["type"] for obj in objs}
    assert {"run", "metric", "task", "record"} <= types
    phases = [ev[1]["phase"] for ev in events if ev[0] == "export_progress"]
    assert phases[0] == "starting"
    assert phases[-1] == "done"

    out_file = tmp_path / "export" / "exp1.jsonl"
    res_file = cmd.export_jsonl(run="alpha/exp1", path=str(out_file))
    assert Path(res_file["path"]).exists()
    file_objs = [json.loads(line) for line in out_file.read_text("utf-8").splitlines() if line.strip()]
    assert any(o["type"] == "run" and o["parameters"]["model/dim"] == 256 for o in file_objs)
    assert any(o["type"] == "task" and o["task"]["summary"]["accuracy"] == 0.875 for o in file_objs)

    with pytest.raises(ValueError):
        cmd.export_jsonl(project="nonexistent_project")


# ── Plot canvas pure math helpers ────────────────────────────────────────────────────────────
def test_tk_panels_clean_xy_clip_and_downsample():
    xs = [3, 1, 2, 2, 4, 5, 6]
    ys = [1.0, 3.0, 2.5, 2.0, float("nan"), -1.0, 0.0]
    cx, cy = tk_panels._clean_xy(xs, ys, logy=False)
    assert cx == [1.0, 2.0, 3.0, 5.0, 6.0]
    assert cy == [3.0, 2.0, 1.0, -1.0, 0.0]

    lx, ly = tk_panels._clean_xy(xs, ys, logy=True)
    assert lx == [1.0, 2.0, 3.0]
    assert ly == [3.0, 2.0, 1.0]

    # Zoom clipping interpolates boundary points cleanly
    clip_x, clip_y = tk_panels._clip_x([0.0, 10.0, 20.0], [0.0, 10.0, 0.0], 5.0, 15.0)
    assert clip_x == [5.0, 10.0, 15.0]
    assert clip_y == [pytest.approx(5.0), pytest.approx(10.0), pytest.approx(5.0)]

    # Single-point and constant series survive cleaning & downsampling
    sx, sy = tk_panels._clean_xy([42], [7.0])
    assert sx == [42.0] and sy == [7.0]
    dx, dy = tk_panels._downsample(list(range(1000)), [3.14] * 1000, max_pts=50)
    assert len(dx) <= 50 and dx == sorted(dx) and all(v == pytest.approx(3.14) for v in dy)


# ── GUI core filtering, metrics comparison, config diff, KPI, debounced fetch ────────────────
def test_gui_core_filtering_and_comparisons():
    runs = [
        {"id": "alpha/exp1", "run": "exp1", "project": "alpha", "status": "finished", "host": "h1"},
        {"id": "alpha/exp2", "run": "exp2", "project": "alpha", "status": "running", "host": "h2"},
        {"id": "beta/other", "run": "other", "project": "beta", "status": "failed", "host": "h1"},
    ]
    assert [r["id"] for r in gui_runs.filter_runs(runs, project="alpha")] == ["alpha/exp1", "alpha/exp2"]
    assert [r["id"] for r in gui_runs.filter_runs(runs, status="running")] == ["alpha/exp2"]
    assert [r["id"] for r in gui_runs.filter_runs(runs, query="OTHER")] == ["beta/other"]
    assert len(gui_runs.filter_runs(runs, project="all projects", status="all")) == 3

    summary = {
        "alpha/exp1": {"train/loss": {"last": 1.0, "min": 0.9, "max": 2.5, "mean": 1.5, "count": 10, "last_step": 100}},
        "alpha/exp2": {"train/loss": {"last": 0.7, "min": 0.7, "max": 2.0, "mean": 1.2, "count": 10, "last_step": 100}},
    }
    rows = gui_runs.metrics_comparison_rows(["alpha/exp1", "alpha/exp2"], summary=summary, baseline="alpha/exp1")
    assert len(rows) == 2
    assert rows[1]["delta"] == pytest.approx(-0.3)

    diff = gui_runs.config_diff_rows(
        "alpha/exp1", {"lr": 3e-4, "dim": 256, "seed": 42},
        "alpha/exp2", {"lr": 1e-4, "dim": 256, "dropout": 0.1},
    )
    # Changed keys sorted first
    assert diff[0]["changed"] == "≠"
    assert diff[1]["changed"] == "≠"
    assert diff[-1]["field"] == "dim" and diff[-1]["changed"] == ""
    only = gui_runs.config_diff_rows("a", {"x": 1, "y": 2}, "b", {"x": 1, "y": 3}, only_diff=True)
    assert [r["field"] for r in only] == ["y"]

    kpi = gui_runs.format_kpi_strip(
        {"status": "running", "steps": 500, "total_steps": 1000, "elapsed": 125},
        {"train/loss": {"last": 0.85, "min": 0.80}, "lr": {"last": 3e-4}},
    )
    assert "running" in kpi and "500/1000" in kpi and "2m 05s" in kpi and "0.85" in kpi


def test_runs_loaded_uses_batched_series_never_watch():
    calls = []
    scheduled = []

    class DummyRenderer:
        def schedule(self, _view, ms, fn):
            scheduled.append((ms, fn))
            return len(scheduled)

        def cancel(self, _view, _handle):
            pass

    class DummyServer:
        up = True

        def call(self, method, params=None, cb=None):
            calls.append((method, params))
            if method == "runs.series" and cb:
                cb({"series": {"p/r1": {"train/loss": [[1, 2.0], [2, 1.5]]}},
                    "summary": {"p/r1": {"train/loss": {"last": 1.5, "min": 1.5, "max": 2.0, "mean": 1.75, "count": 2, "last_step": 2}}},
                    "keys": ["train/loss"], "smooth": 0.0, "x_axis": "step"})

    app = SimpleNamespace(server=DummyServer(), toast=lambda *a, **k: None)
    page = SimpleNamespace(
        page_id="runs", data={}, getters={}, vars={}, refs={}, view=object(),
        renderer=DummyRenderer(),
        spec={"source": {"runrows": {}, "projects": {}, "statuses": {}, "metrics": {},
                         "metrics_table": {}, "panelrows": {}, "wide": {}, "marks": {}}},
        fetch=lambda _names: None, paint=lambda *_a: None,
    )
    gui_runs.runs_loaded(app, page, {"result": [{"id": "p/r1", "run": "r1", "project": "p", "status": "finished"}]})
    # Execute scheduled debounced callback
    assert scheduled
    scheduled[-1][1]()
    methods = [m for m, _p in calls]
    assert "runs.series" in methods
    assert "runs.watch" not in methods
    assert ("p/r1", "train/loss") in page.data["series"]
    assert page.data["panels"]


# ── Deep structural validation of runs.toml and run_detail.toml ──────────────────────────────
@pytest.mark.parametrize("filename", ["runs.toml", "run_detail.toml"])
def test_toml_specs_deep_consistency(filename):
    path = Path("matformer/interface/gui/toml/pages") / filename
    spec = tomllib.loads(path.read_text("utf-8"))
    sources = set(spec.get("source", {}))
    ids = set()

    def collect_ids(node):
        if isinstance(node, dict):
            if node.get("id"):
                ids.add(node["id"])
            for v in node.values():
                collect_ids(v)
        elif isinstance(node, list):
            for item in node:
                collect_ids(item)

    collect_ids(spec.get("view", []))
    collect_ids(spec.get("page", {}).get("actions", []))

    for sname, sdef in spec.get("source", {}).items():
        if "local" in sdef:
            assert sdef["local"] in core_page.LOCALS, f"{filename}: unknown local {sdef['local']}"
        if sdef.get("on_answer") and isinstance(sdef["on_answer"], str):
            assert sdef["on_answer"] in core_page.HANDLERS, f"{filename}: unknown handler {sdef['on_answer']}"

    def verify(node):
        if isinstance(node, dict):
            kind = node.get("type")
            if kind:
                assert kind in tk_render.BUILDERS, f"{filename}: unknown widget {kind}"
            for key in ("source", "values_source"):
                if node.get(key):
                    assert node[key] in sources, f"{filename}: unknown {key} '{node[key]}'"
            if node.get("filter_on"):
                targets = node["filter_on"] if isinstance(node["filter_on"], list) else [node["filter_on"]]
                for t in targets:
                    assert t in ids, f"{filename}: filter_on target '{t}' is not a widget id"
            if node.get("from_table"):
                assert node["from_table"] in ids, f"{filename}: from_table '{node['from_table']}' not in ids"
            if node.get("handler"):
                assert node["handler"] in core_page.HANDLERS, f"{filename}: unknown handler '{node['handler']}'"
            for v in node.values():
                verify(v)
        elif isinstance(node, list):
            for item in node:
                verify(item)

    verify(spec.get("view", []))
    verify(spec.get("page", {}).get("actions", []))
    verify(spec.get("on", {}))
