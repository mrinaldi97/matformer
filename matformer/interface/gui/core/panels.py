"""The panel model: which series a panel selects, how it aggregates them, and the options its editor
offers. Everything here is plain data and maths; a backend draws it. The same spec drives the Tk
canvas, a future web chart and the PNG export."""
import fnmatch
import statistics

KINDS = ("line", "scatter", "bar", "histogram", "table")
AGGS = ("mean", "min", "max", "median", "last", "std", "p10", "p90")
SPLITS = ("per run", "per metric")
XAXES = ("step", "time", "epoch")

SPEC_FIELDS = [
    {"name": "title", "label": "Title", "kind": "text", "doc": "shown above the panel"},
    {"name": "kind", "label": "Picture", "kind": "choice", "options": list(KINDS)},
    {"name": "metrics", "label": "Metric globs", "kind": "text",
     "doc": "comma separated: train/loss, eval/*, lr*"},
    {"name": "split", "label": "One line", "kind": "choice", "options": list(SPLITS)},
    {"name": "agg", "label": "Aggregate", "kind": "choice", "options": list(AGGS)},
    {"name": "xaxis", "label": "X axis", "kind": "choice", "options": list(XAXES)},
    {"name": "smooth", "label": "Smoothing (EMA)", "kind": "float", "min": 0, "max": 0.99,
     "step": 0.05},
    {"name": "bins", "label": "Bins", "kind": "int", "min": 2, "max": 500},
    {"name": "logy", "label": "Log Y", "kind": "bool"},
    {"name": "span", "label": "Width (cells)", "kind": "int", "min": 1, "max": 4},
    {"name": "color", "label": "Colour", "kind": "text", "doc": "#rrggbb, empty = cycle"},
]


def defaults():
    return {"title": "", "kind": "line", "metrics": "*", "split": "per run", "agg": "mean",
            "xaxis": "step", "smooth": 0.0, "bins": 30, "logy": False, "span": 1, "color": ""}


def matches(key, globs):
    return any(fnmatch.fnmatch(key, pattern.strip()) for pattern in (globs or "*").split(","))


def _percentile(values, q):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def aggregate(points, how):
    """One (x, y) series out of possibly many, aggregated per x: what a run-per-run line becomes
    when the metric is shared."""
    by = {}
    for x, y in points:
        by.setdefault(x, []).append(y)
    xs = sorted(by)
    take = {"mean": statistics.fmean, "min": min, "max": max, "median": statistics.median,
            "std": lambda values: statistics.pstdev(values) if len(values) > 1 else 0.0,
            "last": lambda values: values[-1], "p10": lambda values: _percentile(values, 0.10),
            "p90": lambda values: _percentile(values, 0.90)}.get(how, statistics.fmean)
    return xs, [take(by[x]) for x in xs]


class Context:
    """What a panel is allowed to ask for. Everything a panel draws comes through here, so the same
    panel code serves training metrics today and server-side analyses tomorrow."""

    def __init__(self, runs=None, series=None, keys=None, config=None, rpc=None):
        self._runs = runs or (lambda: [])
        self._series = series or (lambda run, key: ([], []))
        self._keys = keys or (lambda: [])
        self._config = config or (lambda run: {})
        self._rpc = rpc

    def runs(self):
        return list(self._runs())

    def series(self, run, key):
        return self._series(run, key)

    def keys(self):
        return list(self._keys())

    def config(self, run):
        return self._config(run) or {}

    def rpc(self, method, params=None):
        return self._rpc(method, params) if self._rpc else None


def panel_points(panel, context):
    """The (label, xs, ys, run, key) lines a panel asks its source for, split and aggregated exactly
    as the panel says."""
    wanted = [key for key in context.keys() if matches(key, panel.get("metrics", "*"))]
    lines = []
    if panel.get("split", "per run") == "per metric":
        for key in wanted:
            points = [point for run in context.runs()
                      for point in zip(*context.series(run, key))]
            if points:
                xs, ys = aggregate(points, panel.get("agg", "mean"))
                lines.append((key, xs, ys, None, key))
        return lines
    for run in context.runs():
        for key in wanted:
            xs, ys = context.series(run, key)
            if xs:
                lines.append((f"{run[:18]} · {key}" if len(wanted) > 1 else run[:22],
                              xs, ys, run, key))
    return lines


def axis_values(panel, context, xs, key):
    """The abscissa a panel plots against: steps, wall-clock seconds, or epochs of the run."""
    if panel.get("xaxis", "step") == "step" or not xs:
        return list(xs)
    if panel.get("xaxis") == "epoch":
        total = context.config(key or "").get("training/total_steps") or 0
        return [x / total if total else x for x in xs]
    return list(xs)