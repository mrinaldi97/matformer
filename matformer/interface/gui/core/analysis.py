"""Analysis maths: flatten a summary, group metrics, build a histogram, rank outliers. This is the
data behind the analysis view; a table, a plot and a TUI all consume these rows unchanged."""
import math
import re

_LAYER = re.compile(r"(?:layers?|blocks?|layer)[._/](\d+)", re.IGNORECASE)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return None
        return None
    return float(value) if math.isfinite(float(value)) else None


def parse_flat(summary, kind_prefix="summary"):
    rows = []
    for key, value in (summary or {}).items():
        numeric = number(value)
        if numeric is None:
            continue
        parts = str(key).split("/")
        metric = parts[-1] if len(parts) > 1 else str(key)
        subject = "/".join(parts[1:-1]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "")
        kind = parts[0] if len(parts) > 1 else kind_prefix
        match = _LAYER.search("/".join(parts))
        layer = int(match.group(1)) if match else None
        rows.append({"key": str(key), "kind": kind, "metric": metric, "subject": subject,
                     "layer": layer, "value": numeric, "x": layer if layer is not None else 0.0})
    return rows


def metrics_rows(metrics):
    rows = []
    for name, points in (metrics or {}).items():
        for point in (points if isinstance(points, list) else []):
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                value = number(point[1])
                if value is None:
                    continue
                rows.append({"key": name, "kind": "metric", "metric": name, "subject": name,
                             "layer": None, "value": value,
                             "x": float(number(point[0]) or len(rows))})
    return rows


def histogram(values, bins=40):
    if not values:
        return [], []
    low, high = min(values), max(values)
    if high <= low:
        high = low + 1e-9
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        counts[min(bins - 1, int((value - low) / width))] += 1
    edges = [low + index * width for index in range(bins + 1)]
    return edges, counts


def outliers(rows):
    """Rows ranked by |z|: the points that do not look like the rest of the run."""
    values = [row["value"] for row in rows]
    if not values:
        return [], 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
    std = variance ** .5 or 1e-12
    ranked = sorted(((abs(row["value"] - mean) / std, row) for row in rows),
                    key=lambda pair: pair[0], reverse=True)
    return ranked, mean, std


def scatter_points(rows, time_series=False):
    points = []
    for index, row in enumerate(rows):
        x = row["x"] if time_series or row.get("layer") is not None else index
        points.append({"x": float(x), "y": row["value"], "key": row["key"]})
    return points