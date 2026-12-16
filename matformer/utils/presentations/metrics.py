# matformer/utils/presentations/metrics.py
import fnmatch
import math


def ema(ys, a):
    pts = list(ys)
    alpha = float(a or 0.0)
    if not pts or alpha <= 0.0 or len(pts) <= 1:
        return pts
    paired = isinstance(pts[0], (list, tuple))
    out, s = [], None
    for item in pts:
        y = item[1] if paired else item
        s = y if s is None else alpha * s + (1 - alpha) * y
        out.append([item[0], s] if paired else s)
    return out


def normalize_key_filter(keys) -> tuple[list[str], bool]:
    if not keys:
        return [], False
    raw = keys.split(",") if isinstance(keys, str) else keys
    patterns = [str(g).strip() for g in raw if str(g).strip()]
    return patterns, any(any(ch in pat for ch in "*?[") for pat in patterns)


def select(series, globs):
    patterns, _ = normalize_key_filter(globs)
    keys = sorted({k for pat in (patterns or ["*"]) for k in series if fnmatch.fnmatch(k, pat)})
    return [(k, series[k]) for k in keys if series[k]]


def last(series, key):
    pts = series.get(key) or []
    return pts[-1][1] if pts else None


def clean_series(points) -> list:
    cleaned = []
    for pair in points or ():
        if len(pair) < 2:
            continue
        x, y = pair[0], pair[1]
        if x is None or y is None or isinstance(x, bool) or isinstance(y, bool):
            continue
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fx) and math.isfinite(fy):
            cleaned.append((fx, fy))
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: item[0])
    out = []
    for fx, fy in cleaned:
        if out and out[-1][0] == fx:
            out[-1][1] = fy
        else:
            out.append([fx, fy])
    return out


def series_summary(points: list) -> dict:
    if not points:
        return {}
    ys = [p[1] for p in points]
    return {
        "last": ys[-1], "min": min(ys), "max": max(ys), "mean": sum(ys) / len(ys),
        "count": len(ys), "first_step": points[0][0], "last_step": points[-1][0],
    }


def downsampling_needed(points, max_points, mode: str = "stride"):
    count = len(points)
    if max_points <= 0 or count <= max_points:
        return points
    if mode == "stride":
        return points[:: count // max_points + 1] + [points[-1]]
    if mode != "minmax":
        raise ValueError(f"unknown downsample mode '{mode}' (expected 'stride' or 'minmax')")
    if max_points <= 2:
        return [points[-1]] if max_points == 1 else [points[0], points[-1]]
    out, interior = [points[0]], points[1:-1]
    m, buckets = len(interior), max(1, (max_points - 2) // 2)
    for b in range(buckets):
        start, end = (b * m) // buckets, ((b + 1) * m) // buckets
        if start >= end:
            continue
        lo_i = min(range(start, end), key=lambda i: interior[i][1])
        hi_i = max(range(start, end), key=lambda i: interior[i][1])
        first, second = (lo_i, hi_i) if lo_i <= hi_i else (hi_i, lo_i)
        out.append(interior[first])
        if second != first:
            out.append(interior[second])
    out.append(points[-1])
    return out
