"""Pure-Python plot math shared across plotting canvases and controllers."""
from __future__ import annotations

import bisect
import math

from matformer.utils.presentations.metrics import (  # noqa: F401
    clean_series,
    downsampling_needed,
    ema,
    series_summary,
)


def fmt_tick(value) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "-"
    magnitude = abs(value)
    for limit, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if magnitude >= limit:
            return f"{value / limit:.2f}{suffix}"
    if magnitude and magnitude < 1e-3:
        return f"{value:.2e}"
    return f"{value:.3g}"


def clean_xy(xs, ys, *, logy: bool = False) -> tuple[list[float], list[float]]:
    pairs = []
    for x, y in zip(xs or (), ys or ()):
        if x is None or y is None or isinstance(x, bool) or isinstance(y, bool):
            continue
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        if logy and fy <= 0.0:
            continue
        pairs.append((fx, fy))
    if not pairs:
        return [], []
    pairs.sort(key=lambda item: item[0])
    out_x, out_y = [], []
    for fx, fy in pairs:
        if out_x and out_x[-1] == fx:
            out_y[-1] = fy
        else:
            out_x.append(fx)
            out_y.append(fy)
    return out_x, out_y


def decimate(xs, ys, budget: int) -> tuple[list, list]:
    """Min/max bucket decimation preserving spikes within pixel budget."""
    count = len(xs)
    if count <= budget:
        return list(xs), list(ys)
    bucket = max(1, math.ceil(count / max(1, budget // 2)))
    out_x, out_y = [], []
    for start in range(0, count, bucket):
        end = min(count, start + bucket)
        chunk = ys[start:end]
        low = min(range(len(chunk)), key=chunk.__getitem__)
        high = max(range(len(chunk)), key=chunk.__getitem__)
        order = (low, high) if low <= high else (high, low)
        for offset in order:
            out_x.append(xs[start + offset])
            out_y.append(chunk[offset])
    return out_x, out_y


def downsample(xs, ys, max_pts: int = 400) -> tuple[list, list]:
    """Min-max envelope downsampling preserving endpoints and peaks in monotonic x order."""
    count = len(xs)
    if max_pts <= 0 or count <= max_pts:
        return list(xs), list(ys)
    if max_pts == 1:
        return [xs[-1]], [ys[-1]]
    if max_pts == 2:
        return [xs[0], xs[-1]], [ys[0], ys[-1]]
    out_x, out_y = [xs[0]], [ys[0]]
    interior_x, interior_y = xs[1:-1], ys[1:-1]
    m = len(interior_x)
    buckets = max(1, (max_pts - 2) // 2)
    for b in range(buckets):
        start = (b * m) // buckets
        end = ((b + 1) * m) // buckets
        if start >= end:
            continue
        lo_i = hi_i = start
        lo_v = hi_v = interior_y[start]
        for idx in range(start + 1, end):
            val = interior_y[idx]
            if val < lo_v:
                lo_v, lo_i = val, idx
            if val > hi_v:
                hi_v, hi_i = val, idx
        if lo_i <= hi_i:
            out_x.append(interior_x[lo_i])
            out_y.append(lo_v)
            if hi_i != lo_i:
                out_x.append(interior_x[hi_i])
                out_y.append(hi_v)
        else:
            out_x.append(interior_x[hi_i])
            out_y.append(hi_v)
            out_x.append(interior_x[lo_i])
            out_y.append(lo_v)
    out_x.append(xs[-1])
    out_y.append(ys[-1])
    return out_x, out_y


def interp_y(x0: float, y0: float, x1: float, y1: float, x_target: float, logy: bool = False) -> float:
    if x1 == x0:
        return y1
    t = (x_target - x0) / (x1 - x0)
    if logy and y0 > 0.0 and y1 > 0.0:
        ly = math.log10(y0) + t * (math.log10(y1) - math.log10(y0))
        return 10.0 ** ly
    return y0 + t * (y1 - y0)


def clip_x(xs, ys, lo_x: float, hi_x: float, logy: bool = False) -> tuple[list, list]:
    if not xs or xs[-1] < lo_x or xs[0] > hi_x:
        return [], []
    i0 = bisect.bisect_left(xs, lo_x)
    i1 = bisect.bisect_right(xs, hi_x)
    cx = list(xs[i0:i1])
    cy = list(ys[i0:i1])
    if 0 < i0 < len(xs) and (not cx or cx[0] > lo_x):
        cx.insert(0, lo_x)
        cy.insert(0, interp_y(xs[i0 - 1], ys[i0 - 1], xs[i0], ys[i0], lo_x, logy))
    if 0 < i1 < len(xs) and (not cx or cx[-1] < hi_x):
        cx.append(hi_x)
        cy.append(interp_y(xs[i1 - 1], ys[i1 - 1], xs[i1], ys[i1], hi_x, logy))
    return cx, cy


def clip_segment(x0: float, y0: float, x1: float, y1: float,
                 xmin: float, ymin: float, xmax: float, ymax: float):
    """Cohen-Sutherland segment clip to [xmin, xmax] x [ymin, ymax]."""
    INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8

    def code(x, y):
        c = INSIDE
        if x < xmin:
            c |= LEFT
        elif x > xmax:
            c |= RIGHT
        if y < ymin:
            c |= TOP
        elif y > ymax:
            c |= BOTTOM
        return c

    c0, c1 = code(x0, y0), code(x1, y1)
    while True:
        if not (c0 | c1):
            return (x0, y0, x1, y1)
        if c0 & c1:
            return None
        out = c0 or c1
        dx, dy = x1 - x0, y1 - y0
        if out & TOP:
            x = x0 + dx * (ymin - y0) / dy if dy else x0
            y = ymin
        elif out & BOTTOM:
            x = x0 + dx * (ymax - y0) / dy if dy else x0
            y = ymax
        elif out & RIGHT:
            y = y0 + dy * (xmax - x0) / dx if dx else y0
            x = xmax
        else:
            y = y0 + dy * (xmin - x0) / dx if dx else y0
            x = xmin
        if out == c0:
            x0, y0 = x, y
            c0 = code(x0, y0)
        else:
            x1, y1 = x, y
            c1 = code(x1, y1)


def clip_polyline(pts, xmin: float, ymin: float, xmax: float, ymax: float):
    """Clip a polyline into contiguous visible sub-polylines inside the plot box."""
    if len(pts) < 2:
        return []
    chunks = []
    cur = []
    for i in range(len(pts) - 1):
        seg = clip_segment(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], xmin, ymin, xmax, ymax)
        if seg is None:
            if len(cur) >= 2:
                chunks.append(cur)
            cur = []
            continue
        sx0, sy0, sx1, sy1 = seg
        if not cur:
            cur = [(sx0, sy0), (sx1, sy1)]
        else:
            lx, ly = cur[-1]
            if abs(lx - sx0) <= 1e-6 and abs(ly - sy0) <= 1e-6:
                cur.append((sx1, sy1))
            else:
                if len(cur) >= 2:
                    chunks.append(cur)
                cur = [(sx0, sy0), (sx1, sy1)]
    if len(cur) >= 2:
        chunks.append(cur)
    return chunks


def rgb_blend(first: str, second: str, amount: float) -> str:
    a = [int(first[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(second[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * amount) for x, y in zip(a, b))


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0]
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(1, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    norm = raw / mag
    step = (1.0 if norm < 1.5 else 2.0 if norm < 3.0 else 5.0 if norm < 7.0 else 10.0) * mag
    start = math.floor(lo / step) * step
    ticks = []
    cur = start
    limit = hi + step * 0.5
    while cur <= limit and len(ticks) < 32:
        if cur >= lo - step * 1e-6:
            ticks.append(round(cur, 12))
        cur += step
    return ticks or [lo, hi]


# Back-compat aliases used by unit tests
_decimate = decimate
_fmt = fmt_tick
