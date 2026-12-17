"""The Tk plot engine's pure helpers: decimation and tick formatting.

These do not open a display: the canvas itself is exercised by the GUI screenshots.
"""
from matformer.interface.gui.core.plot_math import decimate as _decimate, fmt_tick as _fmt


def test_decimation_keeps_spikes_within_budget():
    xs = list(range(1000))
    ys = [0.0] * 1000
    ys[500] = 100.0
    out_x, out_y = _decimate(xs, ys, 100)
    assert len(out_x) <= 100
    assert max(out_y) == 100.0
    assert out_x == sorted(out_x)


def test_decimation_is_a_noop_below_budget():
    xs, ys = list(range(10)), list(range(10))
    assert _decimate(xs, ys, 100) == (xs, ys)


def test_tick_format_is_short():
    assert _fmt(0.005008) == "0.00501"
    assert _fmt(3.548) == "3.55"
    assert _fmt(1_500_000) == "1.50M"
