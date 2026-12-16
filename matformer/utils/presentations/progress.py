# matformer/utils/presentations/progress.py
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from matformer.training.control import datetime_now, read_json, write_atomic_json
from matformer.utils import env_variables

_NAT_RE = re.compile(r"(\d+)")


def natural_sort_key(value: Any) -> tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in _NAT_RE.split("" if value is None else str(value)))


def _write_status_progress(status_path: str, payload: dict[str, Any]) -> None:
    p = Path(status_path)
    existing = read_json(p)
    write_atomic_json(p, {**(existing if isinstance(existing, dict) else {}), **payload, "ts": datetime_now()})


class MatformerProgress:
    def __init__(self, iterable: Optional[Iterable] = None, *, total: Optional[int] = None,
                 desc: str = "", unit: str = "it", disable: Optional[bool] = None, leave: bool = False,
                 min_interval: Optional[float] = None, status_file: Optional[str] = None,
                 report_fn: Optional[Callable[[dict[str, Any]], None]] = None, **tqdm_kwargs):
        self._iterable = iterable
        if total is None and iterable is not None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total, self.desc, self.unit, self.n = total, desc, unit, 0
        interval = env_variables.PROGRESS_UPDATE_INTERVAL if min_interval is None else float(min_interval)
        self._min_interval = max(env_variables.PROGRESS_MIN_INTERVAL, interval)
        self._status_file = status_file if status_file is not None else os.environ.get("MATFORMER_STATUS")
        self._report_fn, self._start, self._last_report, self._postfix, self._bar = report_fn, time.monotonic(), 0.0, {}, None
        if not (not env_variables.use_tqdm if disable is None else disable):
            try:
                from tqdm.auto import tqdm
                self._bar = tqdm(total=total, desc=desc, unit=unit, leave=leave, **tqdm_kwargs)
            except Exception:
                self._bar = None
        self._emit(force=True)

    def _snapshot(self, done: bool = False) -> dict[str, Any]:
        rate = self.n / max(1e-6, time.monotonic() - self._start) if self.n > 0 else 0.0
        pct = min(100.0, 100.0 * self.n / self.total) if (self.total and self.total > 0) else None
        eta = ((self.total - self.n) / rate if (rate > 0 and self.n < self.total) else (0.0 if (done or self.n >= self.total) else None)) if pct is not None else None
        info: dict[str, Any] = {
            "state": "done" if done else "running", "step": self.n, "total": self.total,
            "progress": self.n, "progress_total": self.total,
            "progress_pct": round(pct, 1) if pct is not None else None,
            "progress_desc": self.desc, "progress_unit": self.unit,
            "progress_rate": round(rate, 2), "progress_eta": round(eta, 1) if eta is not None else None,
        }
        if self._postfix:
            info["progress_postfix"] = dict(self._postfix)
        return info

    def _emit(self, force: bool = False, done: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_report) < self._min_interval:
            return
        self._last_report, snap = now, self._snapshot(done=done)
        if self._report_fn is not None:
            try:
                self._report_fn(snap)
            except Exception:
                pass
        if self._status_file:
            _write_status_progress(self._status_file, snap)

    def update(self, n: int = 1) -> None:
        self.n += n
        if self._bar is not None:
            self._bar.update(n)
        self._emit()

    def set_description(self, desc: str) -> None:
        self.desc = str(desc)
        if self._bar is not None:
            self._bar.set_description(self.desc)
        self._emit()

    def set_postfix(self, ordered_dict: Optional[dict] = None, **kwargs) -> None:
        self._postfix.update(ordered_dict or {}, **kwargs)
        if self._bar is not None:
            self._bar.set_postfix(self._postfix, refresh=False)
        self._emit()

    def close(self) -> None:
        self._emit(force=True, done=True)
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def __iter__(self) -> Iterator:
        if self._iterable is None:
            return iter(())
        try:
            for item in self._iterable:
                yield item
                self.update(1)
        finally:
            self.close()

    def __enter__(self) -> "MatformerProgress": return self
    def __exit__(self, *_): self.close()


def progress(iterable: Optional[Iterable] = None, **kwargs) -> MatformerProgress:
    return MatformerProgress(iterable, **kwargs)
