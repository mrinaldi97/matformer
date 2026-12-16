"""Named row-to-text transform functions (Jinja2 templates or Python callables) stored in MDAT."""
from __future__ import annotations

import inspect
import os
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .mdat_common import TransformFunctionError


def detect_transform_kind(source: str, kind: str = "auto") -> str:
    k = (kind or "auto").strip().lower()
    if k in ("jinja", "jinja2", "j2"):
        return "jinja"
    if k in ("python", "py"):
        return "python"
    if k != "auto":
        raise ValueError(f"Unsupported transform kind {kind!r}; expected 'jinja', 'python', or 'auto'.")
    s = source.strip()
    if os.path.isfile(s):
        ext = os.path.splitext(s)[1].lower()
        if ext in (".jinja", ".jinja2", ".j2"):
            return "jinja"
        if ext == ".py":
            return "python"
    if "{{" in s or "{%" in s:
        return "jinja"
    if s.startswith(("def ", "lambda ")) or "\ndef " in s:
        return "python"
    return "jinja"


def resolve_transform_source(source: Any, kind: str = "auto") -> tuple[str, str]:
    if callable(source):
        try:
            code = textwrap.dedent(inspect.getsource(source))
        except (OSError, TypeError) as exc:
            raise TransformFunctionError(
                f"Cannot extract source from callable {source!r} to persist in MDAT; "
                "pass a Python source string, a .py/.jinja file path, or a Jinja2 template string."
            ) from exc
        return "python", code
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Transform source must be a non-empty template/code string, file path, or callable.")
    detected = detect_transform_kind(source, kind=kind)
    candidate = source.strip()
    if "\n" not in candidate and os.path.isfile(os.path.expanduser(candidate)):
        with open(os.path.expanduser(candidate), "r", encoding="utf-8") as f:
            return detected, f.read()
    return detected, source


@dataclass
class TransformFunction:
    name: str
    kind: str
    source: str
    description: str = ""
    _compiled: Optional[Callable[[Dict[str, Any]], Any]] = None

    def compile(self) -> Callable[[Dict[str, Any]], Any]:
        if self._compiled is not None:
            return self._compiled
        if self.kind == "jinja":
            import jinja2
            env = jinja2.Environment()
            template = env.from_string(self.source)

            def _render(row: Dict[str, Any]) -> str:
                ctx = dict(row) if isinstance(row, dict) else {"value": row}
                ctx.setdefault("data", row)
                return template.render(**ctx)

            self._compiled = _render
        elif self.kind == "python":
            ns: Dict[str, Any] = {}
            stripped = self.source.strip()
            if stripped.startswith("lambda "):
                fn = eval(stripped, ns)
            else:
                exec(compile(self.source, f"<mdat_transform:{self.name}>", "exec"), ns)
                callables = [(k, v) for k, v in ns.items()
                             if not k.startswith("_") and callable(v) and not isinstance(v, type)]
                if not callables:
                    raise TransformFunctionError(
                        f"Python transform '{self.name}' did not define any callable function."
                    )
                by_name = dict(callables)
                fn = (by_name.get(self.name)
                      or by_name.get("transform")
                      or by_name.get("to_text")
                      or callables[-1][1])
            self._compiled = fn
        else:
            raise TransformFunctionError(f"Unsupported transform kind: {self.kind!r}")
        return self._compiled

    def __call__(self, data: Dict[str, Any]) -> Any:
        fn = self.compile()
        return fn(data)
