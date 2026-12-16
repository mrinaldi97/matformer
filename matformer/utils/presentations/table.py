# matformer/utils/presentations/table.py
from matformer.utils import env_variables
from matformer.utils.presentations.base import PresentationObject


class Table(PresentationObject):
    _payload_marker = "__table__"

    def __init__(self, columns, rows, empty_text="(empty)"):
        self.columns = list(columns)
        self.empty_text = empty_text
        self.rows = [[r.get(c, "") for c in self.columns] if isinstance(r, dict) else list(r) for r in rows]

    @classmethod
    def is_payload(cls, obj) -> bool:
        return super().is_payload(obj) and isinstance(obj.get("columns"), list) and isinstance(obj.get("rows"), list)

    @classmethod
    def from_dict(cls, payload: dict) -> "Table":
        return cls(payload.get("columns") or [], payload.get("rows") or [],
                   empty_text=payload.get("empty_text") or "(empty)")

    @classmethod
    def from_rows(cls, rows, columns=None, *, empty_text="(empty)") -> "Table":
        rows = list(rows or [])
        if not columns:
            inferred = list(dict.fromkeys(k for r in rows if isinstance(r, dict) for k in r))
            return cls(inferred, rows, empty_text=empty_text)
        headers, specs = zip(*((str(c[0]), c[1]) if isinstance(c, tuple) and len(c) == 2 else (str(c), c) for c in columns))
        extracted = [
            ["" if (v := (spec(r) if callable(spec) else _dotted(r, spec) if isinstance(r, dict) else "")) is None else v
             for spec in specs]
            for r in rows
        ]
        return cls(headers, extracted, empty_text=empty_text)

    @classmethod
    def kv(cls, mapping: dict, *, columns=("key", "value"), empty_text="(empty)") -> "Table":
        return cls(columns, [[k, "" if v is None else v] for k, v in (mapping or {}).items()], empty_text=empty_text)

    def __len__(self):
        return len(self.rows)

    def __repr__(self):
        return f"Table({self.columns}, {len(self.rows)} rows)"

    def text(self) -> str:
        if not self.rows:
            return self.empty_text
        cells = [[_fmt(v) for v in row] for row in self.rows]
        widths = [max(len(self.columns[i]), *(len(row[i]) for row in cells)) for i in range(len(self.columns))]
        head = "  ".join(c.upper().ljust(w) for c, w in zip(self.columns, widths))
        return "\n".join([head, "-" * len(head)] + [
            "  ".join(v.rjust(w) if isinstance(val, (int, float)) and not isinstance(val, bool) else v.ljust(w)
                      for v, w, val in zip(row, widths, raw))
            for row, raw in zip(cells, self.rows)
        ])

    def asdict(self):
        return {"__table__": True, "columns": self.columns,
                "rows": [dict(zip(self.columns, row)) for row in self.rows]}

    def __rich_console__(self, console, options):
        from rich.table import Table as RichTable
        from rich.text import Text
        if not self.rows:
            yield Text(self.empty_text, style="dim italic")
            return
        table = RichTable(border_style="dim", header_style="bold cyan", show_lines=False)
        for i, col in enumerate(self.columns):
            numeric = all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) for r in self.rows)
            table.add_column(str(col).upper(), justify="right" if numeric else "left", overflow="fold")
        for row in self.rows:
            table.add_row(*[f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else _fmt(v) for v in row])
        yield table


def _dotted(mapping: dict, key: str):
    if key in mapping:
        return mapping[key]
    cur = mapping
    for part in str(key).split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return ""
    return cur


def _fmt(value, max_len: int | None = None):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    text = ", ".join(str(x) for x in value) if isinstance(value, list) else str(value)
    cap = env_variables.TABLE_CELL_MAX_CHARS if max_len is None else max_len
    return text[:cap - 1] + "…" if (cap and len(text) > cap) else text
