# matformer/utils/presentations/base.py
from __future__ import annotations

import dataclasses
import json
from typing import Any, ClassVar, Union, get_args, get_origin, get_type_hints


def _serialize(val: Any) -> Any:
    if hasattr(val, "asdict"):
        return val.asdict()
    if isinstance(val, list):
        return [_serialize(v) for v in val]
    if isinstance(val, dict):
        return {k: _serialize(v) for k, v in val.items()}
    return val


def dc_asdict(obj: Any, *, omit_empty: tuple[str, ...] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        val = getattr(obj, f.name)
        if f.name in omit_empty and (val is None or val == [] or val == {}):
            continue
        out[f.name] = _serialize(val)
    return out


def dc_from_dict(cls, payload: dict[str, Any]):
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in payload or payload[f.name] is None:
            continue
        val, hint = payload[f.name], hints.get(f.name)
        origin, args = get_origin(hint), get_args(hint)
        if origin is Union:
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1:
                hint, origin, args = non_none[0], get_origin(non_none[0]), get_args(non_none[0])
        if origin is list and args and isinstance(args[0], type) and hasattr(args[0], "from_dict"):
            val = [args[0].from_dict(item) if isinstance(item, dict) else item for item in val]
        elif origin is list:
            val = list(val)
        elif origin is dict:
            val = dict(val)
        elif hint is float:
            val = float(val)
        elif hint is bool:
            val = bool(val)
        elif hint is str:
            val = str(val)
        kwargs[f.name] = val
    return cls(**kwargs)


class PresentationObject:
    _payload_marker: ClassVar[str] = ""
    _registry: ClassVar[dict[str, type["PresentationObject"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if marker := cls.__dict__.get("_payload_marker"):
            PresentationObject._registry[marker] = cls

    @classmethod
    def _markers(cls) -> tuple[str, ...]:
        return tuple(m for base in reversed(cls.__mro__) if (m := base.__dict__.get("_payload_marker")))

    @classmethod
    def is_payload(cls, obj: Any) -> bool:
        return isinstance(obj, dict) and bool(cls._payload_marker) and bool(obj.get(cls._payload_marker))

    @classmethod
    def is_any_payload(cls, obj: Any) -> bool:
        return isinstance(obj, dict) and any(sub.is_payload(obj) for sub in cls._registry.values())

    @classmethod
    def from_payload(cls, obj: Any) -> "PresentationObject | None":
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            return None
        for sub in reversed(list(cls._registry.values())):
            if sub.is_payload(obj):
                return sub.from_dict(obj)
        return None

    def asdict(self) -> dict[str, Any]:
        if not dataclasses.is_dataclass(self):
            raise NotImplementedError
        return {**{m: True for m in type(self)._markers()}, **dc_asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PresentationObject":
        if not dataclasses.is_dataclass(cls):
            raise NotImplementedError
        return dc_from_dict(cls, payload)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.asdict(), indent=indent, default=str)

    def text(self) -> str:
        return repr(self)

    def __str__(self) -> str:
        return self.text()
