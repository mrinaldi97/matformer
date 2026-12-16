# matformer/utils/preferences.py
import configparser
import json
import re
import tomllib
from pathlib import Path

from matformer.utils import matformer_assets

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
FORMAT = {"registry": "ini", "default_env_vars": "ini", "server": "toml", "slurm": "toml"}
SHIPPED = {"server": PACKAGE / "interface" / "server" / "server.ini", "slurm": PACKAGE / "utils" / "slurm.ini"}
_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def directory() -> Path:
    return matformer_assets.area("preferences") or REPO / "preferences"


def merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in (extra or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _walk(data: dict, key: str, create: bool = False):
    *head, last = key.split(".")
    for part in head:
        data = data.setdefault(part, {}) if create else data[part]
    return data, last


class PreferenceFile:
    def __init__(self, name: str):
        if name not in FORMAT:
            raise ValueError(f"unknown preferences file '{name}' (available: {sorted(FORMAT)})")
        self.name = name
        self.fmt = FORMAT[name]

    @property
    def path(self) -> Path:
        return directory() / f"{self.name}.ini"

    def parse(self, text: str) -> dict:
        if self.fmt == "toml":
            return tomllib.loads(text)
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        parser.read_string(text)
        return {s: dict(parser[s]) for s in parser.sections()}

    def dump(self, data: dict) -> str:
        if self.fmt == "ini":
            parser = configparser.ConfigParser(interpolation=None)
            parser.optionxform = str
            parser.read_dict({s: {k: str(v) for k, v in body.items()} for s, body in data.items() if body})
            return "\n".join(line for s in parser.sections()
                             for line in (f"[{s}]", *(f"{k} = {v}" for k, v in parser[s].items()), ""))
        key = lambda k: k if _BARE.match(k) else json.dumps(k)
        def table(body, prefix=""):
            out = "".join(f"{key(k)} = {json.dumps(v)}\n" for k, v in body.items() if not isinstance(v, dict))
            for k, v in body.items():
                if isinstance(v, dict):
                    full = f"{prefix}.{key(k)}" if prefix else key(k)
                    out += f"\n[{full}]\n{table(v, full)}"
            return out
        return table(data)

    def _save(self, text: str) -> Path:
        file = self.path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, "utf-8")
        return file

    def read_raw(self) -> str:
        return self.path.read_text("utf-8") if self.path.is_file() else ""

    def write_raw(self, text: str) -> Path:
        self.parse(text)
        return self._save(text)

    def read(self) -> dict:
        return self.parse(text) if (text := self.read_raw()) else {}

    def write(self, data: dict) -> Path:
        return self._save(self.dump(data))

    def layered(self) -> dict:
        shipped = SHIPPED.get(self.name)
        base = self.parse(shipped.read_text("utf-8")) if shipped else {}
        return merge(base, self.read())

    def coerce(self, value):
        if self.fmt != "toml" or not isinstance(value, str):
            return value
        try:
            return tomllib.loads(f"v = {value}")["v"]
        except tomllib.TOMLDecodeError:
            return value

    def get(self, key: str = None):
        data = self.layered()
        if not key:
            return data
        parent, last = _walk(data, key)
        return parent[last]

    def set(self, key: str, value) -> Path:
        data = self.read()
        parent, last = _walk(data, key, create=True)
        parent[last] = self.coerce(value)
        return self.write(data)

    def unset(self, key: str) -> bool:
        data = self.read()
        try:
            parent, last = _walk(data, key)
            del parent[last]
        except KeyError:
            return False
        self.write(data)
        return True


def path(name: str) -> Path: return PreferenceFile(name).path
def read_raw(name: str) -> str: return PreferenceFile(name).read_raw()
def write_raw(name: str, text: str) -> Path: return PreferenceFile(name).write_raw(text)
def layered(name: str) -> dict: return PreferenceFile(name).layered()
def get(name: str, key: str = None): return PreferenceFile(name).get(key)
def set(name: str, key: str, value) -> Path: return PreferenceFile(name).set(key, value)
def unset(name: str, key: str) -> bool: return PreferenceFile(name).unset(key)
