# matformer/interface/commands/preferences.py
"""Machine-local Matformer preferences commands."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.matformer_registry import registry
from matformer.utils import preferences


def _flatten(data: dict, prefix: str = ""):
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        yield from (_flatten(v, full) if isinstance(v, dict) else [(full, v)])


def _reload(name: str) -> None:
    if name == "server":
        import matformer.interface.server as server
        server.CONFIG = None
    elif name == "slurm":
        from matformer.utils import slurm
        slurm.config(refresh=True)
    elif name == "registry":
        registry.load_ini()


@registry.register_commands("preferences", description="Machine-local Matformer preferences")
class PreferencesCommands(MatformerCommands):
    namespace = "preferences"
    rpc_aliases = {
        "preferences.env_vars.set_default": "env_vars_set_default",
        "preferences.env_vars.unset_default": "env_vars_unset_default",
        "preferences.registry.set_default_implementation": "registry_set_default_implementation",
        "preferences.server.get": "server_get",
        "preferences.server.set": "server_set",
        "preferences.slurm.get": "slurm_get",
        "preferences.slurm.set": "slurm_set",
    }
    views = {
        "files": {"columns": ["name", "format", "exists", "path"], "empty": "no preference files"},
        "entries": {"path": "entries", "columns": ["key", "value"], "empty": "nothing set"},
    }

    def files(self) -> list:
        """List all known preference files and whether they exist on disk."""
        return [{"name": n, "format": f, "exists": preferences.path(n).is_file(), "path": str(preferences.path(n))}
                for n, f in preferences.FORMAT.items()]

    def entries(self, file: str) -> dict:
        """List flattened key/value entries of one layered preference file."""
        return {"file": file, "path": str(preferences.path(file)),
                "entries": [{"key": k, "value": v} for k, v in _flatten(preferences.layered(file))]}

    def get(self, file: str, key: str = None):
        """Read one key (or the whole mapping) from a preference file."""
        return preferences.get(file, key)

    def set(self, file: str, key: str, value) -> dict:
        """Set a preference key and reload the corresponding subsystem."""
        path = preferences.set(file, key, value)
        _reload(file)
        return {"path": str(path), "msg": f"{file}: {key} = {value}"}

    def unset(self, file: str, key: str) -> dict:
        """Remove a preference key and reload the corresponding subsystem."""
        removed = preferences.unset(file, key)
        _reload(file)
        return {"removed": removed, "msg": f"{file}: {key} removed" if removed else f"{file}: {key} was not set"}

    def raw_get(self, file: str) -> dict:
        """Return the raw text of a preference file."""
        return {"path": str(preferences.path(file)), "format": preferences.FORMAT[file],
                "text": preferences.read_raw(file)}

    def raw_set(self, file: str, text: str) -> dict:
        """Validate, save, and reload raw text of a preference file."""
        path = preferences.write_raw(file, text)
        _reload(file)
        return {"path": str(path), "msg": f"saved {path.name}"}

    def env_vars_set_default(self, variable: str, value: str) -> dict:
        """Set a default environment variable preference."""
        return self.set("default_env_vars", f"env.{variable}", str(value))

    def env_vars_unset_default(self, variable: str) -> dict:
        """Unset a default environment variable preference."""
        return self.unset("default_env_vars", f"env.{variable}")

    def registry_set_default_implementation(self, category: str, variant: str, implementation: str) -> dict:
        """Set a default registry implementation override."""
        if implementation is None:
            raise ValueError("category, variant, and implementation are required")
        return registry.set_ini_override(category, variant, implementation)

    def server_get(self, key: str = None):
        """Get a server preference value."""
        return self.get("server", key)

    def server_set(self, key: str, value) -> dict:
        """Set a server preference value."""
        return self.set("server", key, value)

    def slurm_get(self, key: str = None):
        """Get a SLURM preference value."""
        return self.get("slurm", key)

    def slurm_set(self, key: str, value) -> dict:
        """Set a SLURM preference value."""
        return self.set("slurm", key, value)
