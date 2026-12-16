"""Weight-space parametrizations (LoRA, adapters, hooks) as a thin command group."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import active_model, parse_bool, resolve_path_str
from matformer.matformer_registry import registry
from matformer.utils.key_templates import collapse_template
from matformer.utils.presentations.progress import natural_sort_key


@registry.register_commands("parametrization", description="Weight-space parametrizations on the loaded model")
class ParametrizationCommands(MatformerCommands):
    namespace = "parametrization"
    positionals = {
        "properties": ("name",), "enable": ("name",), "disable": ("name",),
        "remove": ("name",), "merge": ("name",), "report": ("name",),
    }
    views = {
        "kinds": {"path": "parametrizations", "columns": ["kind"], "empty": "no parametrization kinds registered"},
        "targets": {"path": "targets", "columns": ["target", "module", "param", "shape"], "empty": "no matching targets"},
        "list": {
            "path": "parametrizations",
            "columns": ["name", "kind", "targets", "enabled", "total_params", "trainable_params", "origin"],
            "empty": "no parametrizations",
        },
    }

    def kinds(self) -> dict:
        """Registered parametrization kinds with default config fields."""
        info = registry.get_registry_info(category="parametrization")
        rows = []
        for kind in sorted(info.get("parametrization", {}).get("variants", {})):
            defn = registry.get_definition("parametrization", kind)
            defaults = {}
            if defn is not None:
                try:
                    defaults = defn.from_dict({}).asdict()
                    for k in ("name", "targets", "path", "type"):
                        defaults.pop(k, None)
                except Exception:
                    pass
            rows.append({"kind": kind, "defaults": defaults})
        return {"parametrizations": rows}

    def schema(self, kind: str = "lora") -> dict:
        """Form field schema for a registered parametrization kind."""
        from matformer.utils.schema import fields_schema
        defn = registry.get_definition("parametrization", kind)
        if defn is None:
            raise ValueError(f"unknown parametrization '{kind}'")
        return {"kind": kind, "fields": fields_schema(defn, skip=("name", "targets", "type"))}

    def targets(self, pattern: str = "*", kind: str = None, param_names=None,
                module_types=None, collapse: bool = False) -> dict:
        """Preview targetable weight parameters on the loaded model."""
        from matformer.plugins.parametrization_classes import get_target_tensor
        model = active_model()
        p_cls = registry.get_class("parametrization", kind) if kind else None
        found = model.find_parametrization_targets(
            pattern, parametrization_cls=p_cls, param_names=param_names, module_types=module_types,
        )
        rows = [
            {"target": tkey, "module": type(mod).__name__, "param": pname,
             "shape": list(get_target_tensor(mod, pname).shape)}
            for tkey, (mod, pname) in sorted(found.items(), key=lambda kv: natural_sort_key(kv[0]))
        ]
        if collapse and rows:
            grouped = {}
            for r in rows:
                tpl = collapse_template([r["target"]])[0]
                grouped.setdefault(tpl, {**r, "target": tpl})
            rows = [grouped[k] for k in sorted(grouped, key=natural_sort_key)]
        return {"targets": rows, "count": len(found), "pattern": pattern, "collapsed": bool(collapse)}

    def list(self) -> dict:
        """All parametrization groups mounted on the loaded model."""
        return {"parametrizations": active_model().list_parametrizations()}

    def properties(self, name: str) -> dict:
        """Detailed config and per-target parameter breakdown for one parametrization group."""
        try:
            return {"name": name, "properties": active_model().parametrization_properties(name)}
        except KeyError as exc:
            raise RuntimeError(str(exc)) from exc

    def attach(self, targets="*", kind: str = "lora", config: dict = None, name: str = None,
               param_names=None, module_types=None, enabled: bool = True) -> dict:
        """Mount a named parametrization group (e.g. LoRA) on matching weights."""
        defn = registry.get_definition("parametrization", kind)
        if defn is None:
            raise RuntimeError(f"unknown parametrization '{kind}'")
        clean_cfg = {k: v for k, v in (config or {}).items() if v not in (None, "")}
        cfg = defn.from_dict(clean_cfg) if hasattr(defn, "from_dict") else defn(**clean_cfg)
        mounted = active_model().parametrize(
            targets, cfg, name=name, param_names=param_names,
            module_types=module_types, enabled=parse_bool(enabled),
        )
        gname = mounted[0].name
        return {
            "name": gname, "kind": mounted[0].kind, "count": len(mounted),
            "targets": [m.target_address for m in mounted],
            "msg": f"attached '{gname}' ({mounted[0].kind}) to {len(mounted)} parameter(s)",
        }

    def enable(self, name: str) -> dict:
        """Enable a mounted parametrization group."""
        active_model().enable_parametrization(name, True)
        return {"name": name, "enabled": True, "msg": f"enabled '{name}'"}

    def disable(self, name: str) -> dict:
        """Disable a mounted parametrization group without removing its weights."""
        active_model().disable_parametrization(name)
        return {"name": name, "enabled": False, "msg": f"disabled '{name}'"}

    def remove(self, name: str = None, targets=None) -> dict:
        """Remove one (or all) parametrization group(s) without modifying base weights."""
        n = active_model().remove_parametrization(name, merge=False, targets=targets)
        label = name or "all parametrizations"
        return {"name": name, "removed": n, "msg": f"removed {n} target(s) from {label}"}

    def merge(self, name: str = None, targets=None) -> dict:
        """Bake one (or all) parametrization group(s) permanently into the base weights."""
        n = active_model().merge_parametrization(name, targets=targets)
        label = name or "all parametrizations"
        return {"name": name, "merged": n, "msg": f"merged {n} target(s) from {label} into base weights"}

    def save(self, path: str, name: str = None) -> dict:
        """Save a parametrization group as a standalone `.pt` bundle."""
        out = active_model().save_parametrization(name, resolve_path_str(self, path, write=True))
        return {"name": name, "path": out, "msg": f"saved parametrization -> {out}"}

    def load(self, path: str, name: str = None, targets=None, config: dict = None) -> dict:
        """Load and remount a saved parametrization `.pt` bundle (or folder)."""
        resolved = resolve_path_str(self, path)
        mounted = active_model().load_parametrization(
            resolved, name=name, targets=targets, config_overrides=config or None,
        )
        gname = mounted[0].name if mounted else name
        return {
            "name": gname, "path": resolved, "count": len(mounted),
            "targets": [m.target_address for m in mounted],
            "msg": f"loaded '{gname}' onto {len(mounted)} parameter(s)",
        }

    def report(self, name: str = None, top_k_sv: int = 3) -> dict:
        """Weight-space perturbation analysis (base/delta norm, relative delta, effective rank, top SVs)."""
        return active_model().parametrization_report(name=name, top_k_sv=int(top_k_sv)).asdict()

    def compare(self, name_a: str, name_b: str) -> dict:
        """Compare weight-space updates of two parametrization groups across shared targets."""
        return active_model().compare_parametrizations(name_a, name_b).asdict()
