"""Plugins and weight-space interventions, as command groups."""
import fnmatch
import torch

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    active_model,
    active_session,
    parse_bool,
    parse_list,
    resolve_path_str,
)
from matformer.matformer_registry import registry
from matformer.plugins.plugin_manager import PluginManager
from matformer.plugins.plugin_modules.steering import Steering
from matformer.utils import env_variables
from matformer.utils.key_templates import collapse_template, expand_template, match_key_patterns
from matformer.utils.presentations.progress import natural_sort_key
from matformer.utils.presentations.table import Table

_model = active_model


def _editor():
    model = _model()
    if not hasattr(model, "edit"):
        raise RuntimeError("the loaded model does not expose the parameter editor")
    return model


def _named(model):
    from matformer.tasks.analysis import _named_parameters
    return _named_parameters(model)


def _collapse_rows(rows: list, key: str) -> list:
    """Group repetitive per-layer rows using key_templates.collapse_template."""
    grouped = {}
    for row in rows:
        tpl = collapse_template([row[key]])[0]
        if tpl not in grouped:
            grouped[tpl] = {**row, key: tpl, "_matches": 1}
        else:
            grouped[tpl]["_matches"] += 1
    out = []
    for _, row in sorted(grouped.items(), key=lambda kv: natural_sort_key(kv[0])):
        n = row.pop("_matches")
        if n > 1 and "count" in row:
            row["mounted"] = f"({n} sockets) {row.get('mounted', '')}".strip()
        out.append(row)
    return out


def _kind_fields(kind):
    definition = registry.get_definition("plugin", kind)
    if definition is None:
        return {}
    try:
        out = definition.from_dict({}).asdict()
    except Exception:
        return {}
    for internal in ("name", "targets", "type"):
        out.pop(internal, None)
    return out


def _panel_for_kind(kind: str):
    if not kind:
        return None
    from matformer.interface.gui.core.plugin_panels import match_plugin_kind
    for entry in registry.list_gui_panels(slot=None):
        if match_plugin_kind(entry.plugin_kind, [kind]):
            return entry.panel_id
    return None


def _batch_plugin_op(cmd_name: str, id, ids, op, *, single_fn, batch_msg, state: str = None) -> dict:
    target_ids = list(dict.fromkeys([*(parse_list(ids) if ids is not None else []), *([str(id)] if id else [])]))
    if not target_ids:
        raise ValueError(f"{cmd_name} requires 'id' or 'ids'")
    if len(target_ids) == 1:
        return single_fn(target_ids[0])
    done, errors = [], []
    for pid in target_ids:
        try:
            done.append(op(pid))
        except Exception as exc:
            errors.append(f"{pid}: {exc}")
    if not done and errors:
        raise RuntimeError("; ".join(errors))
    out = {"ids": done, "errors": errors, "msg": batch_msg(done, errors)}
    if state is not None:
        out["state"] = state
    return out


@registry.register_commands("plugin", description="Plugins mounted on the loaded model")
class PluginCommands(MatformerCommands):
    namespace = "plugin"
    views = {
        "kinds": {"path": "plugins", "columns": ["kind"], "empty": "no plugin kinds registered"},
        "sockets": {"path": "sockets", "columns": ["address", "count", "owner", "mounted"], "empty": "no sockets"},
        "list": {"path": "plugins", "columns": ["id", "state", "kind", "role", "socket", "class", "origin"], "empty": "no plugins"},
    }

    def kinds(self) -> dict:
        """Every plugin the registry knows, with the defaults of its config."""
        info = registry.get_registry_info(category="plugin")
        return {"plugins": [{"kind": kind, "defaults": _kind_fields(kind)}
                            for kind in info.get("plugin", {}).get("variants", {})]}

    def schema(self, kind: str) -> dict:
        """Form field schema for a registered plugin kind (replaces raw JSON config entry)."""
        from matformer.utils.schema import fields_schema
        definition = registry.get_definition("plugin", kind)
        if definition is None:
            raise ValueError(f"unknown plugin '{kind}'")
        return {"kind": kind, "fields": fields_schema(definition, skip=("name", "targets", "only_first", "type"))}

    def sockets(self, pattern: str = "*", collapse: bool = False) -> dict:
        """The sockets of the loaded model: address, what is mounted, who owns the module."""
        found = _model().find_socket(pattern)
        rows = [{"address": address, "mounted": socket.inspect(),
                 "count": len(socket.components), "owner": type(socket.owner).__name__}
                for address, socket in sorted(found.items(), key=lambda kv: natural_sort_key(kv[0]))]
        if collapse:
            rows = _collapse_rows(rows, "address")
        return {"sockets": rows, "pattern": pattern, "collapsed": bool(collapse)}

    def list(self) -> dict:
        """All plugins on the loaded model (active, disabled, and imported-available)."""
        rows = _model().list_plugins()
        for row in rows:
            pid = _panel_for_kind(row.get("kind", ""))
            row["panel_id"] = pid or ""
            row["has_panel"] = bool(pid)
        return {"plugins": rows}

    def properties(self, id: str) -> dict:
        """Dynamic inspection of one plugin (active, disabled, or available), including saved config & parameters."""
        try:
            return {"id": id, "properties": _model().plugin_properties(id)}
        except KeyError as exc:
            raise RuntimeError(f"no plugin '{id}'") from exc

    def enable(self, id: str = None, ids: list = None, targets=None, name: str = None) -> dict:
        """Mount/re-mount one or more disabled or imported-available plugins onto the model graph."""
        model = _model()

        def _single(pid):
            plug = model.enable_plugin(pid, targets=targets, name=name)
            return {"id": plug.id, "ids": [plug.id],
                    "socket": getattr(getattr(plug, "socket", None), "address", ""),
                    "kind": getattr(plug, "kind", ""), "state": "active", "msg": f"{plug.id} enabled"}

        return _batch_plugin_op(
            "plugin.enable", id, ids,
            lambda pid: model.enable_plugin(pid, targets=targets, name=name).id,
            single_fn=_single, state="active",
            batch_msg=lambda ok, err: f"enabled {len(ok)} plugin(s)" + (f" ({len(err)} failed: {err[0]})" if err else ""),
        )

    def disable(self, id: str = None, ids: list = None) -> dict:
        """Detach one or more mounted plugins from the model graph while keeping them ready to re-mount."""
        model = _model()

        def _single(pid):
            rec = model.disable_plugin(pid)
            return {"id": rec["id"], "ids": [rec["id"]], "socket": rec.get("address") or "",
                    "kind": rec.get("kind") or "", "state": "disabled",
                    "msg": f"{pid} disabled (kept available)"}

        return _batch_plugin_op(
            "plugin.disable", id, ids, lambda pid: model.disable_plugin(pid)["id"],
            single_fn=_single, state="disabled",
            batch_msg=lambda ok, err: f"disabled {len(ok)} plugin(s) (kept available)" + (f" ({len(err)} skipped)" if err else ""),
        )

    def attach(self, socket="*", kind: str = "", config: dict = None, name: str = None,
               state_dict_path: str = None) -> dict:
        """Mount a plugin on one or more sockets (supports 'N' templates) with optional config and weights."""
        if not kind:
            raise RuntimeError("plugin.attach needs the plugin kind")
        definition = registry.get_definition("plugin", kind)
        if definition is None:
            raise RuntimeError(f"unknown plugin '{kind}'")
        config = {k: v for k, v in (config or {}).items() if v not in (None, "")}
        cfg = definition.from_dict(config) if hasattr(definition, "from_dict") else definition(**config)
        model = _model()
        from matformer.utils.key_templates import expand_template
        targets = expand_template(socket or "*", model)
        if not targets:
            raise ValueError("plugin.attach needs at least one socket")
        mounted = [one for target in targets for one in model.attach(target, cfg, name=name or kind)]
        if state_dict_path:
            sd_path = resolve_path_str(self, state_dict_path)
            for one in mounted:
                one.load(path=sd_path)
                one._source = sd_path
        return {"mounted": [{"id": one.id, "socket": getattr(one.socket, "address", ""),
                             "kind": getattr(one, "kind", ""), "class": type(one).__name__}
                            for one in mounted]}

    def detach(self, id: str = None, ids: list = None) -> dict:
        """Permanently unmount or remove one or more plugins by id (active, disabled, or available)."""
        model = _model()

        def _single(pid):
            try:
                msg = model.remove_plugin(pid)
            except KeyError as exc:
                raise RuntimeError(f"no plugin '{pid}'") from exc
            return {"ids": [pid], "msg": msg}

        def _remove(pid):
            model.remove_plugin(pid)
            return pid

        return _batch_plugin_op(
            "plugin.detach", id, ids, _remove, single_fn=_single,
            batch_msg=lambda ok, err: f"removed {len(ok)} plugin(s)" + (f" ({len(err)} failed)" if err else ""),
        )

    def import_source(self, path: str) -> dict:
        """Discover plugins from a folder, .pt file, or URI and register them as available."""
        raw = str(path or "").strip()
        if not raw:
            raise ValueError("plugin.import_source requires 'path'")
        model = _model()
        resolved = resolve_path_str(self, raw)
        listed = model.discover_plugins(resolved, include_state_dict=False, require_exists=True)
        if not listed:
            raise ValueError(f"No plugins found at '{raw}'.")
        added = model.register_available_plugins(listed, holder_path=resolved)
        extra = f" ({len(listed) - len(added)} already present)" if len(added) < len(listed) else ""
        return {"path": resolved, "discovered": len(listed), "added": len(added),
                "plugins": added, "msg": f"Imported {len(added)} available plugin(s) from {raw}{extra}"}

    def load(self, path: str, targets=None, name: str = None,
             activate_classifier: bool = False, early_exit: bool = True) -> dict:
        """Mount pretrained plugins from a .pt file, folder, or holder URI."""
        from matformer.transformer_blocks.models.classification_models import ClassificationPlugin
        model = _model()
        resolved = resolve_path_str(self, path)
        mounted = model.load_plugins_from_source(resolved, targets=targets, name=name)
        activated = None
        if activate_classifier:
            clfs = [one for one in mounted if isinstance(one, ClassificationPlugin)]
            if clfs:
                activated = self.use_classifier(id=clfs[0].id, early_exit=bool(early_exit))
        return {"loaded": resolved,
                "active_classifier": activated.get("id") if isinstance(activated, dict) else None,
                "mounted": [{"id": one.id, "socket": getattr(one.socket, "address", ""),
                             "kind": getattr(one, "kind", "")} for one in mounted]}

    def use_classifier(self, id: str = "", early_exit: bool = True) -> dict:
        """Activate a mounted ClassificationPlugin as the classification head, or clear when id is empty."""
        session = active_session()
        chosen = session.model.activate_classifier(id or None, early_exit=bool(early_exit))
        if chosen is not None:
            scope = getattr(chosen.config, "scope", "sequence")
            signal = "token_classification" if scope == "token" else "sequence_classification"
            group = getattr(session.configs, "task", None)
            if group is not None and "evaluation" in group.objects:
                session.configs.set_override(f"task.evaluation.learning_signal={signal}")
                if session.task_name == "evaluation":
                    session._task = None
            return {
                "id": chosen.id, "socket": getattr(chosen.socket, "address", ""),
                "early_exit": bool(early_exit), "learning_signal": signal,
                "msg": f"Active classifier: {chosen.id} (early_exit={bool(early_exit)}, signal={signal})",
            }
        if session.task_name == "evaluation":
            session._task = None
        return {"id": None, "msg": "Cleared active classifier override"}

    def pack_classifier(self, id: str, output: str, truncate_layers: bool = True) -> dict:
        """Pack the loaded model + a mounted ClassificationPlugin into a standalone ClassificationModel .ckpt."""
        if not id or not output:
            raise ValueError("plugin.pack_classifier requires 'id' and 'output'")
        return _model().pack_classification_model(
            id, resolve_path_str(self, output, write=True), truncate_layers=bool(truncate_layers),
        )

    def available(self, path: str) -> dict:
        """List plugins contained at a local path or holder URI without loading weights."""
        resolved = resolve_path_str(self, path)
        return {"path": resolved, "plugins": PluginManager.discover_plugins(resolved, include_state_dict=False)}

    def gui_panels(self, slot: str = "task_inspector") -> dict:
        """Registered declarative GUI panels for a UI slot (or 'all'), annotated with live mount state."""
        from matformer.interface.gui.core.plugin_panels import collect_slot_panels
        try:
            model = _model()
        except RuntimeError:
            model = None
        mounted_kinds = sorted({
            getattr(p, "kind", "") for p in getattr(model, "plugins", {}).values() if getattr(p, "kind", "")
        }) if model is not None else []
        return {"slot": slot, "mounted_kinds": mounted_kinds,
                "panels": collect_slot_panels(registry, slot=slot, mounted_kinds=mounted_kinds)}


@registry.register_commands("param", description="Stable weights of the loaded model")
class ParamCommands(MatformerCommands):
    namespace = "param"
    positionals = {"stats": ("name",), "edit": ("name",), "freeze": ("name",),
                   "project_out": ("name",), "leak": ("name",), "delta": ("name",)}
    views = {
        "list": {
            "path": "parameters",
            "columns": ["name", "shape", "dtype", "requires_grad", "norm", "edited"],
            "empty": "no matching parameters",
        },
    }

    def list(self, pattern: str = "*", limit: int = 5000, collapse: bool = False) -> dict:
        """Stable weights of the loaded model: shape, dtype, norm, grad and whether an edit is live."""
        model = _editor()
        named = dict(_named(model))
        keys = match_key_patterns(named, expand_template(pattern or "*", model) or [pattern or "*"])
        matched = sorted(((k, named[k]) for k in keys), key=lambda kv: natural_sort_key(kv[0]))
        rows = []
        store = model._store()
        for name, parameter in (matched if collapse else matched[:limit]):
            with torch.no_grad():
                norm = float(parameter.detach().float().norm())
            rows.append({
                "name": name, "shape": list(parameter.shape), "ndim": int(parameter.ndim),
                "is_2d": bool(parameter.ndim == 2), "dtype": str(parameter.dtype),
                "requires_grad": bool(parameter.requires_grad), "norm": norm,
                "edited": float(model.delta(name)) if name in store else 0.0,
            })
        if collapse:
            rows = _collapse_rows(rows, "name")[:limit]
        return {"parameters": rows, "pattern": pattern, "total": len(matched),
                "edited_count": len(store), "collapsed": bool(collapse)}

    def stats(self, name: str, effective: bool = False) -> dict:
        """Full tensor statistics of one stable parameter as a structured Table."""
        formatted = {k: (f"{v:.6g}" if isinstance(v, float) else str(v))
                     for k, v in _editor().stats(name, effective=parse_bool(effective)).items()}
        return Table.kv(formatted, columns=("metric", "value"), empty_text="(no stats)").asdict()

    def values(self, name: str, offset: int = 0, limit: int = env_variables.PARAM_VALUES_LIMIT) -> dict:
        """Inspect individual channels/slices of a parameter for interactive channel editing."""
        return _editor().channel_values(name, offset=offset, limit=limit)

    def set_channels(self, name: str, edits: dict = None, indices=None, value: float = None,
                     scale: float = None, start: int = None, end: int = None,
                     freeze_grad: bool = True) -> dict:
        """Set or scale individual channels, an index list, a [start, end) range, or 'all'."""
        model = _editor()
        p = model.set_channels(
            name, edits=edits, indices=indices, value=value, scale=scale,
            start=start, end=end, freeze_grad=freeze_grad,
        )
        total = int(p.shape[0]) if p.ndim >= 1 else 1
        if indices == "all":
            count = total
        elif indices is not None:
            count = len(edits or {}) + len(indices)
        elif start is not None or end is not None:
            s = max(0, int(start or 0))
            e = total if end is None else min(total, int(end))
            count = len(edits or {}) + max(0, e - s)
        else:
            count = len(edits or {})
        return {"msg": f"updated {count} channel(s) in {name}", "delta": model.delta(name),
                "total_channels": total}

    def set_all(self, name: str, value: float = None, scale: float = None,
                freeze_grad: bool = True) -> dict:
        """Set or scale every channel of a live parameter in-place."""
        if scale is None and value is None:
            raise ValueError("param.set_all requires 'value' or 'scale'")
        res = self.set_channels(
            name, indices="all",
            value=None if value is None else float(value),
            scale=None if scale is None else float(scale),
            freeze_grad=freeze_grad,
        )
        verb = f"scaled all {res['total_channels']} channel(s) of {name} by {float(scale):g}" if scale is not None \
            else f"set all {res['total_channels']} channel(s) of {name} to {float(value):g}"
        return {**res, "msg": verb}

    def zero_all(self, name: str, freeze_grad: bool = True) -> dict:
        """Zero-ablate every channel of a live parameter in-place."""
        res = self.set_channels(name, indices="all", value=0.0, freeze_grad=freeze_grad)
        return {**res, "msg": f"zeroed all {res['total_channels']} channel(s) of {name}"}

    def scale(self, name: str, factor: float = 1.0, indices=None, start: int = None,
              end: int = None, freeze_grad: bool = True) -> dict:
        """Scale an entire parameter or a channel subset/range in-place."""
        if indices is None and start is None and end is None:
            return self.set_all(name, scale=float(factor), freeze_grad=freeze_grad)
        return self.set_channels(name, indices=indices, scale=float(factor),
                                 start=start, end=end, freeze_grad=freeze_grad)

    def model_map(self, max_blocks_per_param: int = env_variables.PARAM_MAP_MAX_BLOCKS) -> dict:
        """Compact per-layer / per-parameter channel norm blocks for Whole Model Cluster Map."""
        return _editor().model_channel_map(max_blocks=max_blocks_per_param)

    def ablate_top(self, name: str, k: int = 1, side: str = "in", freeze_grad: bool = True) -> dict:
        """Project out the top-k singular direction(s) of a 2D weight matrix in one server call."""
        res = _editor().ablate_top(name, k=int(k), side=side, freeze_grad=freeze_grad)
        return {"msg": f"ablated top-{k} ({side}) direction(s) from {name}", **res}

    def edit(self, name: str, value=0, freeze_grad: bool = True) -> dict:
        """Overwrite a parameter (a scalar broadcasts everywhere), optionally freezing it afterwards."""
        model = _editor()
        model.edit(name, value=torch.tensor(value) if isinstance(value, list) else value, freeze_grad=freeze_grad)
        return {"msg": f"{name} edited", "delta": model.delta(name)}

    def freeze(self, name: str, train=None) -> dict:
        """Zero the gradient of a parameter (values untouched), or of all but a mask."""
        _editor().freeze(name, train=None if train is None else torch.tensor(train))
        return {"msg": f"{name} frozen"}

    def freeze_many(self, names: list = None, unfreeze: bool = False) -> dict:
        """Batch freeze or restore a list of stable parameters (supports 'N' templates)."""
        editor = _editor()
        from matformer.utils.key_templates import expand_template
        expanded = expand_template(names or [], editor)
        if not expanded:
            raise ValueError("param.freeze_many needs at least one parameter name")
        fn = editor.restore if unfreeze else editor.freeze
        for name in expanded:
            fn(name)
        verb = "restored" if unfreeze else "frozen"
        return {"count": len(expanded), "action": verb, "names": expanded,
                "msg": f"{len(expanded)} parameter(s) {verb}"}

    def project_out(self, name: str, direction: list, side: str = "in",
                    freeze_grad: bool = True) -> dict:
        """Remove a direction or subspace from a weight matrix's input or output space."""
        model = _editor()
        vector = torch.tensor(direction)
        model.project_out(name, vector, side=side, freeze_grad=freeze_grad)
        return {"msg": f"direction removed from {name}",
                "leak": model.leak(name, vector, side=side), "delta": model.delta(name)}

    def directions(self, name: str, k: int = 5, side: str = "in", raw: bool = False,
                   effective: bool = False) -> dict:
        """Top-k singular directions of a 2D parameter: returns a concise Table (or raw vectors if raw=True)."""
        res = _editor().directions(name, k=int(k), side=side, with_stats=True, effective=parse_bool(effective))
        if raw:
            return {"directions": res["directions"].tolist(), "singular_values": res["singular_values"].tolist()}
        return Table(["rank", "singular_value", "variance_%", "dim", "top_channels"], res["rows"]).asdict()

    def leak(self, name: str, direction: list, side: str = "in") -> dict:
        """How much of the parameter's energy still lies along a direction (0 after a clean ablation)."""
        return {"leak": _editor().leak(name, torch.tensor(direction), side=side)}

    def delta(self, name: str) -> dict:
        """Relative change of one parameter compared to its backup: 0 when it was never edited."""
        return {"name": name, "delta": _editor().delta(name)}

    def restore(self, name: str = None) -> dict:
        """Undo edits and gradient hooks for one parameter, or for all of them."""
        _editor().restore(name)
        return {"msg": f"restored {name or 'every edited parameter'}"}


@registry.register_commands("steer", description="Steering: stored directions mounted on sockets")
class SteerCommands(MatformerCommands):
    namespace = "steer"
    views = {
        "list": {
            "path": "steering",
            "columns": ["id", "name", "socket", "alpha", "positions", "enabled", "dim"],
            "empty": "no steering hooks mounted",
        },
    }

    def list(self) -> dict:
        """Mounted steering hooks with live alpha, enabled state and positions."""
        try:
            model = _model()
        except RuntimeError:
            return {"steering": []}
        return {"steering": [Steering.describe(p) for p in model.find_plugin(cls=Steering, as_list=True)]}

    def set_alpha(self, id: str, alpha: float) -> dict:
        """Update steering intensity alpha on a mounted steering plugin live."""
        res = self.update(id, alpha=float(alpha))
        return {**res, "msg": f"{id}: alpha={res['alpha']:g}"}

    def update(self, id: str, alpha: float = None, enabled: bool = None,
               positions: str = None) -> dict:
        """Update alpha, enabled state or token positions of a mounted steering hook live."""
        found = _model().find_plugin(cls=Steering, id_or_socket=id, as_list=True)
        if not found:
            raise RuntimeError(f"no mounted steering plugin '{id}'")
        en = None if enabled in (None, "") else parse_bool(enabled)
        row = found[0].update(alpha=alpha, enabled=en, positions=positions)
        state = "on" if row["enabled"] else "off"
        return {**row, "msg": f"{id}: alpha={row['alpha']:g}, {state} ({row['positions']})"}

    def apply(self, vector: dict = None, socket=None, alpha: float = None,
              positions: str = "all", direction=None, direction_file: str = None,
              name: str = None, vectors: list = None) -> dict:
        """Mount one or more `steering` plugins on sockets (combining additively on shared sockets)."""
        model = _model()
        specs = [dict(item or {}) for item in vectors] if vectors else [
            {"vector": vector, "socket": socket, "alpha": alpha, "positions": positions,
             "direction": direction, "direction_file": direction_file, "name": name}
        ]
        metas, all_mounted, last_targets, last_alpha = [], [], [], None
        for spec in specs:
            raw_file = spec.get("direction_file")
            file_arg = resolve_path_str(self, raw_file) if isinstance(raw_file, str) and raw_file.strip() else None
            meta, targets, alpha_val, mounted = Steering.mount_from_spec(
                model, vector=spec.get("vector"), socket=spec.get("socket", socket),
                alpha=spec.get("alpha", alpha), positions=spec.get("positions", positions),
                direction=spec.get("direction"), direction_file=file_arg, name=spec.get("name", name),
            )
            metas.append(meta)
            all_mounted.extend(mounted)
            last_targets, last_alpha = targets, alpha_val
        rows = [Steering.describe(one) for one in all_mounted]
        if vectors:
            return {"vectors": metas, "mounted": rows}
        return {"vector": metas[0],
                "socket": last_targets if len(last_targets) > 1 else last_targets[0],
                "alpha": last_alpha, "mounted": rows}

    def clear(self) -> dict:
        """Unmount every steering plugin, leaving the weights and the other plugins untouched."""
        model = _model()
        plugins = list(model.find_plugin(cls=Steering, as_list=True))
        for p in plugins:
            model.detach(p.socket.address, p.name)
        return {"removed": [p.id for p in plugins]}
