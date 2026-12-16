import os
import warnings
from collections import namedtuple
from dataclasses import asdict
from pathlib import Path

import torch.nn as nn
from matformer.matformer_registry import registry          
from matformer.loading.utils import make_holder
from matformer.plugins.socket_mixin import SocketMixin   
from matformer.plugins.attachment_base import (
    align_module_to_owner,
    json_safe_value,
    match_key_patterns,
    resolve_unique_name,
    summarize_module_parameters,
)
from matformer.plugins.plugin_classes import Plugin, PluginConfig
from matformer.utils.presentations.progress import natural_sort_key
from fnmatch import fnmatchcase
class PluginManager:
    def init_plugins(self):
        self.plugins = {}
        self.disabled_plugins = {}
        self.available_plugins = {}
        self.index_sockets()
        self.mount_configured()
        for target, plugin_cfg in getattr(self.model, 'default_plugins', lambda: [])():
            self.attach(target, plugin_cfg) 
        self._native_plugins = set(self.plugins)

    def _ensure_plugin_catalogs(self):
        if not hasattr(self, "disabled_plugins"):
            self.disabled_plugins = {}
        if not hasattr(self, "available_plugins"):
            self.available_plugins = {}

    def plugin_origin(self, plugin) -> str:
        native = getattr(self, "_native_plugins", None)
        if native is None:
            return "model"
        pid = plugin if isinstance(plugin, str) else getattr(plugin, "id", None)
        return "model" if pid in native else "runtime"

    def temporary_plugins(self):
        return [plugin for plugin in self.plugins.values() if self.plugin_origin(plugin) == "runtime"]
    def index_sockets(self):
        found = {}
        for path, module in self.model.named_modules():
            for name, socket in getattr(module, "sockets", {}).items():
                socket.address = f"{path}.{name}".lstrip(".")
                found[socket.address] = socket
        self.sockets = {addr: found[addr] for addr in sorted(found, key=natural_sort_key)}

    def attach(self, pattern, plugin, config=None, at=None, name=None):
        sockets = self.find_socket(pattern)
        if not sockets:
            raise ValueError(f"No socket matches attach pattern '{pattern}'. The pattern is wrong, or the mounted "
                             f"kernels don't expose it (e.g. a non-interpretable MLP kernel has no 'hidden_act' socket: "
                             f"check the MATFORMER_MLP_* env vars). Available sockets (first 15): "
                             f"{sorted(self.sockets, key=natural_sort_key)[:15]}")
        return [self._mount(s, plugin=plugin, index=at, name=name, config=config) for s in sockets.values()]
    
    def _resolve_socket_address(self, address):
        """Resolve a saved plugin socket address across wrapper variants (e.g. 'encoder.layers.4.layer_output' <-> 'layers.4.layer_output')."""
        if not address:
            return None
        if address in self.sockets:
            return address
        for prefix in ("encoder.", "model."):
            if address.startswith(prefix):
                stripped = address[len(prefix):]
                if stripped in self.sockets:
                    return stripped
            else:
                prefixed = prefix + address
                if prefixed in self.sockets:
                    return prefixed
        tail_matches = [s for s in self.sockets if s.endswith("." + address) or address.endswith("." + s)]
        return tail_matches[0] if len(tail_matches) == 1 else None

    def mount_plugins(self, plugins, targets=None, name=None, config=None, only_first=False):
        patterns = [targets] if isinstance(targets, str) else list(targets or [])
        mounted, matched = [], set()
        for entry in plugins:
            raw_address = entry.get("address")
            if raw_address is None and len(patterns) == 1 and not any(c in patterns[0] for c in "*?["):
                raw_address = patterns[0]
            address = self._resolve_socket_address(raw_address)
            match_names = [a for a in (raw_address, address) if a]
            hits = [p for p in patterns if any(fnmatchcase(a, p) for a in match_names)]
            if patterns and not hits:
                continue
            matched.update(hits)
            if address is None:
                warnings.warn(f"No socket '{raw_address}' here: skipping "
                              f"{entry.get('name') or entry['type']} ({entry.get('source', 'source')})")
                continue
            cfg_cls = registry.get_definition("plugin", entry["type"])
            cfg = cfg_cls.from_dict({**entry.get("config", {}), **(config or {})})
            plugin = self._mount(self.sockets[address], cfg, entry.get("index"), name or entry.get("name"), init_weights=False)
            missing, unexpected = plugin.load(sd=entry["state_dict"])
            if missing or unexpected:
                warnings.warn(f"{plugin.id} loaded from {entry.get('source', 'source')} with "
                              f"missing={sorted(missing)} unexpected={unexpected}")
            if entry.get("source"):
                plugin._source = str(entry["source"])
            mounted.append(plugin)
            if only_first:
                break
        for pattern in set(patterns) - matched:
            warnings.warn(f"No plugin for '{pattern}' in this source (available: "
                          f"{sorted({e['address'] for e in plugins if e.get('address')}, key=natural_sort_key)})")
        return mounted

    def _mount(self, socket, plugin, index, name, config=None, init_weights=True):
        fresh = False
        if isinstance(plugin, PluginConfig) or (isinstance(plugin, type) and issubclass(plugin, PluginConfig)): #If it's a PluginConfig, it's instantiated
            plugin = plugin.instantiate(use_cache=False, model_config=self.config, cache=self.cache)
            fresh = True
        elif isinstance(plugin, type) and issubclass(plugin, Plugin):
            plugin = plugin(config=config, model_config=self.config, cache=self.cache)
            fresh = True
        elif isinstance(plugin, type) and issubclass(plugin, nn.Module):
            plugin = plugin()
            fresh = True
        elif not isinstance(plugin, nn.Module):
            raise Exception(f"Unmountable plugin: {plugin}")
        if fresh:
            plugin = align_module_to_owner(plugin, self, init_weights=init_weights)
        reg_kind = getattr(type(plugin), "name", None) or getattr(getattr(plugin, "config", None), "_matformer_variant", None)
        label = name or reg_kind or getattr(plugin, "name", None)
        assert label is not None, f"The plugin misses its kind. Please provide a name to the _mount function."
        plugin.kind = reg_kind or label
        taken = {getattr(component, "name", None) for component in socket.components}
        plugin.name = resolve_unique_name(label, taken)

        socket.add(plugin, index)
        plugin.socket = socket
        plugin._last_socket_address = socket.address
        plugin._last_index = plugin.index
        plugin.id = f"{socket.address}_{plugin.name}"
        if isinstance(plugin, nn.Module): # added to the model's state dict
            safe_name = str(plugin.name).replace(".", "_")
            plugin._key = f"{socket.name}_{safe_name}"            
            socket.owner.add_module(plugin._key, plugin)
            socket.owner.__dict__.setdefault("__instance_annotations__", {})[plugin._key] = \
                f"param_name:{socket.name}.{plugin.name}"      # keeps freeze-by-stable-name working
        self.plugins[plugin.id]=plugin 
        if getattr(plugin, "sockets", None):
            self.index_sockets()
        if hasattr(self, "invalidate_mappings"):
            self.invalidate_mappings()
        return plugin

    def mount_configured(self):
        if hasattr(self.configs,"plugin"):
            for plugin_cfg in self.configs.plugin.instances():
                if getattr(plugin_cfg, "path", None):
                    declared = {f: getattr(plugin_cfg, f) for f in getattr(plugin_cfg, "_explicit_fields", ())
                                if f not in ("path", "targets", "only_first", "name")}
                    self.mount_plugins(make_holder(plugin_cfg.path).get_plugins(),
                                       targets=plugin_cfg.targets, name=plugin_cfg.name,
                                       config=declared, only_first=getattr(plugin_cfg, "only_first", False))
                    continue
                targets=plugin_cfg.targets
                if targets is None:
                    continue 
                targets=[targets] if not isinstance(targets,list) else targets
                for target in targets:
                    if getattr(plugin_cfg, "only_first", False):
                        sockets = self.find_socket(target)
                        if not sockets:
                            continue
                        first = next(iter(sockets))
                        self.attach(first, plugin_cfg, name=plugin_cfg.name)
                    else:
                        self.attach(target, plugin_cfg, name=plugin_cfg.name)


    def find_socket(self, pattern="*"):
        if not hasattr(self, "sockets"):
            raise ValueError("Plugin Manager not initialised yet. Run init_plugins()")
        from matformer.utils.key_templates import expand_template
        return {k: self.sockets[k] for k in match_key_patterns(self.sockets, expand_template(pattern or "*", self))}
    
    def get_socket(self,socket_name):
        return self.sockets.get(socket_name)

    def find_plugin(self, pattern="*", *, cls=None, id_or_socket: str = None, as_list: bool = False):
        """Find mounted plugins by glob pattern, class, and/or exact plugin id or socket address."""
        patterns = [pattern] if isinstance(pattern, str) else list(pattern or ["*"])
        found = sorted(
            (
                p for p in self.plugins.values()
                if (cls is None or isinstance(p, cls))
                and any(fnmatchcase(str(getattr(p, "id", "")), pat) for pat in patterns)
            ),
            key=lambda p: natural_sort_key(str(getattr(p, "id", ""))),
        )
        if id_or_socket:
            by_id = [p for p in found if getattr(p, "id", None) == id_or_socket]
            found = by_id or [p for p in found if getattr(getattr(p, "socket", None), "address", None) == id_or_socket]
        if as_list:
            return found
        return found[0] if len(found) == 1 else found

    @staticmethod
    def discover_plugins(source: str, *, include_state_dict: bool = False,
                         map_location=None, require_exists: bool = False) -> list:
        """Discover saved Matformer plugins from a local file/folder or holder URI."""
        from matformer.loading.matformer_holder import MatformerCheckpointHolder
        src = str(source)
        if "://" not in src:
            if require_exists and not Path(src).exists():
                raise FileNotFoundError(f"Plugin path not found: '{source}'")
            return MatformerCheckpointHolder.scan_plugins(src, include_state_dict=include_state_dict)
        kw = {"map_location": map_location} if map_location is not None else {}
        holder = make_holder(src, **kw)
        return holder.get_plugins() if include_state_dict else holder.list_plugins()

    def load_plugins_from_source(self, source: str, *, targets=None, name: str = None,
                                 require_exists: bool = True) -> list:
        """Discover and mount pretrained plugins from a local file/folder or holder URI."""
        entries = self.discover_plugins(
            source, include_state_dict=True,
            map_location=getattr(self, "device", None), require_exists=require_exists,
        )
        if not entries:
            raise ValueError(f"'{source}' contains no saved Matformer plugins.")
        mounted = self.mount_plugins(entries, targets=targets, name=name)
        if not mounted:
            raise ValueError(f"No plugins from '{source}' matched any socket on the loaded model.")
        return mounted

    def add_first(self, pattern, plugin, config=None, at=None, name=None): return self.attach(pattern=pattern, plugin=plugin, config=config, at=0, name=name)
    def add_end(self, pattern, plugin, config=None, at=None, name=None):   return self.attach(pattern=pattern, plugin=plugin, config=config, at=-1, name=name)

    def detach(self, pattern, ref):
        for s in self.find_socket(pattern).values():
            self._unmount(s, ref)

    def replace(self, pattern, plugin, ref=0):
        for s in self.find_socket(pattern).values():
            i = s.index(ref)
            self._mount(s, plugin, i, None)          # new one goes in front of the old one
            self._unmount(s, i + 1)

    def swap(self, pattern, a, b):
        for s in self.find_socket(pattern).values(): s.swap(a, b)

    def reorder(self, pattern, order):
        for s in self.find_socket(pattern).values(): s.reorder(order)

    def inspect(self, pattern="*"):
        return {a: s.inspect() for a, s in self.find_socket(pattern).items()}

    def all_plugin_params(self):
        params = []
        for p in self.plugins.values():
            if hasattr(p, "parameters"):
                params.extend(p.parameters())
        return params

    def reset_visits(self):                          # once per forward
        for m in self.model.modules():
            for s in getattr(m, "sockets", {}).values():
                s.visits = 0

    def _unmount(self, sock, ref):
        plugin=None
        try:
            plugin = sock.remove(ref)
            if getattr(plugin, "_key", None) and hasattr(sock.owner, plugin._key):
                delattr(sock.owner, plugin._key)
                sock.owner.__dict__.get("__instance_annotations__", {}).pop(plugin._key, None)
            self.plugins.pop(getattr(plugin, "id", None), None)
            if plugin is not None:
                plugin.socket = None
            if hasattr(self, "invalidate_mappings"):
                self.invalidate_mappings()
        except IndexError:
            print(f"No plugins at socket {sock}")
        return plugin

    def disable_plugin(self, plugin_id: str):
        """Detach a mounted plugin from the model graph while keeping it ready for re-mounting."""
        self._ensure_plugin_catalogs()
        if plugin_id in self.disabled_plugins:
            return self.disabled_plugins[plugin_id]
        plugin = self.plugins.get(plugin_id)
        if plugin is None:
            raise KeyError(f"No active mounted plugin '{plugin_id}'")
        sock = plugin.socket
        addr = getattr(sock, "address", None) or getattr(plugin, "_last_socket_address", None)
        idx = plugin.index
        origin = self.plugin_origin(plugin)
        source = getattr(plugin, "_source", None)
        if sock is not None:
            self._unmount(sock, plugin.name)
        else:
            self.plugins.pop(plugin_id, None)
        plugin._last_socket_address = addr
        plugin._last_index = idx
        record = {
            "id": plugin_id,
            "plugin": plugin,
            "address": addr,
            "index": idx,
            "name": getattr(plugin, "name", None),
            "kind": getattr(plugin, "kind", None),
            "origin": origin,
            "source": source,
        }
        self.disabled_plugins[plugin_id] = record
        return record

    def enable_plugin(self, plugin_id: str, targets=None, name: str = None):
        """Re-mount a disabled plugin, or lazily load and mount an imported available plugin."""
        self._ensure_plugin_catalogs()
        if plugin_id in self.plugins:
            plug = self.plugins[plugin_id]
            if hasattr(plug, "enabled"):
                plug.enabled = True
            return plug
        if plugin_id in self.disabled_plugins:
            rec = self.disabled_plugins.pop(plugin_id)
            plug = rec["plugin"]
            raw_addr = targets if isinstance(targets, str) and targets else rec.get("address")
            addr = self._resolve_socket_address(raw_addr)
            if addr is None:
                self.disabled_plugins[plugin_id] = rec
                raise ValueError(f"Socket '{raw_addr}' not found on loaded model for plugin '{plugin_id}'.")
            sock = self.sockets[addr]
            idx = rec.get("index")
            if idx is not None:
                idx = max(0, min(int(idx), len(sock.components)))
            mounted = self._mount(sock, plug, idx, name or rec.get("name"), init_weights=False)
            if rec.get("source"):
                mounted._source = rec["source"]
            if hasattr(mounted, "enabled"):
                mounted.enabled = True
            return mounted
        if plugin_id in self.available_plugins:
            entry = dict(self.available_plugins[plugin_id])
            source = entry.get("source") or entry.get("holder_path")
            if not source:
                raise ValueError(f"Available plugin '{plugin_id}' has no source path.")
            loaded_entries = self.discover_plugins(
                str(source), include_state_dict=True, map_location=getattr(self, "device", None),
            )
            if not loaded_entries:
                raise ValueError(f"No plugin weights found at '{source}'.")
            target_spec = targets or entry.get("resolved_address") or entry.get("address")
            mounted = self.mount_plugins(
                loaded_entries,
                targets=target_spec if targets else None,
                name=name or entry.get("name"),
                only_first=True,
            )
            if not mounted:
                raise ValueError(
                    f"Plugin '{plugin_id}' (socket '{target_spec}') could not match any socket on the loaded model."
                )
            self.available_plugins.pop(plugin_id, None)
            plug = mounted[0]
            plug._source = str(source)
            return plug
        raise KeyError(f"Unknown plugin '{plugin_id}'")

    def remove_plugin(self, plugin_id: str) -> str:
        """Permanently detach/remove a plugin whether active, disabled, or available."""
        self._ensure_plugin_catalogs()
        if plugin_id in self.plugins:
            plug = self.plugins[plugin_id]
            if plug.socket is not None:
                self._unmount(plug.socket, plug.name)
            else:
                self.plugins.pop(plugin_id, None)
            return f"{plugin_id} unmounted"
        if plugin_id in self.disabled_plugins:
            self.disabled_plugins.pop(plugin_id, None)
            return f"{plugin_id} removed"
        if plugin_id in self.available_plugins:
            self.available_plugins.pop(plugin_id, None)
            return f"{plugin_id} removed from available plugins"
        raise KeyError(f"No plugin '{plugin_id}'")

    def register_available_plugins(self, entries: list, holder_path: str = "") -> list:
        """Register discovered plugins (from a CheckpointHolder or folder) in unmounted 'available' state."""
        self._ensure_plugin_catalogs()
        existing_sources = {
            getattr(p, "_source", None) for p in self.plugins.values()
        } | {
            rec.get("source") for rec in self.disabled_plugins.values()
        } | {
            rec.get("source") for rec in self.available_plugins.values()
        }
        added = []
        for entry in entries or []:
            src = str(entry.get("source") or holder_path or "")
            if src and src in existing_sources:
                continue
            raw_addr = entry.get("address")
            resolved_addr = self._resolve_socket_address(raw_addr) if raw_addr else None
            kind = entry.get("type") or entry.get("plugin_kind") or "plugin"
            base_name = entry.get("name") or kind
            addr_label = resolved_addr or raw_addr or Path(src).stem or "unassigned"
            base_id = f"{addr_label}_{base_name}"
            pid = resolve_unique_name(base_id, (*self.plugins, *self.disabled_plugins, *self.available_plugins))
            rec = {
                "id": pid,
                "type": kind,
                "kind": kind,
                "name": base_name,
                "address": raw_addr,
                "resolved_address": resolved_addr,
                "index": entry.get("index"),
                "config": dict(entry.get("config") or {}),
                "source": src,
                "holder_path": str(holder_path or src),
            }
            self.available_plugins[pid] = rec
            if src:
                existing_sources.add(src)
            added.append(rec)
        return added

    @staticmethod
    def _plugin_row(pid: str, *, state: str, socket: str, kind: str, cls_name: str,
                    name: str, origin: str, source: str = "", role: str = "",
                    is_classifier: bool = False, plugin=None) -> dict:
        is_mounted = state in ("active", "muted")
        is_active = state == "active"
        row = {
            "id": pid, "state": state, "active": is_active,
            "is_mounted": is_mounted, "is_disabled": state == "disabled",
            "is_available": state == "available",
            "can_enable": not is_active, "can_disable": is_mounted,
            "socket": socket or "", "kind": kind, "role": role,
            "is_classifier": is_classifier, "class": cls_name,
            "name": name or "", "origin": origin, "source": source or "",
        }
        if is_mounted and plugin is not None and hasattr(plugin, "runtime_summary"):
            st = plugin.runtime_summary().get("steering")
            if isinstance(st, dict):
                row.update(alpha=st["alpha"], positions=st["positions"],
                           enabled=st["enabled"], dim=st["direction_dim"])
        return row

    def list_plugins(self) -> list[dict]:
        """List all plugins on the model (active, muted, disabled, and imported-available)."""
        from matformer.transformer_blocks.models.classification_models import ClassificationPlugin
        self._ensure_plugin_catalogs()
        rows = []
        for plugin in sorted(self.plugins.values(), key=lambda p: natural_sort_key(p.id)):
            is_clf = isinstance(plugin, ClassificationPlugin)
            role = (
                "probe" if getattr(plugin.config, "as_probe", False)
                else ("ACTIVE (early exit)" if getattr(plugin.config, "early_exit", False) else "ACTIVE")
            ) if is_clf else ""
            is_active = bool(getattr(plugin, "enabled", True))
            rows.append(self._plugin_row(
                plugin.id, state="active" if is_active else "muted",
                socket=getattr(getattr(plugin, "socket", None), "address", ""),
                kind=getattr(plugin, "kind", ""), cls_name=type(plugin).__name__,
                name=getattr(plugin, "name", ""), origin=self.plugin_origin(plugin),
                source=getattr(plugin, "_source", "") or "", role=role,
                is_classifier=is_clf, plugin=plugin,
            ))
        for pid, rec in sorted(self.disabled_plugins.items(), key=lambda kv: natural_sort_key(kv[0])):
            plugin = rec["plugin"]
            rows.append(self._plugin_row(
                pid, state="disabled", socket=rec.get("address") or "",
                kind=rec.get("kind") or getattr(plugin, "kind", ""),
                cls_name=type(plugin).__name__, name=rec.get("name") or getattr(plugin, "name", ""),
                origin=rec.get("origin") or "runtime", source=rec.get("source") or "",
                role="probe (disabled)" if isinstance(plugin, ClassificationPlugin) else "",
            ))
        for pid, rec in sorted(self.available_plugins.items(), key=lambda kv: natural_sort_key(kv[0])):
            kind = rec.get("kind") or rec.get("type") or ""
            rows.append(self._plugin_row(
                pid, state="available",
                socket=rec.get("resolved_address") or rec.get("address") or "",
                kind=kind, cls_name=kind, name=rec.get("name") or kind,
                origin="imported", source=rec.get("source") or "",
            ))
        return rows

    @staticmethod
    def _build_properties(pid: str, *, name, kind, state: str, origin: str, address,
                          index=None, source=None, plugin=None, extra: dict = None,
                          config: dict = None) -> dict:
        data = {
            "id": pid, "name": name, "plugin_kind": kind, "state": state,
            "origin": origin, "address": address,
            "index": index if index is not None else 0,
        }
        if plugin is not None:
            data["class"] = type(plugin).__name__
        if source:
            data["source"] = source
        if extra:
            data.update(extra)
        if plugin is not None:
            params_info = summarize_module_parameters(plugin, include_tensors=True)
            if params_info:
                data["parameters"] = params_info
            if hasattr(plugin, "runtime_summary"):
                data.update(plugin.runtime_summary())
            if getattr(plugin, "sockets", None):
                data["sockets"] = sorted(plugin.sockets.keys(), key=natural_sort_key)
            data["plugin_config"] = (
                plugin.config_dict() if hasattr(plugin, "config_dict")
                else json_safe_value(getattr(plugin, "config", None) or {})
            )
        else:
            data["plugin_config"] = json_safe_value(config or {})
        return data

    def plugin_properties(self, plugin_id: str) -> dict:
        """Dynamic inspection of one plugin (active, disabled, or available), including config & parameters."""
        self._ensure_plugin_catalogs()
        if plugin_id in self.plugins:
            plugin = self.plugins[plugin_id]
            state = "active" if bool(getattr(plugin, "enabled", True)) else "muted"
            return self._build_properties(
                plugin.id, name=getattr(plugin, "name", None), kind=getattr(plugin, "kind", None),
                state=state, origin=self.plugin_origin(plugin),
                address=getattr(getattr(plugin, "socket", None), "address", None),
                index=getattr(plugin, "index", None), source=getattr(plugin, "_source", None),
                plugin=plugin,
            )
        if plugin_id in self.disabled_plugins:
            rec = self.disabled_plugins[plugin_id]
            return self._build_properties(
                plugin_id, name=rec.get("name"), kind=rec.get("kind"), state="disabled",
                origin=rec.get("origin") or "runtime", address=rec.get("address"),
                index=rec.get("index"), source=rec.get("source"), plugin=rec["plugin"],
            )
        if plugin_id in self.available_plugins:
            rec = self.available_plugins[plugin_id]
            return self._build_properties(
                plugin_id, name=rec.get("name"), kind=rec.get("kind") or rec.get("type"),
                state="available (not mounted)", origin="imported", address=rec.get("address"),
                index=rec.get("index"), config=rec.get("config"),
                extra={"resolved_socket": rec.get("resolved_address"), "source": rec.get("source")},
            )
        raise KeyError(f"no plugin '{plugin_id}'")
