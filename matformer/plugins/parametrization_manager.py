from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional
import warnings

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as P

from matformer.matformer_registry import registry
from matformer.plugins.attachment_base import (
    align_module_to_owner,
    match_key_patterns,
    resolve_unique_name,
    summarize_module_parameters,
)
from matformer.plugins.parametrization_classes import (
    FunctionParametrization,
    Parametrization,
    ParametrizationConfig,
    get_target_tensor,
    matches_target_types,
)
from matformer.utils.key_templates import expand_template
from matformer.utils.presentations.progress import natural_sort_key
from matformer.utils.presentations.table import Table


class ParametrizationManager:
    """Symmetrical counterpart to PluginManager for weight-space PyTorch parametrizations."""

    def _param_root(self) -> nn.Module:
        return getattr(self, "model", self)

    def init_parametrizations(self) -> None:
        self.parametrizations: dict[str, dict[str, Parametrization]] = {}
        self._native_parametrizations: set[str] = set()
        self.mount_configured_parametrizations()
        self._native_parametrizations = set(self.parametrizations)

    def _ensure_parametrizations(self) -> None:
        if not hasattr(self, "parametrizations"):
            self.parametrizations = {}
        if not hasattr(self, "_native_parametrizations"):
            self._native_parametrizations = set()

    def _resolve_parametrization_cls(self, spec):
        if isinstance(spec, ParametrizationConfig):
            variant = getattr(spec, "_matformer_variant", None)
            return registry.get_class("parametrization", variant) if variant else None
        if isinstance(spec, type) and issubclass(spec, Parametrization):
            return spec
        if isinstance(spec, str):
            return registry.get_class("parametrization", spec)
        return None

    def find_parametrization_targets(
        self,
        pattern="*",
        *,
        parametrization_cls=None,
        param_names=None,
        module_types=None,
    ) -> dict[str, tuple[nn.Module, str]]:
        """Resolve module or parameter globs (or `.N.` templates) to `{stable_param_key: (module, raw_param)}`."""
        root = self._param_root()
        if param_names is None:
            pnames = getattr(parametrization_cls, "default_param_names", ("weight",))
        else:
            pnames = (param_names,) if isinstance(param_names, str) else tuple(param_names)

        candidates: dict[str, tuple[str, nn.Module, str]] = {}
        for stable_mod, (_actual_mod, mod) in root._module_mappings.items():
            if not stable_mod or isinstance(mod, Parametrization):
                continue
            if module_types == "*":
                type_ok = True
            elif module_types is not None:
                raw_types = [module_types] if isinstance(module_types, str) else module_types
                parsed = tuple(tuple(t) if isinstance(t, (list, tuple)) else (t, "*") for t in raw_types)
                type_ok = matches_target_types(mod, parsed)
            elif parametrization_cls is not None and hasattr(parametrization_cls, "supports_module"):
                type_ok = None
            else:
                type_ok = True
            if type_ok is False:
                continue

            mod_pnames = getattr(mod, "_params_names", {})
            for pname in pnames:
                if type_ok is None:
                    if not parametrization_cls.supports_module(mod, pname):
                        continue
                else:
                    try:
                        get_target_tensor(mod, pname)
                    except (AttributeError, NotImplementedError):
                        continue
                stable_pname = mod_pnames.get(pname, pname)
                candidates[f"{stable_mod}.{stable_pname}"] = (stable_mod, mod, pname)

        patterns = expand_template(pattern or "*", self)
        matched_keys = set(match_key_patterns(candidates.keys(), patterns))
        mod_to_pkeys: dict[str, list[str]] = {}
        for pkey, (smod, _, _) in candidates.items():
            mod_to_pkeys.setdefault(smod, []).append(pkey)
        for smod in match_key_patterns(mod_to_pkeys.keys(), patterns):
            matched_keys.update(mod_to_pkeys[smod])

        result: dict[str, tuple[nn.Module, str]] = {}
        seen_tensors: dict[int, str] = {}
        for pkey in sorted(matched_keys, key=natural_sort_key):
            _, mod, pname = candidates[pkey]
            tid = id(get_target_tensor(mod, pname))
            if tid in seen_tensors:
                warnings.warn(
                    f"Skipping tied parameter '{pkey}' (shares tensor with '{seen_tensors[tid]}'). "
                    "Parametrizing tied weights independently would untie them."
                )
                continue
            seen_tensors[tid] = pkey
            result[pkey] = (mod, pname)
        return result

    def _instantiate_parametrization(self, spec, target_module, param_name, config=None):
        kw = {"target_module": target_module, "param_name": param_name,
              "model_config": getattr(self, "config", None), "cache": getattr(self, "cache", None)}
        if isinstance(spec, ParametrizationConfig):
            return spec.instantiate(use_cache=False, **kw)
        if isinstance(spec, type) and issubclass(spec, Parametrization):
            return spec(config=config, **kw)
        if isinstance(spec, str):
            return registry.create("parametrization", spec, config=config, **kw)
        if callable(spec):
            return spec(target_module, param_name)
        raise TypeError(f"Unmountable parametrization spec: {spec!r}")

    def parametrize(
        self,
        pattern,
        parametrization,
        *,
        config=None,
        name: Optional[str] = None,
        param_names=None,
        module_types=None,
        init_weights: bool = True,
        enabled: bool = True,
    ) -> list[Parametrization]:
        """Attach a named group of parametrizations to all matching targets."""
        self._ensure_parametrizations()
        p_cls = self._resolve_parametrization_cls(parametrization)
        if isinstance(parametrization, ParametrizationConfig):
            param_names = param_names if param_names is not None else parametrization.param_names
            module_types = module_types if module_types is not None else parametrization.module_types
            name = name or parametrization.name
            enabled = parametrization.enabled

        targets = self.find_parametrization_targets(
            pattern, parametrization_cls=p_cls, param_names=param_names, module_types=module_types
        )
        if not targets:
            raise ValueError(f"No parametrization targets match pattern {pattern!r}.")

        raw_kind = (
            getattr(parametrization, "_matformer_variant", None)
            or getattr(p_cls, "_parametrization_name", None)
            or (parametrization if isinstance(parametrization, str) else None)
            or "parametrization"
        )
        group_name = resolve_unique_name(name or raw_kind, self.parametrizations)

        mounted: list[Parametrization] = []
        group_map: dict[str, Parametrization] = {}
        try:
            for target_key, (mod, pname) in targets.items():
                p_mod = self._instantiate_parametrization(parametrization, mod, pname, config=config)
                p_mod.kind = getattr(type(p_mod), "_parametrization_name", None) or raw_kind
                p_mod.name = group_name
                p_mod.target_address = target_key
                p_mod.id = f"{target_key}:{group_name}"
                p_mod.enabled = bool(enabled)

                p_mod = align_module_to_owner(p_mod, mod, fallback=self, init_weights=init_weights)
                if hasattr(p_mod, "right_inverse"):
                    with torch.no_grad():
                        inv = p_mod.right_inverse(get_target_tensor(mod, pname))
                    if isinstance(inv, (tuple, list)) and len(inv) != 1:
                        raise NotImplementedError(
                            f"Multi-tensor parametrization '{p_mod.kind}' on '{target_key}' is not supported."
                        )
                P.register_parametrization(mod, pname, p_mod)

                if not getattr(mod.parametrizations[pname], "is_tensor", False):
                    P.remove_parametrizations(mod, pname, leave_parametrized=True)
                    raise NotImplementedError(
                        f"Multi-tensor parametrization '{p_mod.kind}' on '{target_key}' is not supported."
                    )
                group_map[target_key] = p_mod
                mounted.append(p_mod)
        except Exception:
            for prev in mounted:
                self._unmount_one(prev.target_module, prev.param_name, prev, merge=False)
            if hasattr(self, "invalidate_mappings"):
                self.invalidate_mappings()
            raise

        self.parametrizations[group_name] = group_map
        if hasattr(self, "invalidate_mappings"):
            self.invalidate_mappings()
        return mounted

    def _unmount_one(self, mod: nn.Module, param_name: str, target_p: Parametrization, *, merge: bool = False):
        p_dict = getattr(mod, "parametrizations", None)
        if p_dict is None or param_name not in p_dict:
            return
        plist = p_dict[param_name]
        remaining = [p for p in plist if p is not target_p]
        if not remaining:
            P.remove_parametrizations(mod, param_name, leave_parametrized=merge)
            return
        idx = next((i for i, p in enumerate(plist) if p is target_p), None)
        if merge and idx != 0:
            raise ValueError(
                f"Cannot merge non-innermost parametrization '{target_p.name}' at index {idx} "
                f"on '{target_p.target_address}'. Merge all parametrizations or remove outer ones first."
            )
        with torch.no_grad():
            baked = target_p(plist.original) if merge else plist.original.clone()
        P.remove_parametrizations(mod, param_name, leave_parametrized=False)
        with torch.no_grad():
            getattr(mod, param_name).copy_(baked)
        for p in remaining:
            P.register_parametrization(mod, param_name, p, unsafe=True)

    def remove_parametrization(self, name: Optional[str] = None, *, merge: bool = False, targets=None) -> int:
        """Remove (or bake/merge into base weights) one named group, or all groups when `name=None`."""
        self._ensure_parametrizations()
        if name is None:
            if not self.parametrizations:
                return 0
            if targets is None:
                seen_pairs, count = set(), 0
                for grp in list(self.parametrizations.values()):
                    for p in grp.values():
                        count += 1
                        pair = (id(p.target_module), p.param_name)
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            if p.param_name in getattr(p.target_module, "parametrizations", {}):
                                P.remove_parametrizations(p.target_module, p.param_name, leave_parametrized=merge)
                self.parametrizations.clear()
                if hasattr(self, "invalidate_mappings"):
                    self.invalidate_mappings()
                return count
            return sum(self.remove_parametrization(g, merge=merge, targets=targets) for g in list(self.parametrizations))

        if name not in self.parametrizations:
            raise KeyError(f"Unknown parametrization group '{name}'. Available: {sorted(self.parametrizations)}")
        group = self.parametrizations[name]
        keys = match_key_patterns(group.keys(), targets) if targets else list(group.keys())
        for k in keys:
            p = group.pop(k)
            self._unmount_one(p.target_module, p.param_name, p, merge=merge)
        if not group:
            self.parametrizations.pop(name, None)
        if hasattr(self, "invalidate_mappings"):
            self.invalidate_mappings()
        return len(keys)

    def merge_parametrization(self, name: Optional[str] = None, *, targets=None) -> int:
        """Bake one (or all) parametrization group(s) permanently into the base weights."""
        return self.remove_parametrization(name, merge=True, targets=targets)

    def enable_parametrization(self, name: str, enabled: bool = True) -> None:
        self._ensure_parametrizations()
        if name not in self.parametrizations:
            raise KeyError(f"Unknown parametrization group '{name}'.")
        for p in self.parametrizations[name].values():
            p.enable() if enabled else p.disable()

    def disable_parametrization(self, name: str) -> None:
        self.enable_parametrization(name, enabled=False)

    def save_parametrization(self, name: Optional[str] = None, path: str = "") -> str:
        """Save a named parametrization group as a self-contained remountable `.pt` bundle."""
        self._ensure_parametrizations()
        if name is None:
            if len(self.parametrizations) != 1:
                raise ValueError(f"Specify parametrization name. Available: {sorted(self.parametrizations)}")
            name = next(iter(self.parametrizations))
        if name not in self.parametrizations or not self.parametrizations[name]:
            raise KeyError(f"Unknown or empty parametrization group '{name}'.")
        group = self.parametrizations[name]
        first = next(iter(group.values()))
        out_path = str(Path(path).expanduser().resolve())
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "matformer_parametrization",
                "version": 1,
                "parametrization_kind": first.kind,
                "name": name,
                "parametrization_config": first.config_dict(),
                "entries": [group[k].to_entry_dict() for k in sorted(group, key=natural_sort_key)],
            },
            out_path,
        )
        return out_path

    def mount_parametrization_bundle(
        self,
        bundle: dict,
        *,
        name: Optional[str] = None,
        targets=None,
        config_overrides: Optional[dict] = None,
        source: Optional[str] = None,
    ) -> list[Parametrization]:
        if bundle.get("format") != "matformer_parametrization":
            raise ValueError(f"'{source or '<bundle>'}' is not a Matformer parametrization bundle.")
        kind = bundle["parametrization_kind"]
        cfg_cls = registry.get_definition("parametrization", kind)
        raw_cfg = {**(bundle.get("parametrization_config") or {}), **(config_overrides or {})}
        raw_cfg.pop("type", None)
        cfg = cfg_cls.from_dict(raw_cfg)

        entries = bundle.get("entries") or []
        if targets is not None:
            wanted = set(match_key_patterns([e["target"] for e in entries], targets))
            entries = [e for e in entries if e["target"] in wanted]
        if not entries:
            raise ValueError(f"No parametrization entries matched targets={targets!r}.")

        mounted = self.parametrize(
            [e["target"] for e in entries], cfg,
            name=name or bundle.get("name") or kind, init_weights=False,
        )
        by_target = {p.target_address: p for p in mounted}
        for entry in entries:
            p = by_target.get(entry["target"])
            if p is None:
                warnings.warn(f"Target '{entry['target']}' not found on model; skipping.")
                continue
            missing, unexpected = p.load(sd=entry["state_dict"])
            if missing or unexpected:
                warnings.warn(f"{p.id} loaded with missing={sorted(missing)} unexpected={unexpected}")
            if source:
                p._source = str(source)
        return mounted

    def load_parametrization(
        self,
        path: str,
        *,
        name: Optional[str] = None,
        targets=None,
        config_overrides: Optional[dict] = None,
    ) -> list[Parametrization]:
        """Load a saved `.pt` bundle (or folder of bundles) and remount by stable target keys."""
        p = Path(path).expanduser()
        if p.is_dir():
            mounted = []
            for f in sorted(p.rglob("*.pt")):
                blob = torch.load(f, map_location="cpu", weights_only=False)
                if isinstance(blob, dict) and blob.get("format") == "matformer_parametrization":
                    mounted.extend(self.mount_parametrization_bundle(
                        blob, name=name, targets=targets, config_overrides=config_overrides, source=str(f)
                    ))
            if not mounted:
                raise ValueError(f"No Matformer parametrization bundles found in '{path}'.")
            return mounted
        bundle = torch.load(p, map_location="cpu", weights_only=False)
        return self.mount_parametrization_bundle(
            bundle, name=name, targets=targets, config_overrides=config_overrides, source=str(p)
        )

    def mount_configured_parametrizations(self) -> None:
        if not hasattr(getattr(self, "configs", None), "parametrization"):
            return
        for p_cfg in self.configs.parametrization.instances():
            if getattr(p_cfg, "path", None):
                overrides = {
                    f: getattr(p_cfg, f)
                    for f in getattr(p_cfg, "_explicit_fields", ())
                    if f not in ("path", "targets", "name", "param_names", "module_types")
                }
                self.load_parametrization(
                    p_cfg.path, name=p_cfg.name, targets=p_cfg.targets, config_overrides=overrides
                )
            elif p_cfg.targets is not None:
                self.parametrize(p_cfg.targets, p_cfg, name=p_cfg.name)

    def all_parametrization_params(self, name: Optional[str] = None) -> list[nn.Parameter]:
        self._ensure_parametrizations()
        groups = [self.parametrizations[name]] if name is not None else self.parametrizations.values()
        return [p for grp in groups for mod in grp.values() for p in mod.parameters()]

    def list_parametrizations(self) -> list[dict]:
        self._ensure_parametrizations()
        rows = []
        for gname in sorted(self.parametrizations, key=natural_sort_key):
            grp = self.parametrizations[gname]
            if not grp:
                continue
            mods = list(grp.values())
            first = mods[0]
            all_params = [p for m in mods for p in m.parameters()]
            total = sum(int(p.numel()) for p in all_params)
            trainable = sum(int(p.numel()) for p in all_params if p.requires_grad)
            n_enabled = sum(1 for m in mods if m.enabled)
            rows.append({
                "name": gname, "kind": first.kind, "class": type(first).__name__,
                "targets": len(mods), "enabled": n_enabled == len(mods), "enabled_count": n_enabled,
                "total_params": total, "trainable_params": trainable,
                "origin": "model" if gname in self._native_parametrizations else "runtime",
                "source": getattr(first, "_source", "") or "",
            })
        return rows

    def parametrization_properties(self, name: str) -> dict:
        self._ensure_parametrizations()
        if name not in self.parametrizations:
            raise KeyError(f"Unknown parametrization group '{name}'.")
        grp = self.parametrizations[name]
        first = next(iter(grp.values()))
        return {
            "name": name, "kind": first.kind, "class": type(first).__name__,
            "config": first.config_dict(),
            "targets": {
                k: {
                    "id": m.id, "enabled": m.enabled, "index": m.index,
                    "parameters": summarize_module_parameters(m, include_tensors=True),
                    **m.runtime_summary(),
                }
                for k, m in sorted(grp.items(), key=lambda kv: natural_sort_key(kv[0]))
            },
        }

    # ── Weight-space mechanistic interpretability sugars ─────────────────────

    @contextmanager
    def without_parametrizations(self, names=None):
        """Temporarily disable selected (or all) parametrization groups and restore on exit."""
        self._ensure_parametrizations()
        selected = list(self.parametrizations) if names is None else ([names] if isinstance(names, str) else list(names))
        prev = [(p, p.enabled) for g in selected if g in self.parametrizations for p in self.parametrizations[g].values()]
        for p, _ in prev:
            p.disable()
        try:
            yield self
        finally:
            for p, was_enabled in prev:
                p.enable() if was_enabled else p.disable()

    @contextmanager
    def weight_hook(self, pattern, fn: Callable, *, name: str = "_weight_hook",
                    param_names=None, module_types="*"):
        """Mount a temporary weight-space callable `fn(W) -> W'` on matching weights; cleanly unmount on exit."""
        mounted = self.parametrize(
            pattern,
            lambda mod, pname: FunctionParametrization(fn, mod, pname, model_config=getattr(self, "config", None), cache=getattr(self, "cache", None)),
            name=name, param_names=param_names, module_types=module_types, init_weights=False,
        )
        group_name = mounted[0].name
        try:
            yield mounted
        finally:
            if group_name in self.parametrizations:
                self.remove_parametrization(group_name, merge=False)

    @torch.no_grad()
    def parametrization_report(self, name: Optional[str] = None, top_k_sv: int = 3) -> Table:
        """Per-target weight-space perturbation analysis (base/delta norms, relative update, effective rank, top SVs)."""
        self._ensure_parametrizations()
        groups = [name] if name is not None else sorted(self.parametrizations, key=natural_sort_key)
        rows = []
        for gname in groups:
            if gname not in self.parametrizations:
                raise KeyError(f"Unknown parametrization group '{gname}'.")
            for tkey, p in sorted(self.parametrizations[gname].items(), key=lambda kv: natural_sort_key(kv[0])):
                base = get_target_tensor(p.target_module, p.param_name).detach().float()
                base_norm = float(base.norm().item())
                if hasattr(p, "singular_values"):
                    sv = p.singular_values().detach().float()
                    delta_norm = float(sv.norm().item())
                else:
                    d = p.delta(base).detach().float()
                    delta_norm = float(d.norm().item())
                    sv = torch.linalg.svdvals(d) if d.ndim == 2 else torch.tensor([delta_norm])
                sv_pos = sv[sv > 1e-12]
                if sv_pos.numel() > 0:
                    probs = (sv_pos ** 2) / (sv_pos ** 2).sum()
                    eff_rank = float(torch.exp(-(probs * probs.log()).sum()).item())
                else:
                    eff_rank = 0.0
                top_sv = ", ".join(f"{v:.4g}" for v in sv[:max(1, int(top_k_sv))].tolist())
                rows.append({
                    "group": gname, "target": tkey, "enabled": p.enabled,
                    "base_norm": round(base_norm, 4), "delta_norm": round(delta_norm, 4),
                    "rel_delta": round(delta_norm / max(base_norm, 1e-12), 6),
                    "eff_rank": round(eff_rank, 2), "top_sv": top_sv,
                })
        return Table(["group", "target", "enabled", "base_norm", "delta_norm", "rel_delta", "eff_rank", "top_sv"], rows)

    @torch.no_grad()
    def compare_parametrizations(self, name_a: str, name_b: str) -> Table:
        """Compare weight-space updates of two parametrization groups across shared targets (cosine similarity, norm ratio)."""
        self._ensure_parametrizations()
        for n in (name_a, name_b):
            if n not in self.parametrizations:
                raise KeyError(f"Unknown parametrization group '{n}'.")
        grp_a, grp_b = self.parametrizations[name_a], self.parametrizations[name_b]
        shared = sorted(set(grp_a) & set(grp_b), key=natural_sort_key)
        rows = []
        for tkey in shared:
            da = grp_a[tkey].delta().detach().float().reshape(-1)
            db = grp_b[tkey].delta().detach().float().reshape(-1)
            na, nb = float(da.norm().item()), float(db.norm().item())
            cos = float((da @ db).item() / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
            rows.append({
                "target": tkey,
                "norm_a": round(na, 4), "norm_b": round(nb, 4),
                "norm_ratio": round(na / max(nb, 1e-12), 4),
                "cosine": round(cos, 4),
            })
        return Table(["target", "norm_a", "norm_b", "norm_ratio", "cosine"], rows)
