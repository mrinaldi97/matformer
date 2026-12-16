# matformer/matformer_module.py
from matformer.matformer_registry import registry
import torch
import torch.nn as nn
from typing import Optional
from itertools import chain
from fnmatch import fnmatch
from matformer.plugins.socket_mixin import SocketMixin

class ParametersRenamer:
    def invalidate_mappings(self):
        for m in self.modules() if isinstance(self, nn.Module) else (self,):
            m.__dict__.pop("_parameters_mappings", None)
            m.__dict__.pop("_module_mappings_cache", None)

    @property
    def _mappings(self): 
        if not hasattr(self, '_parameters_mappings'):
            self._parameters_mappings = {}
            self._scan_tree(self, "", "")
        return self._parameters_mappings
    
    @staticmethod
    def _module_annotations(module):
        anns = {}
        for cls in reversed(module.__class__.__mro__):
            anns.update(getattr(cls, '__annotations__', {}))
        anns.update(getattr(module, '__instance_annotations__', {}))
        return anns

    @staticmethod
    def _iter_parametrizations(module, p_dict, stable_prefix, actual_prefix):
        p_names = getattr(module, '_params_names', {})
        for pname, plist in p_dict.items():
            if not getattr(plist, 'is_tensor', False):
                raise NotImplementedError(
                    f"Multi-tensor parametrization on {type(module).__name__}.{pname} is not supported."
                )
            stable_pname = p_names.get(pname, pname)
            base_stable = '.'.join(filter(None, [stable_prefix, stable_pname]))
            list_actual = '.'.join(filter(None, [actual_prefix, 'parametrizations', pname]))
            has_orig = 'original' in plist._parameters or 'original' in plist._buffers
            orig_actual = f"{list_actual}.original" if has_orig else None
            used, items = set(), []
            for idx, p_mod in enumerate(plist):
                base = (getattr(p_mod, 'name', None)
                        or getattr(type(p_mod), '_parametrization_name', None)
                        or type(p_mod).__name__.lower())
                label, n = base, 0
                while label in used:
                    n += 1
                    label = f"{base}_{n}"
                used.add(label)
                items.append(('.'.join(filter(None, [base_stable, label])), f"{list_actual}.{idx}", p_mod))
            yield base_stable, orig_actual, items

    def _scan_tree(self,module,stable_prefix,actual_prefix):
        class_annotations = self._module_annotations(module)
        registry_annotations=getattr(module,'_params_names',{})
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for actual_name, _ in chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False)):
            if actual_name in non_persistent:
                continue
            stable_name=registry_annotations.get(actual_name,actual_name) # Get the stable name; if missing, regression to actual name
            stable_path = '.'.join(filter(None, [stable_prefix, stable_name]))
            actual_path = '.'.join(filter(None, [actual_prefix, actual_name]))
            self._parameters_mappings[stable_path]=actual_path
        
        for actual_child_name, child_module in module.named_children():
            if actual_child_name == "parametrizations" and isinstance(child_module, nn.ModuleDict):
                for base_stable, orig_actual, items in self._iter_parametrizations(
                    module, child_module, stable_prefix, actual_prefix
                ):
                    if orig_actual is not None:
                        self._parameters_mappings[base_stable] = orig_actual
                    for p_stable, p_actual, p_mod in items:
                        self._scan_tree(p_mod, p_stable, p_actual)
                continue
            ann=class_annotations.get(actual_child_name, actual_child_name)
            if "transparent" in ann:
                stable_child_name = None
            elif ann.startswith('param_name:'):
                stable_child_name = ann.split(':', 1)[1]
            else:
                stable_child_name = actual_child_name
            child_stable_path = '.'.join(filter(None, [stable_prefix, stable_child_name]))
            child_actual_path = '.'.join(filter(None, [actual_prefix, actual_child_name]))
            self._scan_tree(child_module,child_stable_path,child_actual_path)
 

    @property
    def _module_mappings(self):
        if not hasattr(self, '_module_mappings_cache'):
            self._module_mappings_cache = {}
            self._scan_modules(self, "", "")
        return self._module_mappings_cache

    def _scan_modules(self, module, stable_prefix, actual_prefix):
        self._module_mappings_cache[stable_prefix] = (actual_prefix, module)
        class_annotations = self._module_annotations(module)

        for name, child in module.named_children():
            if name == "parametrizations" and isinstance(child, nn.ModuleDict):
                for _, _, items in self._iter_parametrizations(module, child, stable_prefix, actual_prefix):
                    for p_stable, p_actual, p_mod in items:
                        self._scan_modules(p_mod, p_stable, p_actual)
                continue
            ann = class_annotations.get(name, name)
            if "transparent" in ann:
                child_stable = stable_prefix
            elif ann.startswith('param_name:'):
                child_stable = '.'.join(filter(None, [stable_prefix, ann.split(':', 1)[1]]))
            else:
                child_stable = '.'.join(filter(None, [stable_prefix, name]))
            self._scan_modules(child, child_stable, '.'.join(filter(None, [actual_prefix, name])))    
class StableWeightsMixin(ParametersRenamer):
    """Shared stable-key state-dict inspection and loading (inherited by both Wrapper and Plugin)."""

    def stable_state_dict(self):
        mapping = self._mappings
        reverse = {v: k for k, v in mapping.items()}
        raw_dict = nn.Module.state_dict(self)
        return {reverse.get(k, k): v for k, v in raw_dict.items()}

    def _get_weight_pointer(self, stable_name):
        """Return parameter or persistent buffer for a stable name, or None."""
        actual = self._mappings.get(stable_name)
        if actual is None:
            return None
        try:
            return self.get_parameter(actual)
        except AttributeError:
            pass
        try:
            return self.get_buffer(actual)
        except AttributeError:
            return None

    def _set_weight(self, stable_name, weight):
        """Copy `weight` into the parameter/buffer for `stable_name`. Returns False on mismatch."""
        target = self._get_weight_pointer(stable_name)
        if target is None:
            return False
        with torch.no_grad():
            try:
                target.copy_(weight)
                return True
            except Exception as e:
                print(f"Impossible to set {stable_name}: {e}")
                return False

    def load_stable_state_dict(self, stable_state_dict, include=None, exclude=None):
        """Load weights keyed by stable names; include/exclude are fnmatch patterns."""
        ignored = ('alibi', 'extra_state')
        inc = [include] if isinstance(include, str) else (include or [])
        exc = [exclude] if isinstance(exclude, str) else (exclude or [])
        keep = lambda k: (not inc or any(fnmatch(k, p) for p in inc)) and not any(fnmatch(k, p) for p in exc)
        obtained, unexpected = [], []
        for key, tensor in stable_state_dict.items():
            if not keep(key):
                continue
            if self._get_weight_pointer(key) is None:
                unexpected.append(key)
            elif self._set_weight(key, tensor):
                obtained.append(key)
        missing = {k for k in self._mappings if keep(k)} - set(obtained)
        ign = lambda k: any(s in k for s in ignored)
        missing = {k for k in missing if not ign(k)}
        unexpected = [k for k in unexpected if not ign(k)]
        if missing or unexpected:
            print(f"MISSING: {missing}\nUNEXPECTED: {unexpected}")
        return missing, unexpected

class ParameterEditor:

    def _store(self):
        if not hasattr(self, "_param_backup"):
            self._param_backup, self._param_hooks = {}, {}
        return self._param_backup

    def _p(self, name):
        params = dict(self.named_parameters())
        if name in params:
            return params[name]
        raw = self._mappings.get(name, name)
        if raw in params:
            return params[raw]
        all_params = dict(self.named_parameters(remove_duplicate=False))
        if name in all_params:
            return all_params[name]
        if raw in all_params:
            return all_params[raw]
        raise KeyError(f"'{name}' is not a parameter of {type(self).__name__}. "
                       f"Stable names available: {sorted(self._mappings)}")

    def _tensor(self, name, effective: bool = False) -> torch.Tensor:
        if effective:
            actual = self._mappings.get(name, name)
            if ".parametrizations." in actual and actual.endswith(".original"):
                mod_path, _, rest = actual.partition(".parametrizations.")
                pname = rest.split(".", 1)[0]
                owner = self.get_submodule(mod_path) if mod_path else self
                with torch.no_grad():
                    return getattr(owner, pname).detach()
        return self._p(name).detach()

    def effective_weight(self, name) -> torch.Tensor:
        return self._tensor(name, effective=True)

    def weight_delta(self, name) -> torch.Tensor:
        return self.effective_weight(name) - self._p(name).detach()

    def snapshot(self, name):
        return self._p(name).detach().clone()

    def _remember(self, name):
        s = self._store()
        if name not in s:
            s[name] = self.snapshot(name)

    def _hook(self, name, fn):
        p = self._p(name)
        self._remember(name)
        if p.requires_grad:
            self._param_hooks.setdefault(name, []).append(p.register_hook(fn))

    @staticmethod
    def _proj(x, d, side):
        return x - (x @ d.T) @ d if side == "in" else x - d.T @ (d @ x)

    @staticmethod
    def _basis(p, direction):
        d = torch.as_tensor(direction, device=p.device, dtype=torch.float32)
        d = d.unsqueeze(0) if d.dim() == 1 else d
        return torch.linalg.qr(d.T).Q.T.to(p.dtype)      

    def freeze(self, name, train=None):
        p = self._p(name)
        if train is None:
            frozen = torch.ones_like(p, dtype=torch.bool)
        else:
            frozen = ~torch.as_tensor(train, device=p.device, dtype=torch.bool)
        self._hook(name, lambda g, f=frozen: g.masked_fill(f, 0))
        return p

    def edit(self, name, value=0, mask=None, freeze_grad=True):
        p = self._p(name)
        self._remember(name)
        keep = None if mask is None else torch.as_tensor(mask, device=p.device, dtype=torch.bool)
        with torch.no_grad():
            if keep is None:
                if isinstance(value, (int, float)):
                    p.fill_(float(value))
                else:
                    p.copy_(torch.as_tensor(value, device=p.device, dtype=p.dtype))
            else:
                p.masked_fill_(~keep, value)
        if freeze_grad:
            self.freeze(name, train=keep)
        return p

    def zero(self, name, indices=None, freeze_grad=True):
        if indices is None or indices == "all":
            return self.edit(name, value=0.0, freeze_grad=freeze_grad)
        return self.set_channels(name, indices=indices, value=0.0, freeze_grad=freeze_grad)

    def scale(self, name, factor, indices=None, freeze_grad=True):
        p = self._p(name)
        self._remember(name)
        f = float(factor)
        with torch.no_grad():
            if indices is None or indices == "all":
                p.mul_(f)
            else:
                for idx in indices:
                    p[int(idx)].mul_(f)
        if freeze_grad:
            self.freeze(name)
        return p

    @staticmethod
    def _channel_metrics(p: torch.Tensor, backup):
        """Return (total_channels, row_norms_cpu, zeroed_mask_cpu, edited_mask_cpu) for 1D or ND tensors."""
        if p.ndim <= 1:
            flat = p.reshape(-1)
            total = int(flat.numel())
            norms = flat.abs().cpu()
            zeroed = norms < 1e-12
            if backup is not None:
                b = backup.detach().float().reshape(-1).to(flat.device)
                edited = ((flat - b).abs() > 1e-12).cpu()
            else:
                edited = torch.zeros(total, dtype=torch.bool)
            return total, norms, zeroed, edited
        total = int(p.shape[0])
        rdims = tuple(range(1, p.ndim))
        norms = p.norm(dim=rdims).cpu()
        zeroed = (p.abs().amax(dim=rdims) < 1e-12).cpu()
        if backup is not None:
            b = backup.detach().float().to(p.device)
            edited = ((p - b).abs().amax(dim=rdims) > 1e-12).cpu()
        else:
            edited = torch.zeros(total, dtype=torch.bool)
        return total, norms, zeroed, edited

    def set_channels(self, name, edits=None, indices=None, value=None, scale=None,
                     start=None, end=None, freeze_grad=True):
        p = self._p(name)
        self._remember(name)
        total = int(p.shape[0]) if p.ndim >= 1 else 1
        if indices is None and (start is not None or end is not None):
            indices = list(range(max(0, int(start or 0)), total if end is None else min(total, int(end))))
        with torch.no_grad():
            for idx_raw, val in (edits or {}).items():
                idx = int(idx_raw)
                p[idx].fill_(float(val)) if p.ndim > 1 else p.__setitem__(idx, float(val))
            if indices is not None:
                if indices == "all":
                    if scale is not None:
                        p.mul_(float(scale))
                    if value is not None:
                        p.fill_(float(value))
                else:
                    for idx_raw in indices:
                        idx = int(idx_raw)
                        if scale is not None:
                            p[idx].mul_(float(scale))
                        if value is not None:
                            p[idx].fill_(float(value)) if p.ndim > 1 else p.__setitem__(idx, float(value))
        if freeze_grad:
            self.freeze(name)
        return p

    def channel_values(self, name, offset=0, limit=None) -> dict:
        from matformer.utils import env_variables
        p = self._p(name).detach().float().cpu()
        off = max(0, int(offset or 0))
        lim = max(1, min(int(limit or env_variables.PARAM_VALUES_LIMIT), 4096))
        with torch.no_grad():
            total, row_norms, zeroed_mask, edited_mask = self._channel_metrics(p, self._store().get(name))
            end = min(off + lim, total)
            norms_l = row_norms[off:end].tolist()
            z_l = zeroed_mask[off:end].tolist()
            e_l = edited_mask[off:end].tolist()
            if p.ndim <= 1:
                vals = p.reshape(-1)[off:end].tolist()
                rows = [
                    {"index": off + i, "value": round(float(vals[i]), 6),
                     "norm": round(float(norms_l[i]), 6), "zeroed": bool(z_l[i]), "edited": bool(e_l[i])}
                    for i in range(end - off)
                ]
            else:
                rdims = tuple(range(1, p.ndim))
                sl = p[off:end]
                means, mins, maxs = sl.mean(dim=rdims).tolist(), sl.amin(dim=rdims).tolist(), sl.amax(dim=rdims).tolist()
                rows = [
                    {"index": off + i, "value": round(float(means[i]), 6),
                     "norm": round(float(norms_l[i]), 6), "min": round(float(mins[i]), 6),
                     "max": round(float(maxs[i]), 6), "zeroed": bool(z_l[i]), "edited": bool(e_l[i])}
                    for i in range(end - off)
                ]
        return {
            "name": name, "shape": list(p.shape), "ndim": p.ndim, "total": total,
            "total_channels": total, "zeroed_count": int(zeroed_mask.sum().item()),
            "edited_count": int(edited_mask.sum().item()), "offset": off, "rows": rows,
        }

    def model_channel_map(self, max_blocks=None) -> dict:
        from matformer.tasks.analysis import _named_parameters
        from matformer.utils import env_variables
        from matformer.utils.key_templates import parameter_metadata
        from matformer.utils.presentations.progress import natural_sort_key
        n_max = max(1, min(int(max_blocks or env_variables.PARAM_MAP_MAX_BLOCKS), 256))
        backups = self._store()
        plugin_param_ids = {id(p) for p in self.all_plugin_params()} if hasattr(self, "all_plugin_params") else set()
        if hasattr(self, "all_parametrization_params"):
            plugin_param_ids |= {id(p) for p in self.all_parametrization_params()}
        grouped = {}
        with torch.no_grad():
            for name, param in sorted(_named_parameters(self), key=lambda kv: natural_sort_key(kv[0])):
                meta = parameter_metadata(name, is_plugin=(id(param) in plugin_param_ids))
                total, row_norms, row_zero, row_edited = self._channel_metrics(
                    param.detach().float(), backups.get(name),
                )
                has_backup = name in backups
                n_blocks = min(total, n_max)
                blocks = []
                for bi in range(n_blocks):
                    s = (bi * total) // n_blocks
                    e = max(min(total, s + 1), ((bi + 1) * total) // n_blocks)
                    blocks.append({
                        "start": s, "end": e,
                        "norm": round(float(row_norms[s:e].mean().item()) if e > s else 0.0, 6),
                        "zeroed": bool(row_zero[s:e].all().item()) if e > s else False,
                        "edited": bool(row_edited[s:e].any().item()) if (has_backup and e > s) else False,
                    })
                entry = {
                    "name": name, "component": meta["component"], "shape": list(param.shape),
                    "total_channels": total, "edited": float(self.delta(name)) if has_backup else 0.0,
                    "blocks": blocks,
                }
                grouped.setdefault(meta["section_key"], {"section": meta["section"], "params": []})["params"].append(entry)
        return {"groups": [grouped[k] for k in sorted(grouped)], "max_blocks_per_param": n_max}

    def project_out(self, name, direction, side="in", freeze_grad=True):
        p = self._p(name)
        self._remember(name)
        d = self._basis(p, direction)
        with torch.no_grad():
            p.copy_(self._proj(p, d, side))
        if freeze_grad:
            self._hook(name, lambda g, D=d: self._proj(g, D, side))
        return p

    def directions(self, name, k=1, side="in", with_stats=False, effective=False):
        p = self._tensor(name, effective=effective).float()
        if p.ndim != 2:
            raise ValueError(f"'{name}' has shape {tuple(p.shape)}; SVD directions require a 2D matrix.")
        U, S, Vh = torch.linalg.svd(p, full_matrices=False)
        k = max(1, min(int(k), S.numel()))
        vecs = Vh[:k] if side == "in" else U[:, :k].T
        if not with_stats:
            return vecs
        energy = (S ** 2).sum().clamp_min(1e-12)
        rows = []
        for i in range(k):
            v = vecs[i]
            top_idx = v.abs().topk(min(5, v.numel())).indices.tolist()
            rows.append({
                "rank": i + 1, "singular_value": round(float(S[i].item()), 4),
                "variance_%": round(float((S[i] ** 2 / energy * 100).item()), 2),
                "dim": v.numel(),
                "top_channels": ", ".join(f"[{j}]={v[j].item():+.3f}" for j in top_idx),
            })
        return {"directions": vecs, "singular_values": S[:k], "rows": rows}

    def ablate_top(self, name, k=1, side="in", freeze_grad=True) -> dict:
        p = self._p(name)
        if p.ndim != 2:
            raise ValueError(f"'{name}' has shape {tuple(p.shape)}; SVD direction ablation requires a 2D matrix.")
        vecs = self.directions(name, k=int(k), side=side)
        self.project_out(name, vecs, side=side, freeze_grad=freeze_grad)
        return {"leak": self.leak(name, vecs, side=side), "delta": self.delta(name)}

    def leak(self, name, direction, side="in", effective=False):
        p = self._tensor(name, effective=effective)
        d = self._basis(p, direction)
        part = p @ d.T if side == "in" else d @ p
        return (part.float().norm() ** 2 / p.float().norm() ** 2).item()

    def delta(self, name):
        b = self._store().get(name)
        if b is None:
            return 0.0
        p = self._p(name).detach()
        return ((p - b).float().norm() / b.float().norm().clamp_min(1e-12)).item()
    def l1(self, name, lam):
        p = self._p(name)
        self._hook(name, lambda g, p=p: g + lam * p.detach().sign())

    def stats(self, name, effective=False, **kwargs):
        from matformer.utils.tensor_stats import compute_tensor_stats
        return compute_tensor_stats(self._tensor(name, effective=effective), **kwargs)

    def restore(self, name=None):
        for k in list(self._store()):
            if name is None or k == name:
                for h in self._param_hooks.pop(k, []):
                    h.remove()
                with torch.no_grad():
                    self._p(k).copy_(self._param_backup.pop(k))
    def get_direction(self, name, dir1=1, dir2=0):
        w = self._p(name)
        assert -w.shape[0] <= dir1 < w.shape[0] and -w.shape[0] <= dir2 < w.shape[0], (
            f"Direction index out of range for shape {tuple(w.shape)}: dir1={dir1}, dir2={dir2}"
        )
        return w[dir1] - w[dir2]


class MatformerModule(nn.Module, StableWeightsMixin, SocketMixin, ParameterEditor):
        def __init__(self):
            super().__init__()
            self._matformer_device = None
            self._matformer_dtype = None
            self.has_lightning = False
            self.tokenizer = None

        def to(self, *args, **kwargs):
            result = super().to(*args, **kwargs)
            for arg in args:
                if isinstance(arg, torch.device):
                    self._matformer_device = arg
                elif isinstance(arg, torch.dtype):
                    self._matformer_dtype = arg
                elif isinstance(arg, str):
                    try:
                        self._matformer_device = torch.device(arg)
                    except Exception:
                        pass
            if 'device' in kwargs:
                self._matformer_device = kwargs['device']
            if 'dtype' in kwargs:
                self._matformer_dtype = kwargs['dtype']
            return result

        @property
        def device(self):
            if self._matformer_device is not None:
                return self._matformer_device
            try:
                return next(self.parameters()).device
            except StopIteration:
                return torch.device('cpu')

        @property
        def dtype(self):
            if self._matformer_dtype is not None:
                return self._matformer_dtype
            try:
                return next(self.parameters()).dtype
            except StopIteration:
                return torch.float32

        def configure_sockets(self):
            return None

