# matformer/matformer_wrapper.py
import fnmatch
import gc
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
import dataclasses
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor, TensorDC, UnpaddedTensor
from matformer.loading.utils import make_holder
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_module import MatformerModule
from matformer.matformer_registry import registry
from matformer.plugins.parametrization_manager import ParametrizationManager
from matformer.plugins.plugin_classes import Plugin
from matformer.plugins.plugin_manager import PluginManager
from matformer.utils import env_variables
from matformer.utils.matformer_cache import CachedStuff
from matformer.utils.presentations.table import Table
from matformer.virtual_model import VirtualModel, VirtualModelConfig


def memory_report(model, tag: str = "", print_report: bool = True) -> dict:
    by_dtype = Counter()
    for t in (*model.parameters(), *model.buffers()):
        by_dtype[str(t.dtype)] += t.numel() * t.element_size()
    total_bytes = sum(by_dtype.values())
    stats = {"by_dtype_bytes": dict(by_dtype), "total_bytes": total_bytes}
    gb = lambda b: f"{b / 1024**3:.2f} GB"
    prefix = f"[{tag}] " if tag else ""
    if print_report:
        parts = ", ".join(f"{d}: {gb(b)}" for d, b in by_dtype.items()) or "none"
        print(f"{prefix}model tensors: {parts} | total: {gb(total_bytes)}")
    from matformer.utils.gpu import accelerator
    mem = accelerator.memory_stats()
    if mem:
        alloc, res, peak = mem["allocated"], mem["reserved"], mem["peak"]
        stats.update(cuda_allocated_bytes=alloc, cuda_reserved_bytes=res, cuda_peak_bytes=peak)
        if print_report:
            print(f"{prefix}{accelerator.device_type} allocated: {gb(alloc)} | reserved: {gb(res)} | peak allocated: {gb(peak)}")
    return stats

_LM_CLASS_ALIASES = frozenset({"autoregressivemodel", "bertmodel", "languagemodel", "transformerwithlmhead"})


def model_variant(config) -> str:
    """Resolve the registered `model` variant for `config`."""
    variants = registry.registry["model"].variants
    variant = getattr(config, "_matformer_variant", None)
    declared = getattr(config, "model_class", None)
    if variant not in (None, "", "default", "language_model") and variant in variants:
        if not declared or declared == "language_model" or str(declared).replace("_", "").lower() in _LM_CLASS_ALIASES:
            return variant
    if declared:
        if declared in variants:
            return declared
        if str(declared).replace("_", "").lower() in _LM_CLASS_ALIASES:
            return "language_model"
        raise ValueError(f"Unknown model_class '{declared}'. Available: {sorted(variants)}")
    return "language_model" if variant in (None, "", "default") else variant
class MatformerModelWrapper(MatformerModule, PluginManager, ParametrizationManager):
    """
    The ModelWrapper contains methods to load checkpoints, weights as well as everything required to train the model.
    The training procedure itself, however, is not hard-coded into the Wrapper but is handled through another class,
    called LearningSignal. The LearningSignal is the one containing the actual preparation of the inputs 
    (ex. masking for Bert-like models) and the selection of targets for the loss function.
    For more complex scenario, it is possible to use a "LearningSignalSelector", another class that select the correct LearningSignal according
    to specific criteria step by step (ex. to randomly mix more LearningSignal(s) or to correctly route the data according
    to info present in the batch's metadata.)
    The LearningSignal, LearningSignalSelector and the model class are all accessed through the [[MatformerRegistry]]
    """

    model: "transparent"

    def __init__(self, configs, device, runtime_mode="live", activation_store=None,
                 inference=False):
        super().__init__()
        self.configs = configs
        self._init_device = device
        has_model, has_store = hasattr(configs, 'model'), hasattr(configs, 'activation_store')
        assert has_model or has_store, "Configs need a 'model' or an 'activation_store' section."
        self.cache = CachedStuff()
        self._models = {}
        self.chat_template = None

        self.activation_store = activation_store
        if has_store and self.activation_store is None:
            self.activation_store = configs.instantiate(
                'activation_store', model_config=configs.model if has_model else None, cache=self.cache)
        elif self.activation_store is not None:
            self.activation_store.cache = self.cache

        self.config = configs.model
        self.runtime_mode = runtime_mode
        training_scope = (
            registry.scoped_constraints(['is_training'])
            if hasattr(configs, 'training') and not inference
            else nullcontext()
        )
        with training_scope:
            self.model = self._get_model(self.runtime_mode)
            self.init_plugins()
        tokenizer = None
        if hasattr(configs, 'tokenizer'):
            try:
                tok_scope = (
                    registry.scoped_constraints(['has_word_mapping'])
                    if getattr(self.config, 'scope', None) == 'token'
                    else nullcontext()
                )
                with tok_scope:
                    tokenizer = configs.tokenizer.instantiate()
            except Exception:
                print(f"WARNING: Impossible to instantiate Tokenizer {configs.tokenizer}")
        if tokenizer is not None:
            self.attach_tokenizer(tokenizer)

        if hasattr(self.configs, 'training') and not (inference and runtime_mode == 'virtual'):
            from matformer.utils.initialization import init_transformer_weights_
            self.model.apply(init_transformer_weights_)
            self.init_parametrizations()
            self.learning_signal_selector = registry.create(
                "learning_signal_selector", configs.training.learning_signal_selector,
                wrapper=self
            )
            self.apply_freeze_config()
            print(self.trainable_param_report())
        else:
            self.init_parametrizations()

    def on_epoch_start(self):
        try:
            self.model.on_epoch_start()
        except:
            pass

    def _get_model(self, mode):
        if mode not in self._models:           
            if mode == 'live':
                variant = model_variant(self.config)
                self._models[mode] = registry.create("model", variant, config=self.config,
                    device=self._init_device, cache=self.cache, wrapper=self)
            else:
                self._models[mode] = VirtualModel(self.configs.virtual_model, self.cache, self.activation_store, model_config=self.config)
        return self._models[mode]

    def set_runtime_mode(self, mode):
        assert mode in ('live', 'virtual')
        if mode == self.runtime_mode:
            return
        moving = [(p.socket.address, p) for p in list(self.plugins.values())]
        for address, p in moving:
            self._unmount(p.socket, p.name)
        self.model = self._get_model(mode)   
        self.runtime_mode = mode
        self.index_sockets()
        for address, p in moving:
            socket = self.sockets.get(address)
            if socket is None:
                print(f"WARNING: no socket {address} in {mode} model; plugin {p.id} dropped")
            else:
                self._mount(socket, p, None, p.kind)
        self._matformer_device = self.model.device
        
    def forward(self, _input, *args, **kwargs):
        """ The input is always wrapped into a TensorDC if it's a plain torch.Tensor """
        self.reset_visits()
        if isinstance(_input, torch.Tensor):
            _input = NormalTensor(tensor=_input)
        if isinstance(_input, NormalTensor) and _input.tensor.ndim == 1:
            warnings.warn("1-D input: adding batch dim. Output will be (1, S, ...).")
            _input = replace(_input, tensor=_input.tensor.unsqueeze(0))
        active = self.active_classifier()
        if active is not None:
            self.cache.storage.pop("active_classifier_output", None)
            if getattr(active.config, "early_exit", False):
                if active.layer_idx is not None:
                    kwargs.setdefault("stop", active.layer_idx)
                    kwargs.setdefault("skip_final_norm", True)
                from matformer.transformer_blocks import TransformerWithLMHead
                if isinstance(self.model, TransformerWithLMHead):
                    kwargs.setdefault("return_type", "hidden")
        out = self.model(_input.to(self.device), *args, **kwargs)
        if active is not None and "active_classifier_output" in self.cache.storage:
            return self.cache.storage.pop("active_classifier_output")
        return out

    # ── MultiProbe ↔ ClassificationModel helpers ──────────────────────────────

    def _classification_plugins(self):
        from matformer.transformer_blocks.models.classification_models import ClassificationPlugin
        return [p for p in self.plugins.values() if isinstance(p, ClassificationPlugin)]

    def _resolve_classifier_plugin(self, plugin_id: str):
        from matformer.transformer_blocks.models.classification_models import ClassificationPlugin
        plugin = self.plugins.get(plugin_id)
        if plugin is None:
            for p in self._classification_plugins():
                addr = getattr(getattr(p, "socket", None), "address", "")
                if plugin_id in (addr, p.name) or addr.endswith("." + plugin_id) or p.id.endswith(plugin_id):
                    plugin = p
                    break
        if plugin is None or not isinstance(plugin, ClassificationPlugin):
            avail = [p.id for p in self._classification_plugins()]
            raise KeyError(f"Classification plugin '{plugin_id}' not found. Available: {avail}")
        return plugin

    def active_classifier(self):
        """Return the currently active (non-probe) ClassificationPlugin, if any."""
        for p in self._classification_plugins():
            if not getattr(p.config, "as_probe", False):
                return p
        return None

    def activate_classifier(self, plugin_id=None, *, early_exit: bool = True):
        """Switch which mounted ClassificationPlugin acts as the model's classification head.
        Passing None/'' restores the plugins' previous probe/classifier flags."""
        clfs = self._classification_plugins()
        saved = getattr(self, "_saved_classifier_states", None)
        if not plugin_id:
            if saved:
                for p in clfs:
                    if p.id in saved:
                        p.config.as_probe, p.config.early_exit = saved[p.id]
                self._saved_classifier_states = None
            else:
                for p in clfs:
                    p.config.as_probe = True
                    p.config.early_exit = False
            return None
        chosen = self._resolve_classifier_plugin(plugin_id)
        if saved is None:
            self._saved_classifier_states = {
                p.id: (bool(p.config.as_probe), bool(getattr(p.config, "early_exit", False)))
                for p in clfs
            }
        for p in clfs:
            if p is chosen:
                p.config.as_probe = False
                p.config.early_exit = bool(early_exit)
            else:
                p.config.as_probe = True
                p.config.early_exit = False
        return chosen

    def load_probe_as_classifier(self, path: str, *, target=None, name: str = None, early_exit: bool = True):
        """Load one or more saved MultiProbe .pt plugin(s) onto this model and activate the selected one."""
        from matformer.transformer_blocks.models.classification_models import ClassificationPlugin
        holder = make_holder(path, map_location=self.device)
        mounted = self.mount_plugins(holder.get_plugins(), targets=target, name=name)
        clfs = [p for p in mounted if isinstance(p, ClassificationPlugin)]
        if not clfs:
            raise ValueError(f"No ClassificationPlugin mounted from '{path}' (targets={target!r}).")
        chosen = self.activate_classifier(clfs[0].id, early_exit=early_exit)
        return chosen, mounted

    def pack_classification_model(self, plugin_id: str, output_path: str, *,
                                  truncate_layers: bool = True, label2id=None) -> dict:
        """Export base model + a mounted ClassificationPlugin as a standalone ClassificationModel .ckpt."""
        import os, re
        from matformer.transformer_blocks.models.classification_models import ClassificationConfig

        plugin = self._resolve_classifier_plugin(plugin_id)
        raw_addr = plugin.socket.address
        rel_addr = raw_addr
        for prefix in ("encoder.", "model."):
            if rel_addr.startswith(prefix):
                rel_addr = rel_addr[len(prefix):]
                break

        layer_idx = plugin.layer_idx
        if layer_idx is None:
            m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", rel_addr)
            if m:
                layer_idx = int(m.group(1))
        is_final_norm = rel_addr.endswith("final_norm")

        cls_fields = {f.name for f in dataclasses.fields(ClassificationConfig)}
        base_dict = {k: v for k, v in self.config.asdict(include_defaults=True).items() if k in cls_fields}
        plug_dict = {k: v for k, v in plugin.config.asdict(include_defaults=True).items() if k in cls_fields}
        cls_dict = {**base_dict, **plug_dict}

        orig_layers = int(cls_dict.get("num_hidden_layers") or 0)
        new_layers = (layer_idx + 1) if (truncate_layers and layer_idx is not None and not is_final_norm and orig_layers > layer_idx + 1) else orig_layers
        if new_layers and new_layers != orig_layers:
            cls_dict["num_hidden_layers"] = new_layers
            if isinstance(cls_dict.get("custom_layers"), dict):
                cls_dict["custom_layers"] = {
                    k: v for k, v in cls_dict["custom_layers"].items()
                    if not (str(k).isdigit() and int(k) >= new_layers)
                }

        eff_label2id = label2id or getattr(plugin.config, "label2id", None) or getattr(self.config, "label2id", None)
        if eff_label2id:
            cls_dict["label2id"] = dict(eff_label2id)
        cls_dict["type"] = "classification"
        cls_dict["model_class"] = None
        cls_dict["classification_target"] = rel_addr if rel_addr.startswith("*") else f"*.{rel_addr}"
        cls_dict["early_exit"] = not is_final_norm

        cfg_payload = {"model": cls_dict}
        if hasattr(self.configs, "tokenizer") and self.configs.tokenizer is not None:
            cfg_payload["tokenizer"] = self.configs.tokenizer.asdict(include_defaults=False)
        packed_configs = MatformerConfigs.create_configs(stdin=cfg_payload)

        # Build a zero-memory meta wrapper to get exact stable key mappings for the target ClassificationModel
        with torch.device("meta"):
            meta_wrapper = MatformerModelWrapper(configs=packed_configs, device="meta", inference=True)
        target_keys = set(meta_wrapper.model._mappings.keys())
        meta_plug = next(iter(meta_wrapper.plugins.values()))
        meta_plug_keys = set(meta_plug.stable_state_dict().keys())
        plug_prefix = None
        for sk in target_keys:
            for pk in meta_plug_keys:
                if sk.endswith("." + pk):
                    plug_prefix = sk[:-(len(pk) + 1)]
                    break
            if plug_prefix is not None:
                break

        src_sd = self.stable_state_dict()
        packed_sd = {}
        for sk, tensor in src_sd.items():
            cand = sk
            if cand not in target_keys:
                for prefix in ("encoder.", "model."):
                    if cand.startswith(prefix) and cand[len(prefix):] in target_keys:
                        cand = cand[len(prefix):]
                        break
                    if (prefix + cand) in target_keys:
                        cand = prefix + cand
                        break
            if cand in target_keys:
                packed_sd[cand] = tensor.detach().cpu()

        plug_sd = plugin.stable_state_dict()
        for pk, tensor in plug_sd.items():
            full_k = f"{plug_prefix}.{pk}" if plug_prefix else pk
            packed_sd[full_k] = tensor.detach().cpu()

        out_path = os.path.abspath(os.path.expanduser(str(output_path)))
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        torch.save({
            "state_dict": packed_sd,
            "configs": packed_configs.save_config(exclude=[], fmt="dict"),
            "step": 0,
            "epoch": 0,
        }, out_path)
        return {
            "output": out_path,
            "plugin_id": plugin.id,
            "classification_target": cls_dict["classification_target"],
            "early_exit": cls_dict["early_exit"],
            "num_hidden_layers": cls_dict.get("num_hidden_layers"),
            "num_classes": cls_dict.get("num_classes"),
            "truncated": bool(new_layers != orig_layers),
            "msg": f"Packed ClassificationModel -> {out_path} ({cls_dict['classification_target']}, layers={cls_dict.get('num_hidden_layers')}, early_exit={cls_dict['early_exit']})",
        }
    def params_for_target(self, target):
        """Resolve a freeze/unfreeze target (preset, prefix, glob, layer rule, or {layer, component} dict)."""
        from matformer.utils.key_templates import expand_template, match_key_patterns, parse_layer_spec

        n_layers = getattr(self.config, "num_hidden_layers", None) or (
            max((getattr(m, "layer_idx", -1) for m in self.model.modules() if getattr(m, "layer_idx", None) is not None), default=-1) + 1
        )

        def _layer_params(spec, component=None):
            wanted = parse_layer_spec(spec, n_layers)
            return [
                p for _, mod in self.model.named_modules()
                if getattr(mod, "layer_idx", None) in wanted
                for name, child in (mod.named_children() if component else [(None, mod)])
                if not component or component in name
                for p in child.parameters(recurse=True)
            ]

        def _component_params(comp):
            return [
                ptr for stable in self.model._mappings
                if comp in stable.split(".") and isinstance(ptr := self.model._get_weight_pointer(stable), nn.Parameter)
            ]

        def _param_globs(pat):
            keys = match_key_patterns(self.model._mappings, expand_template(pat, self) or [pat],
                                      case_sensitive=True, prefix_match=True)
            return [ptr for k in keys if isinstance(ptr := self.model._get_weight_pointer(k), nn.Parameter)]

        def _attachment_params(items, pat):
            return [
                p for mod, labels in items
                if any(fnmatch.fnmatch(str(lbl), pat) for lbl in labels if lbl)
                for p in mod.parameters()
            ]

        def _plugin_params(pat):
            return _attachment_params(
                [(pl, (getattr(type(pl), "name", type(pl).__name__.lower()), pl.name)) for pl in self.plugins.values()], pat,
            )

        def _parametrization_params(pat):
            return _attachment_params(
                [(pm, (gname, getattr(pm, "kind", None) or getattr(type(pm), "_parametrization_name", "")))
                 for gname, grp in getattr(self, "parametrizations", {}).items() for pm in grp.values()], pat,
            )

        def _socket_params(pat):
            return [p for s in self.find_socket(pat).values() for c in s.components if isinstance(c, Plugin) for p in c.parameters()]

        if isinstance(target, dict):
            return _layer_params(target.get("layers", target.get("layer", "all")), target.get("component"))
        if target == "all":
            return list(self.model.parameters())
        if target == "plugins":
            return self.all_plugin_params()
        if target == "parametrizations":
            return self.all_parametrization_params()
        if target == "backbone":
            excluded = {id(p) for p in self.all_plugin_params()} | {id(p) for p in self.all_parametrization_params()}
            return [p for p in self.model.parameters() if id(p) not in excluded]

        prefix, sep, rest = target.partition(":")
        if sep:
            dispatch = {
                "plugin": _plugin_params, "plugin_type": _plugin_params,
                "parametrization": _parametrization_params, "parametrization_type": _parametrization_params,
                "socket": _socket_params, "param": _param_globs,
                "layer": _layer_params, "component": _component_params,
            }
            if prefix in dispatch:
                return dispatch[prefix](rest)

        # Bare name: socket -> plugin -> parametrization -> component -> stable param glob
        return (
            _socket_params(target)
            or _plugin_params(target)
            or _parametrization_params(target)
            or _component_params(target)
            or _param_globs(target)
        )

    def apply_freeze_config(self):
        if not hasattr(self.configs, 'training'):
            return
        for param in self.model.parameters():
            param.requires_grad = True
        fc = self.configs.training.effective_freeze()
        for target in fc.freeze:
            for param in self.params_for_target(target):
                param.requires_grad = False
        for target in fc.unfreeze:
            for param in self.params_for_target(target):
                param.requires_grad = True

    def trainable_param_report(self) -> Table:
        groups = [
            ("total",            self.params_for_target("all")),
            ("backbone",         self.params_for_target("backbone")),
            ("plugins",          self.params_for_target("plugins")),
            ("parametrizations", self.params_for_target("parametrizations")),
            ("mlp",              self.params_for_target("component:mlp")),
            ("attn",             self.params_for_target("component:attn")),
            ("norms",            self.params_for_target("param:*norm*")),
            ("embedding",        self.params_for_target("param:*embed*")),
            ("head",             self.params_for_target("plugin:classification")),
        ]
        rows = []
        for name, params in groups:
            total = sum(p.numel() for p in params)
            trainable = sum(p.numel() for p in params if p.requires_grad)
            rows.append({"name": name, "total": total, "frozen": total - trainable, "trainable": trainable})
        return Table(["name", "total", "frozen", "trainable"], rows)
    def _zero_loss(self):
        trainable = [p.sum() for p in self.parameters() if p.requires_grad]
        if trainable:
            return sum(trainable) * 0.0
        return torch.tensor(0.0, device=self.device, requires_grad=True)

    def training_step(self, batch, batch_idx=None):
        self._last_step_failed = False
        try:
            if batch.attributes.get('worker_has_finished', False):
                return self._zero_loss()

            self.learning_signal_selector.pre_step(batch) #an optional hook
            active_signals = self.learning_signal_selector.pick(batch, batch_idx) #Get the learning signal(s) to be used in this batch
            total_loss = None #Loss of each learning signal's forward pass is summed

            for signal in active_signals:
                input_sequence, metadata = signal.prepare_inputs(batch)
                predictions = self(input_sequence, **signal.model_kwargs(metadata)) #Input to the model
                predictions, targets = signal.select_targets(predictions, batch, metadata)
                if torch.is_tensor(targets) and targets.numel() == 0:
                    loss = self._zero_loss()
                else:
                    loss = signal.loss_function(predictions, targets) #Loss
                    signal.post_loss(loss, predictions, targets) #an optional hook
                total_loss = loss if total_loss is None else total_loss + loss

            self.log('train/loss', total_loss, prog_bar=True, batch_size=self.configs.training.batch_size)

            if self.cache.additional_losses: # Terms reported by components during the forward (SAE sparsity, MoE router...)
                for additional in self.cache.additional_losses:
                    #@TODO: Make the logging of each auxiliary loss the default behaviour but optional
                    self.log(f"train/{additional.name}", additional.loss, on_step=True,
                             batch_size=self.configs.training.batch_size)
                total_aux_loss = torch.stack([additional.loss for additional in self.cache.additional_losses]).sum()
                total_loss = total_loss + total_aux_loss
                self.log("train/aux_loss", total_aux_loss, on_step=True,
                         batch_size=self.configs.training.batch_size)
                self.cache.additional_losses = []
            
            for name, value in self.cache.additional_logs.items(): # Numbers a component measured
                self.log(f"train/{name}", value, on_step=True,
                         batch_size=self.configs.training.batch_size)
            self.cache.additional_logs = {}

            try:
                current_lr = self.lr_schedulers().get_last_lr()[0] # Logging the learning rate
                self.log("lr", current_lr, prog_bar=True, on_step=True, on_epoch=False,
                         batch_size=self.configs.training.batch_size)
            except Exception:
                pass

            return total_loss

        except Exception as e:
            return self._handle_exception(e)
    def _handle_exception(self, e):
            if getattr(self, "strict_steps", False) or not env_variables.IGNORE_TRAINING_EXCEPTION:
                raise e
            self._last_step_failed = True
            print("------------------  ALARM ------------------")
            if not any(s in str(e).lower() for s in ("out of memory", "cuda out of memory", "cublas")):
                print("CAUGHT EXCEPTION:")
                print(e)
                print("Training will try to continue but this may be unreliable. Careful check what is happening")
                import traceback
                traceback.print_exc()
                self.log("train/EXCEPTIONS", 1, on_step=True, on_epoch=False, batch_size=self.configs.training.batch_size)
            else:
                print(f"OUT OF MEMORY ERROR {e}")
                print("Training is continuing, but be sure that this happens very seldom or reduce the batch size.")
                self.log(
                    "train/skipped_oom", 1,
                    on_step=True, on_epoch=False, batch_size=self.configs.training.batch_size
                )
            print("All the gradients from the current batch and all the previous accumulated gradients were discarded.")
            try:
                opts = self.optimizers()
                for o in opts if isinstance(opts, list) else (opts,):
                    o.zero_grad(set_to_none=True)
            except Exception:
                pass

            if hasattr(self.cache, "storage"):
                self.cache.storage.clear()
                self.cache.additional_losses = []

            gc.collect()
            from matformer.utils.gpu import accelerator
            accelerator.empty_cache()
            accelerator.synchronize()

            return self._zero_loss()
    def setup_logging(self, logger, step_ref):
        self._matformer_logger = logger
        self._step_ref = step_ref
    def log(self, key, value, **kwargs):
        if getattr(self, '_matformer_logger', None) is not None:
            v = value.item() if hasattr(value, 'item') else value
            self._matformer_logger.log(key, v, step=self._step_ref[0], **kwargs)
    @property
    def global_step(self):
        return self._step_ref[0] if getattr(self, '_step_ref', None) else 0        
    def diagnostic_modules(self) -> dict:
        return {n: m for n, m in self.model.named_modules() if n and callable(getattr(m, "_log", None))}

    refresh_diagnostics = diagnostic_modules

    def enable_module_diagnostics(self, enabled: bool = True) -> None:
        for module in self.diagnostic_modules().values():
            module._diagnostics = bool(enabled)

    def collect_module_diagnostics(self) -> dict:
        out = {}
        for name, module in self.diagnostic_modules().items():
            try:
                values = module._log()
            except Exception as problem:
                values = {"error": f"{type(problem).__name__}: {problem}"}
            if values:
                out[name] = values
        return out

    @contextmanager
    def diagnostics(self):
        """Enable module `_log()` diagnostics for the block and yield `collect_module_diagnostics`."""
        self.enable_module_diagnostics(True)
        try:
            yield self.collect_module_diagnostics
        finally:
            self.enable_module_diagnostics(False)

    @contextmanager
    def capture(self, sockets="*", move_to_cpu: bool = False):
        """Mount temporary ActivationCache plugins on matching sockets; yield {address: tensor}."""
        cfg = registry.get_definition("plugin", "activation_cache")(move_to_cpu=move_to_cpu)
        previous = self.cache.storage.get("activation_cache")
        captured = {}
        mounted = []
        try:
            self.cache.storage["activation_cache"] = captured
            mounted = self.attach(sockets, cfg, name="_capture")
            yield captured
        finally:
            for plugin in mounted:
                self._unmount(plugin.socket, plugin.name)
            if previous is None:
                self.cache.storage.pop("activation_cache", None)
            else:
                self.cache.storage["activation_cache"] = previous

    def hook(self, sockets, fn, at=None, name="_hook"):
        """Context manager mounting a temporary Python function hook on matching sockets."""
        from matformer.interpretability.interactive import hook as _hook
        return _hook(self, sockets, fn, at=at, name=name)

    def _transformer_blocks(self):
        from matformer.transformer_blocks.transformer import NakedTransformer
        for m in self.model.modules():
            if isinstance(m, NakedTransformer):
                return m
        raise RuntimeError("No NakedTransformer found in this model.")

    def _after_structure_change(self, reinit_model: bool = False):
        if reinit_model:
            from matformer.utils.initialization import init_transformer_weights_
            self.model.apply(init_transformer_weights_)
        self.index_sockets()
        self.invalidate_mappings()

    def set_interpretable_layers(self, layers="all", enabled: bool = True,
                                 components=("self_attn", "mlp"), weights: str = "transfer"):
        """Selectively switch transformer layers between interpretable and fast kernels live."""
        from matformer.utils.key_templates import parse_layer_spec
        blocks = self._transformer_blocks()
        indices = sorted(parse_layer_spec(layers, len(blocks.layers)))
        constraints = ["is_interpretable"] if enabled else None
        reports = {}
        for i in indices:
            block = blocks.layers[i]
            block.layer_config.interpretability_friendly = bool(enabled)
            for slot in components:
                if slot in block.sockets and block.sockets[slot].components:
                    reports[f"layer_{i}.{slot}"] = block.replace_component(
                        slot, constraints=constraints, weights=weights
                    )
        self._after_structure_change()
        return reports

    def replace_component(self, target, component=None, *, variant=None, preferred=None,
                          constraints=None, weights="transfer", reinit_model: bool = False, **overrides):
        """Replace a structural component on matching sockets (glob/address or (layers, slot) tuple)."""
        from matformer.utils.key_templates import parse_layer_spec
        from matformer.transformer_blocks.transformer import TransformerBlock
        reports = {}
        if isinstance(target, tuple) and len(target) == 2:
            layer_spec, slot = target
            blocks = self._transformer_blocks()
            for i in sorted(parse_layer_spec(layer_spec, len(blocks.layers))):
                reports[f"layer_{i}.{slot}"] = blocks.layers[i].replace_component(
                    slot, component, variant=variant, preferred=preferred,
                    constraints=constraints, weights=weights, **overrides
                )
        else:
            matched = self.find_socket(target)
            if not matched:
                raise ValueError(f"No socket matches '{target}'. Available (first 15): {sorted(self.sockets)[:15]}")
            for addr, sock in matched.items():
                owner = sock.owner
                if isinstance(owner, TransformerBlock) and (
                    sock.name in owner.NORM_SLOTS or sock.name in ("self_attn", "mlp")
                ):
                    reports[addr] = owner.replace_component(
                        sock.name, component, variant=variant, preferred=preferred,
                        constraints=constraints, weights=weights, **overrides
                    )
                else:
                    reports[addr] = owner.replace_socket(sock.name, component, weights=weights)
        self._after_structure_change(reinit_model=reinit_model)
        return reports

    def replace_layer(self, layer_idx: int, layer_config=None, module=None,
                      weights: str = "transfer", reinit_model: bool = False):
        """Replace an entire layer in NakedTransformer with a rebuilt TransformerBlock or custom module."""
        report = self._transformer_blocks().replace_layer(
            layer_idx, layer_config=layer_config, module=module, weights=weights
        )
        self._after_structure_change(reinit_model=reinit_model)
        return report

    @contextmanager
    def trace_activations(self, sink, include=None, exclude=None):
        """Call `sink(name, output)` on forward output of socket-holding modules matching include/exclude."""
        modules = {
            name: mod for name, mod in self.model.named_modules()
            if name and hasattr(mod, "sockets")
            and (not include or any(fnmatch.fnmatch(name, p) for p in include))
            and not (exclude and any(fnmatch.fnmatch(name, p) for p in exclude))
        }
        handles = [mod.register_forward_hook(lambda _m, _i, out, n=name: sink(n, out)) for name, mod in modules.items()]
        try:
            yield modules
        finally:
            for handle in handles:
                handle.remove()

    def component_profiler(self, **kwargs):
        from matformer.training.profiling import ComponentProfiler
        return ComponentProfiler(self.model, **kwargs)


    def save_checkpoint(self, path: str, *, merge_parametrizations: bool = False, exclude=None) -> str:
        """Save a standalone Matformer `.ckpt` (optionally merging active parametrizations into base weights)."""
        if merge_parametrizations and getattr(self, "parametrizations", None):
            self.merge_parametrization()
        excl = list(exclude or [])
        if not getattr(self, "parametrizations", None) and "parametrization" not in excl:
            excl.append("parametrization")
        out_path = str(Path(path).expanduser().resolve())
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.stable_state_dict().items()},
            "configs": self.configs.save_config(exclude=excl, fmt="dict"),
            "step": self.global_step,
            "epoch": 0,
        }
        if getattr(self, "chat_template", None) and getattr(self.chat_template, "source", None):
            payload["chat_template"] = self.chat_template.source
        torch.save(payload, out_path)
        return out_path

    def load_additional_weights(self):
        """
        Load additional weights, useful for things such as model merging, autoencoders,
        classification heads...
        Each entry may set 'wanted' or 'discard' (mutually exclusive) to choose which stable keys
        to inherit from that checkpoint: the selection is applied lazily at the holder, and the
        missing/unexpected bookkeeping below is scoped to the same selection. A source that holds
        standalone plugins (a Plugin.save file/folder, an sae:// artifact) has them mounted too,
        through holder.get_plugins() -> mount_plugins().
        """
        if not hasattr(self.configs, 'weights'):
            return []
        results = []
        for _, w in self.configs.weights:
            result = {"path": w.path, "plugins": [], "parametrizations": [], "missing": set(), "unexpected": []}
            holder = make_holder(w.path, map_location=self.device)
            result["plugins"] = [p.id for p in self.mount_plugins(holder.get_plugins())]
            for bundle in holder.get_parametrizations():
                mounted = self.mount_parametrization_bundle(bundle, source=bundle.get("source"))
                if mounted:
                    result["parametrizations"].append(mounted[0].name)
            if holder.has_model_weights():
                missing, unexpected = self.load_stable_state_dict(
                    holder.get_weights(w.definition, wanted=w.wanted, discard=w.discard),
                    include=w.wanted, exclude=w.discard)
                result.update(missing=missing, unexpected=list(unexpected) + holder.unresolved)
            results.append(result)
        return results


    def attach_tokenizer(self, tokenizer):
        self.model.tokenizer = self.tokenizer = tokenizer
        if hasattr(self.configs, 'model'):
            self.configs.model.tokenizer = tokenizer.config

    def attach_chat_template(self, source):
        """Build (or drop) the chat template from a raw Jinja source, injecting this tokenizer's
        special tokens. Called at load time with what the checkpoint holder found; a None or broken
        template leaves the model with plain, untemplated generation exactly as before."""
        self.chat_template = None
        if not source or not str(source).strip():
            return None
        try:
            from matformer.generation.chat_template import ChatTemplate
            special = self.tokenizer.chat_specials() if getattr(self, 'tokenizer', None) else {}
            self.chat_template = ChatTemplate(source, special=special)
        except Exception as error:
            warnings.warn(f"Could not build a chat template ({error}): generation stays untemplated.")
        if getattr(self, 'tokenizer', None) is not None:
            self.tokenizer.chat_template = self.chat_template
        return self.chat_template

    def set_chat_template(self, source) -> str:
        """Runtime override: load a template from an inline Jinja string, or clear it with ''."""
        self.attach_chat_template(source or None)
        return f"chat template {'cleared' if self.chat_template is None else 'set'}"
        
def _resolve_chat_template(configs, checkpoint_holder=None):
    declared = getattr(getattr(configs, 'tokenizer', None), 'chat_template', None)
    if declared:
        if not declared.strip().endswith('.jinja'):
            return declared
        p = Path(declared)
        return p.read_text(encoding="utf-8") if p.is_file() else None
    return checkpoint_holder.get_chat_template() if checkpoint_holder is not None else None


def load_model(path=None, checkpoint_holder=None, weights_definition=None, configs=None,
               map_location='cpu', dtype=torch.bfloat16, inference=False,
               inherit_sections=('model', 'tokenizer', 'parametrization'),
               interpretable_layers=None, release_holder=True):
    # Virtual-only runs: the store replaces the backbone, so its weights are never loaded.
    training = getattr(configs, 'training', None)
    virtual_only = bool(training is not None and training.get('virtual_only', False))
    store = None
    if virtual_only:
        assert hasattr(configs, 'activation_store'), "virtual_only needs an 'activation_store' section."
        store = configs.instantiate('activation_store', model_config=None, cache=None)

    if path is None and checkpoint_holder is None and configs is not None:
        path = configs.checkpoint_path()

    if path is not None:
        assert checkpoint_holder is None, "Either you load from path or from a checkpoint holder"
        checkpoint_holder = make_holder(path, map_location=map_location)

    if checkpoint_holder:
        if hasattr(checkpoint_holder, "has_model_weights") and not checkpoint_holder.has_model_weights():
            plugins = checkpoint_holder.get_plugins() if hasattr(checkpoint_holder, "get_plugins") else []
            if plugins:
                kinds = ", ".join(sorted({str(p.get("type") or "plugin") for p in plugins}))
                raise ValueError(
                    f"'{path or checkpoint_holder.path}' is a saved plugin ({kinds}), not a standalone model checkpoint. "
                    "Load a base model first, then mount it via 'Load as plugin…'."
                )
            params = checkpoint_holder.get_parametrizations() if hasattr(checkpoint_holder, "get_parametrizations") else []
            if params:
                kinds = ", ".join(sorted({str(p.get("parametrization_kind") or "parametrization") for p in params}))
                raise ValueError(
                    f"'{path or checkpoint_holder.path}' is a saved parametrization ({kinds}), not a standalone model checkpoint. "
                    "Load a base model first, then mount it via load_parametrization() or configs.parametrization."
                )
        ckpt_configs = checkpoint_holder.get_configs()
        assert ckpt_configs is not None, (
            "No valid configs found. Hint: if you are loading a HuggingFace model, remember hf:// before its path!"
        )
        for s in list(ckpt_configs.list_configs()):
            if s not in inherit_sections:
                ckpt_configs.remove_section(s)
        if hasattr(ckpt_configs, "parametrization"):
            for p_cfg in ckpt_configs.parametrization.instances():
                if getattr(p_cfg, "path", None):
                    p_cfg.path = None  # weights are already embedded in this checkpoint's state_dict
    elif store is not None:
        ckpt_configs = MatformerConfigs.create_configs(stdin={"model": store.load_model_config()})
    else:
        ckpt_configs = MatformerConfigs()

    if configs:
        ckpt_configs.import_config(configs.asdict(include_defaults=False), sweeps_on=False)
        ckpt_configs.resolve_references()
        ckpt_configs.sweeps, ckpt_configs.active_sweep = dict(configs.sweeps), configs.active_sweep
    configs = ckpt_configs

    assert configs is not None, "Either pass valid configs or a checkpoint path containing a valid configuration."
    if interpretable_layers is not None and hasattr(configs, 'model'):
        configs.model.interpretable_layers = interpretable_layers
        configs.model._layer_cache.clear()
    prev = torch.get_default_dtype()
    if dtype is not None:
        torch.set_default_dtype(dtype)
    try:
        with torch.device(map_location) if map_location is not None else nullcontext():
            model = MatformerModelWrapper(
                configs=configs, device=map_location,
                runtime_mode='virtual' if virtual_only else 'live',
                activation_store=store, inference=inference,
            )
    finally:
        torch.set_default_dtype(prev)

    if map_location:
        model = model.to(map_location)
    if dtype:
        model = model.to(dtype)
    for m in model.modules():
        if getattr(m, "alibi_slopes", None) is not None:
            m.alibi_slopes = m.alibi_slopes.to(torch.float32)
    if inference:
        model.eval()

    if checkpoint_holder:
        weights = checkpoint_holder.get_weights(
            weights_definition, wanted=model._mappings if virtual_only else None)
        missing, unexpected = model.load_stable_state_dict(weights)
        model.attach_chat_template(_resolve_chat_template(configs, checkpoint_holder))
        if release_holder:
            checkpoint_holder.release()
    else:
        missing, unexpected = None, None
        template = _resolve_chat_template(configs)
        if template:
            model.attach_chat_template(template)

    gc.collect()
    from matformer.utils.gpu import accelerator
    accelerator.empty_cache()

    additional_weights_results = model.load_additional_weights() if hasattr(model.configs, 'weights') else None
    memory_report(model, tag="load_model")
    return {
        "model": model,
        "configs": configs,
        "missing": missing,
        "unexpected": unexpected,
        "additional_weights_results": additional_weights_results,
    }
