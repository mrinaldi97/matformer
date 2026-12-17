import json
import re
from collections import namedtuple
from dataclasses import asdict
from itertools import chain
from pathlib import Path

import einx
import torch
import yaml
from safetensors.torch import load_file

from matformer.matformer_registry import registry
from matformer.loading.utils import  _get_path, _axis_size, _ShardedWeights, StableWeights, StateHolder
from matformer.loading.checkpoint_holder import CheckpointHolder
from matformer.utils import env_variables

@registry.register("checkpoint_holder", "matformer", "default")  
class MatformerCheckpointHolder(CheckpointHolder):
    def __init__(self, path, map_location=None, what_to_reset=None):
        """
        1. '.ckpt' file: weights, configs and states from a Matformer checkpoint
        2. raw weights (.pt / .safetensors): weights only, no configs
        3. folder: all yaml as configs + exactly one weight file
        4. Plugin.save file or folder of them: components only, see get_plugins
        """
        super().__init__(path, map_location)
        p = self.path
        self.checkpoint, self.configs = None, None
        self.plugins = []
        self.parametrizations = []
        self.what_to_reset = what_to_reset
        self.ckpt_manager = None
        self.active_checkpoint = None
        if p.is_file() and p.suffix == '.ckpt':
            self._load_ckpt_file(p)
        elif p.is_file():
            entry = self._plugin_entry(p)
            p_entry = None if entry is not None else self._parametrization_entry(p)
            if entry is not None:
                self.plugins.append(entry)
            elif p_entry is not None:
                self.parametrizations.append(p_entry)
            else:
                self._load_state(p, map_location)
        elif p.is_dir():
            from matformer.training.ckpt_manager import CheckpointDirectoryManager
            if CheckpointDirectoryManager.is_checkpoint_dir(p):
                target = CheckpointDirectoryManager.resolve_checkpoint(p)
                parsed = CheckpointDirectoryManager.parse(target.name)
                proj, run, sw = CheckpointDirectoryManager._extract_hierarchy(p, target)
                mname = parsed[0] if parsed else target.stem
                ver = parsed[1] if parsed else None
                self.ckpt_manager = CheckpointDirectoryManager(
                    str(p), mname, version=ver, sweep=sw or None,
                    project_name=proj or None, run_name=run or None,
                )
                self._load_ckpt_file(target)
            else:
                from matformer.matformer_configs import MatformerConfigs
                yaml_files = [str(y) for y in p.rglob('*.yaml')]
                self.configs = MatformerConfigs.create_configs(yaml_files) if yaml_files else None
                weight_files = []
                for f in chain(p.rglob('*.pt'), p.rglob('*.safetensors')):
                    entry = self._plugin_entry(f)
                    if entry is not None:
                        self.plugins.append(entry)
                    elif (p_entry := self._parametrization_entry(f)) is not None:
                        self.parametrizations.append(p_entry)
                    else:
                        weight_files.append(f)
                if len(weight_files) > 1:
                    raise ValueError(f"Multiple weight files found in {p}. Move extra files to subfolders.")
                if weight_files:
                    self._load_state(weight_files[0], map_location)
                elif not self.plugins and not self.parametrizations:
                    raise ValueError(f"No weight file (.pt, .safetensors) found in {p}")

    def _load_ckpt_file(self, p: Path):
        # Prefer mmap on CPU so weights stream one tensor at a time into the target device
        # instead of duplicating the full checkpoint in GPU VRAM or system RAM.
        try:
            self.checkpoint = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError:
            self.checkpoint = torch.load(p, map_location="cpu", weights_only=False)
        self.state_dict = self.checkpoint['state_dict']
        self.configs = self._configs_from_checkpoint(self.checkpoint)
        self.active_checkpoint = p

    def list_checkpoints(self, model_name=None, sweep=None, project=None, run_name=None) -> list:
        from matformer.training.ckpt_manager import CheckpointDirectoryManager
        root = self.ckpt_manager.root_path if self.ckpt_manager is not None else self.path
        if not Path(root).is_dir():
            return []
        return CheckpointDirectoryManager.inspect(
            root, model_name=model_name, sweep=sweep, project=project, run_name=run_name
        )["checkpoints"]

    def switch_checkpoint(self, version: int = None, step: int = None,
                          model_name: str = None, sweep: str = None,
                          project: str = None, run_name: str = None) -> Path:
        from matformer.training.ckpt_manager import CheckpointDirectoryManager
        if self.ckpt_manager is None:
            raise RuntimeError(f"'{self.path}' is not managed by a CheckpointDirectoryManager")
        target = CheckpointDirectoryManager.resolve_checkpoint(
            self.ckpt_manager.root_path, version=version, step=step,
            model_name=model_name, sweep=sweep, project=project, run_name=run_name,
        )
        self.release()
        self._load_ckpt_file(target)
        parsed = CheckpointDirectoryManager.parse(target.name)
        if parsed:
            self.ckpt_manager.model_name = parsed[0]
            self.ckpt_manager.set_version(parsed[1])
            self.ckpt_manager.current_step = parsed[2]
        return target

    @staticmethod
    def _peek(path):
        if path.suffix != '.pt':
            return None
        try:
            return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        except Exception:
            return None

    @classmethod
    def _plugin_entry(cls, path, *, include_state_dict: bool = True):
        # None if the file is model parameters and not a saved plugin
        blob = cls._peek(path)
        if not isinstance(blob, dict) or "plugin_kind" not in blob:
            return None
        entry = {"type": blob["plugin_kind"], "address": blob.get("address"),
                 "name": blob.get("name"), "index": blob.get("index"),
                 "config": blob.get("plugin_config") or {},
                 "source": str(path)}
        if include_state_dict:
            entry["state_dict"] = blob["state_dict"]
        return entry

    @classmethod
    def scan_plugins(cls, path, *, include_state_dict: bool = True) -> list:
        p = Path(path)
        if p.is_file():
            entry = cls._plugin_entry(p, include_state_dict=include_state_dict)
            return [entry] if entry is not None else []
        if p.is_dir():
            found = []
            for f in sorted(p.rglob('*.pt')):
                entry = cls._plugin_entry(f, include_state_dict=include_state_dict)
                if entry is not None:
                    found.append(entry)
            return found
        return []

    def get_plugins(self):
        return self.plugins

    def list_plugins(self):
        return [{key: value for key, value in entry.items() if key != "state_dict"}
                for entry in self.plugins]

    @classmethod
    def _parametrization_entry(cls, path, *, include_state_dict: bool = True):
        blob = cls._peek(path)
        if not isinstance(blob, dict) or blob.get("format") != "matformer_parametrization":
            return None
        entry = {
            "format": "matformer_parametrization",
            "version": blob.get("version", 1),
            "parametrization_kind": blob.get("parametrization_kind"),
            "name": blob.get("name"),
            "parametrization_config": blob.get("parametrization_config") or {},
            "targets": [e.get("target") for e in (blob.get("entries") or [])],
            "source": str(path),
        }
        if include_state_dict:
            entry["entries"] = blob.get("entries") or []
        return entry

    def get_parametrizations(self):
        return self.parametrizations

    def list_parametrizations(self):
        return [{k: v for k, v in e.items() if k != "entries"} for e in self.parametrizations]

    def has_model_weights(self):
        return self.checkpoint is not None or self.state_dict is not None

    def _load_state(self, path, map_location=None):
        if path.suffix == '.safetensors':
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as sf:
                shard_map = {k: path.name for k in sf.keys()}
            self.state_dict = _ShardedWeights(path.parent, shard_map, device=map_location or "cpu")
        else:
            self.state_dict = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    def get_configs(self):
        return self.configs

    @classmethod
    def read_config(cls, ckpt_path) -> dict:
        """Read embedded config (or plugin metadata) from a checkpoint/plugin file without retaining weights."""
        target = Path(ckpt_path)
        if target.suffix.lower() == ".pt":
            plugin_entry = cls._plugin_entry(target, include_state_dict=False)
            if plugin_entry is not None:
                cfg_dict = {"plugin": {
                    "kind": plugin_entry.get("type"), "name": plugin_entry.get("name"),
                    "address": plugin_entry.get("address"), "index": plugin_entry.get("index"),
                    "config": plugin_entry.get("config") or {},
                }}
                return {
                    "path": str(target), "kind": "plugin_config", "config": cfg_dict,
                    "text": yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), "editable": False,
                }
            param_entry = cls._parametrization_entry(target, include_state_dict=False)
            if param_entry is not None:
                cfg_dict = {"parametrization": {
                    "kind": param_entry.get("parametrization_kind"), "name": param_entry.get("name"),
                    "targets": param_entry.get("targets") or [],
                    "config": param_entry.get("parametrization_config") or {},
                }}
                return {
                    "path": str(target), "kind": "parametrization_config", "config": cfg_dict,
                    "text": yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), "editable": False,
                }
        holder = cls(str(target), map_location="cpu")
        try:
            cfgs = holder.get_configs()
            plugins = holder.list_plugins()
        finally:
            holder.release()
        if cfgs:
            cfg_dict = cfgs.asdict(include_defaults=False)
            return {
                "path": str(target), "kind": "checkpoint_config", "config": cfg_dict,
                "text": yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), "editable": False,
            }
        if plugins:
            cfg_dict = {"plugins": plugins}
            return {
                "path": str(target), "kind": "plugin_config", "config": cfg_dict,
                "text": yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), "editable": False,
            }
        return {
            "path": str(target), "kind": "checkpoint_config", "config": {},
            "text": "(no config in checkpoint)", "editable": False,
        }

    def get_chat_template(self):
        """Where a Matformer checkpoint keeps its chat template: an embedded 'chat_template' key
        inside the .ckpt (the self-contained case, saved by the trainer/publisher), otherwise a
        chat_template.jinja in the checkpoint folder or beside the weight file. None if neither."""
        if isinstance(self.checkpoint, dict):
            template = self.checkpoint.get("chat_template")
            if isinstance(template, str) and template.strip():
                return template
        return self._read_jinja_sidecar()

    def get_weights(self, definition=None, wanted=None, discard=None):
        """Native weights are already stable-keyed: returned as-is unless a user definition
        is given. `wanted`/`discard` (mutually exclusive) select the stable keys to return."""
        if definition is not None:
            return super().get_weights(definition, wanted=wanted, discard=discard)
        keep = self._keep_filter(wanted, discard)
        if keep is None:
            return StableWeights(lambda: ((k, self.state_dict[k]) for k in self.state_dict.keys()))
        return StableWeights(lambda: ((k, self.state_dict[k]) for k in self.state_dict.keys() if keep(k)))

    def _raw_weights(self, rename, rules):
        return self.state_dict

    def get_states(self):
        if self.checkpoint is None:
            return None
        c = self.checkpoint
        if isinstance(self.what_to_reset, str):
            self.what_to_reset = self.what_to_reset.split(',')
        self.what_to_reset = {k.strip() for k in (self.what_to_reset or [])}
        pick = lambda flag, key, default=None: default if flag in self.what_to_reset else c.get(key, default)
        return StateHolder(optimizer=pick('optimizer', 'optimizer'),
                        lr_scheduler=pick('lr_scheduler', 'scheduler'),
                        datamodule=pick('datamodule', 'datamodule'),
                        step=pick('steps', 'step', 0), epoch=pick('steps', 'epoch', 0),
                        training_meta=pick('steps', 'training_meta'))

    def _configs_from_checkpoint(self, ckpt):
        from matformer.matformer_configs import MatformerConfigs
        if 'configs' in ckpt:
            return MatformerConfigs.create_configs(stdin=ckpt['configs'])
        hp = ckpt.get('hyper_parameters')
        if hp is not None:
            print("WARNING: You are restoring from a deprecated Lightning checkpoint")
            legacy = hp if isinstance(hp, dict) else {'config': hp}
            return MatformerConfigs.from_sections(self._configs_from_legacy_checkpoint(legacy))
        print("WARNING: The checkpoint doesn't contain a Config")
        return None

    @staticmethod
    def _configs_from_legacy_checkpoint(checkpoint: dict) -> dict:
        """
        TO BE REMOVED once old checkpoints fall out of use. Old checkpoints store a single
        'config' key holding an already-instantiated (old-style) ModelConfig that nested
        tokenizer_config/masking_config directly, instead of those being their own top-level
        sections as they are today. Splits that object into today's shape:
        {'model': ModelConfig, 'tokenizer': TokenizerConfig, 'masking': MaskingConfig}.
        Returned as a plain dict of instances; the caller wraps it via MatformerConfigs.from_sections().
        """        
        from matformer.dataclasses.model_dataclasses import ModelConfig,MaskingConfig,TokenizerConfig
        _d = lambda x: asdict(x) if hasattr(x, '__dataclass_fields__') else dict(x or {})
        d = dict(checkpoint['config'].__dict__)
        tok, mask = _d(d.pop('tokenizer_config', None)), _d(d.pop('masking_config', None))
 
        for k in ('vocab_size', 'pad_token_id', 'bos_token_id', 'eos_token_id', 'mask_token_id'):
            if k in d: tok[k] = d.pop(k)
        d['vocab_size'] = tok.get('vocab_size')          # ModelConfig keeps it too
        if 'tokenizer_name' in d: tok['pretrained_name'] = d.pop('tokenizer_name')
        for k in ('masked_substitution_rate', 'cloze_probability', 'random_probability', 'same_probability'):
            if k in d: mask[k] = d.pop(k)
 
        # Legacy layers kept attention scalars flat; today they live in sequence_mixer_config.
        # Also pre-fill q/k/v dims and head counts (get_layer_config does this lazily, but
        # head construction reads default_layer directly before that runs).
        hidden, heads = d.get('hidden_size'), d.pop('num_attention_heads', None)
        layers = d.get('custom_layers') or {}
        for lay in [d.setdefault('default_layer', {}), *layers.values()]:
            lay['sequence_mixer'] = lay.get('sequence_mixer', 'attention')
            smc = lay.setdefault('sequence_mixer_config', {})
            for f in ('attn_impl', 'sliding_window_size', 'positional_encoding', 'rope_theta'):
                if f in lay: smc.setdefault(f, lay.pop(f))
            if heads is not None:
                smc.setdefault('num_attention_heads', heads)
                smc.setdefault('num_key_value_heads', heads)
            if hidden is not None:
                for dim in ('q_dim', 'k_dim', 'v_dim'): smc.setdefault(dim, hidden)
 
        d['sliding_type'] = d.get('sliding_type') or 'disabled'
        if d.get('loss_type') in (None, 'normal'): d['loss_type'] = 'cross_entropy_loss'
 
        out = {'model':     ModelConfig.from_dict(d, strict=False),
            'tokenizer': TokenizerConfig.from_dict(tok, strict=False),
            'masking':   MaskingConfig.from_dict(mask, strict=False)}
        if (n := env_variables.legacy_tokenizer()):
            from matformer.matformer_tokenizers import MatformerTokenizer
            out['tokenizer'] = MatformerTokenizer.from_huggingface(n).config
        return out
