# matformer/matformer_configs.py
from __future__ import annotations

import copy
import dataclasses
import fnmatch
import hashlib
import itertools
import json
import os
import re
import warnings
import yaml
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

from matformer.matformer_registry import registry
from matformer.utils import matformer_assets
from matformer.dataclasses.matformer_config import MatformerConfig

SWEEP_NAME_LIMIT = 56 #@ TODO: all magics should be moved to env_vars
_SWEEP_SPLIT = re.compile(r'(?<!\\)\|')
_SWEEP_UNSAFE = re.compile(r'[^A-Za-z0-9.+_-]+')
_SWEEP_STEP = re.compile(r'_s_?(\d+)$')
_GENERIC_FIELDS = ('path', 'file', 'filename', 'dir', 'location', 'value')
_MODEL_SECTIONS = frozenset(('model', 'tokenizer', 'checkpoint', 'weights', 'plugin',
                             'parametrization', 'activation_store', 'virtual_model'))


class SweepPoint:
    __slots__ = ('index', 'values', 'name')

    def __init__(self, index: int, values: dict, name: str | None = None):
        self.index, self.values, self.name = index, values, name

    def describe(self) -> str:
        return '  '.join(f"{p}={os.path.basename(v) if isinstance(v, str) else v}"
                         for p, v in self.values.items())

    def asdict(self) -> dict:
        return {'name': self.name, 'index': self.index, 'values': dict(self.values)}

    def __str__(self) -> str: return self.name or ''
    def __repr__(self) -> str: return f"<sweep {self.index}: {self.name}>"


def _sweep_candidates(value: Any) -> list | None:
    if not isinstance(value, str) or '|' not in value:
        return None
    fields = _SWEEP_SPLIT.split(value)
    if len(fields) < 2:
        return None
    found, seen = [], set()
    for raw in fields:
        text = raw.strip().replace('\\|', '|')
        if not text:
            raise ValueError(f"'{value}': an empty candidate. Write '\\|' for a literal pipe.")
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError:
            parsed = text
        key = json.dumps(parsed, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            found.append(parsed)
    return found


def _harvest_sweeps(document: Any, prefix: str = '') -> tuple[Any, dict, set]:
    found, touched = {}, set()

    def walk(node, path):
        if isinstance(node, dict):
            return {k: walk(v, f"{path}.{k}") for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(v, f"{path}.{i}") for i, v in enumerate(node)]
        touched.add(path)
        opts = _sweep_candidates(node)
        if not opts:
            return node
        found[path] = opts
        return opts[0]

    return walk(document, prefix), found, touched


def _sweep_token(value: Any) -> str:
    if value is None: return 'null'
    if isinstance(value, bool): return 'on' if value else 'off'
    if isinstance(value, (list, tuple)):
        return '+'.join(_sweep_token(x) for x in value) or 'empty'
    if isinstance(value, dict):
        return '+'.join(f"{k}{_sweep_token(v)}" for k, v in value.items()) or 'empty'
    if isinstance(value, float): return f"{value:g}"
    text = str(value)
    if os.sep in text or '/' in text:
        text = os.path.splitext(os.path.basename(text.rstrip(os.sep + '/')))[0] or text
        if m := _SWEEP_STEP.search(text):
            return f"s{m.group(1)}"
    return _SWEEP_UNSAFE.sub('-', text).strip('-') or 'empty'


def _sweep_point_name(values: dict, forced: bool = False) -> str:
    parts = []
    for path, val in values.items():
        trail = path.split('.')
        leaf = trail[-2] if len(trail) >= 2 and trail[-1] in _GENERIC_FIELDS else trail[-1]
        parts.append(f"{_SWEEP_UNSAFE.sub('-', leaf)[:28]}-{_sweep_token(val)[:16]}")
    readable = '_'.join(parts).strip('_-') or 'point'
    if not forced and len(readable) <= SWEEP_NAME_LIMIT:
        return readable
    digest = hashlib.sha1(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:6]
    budget = SWEEP_NAME_LIMIT - len(digest) - len(f"+{len(parts)}") - 3
    kept, used = [], 0
    for part in parts:
        if used + len(part) + 1 > budget:
            break
        kept.append(part)
        used += len(part) + 1
    if len(kept) < len(parts):
        kept.append(f"+{len(parts) - len(kept)}")
    return f"{'_'.join(kept).strip('_-')}-{digest}"


def scope_artifact(value: Any, tag: str) -> Any:
    if value in (None, ''):
        return value
    text, suffix = os.path.splitext(str(value))
    if text == tag or text.endswith((f"_{tag}", f".{tag}")):
        return text + suffix
    if suffix and len(suffix) <= 8 and '/' not in suffix:
        return f"{text}.{tag}{suffix}"
    return f"{text}_{tag}"


def summarize_sweep(points: list[SweepPoint], out=print) -> None:
    if not points:
        out("No sweep declared: these configs are one run.")
        return
    out(f"Sweep: {len(points)} runs over {', '.join(points[0].values)}")
    for point in points:
        out(f"  [{point.index}] {point.name}\n      {point.describe()}")


class GroupConfig:
    def __init__(self, section_name: str | None = None, parent: GroupConfig | None = None):
        self.section_name = section_name
        self.parent = parent
        self.objects = []
        self.default = None

    def list_configs(self) -> list[str]:
        """Names of the configs in this group."""
        return self.objects

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        for k, v in self.items():
            yield k, v

    def items(self) -> list[tuple[str, Any]]:
        """(name, config) pairs."""
        return [(name, getattr(self, name)) for name in self.objects]

    def add_or_update_dataclass(self, section_name: str, object_name: str, section_config: dict, dataclass_obj: type[MatformerConfig]) -> None:
        """Add a new config or update the existing one with the same name."""
        if self.parent is not None:
            assert section_name == self.section_name, (
                f"FATAL: This is the GroupConfig for {self.section_name}, but you are trying "
                f"to add a config with section name: {section_name}"
            )
            if self.section_name not in self.parent.objects:
                self.parent.objects.append(self.section_name)

        key = object_name if self.parent is not None else section_name
        is_new = key not in self.objects

        if is_new:
            setattr(self, key, dataclass_obj.from_dict(section_config, strict=False))
            self.objects.append(key)
        else:
            existing = getattr(self, key)

            # If incoming config does not specify a type, preserve existing (more specific) type
            if 'type' not in section_config and type(existing) is not dataclass_obj:
                dataclass_obj = type(existing)

            if type(existing) is not dataclass_obj:
                # Type change with explicit type field
                skip = set(getattr(existing, '_linked_fields', [])) | set(getattr(existing, '_ref_fields', {}).keys())
                explicit_fields = getattr(existing, '_explicit_fields', set())
                base_fields = {
                    k: v for k, v in existing.asdict(include_defaults=False).items()
                    if k not in skip and k in explicit_fields
                }
                merged_config = {**base_fields, **section_config}
                setattr(self, key, dataclass_obj.from_dict(merged_config, strict=False))
            else:
                setattr(self, key, existing.update(section_config))

        if is_new and self.parent is not None and self.default is None:
            self.default = key

    def set_default(self, name: str) -> None:
        """Make `name` the default entry."""
        assert name in self.objects, f"You are trying to set {name} as default, but it is not registered in this group"
        self.default = name

    def instances(self) -> list[Any]:
        """All the configs, flattened."""
        out = []
        for name in self.objects:
            obj = getattr(self, name)
            if isinstance(obj, GroupConfig):
                out.extend(obj.instances())
            else:
                out.append(obj)
        return out

    def remove_section(self, section_name: str) -> GroupConfig:
        """Drop a section if present."""
        if section_name in self.objects:
            self.objects.remove(section_name)
        if hasattr(self, section_name):
            delattr(self, section_name)
        return self

    def asdict(self, include_defaults: bool = False) -> list[dict]:
        """Every config as a dict."""
        return [getattr(self, name).asdict(include_defaults) for name in self.objects]
    """
    def __getattr__(self, attribute):
        Unknown attribute access falls through to the group's default entry, e.g.
        configs.data.batch_size resolving via configs.data.train (the default)
        if self.default:
            return getattr(getattr(self, self.default), attribute)
        raise AttributeError(f"'{self.section_name}' has no attribute '{attribute}' and no default entry is set")
    """
    def __repr__(self) -> str:
        return f"<{self.section_name}: {', '.join(self.objects)} (default={self.default})>"


class MatformerConfigs(GroupConfig):
    def __init__(self):
        super().__init__()
        self.known_categories = registry.list_categories()
        self.sweeps, self.active_sweep = {}, None

    def load_config(self, configs_paths: str | list[str] | None = None, stdin: str | dict | None = None, resolve: bool = True) -> None:
        """Load configs from yaml/json files and/or a string or dict."""
        assert configs_paths or stdin is not None, "Provide either config file path(s) or a stdin string"
        if stdin is not None:
            self.import_config(stdin if isinstance(stdin, dict) else yaml.safe_load(stdin))
        if configs_paths is not None:
            for config_path in ([configs_paths] if isinstance(configs_paths, str) else configs_paths):
                config_path = matformer_assets.expand(config_path)
                extension = config_path.split('.')[-1]
                assert extension in ('yaml', 'json'), "Please provide either a yaml or a json file."
                with open(config_path) as f:
                    config_dict = yaml.safe_load(f) if extension == 'yaml' else json.load(f)
                self.import_config(config_dict, base_dir=os.path.dirname(os.path.abspath(config_path)))
        if resolve:
            self.resolve_references()

    def import_config(self, config_dict: dict, base_dir: str = '.', sweeps_on: bool = True) -> None:
        """Merge a config dict into this object, following includes."""
        config_dict = matformer_assets.expand_tree(config_dict)
        includes = config_dict.pop('includes', None)
        if includes:
            includes = [includes] if isinstance(includes, str) else includes
            self.load_config([os.path.join(base_dir, inc) for inc in includes], resolve=False)
        for legacy_section in ("saver",):
            if legacy_section in config_dict and legacy_section not in self.known_categories:
                warnings.warn(
                    f"Ignoring deprecated config section '{legacy_section}' "
                    f"(folded into 'checkpoint'/'training').",
                    DeprecationWarning,
                    stacklevel=2,
                )
                config_dict.pop(legacy_section)
        declared_sections = config_dict.keys()
        if declared_sections - self.known_categories:
            raise ValueError(f"Unknown config section(s) {sorted(declared_sections - self.known_categories)}. Available: {sorted(self.known_categories)}")
        for section_name, sections_config in config_dict.items():
            listed = section_name in registry.list_categories(multi_only=True)
            if not listed:
                assert isinstance(sections_config, dict), f"You are providing a list of configs for section '{section_name}', but it supports only a single configuration. More than one {section_name} sections cannot co-exist in the same config."
            if listed and not hasattr(self, section_name):
                setattr(self, section_name, GroupConfig(section_name, parent=self))
            entries = sections_config if isinstance(sections_config, list) else [sections_config]
            for position, section_config in enumerate(entries):
                section_type = section_config.get('type', None)
                object_name = section_config.get('name', None)
                dataclass_obj = registry.get_definition(section_name, section_type)
                if not dataclass_obj:
                    raise ValueError(f"No config dataclass registered for section '{section_name}', type '{section_type}'")
                if object_name is None:
                    object_name = getattr(dataclass_obj, 'name', None) or f'default_{section_type}'
                    if listed and len(entries) > 1:
                        object_name = f'{object_name}_{position}'
                target = getattr(self, section_name) if listed else self
                if sweeps_on:
                    prefix = f"{section_name}.{object_name}" if listed else section_name
                    section_config, found, touched = _harvest_sweeps(section_config, prefix)
                    self.sweeps.update(found)
                    for path in touched:
                        if path not in found:
                            self.sweeps.pop(path, None)
                target.add_or_update_dataclass(section_name, object_name, section_config, dataclass_obj)

    @staticmethod
    def _patch(node: Any, keys: list[str], value: Any, path: str = '') -> Any:
        """Return `node` with the value at `keys` replaced (configs, dicts, lists)."""
        if not keys:
            return value
        head, *rest = keys
        if isinstance(node, MatformerConfig):
            child = value if not rest else MatformerConfigs._patch(node.get(head), rest, value, path)
            return node.update({head: child})
        is_number = head.lstrip('-').isdigit()
        index = None
        if isinstance(node, dict):
            if head in node:
                index = head
            elif is_number and int(head) in node:
                index = int(head)
        elif isinstance(node, (list, tuple)) and is_number and 0 <= int(head) < len(node):
            index = int(head)
        if index is None:
            raise ValueError(f"'{path}': no such field '{head}' inside {type(node).__name__}")
        out = list(node) if isinstance(node, (list, tuple)) else dict(node)
        out[index] = MatformerConfigs._patch(node[index], rest, value, path)
        return out

    def set_value(self, path: str, value: Any, declare: bool = True, resolve: bool = True) -> MatformerConfigs:
        """Set a dotted path like 'model.hidden_size' to a value."""
        section, *rest = str(path).split('.')
        held = getattr(self, section, None)
        if held is None:
            raise ValueError(f"'{path}': these configs have no '{section}' section "
                             f"({', '.join(self.objects) or 'none loaded'})")
        if declare:
            found = _sweep_candidates(value)
            if found is None:
                self.sweeps.pop(path, None)
            else:
                self.sweeps[path] = found
                value = found[0]
        if isinstance(held, GroupConfig):
            if rest and rest[0] in held.objects:
                name, rest = rest[0], rest[1:]
            elif held.default is not None:
                name = held.default
            else:
                raise ValueError(f"'{path}': section '{section}' has no entry named "
                                 f"{rest[:1]} and no default one ({', '.join(held.objects)})")
            setattr(held, name, self._patch(getattr(held, name), rest, value, path))
        else:
            setattr(self, section, self._patch(held, rest, value, path))
        if resolve:
            self.resolve_references()
        return self

    def set_override(self, overrides: str | list[str]) -> None:
        """Apply 'path=value' overrides."""
        if isinstance(overrides, str):
            overrides = [overrides]
        for override in overrides:
            path, value = override.split('=', 1)
            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError:
                value = value.strip().strip('"\'')
            self.set_value(path.strip(), matformer_assets.expand(value))

    def checkpoint_path(self, name: str | None = None) -> str | None:
        """Path of the checkpoint `name` (or the default one)."""
        group = getattr(self, 'checkpoint', None)
        if group is None:
            return None
        if not isinstance(group, GroupConfig):
            return group.get('path')
        entry = getattr(group, name or group.default, None)
        return entry.get('path') if entry is not None else None

    def check_sweeps(self) -> MatformerConfigs:
        """Raise if a swept path does not exist."""
        for path in self.sweeps:
            section, *rest = path.split('.')
            node = getattr(self, section, None)
            if node is None:
                raise ValueError(f"swept '{path}': these configs have no '{section}' section "
                                 f"({', '.join(self.objects) or 'none loaded'})")
            if isinstance(node, GroupConfig):
                if rest and rest[0] in node.objects:
                    node, rest = getattr(node, rest[0]), rest[1:]
                elif node.default is not None:
                    node = getattr(node, node.default)
                else:
                    raise ValueError(f"swept '{path}': section '{section}' has no entries yet")
            for key in rest:
                valid = ([f.name for f in dataclasses.fields(node)]
                         if hasattr(node, '__dataclass_fields__') else [])
                if valid and key not in valid:
                    raise ValueError(f"swept '{path}': '{key}' is not a field of "
                                     f"{type(node).__name__} (available: {', '.join(sorted(valid))}). "
                                     f"Hint: 'type' and 'name' pick which config an entry *is*, "
                                     f"and cannot be swept.")
                node = node.get(key)
        return self

    def model_axes(self) -> dict[str, list]:
        """Sweep axes coming from checkpoint paths that expand to several models."""
        group = getattr(self, 'checkpoint', None)
        if not isinstance(group, GroupConfig):
            return {}
        axes = {}
        for name, entry in group.items():
            path = f"checkpoint.{name}.path"
            found = [one for candidate in (self.sweeps.get(path) or [entry.path])
                     for one in entry.expand(candidate)]
            if len(found) > 1:
                axes[path] = found
        return axes

    def _config_entries(self):
        for name in self.objects:
            node = getattr(self, name)
            if isinstance(node, GroupConfig):
                for entry in node.objects:
                    yield node, entry, getattr(node, entry)
            else:
                yield self, name, node

    def iter_entries(self) -> Iterator[tuple[str, str | None, Any]]:
        """Yield (section, entry_name_or_None, dataclass) for every loaded config instance."""
        for section in list(self.objects):
            obj = getattr(self, section)
            if isinstance(obj, GroupConfig):
                for name, child in obj.items():
                    if hasattr(child, "__dataclass_fields__"):
                        yield section, name, child
            elif hasattr(obj, "__dataclass_fields__"):
                yield section, None, obj

    def crosses_model(self) -> bool:
        sections = {p.split('.')[0] for p in self.sweeps} | {p.split('.')[0] for p in self.model_axes()}
        return bool(sections & _MODEL_SECTIONS)

    def sweep_points(self, selection: Any = None) -> list[SweepPoint]:
        """All sweep points (Cartesian product), optionally filtered by 1-based indices or globs."""
        self.check_sweeps()
        axes = self.model_axes()
        dims = {**axes, **{p: v for p, v in self.sweeps.items() if p not in axes}}
        if not dims:
            points = []
        else:
            keys = list(dims)
            points = [SweepPoint(i, dict(zip(keys, combo)))
                      for i, combo in enumerate(itertools.product(*(dims[k] for k in keys)), 1)]
            for forced in (False, True):
                for pt in points:
                    pt.name = _sweep_point_name(pt.values, forced=forced)
                if len({pt.name for pt in points}) == len(points):
                    break
        if selection is None or str(selection).strip() in ('', 'all', '*'):
            return points
        if not points:
            raise ValueError(f"'{selection}' selects sweep points, but these configs declare no sweep.")
        wanted = []
        for clause in str(selection).replace(' ', ',').split(','):
            if not clause:
                continue
            hits = [pt for pt in points
                    if (clause.isdigit() and pt.index == int(clause)) or fnmatch.fnmatch(pt.name, clause)]
            if not hits:
                raise ValueError(f"'{clause}' is not a point of this sweep: {', '.join(pt.name for pt in points)}")
            wanted.extend(pt for pt in hits if pt not in wanted)
        return wanted

    def sweep_variant(self, point: SweepPoint) -> MatformerConfigs:
        """Return a detached copy with `point` applied and `_sweep_scoped` artifacts renamed."""
        twin = type(self)()
        twin.import_config(copy.deepcopy(self.asdict(include_defaults=False)), sweeps_on=False)
        for path, val in point.values.items():
            twin.set_value(path, val, declare=False, resolve=False)
        twin.sweeps, twin.active_sweep = {}, point
        for holder, key, inst in twin._config_entries():
            fields = getattr(type(inst), '_sweep_scoped', None)
            if not fields or inst.get('readonly'):
                continue
            patch = {f: scope_artifact(v, point.name) for f in fields if isinstance(v := inst.get(f), str) and v}
            if patch:
                setattr(holder, key, inst.update(patch))
        twin.resolve_references()
        return twin

    def sweep_variants(self, selection: Any = None) -> list[MatformerConfigs]:
        """One configs object per sweep point (just [self] if no sweep)."""
        points = self.sweep_points(selection)
        return [self] if not points else [self.sweep_variant(pt) for pt in points]

    def resolve_references(self, strict: bool = False) -> None:
        """Link ref fields and linked fields to the sections they point to."""
        for instance in self.instances():
            for field_name, target_section in getattr(instance, '_ref_fields', {}).items():
                if not hasattr(self, target_section):
                    if target_section in getattr(instance, '_mandatory_references', []):
                        raise ValueError(f"'{instance} {instance.name}' requires section '{target_section}' (field '{field_name}'), but it is absent from the config")
                    setattr(instance, target_section, None)
                    continue
                target = getattr(self, target_section)
                referenced_name = getattr(instance, field_name)
                if not isinstance(target, GroupConfig):
                    raise ValueError("You used _ref_fields but the requested section is a non-listed section, thus you must use _linked_fields instead.")
                if referenced_name not in target.objects:
                    raise ValueError(f"'{instance.name}.{field_name}' references '{referenced_name}', not a registered variant of '{target_section}'")
                setattr(instance, target_section, getattr(target, referenced_name))
            for field_name in getattr(instance, '_linked_fields', []):
                if strict and not hasattr(self, field_name):
                    raise ValueError(f"'{instance} {instance.name}' requires section {field_name}, but it is absent from the config. Available sections: {self.list_configs()}")
                setattr(instance, field_name, getattr(self, field_name, None))
        training_cfg = getattr(self, "training", None)
        if training_cfg is not None:
            from matformer.dataclasses.matformer_config import RuntimeConfig
            runtime_fields = RuntimeConfig.runtime_field_names()
            for instance in self.instances():
                if instance is training_cfg or not isinstance(instance, RuntimeConfig):
                    continue
                explicit = getattr(instance, "_explicit_fields", set())
                for fname in runtime_fields:
                    if fname not in explicit:
                        setattr(instance, fname, getattr(training_cfg, fname))

    def instantiate(self, section_name: str, object_name: str | None = None, *args, **kwargs) -> Any:
        """Build the implementation class for a section entry."""
        assert 'config' not in kwargs, "'config' is a reserved kwarg for instantiate()."
        target = getattr(self, section_name)
        if isinstance(target, GroupConfig):
            target = getattr(target, object_name or target.default)
        impl_cls = registry.create(target._matformer_category, target._matformer_variant, config=target, **kwargs)
        return impl_cls

    def asdict(self, include_defaults: bool = False) -> dict[str, Any]:
        """All the sections as a dict."""
        return {name: getattr(self, name).asdict(include_defaults) for name in self.objects}

    def save_config(self, path: str | None = None, fmt: str = 'yaml', include_defaults: bool = False, exclude: list[str] | None = None) -> str | dict:
        """Dump the configs as yaml/json (written to `path` if given) or a dict."""
        exclude = set(exclude or [])
        data = {k: v for k, v in self.asdict(include_defaults).items() if k not in exclude}
        if fmt == 'dict':
            return data
        dumped = yaml.safe_dump(data, sort_keys=False) if fmt == 'yaml' else json.dumps(data, indent=2)
        if path:
            with open(path, 'w') as f:
                f.write(dumped)
        return dumped

    def convert_and_import(self, definition: dict | str, source: dict) -> MatformerConfigs:
        """Build configs from a foreign `source` dict using a mapping definition."""
        if not isinstance(definition, dict):
            with open(definition) as f:
                definition = yaml.safe_load(f)

        built = defaultdict(dict)
        assigned = []  # (section, dotted field, value)

        for section, section_defaults in definition.get('defaults', {}).items():
            try:
                built[section].update(section_defaults)
            except Exception as e:
                print(f"Problem with interpretation of section {section} with defaults {section_defaults}")
                raise e
        for key, field_map in definition.items():
            if not key.endswith('_mapping') or key == 'weight_mapping':
                continue
            section = key[:-len('_mapping')]
            for target_field, source_path in field_map.items():
                value = source
                try:
                    for part in (source_path.split('.') if isinstance(source_path, str) else source_path):
                        value = value[part]
                except (KeyError, TypeError):
                    continue
                assigned.append((section, target_field, value))

        for dotted, expr in definition.get('derived', {}).items():
            section, field = dotted.split('.', 1)
            assigned.append((section, field, eval(str(expr), {}, source)))

        for section, field, value in assigned:
            *path, leaf = field.split('.')
            node = built[section]
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = value

        self.load_config(stdin=dict(built))
        return self

    def __repr__(self) -> str:
        return f"MatformerConfigs({', '.join(self.objects)})"

    @classmethod
    def create_configs(cls, configs_paths: str | list[str] | None = None, overrides: str | list[str] | None = None, stdin: str | dict | None = None) -> MatformerConfigs:
        """Make a configs object, load files/stdin and apply overrides."""
        config_inst = cls()
        if configs_paths or stdin is not None:
            config_inst.load_config(configs_paths=configs_paths, stdin=stdin)
        if overrides:
            config_inst.set_override(overrides)
        return config_inst

    def merge_sections(self, sections: dict) -> MatformerConfigs:
        """Add ready-made sections as they are."""
        for name, value in sections.items():
            if name not in self.objects:
                self.objects.append(name)
            setattr(self, name, value)
        return self

    @classmethod
    def from_sections(cls, sections: dict) -> MatformerConfigs:
        """Make a configs object from ready-made sections and resolve references."""
        configs = cls().merge_sections(sections)
        configs.resolve_references()
        return configs

    @classmethod
    def soft_load(cls, path: str | os.PathLike) -> tuple[MatformerConfigs | None, list[str]]:
        """Load a config file leniently, salvaging valid sections and collecting warnings."""
        file = str(path)
        with open(file, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if raw is None or raw == {}:
            return None, []
        if not isinstance(raw, dict):
            raise ValueError(f"config '{file}' must be a YAML mapping, got {type(raw).__name__}")
        warnings_list: list[str] = []
        configs = cls()
        try:
            configs.load_config([file], resolve=False)
        except Exception as first_err:
            configs = cls()
            base_dir = os.path.dirname(os.path.abspath(file))
            working = dict(raw)
            includes = working.pop("includes", None)
            if includes:
                inc_list = [includes] if isinstance(includes, str) else list(includes)
                try:
                    configs.load_config([os.path.join(base_dir, inc) for inc in inc_list], resolve=False)
                except Exception as inc_err:
                    warnings_list.append(f"includes: {inc_err}")
            for sec_name, sec_val in working.items():
                val = copy.deepcopy(sec_val)
                if sec_name == "model" and isinstance(val, dict) and val.get("type") == "language_model":
                    val["type"] = "default"
                    val.setdefault("model_class", "language_model")
                    warnings_list.append(
                        "normalized model.type 'language_model' -> type 'default' with model_class='language_model'"
                    )
                try:
                    configs.import_config({sec_name: val}, base_dir=base_dir)
                except Exception as sec_err:
                    warnings_list.append(f"{sec_name}: {sec_err}")
            if not list(configs.iter_entries()):
                raise ValueError(f"failed to load config '{file}': {first_err}") from first_err
        try:
            configs.resolve_references()
        except Exception as ref_err:
            warnings_list.append(f"references: {ref_err}")
        return configs, warnings_list


def ensure_multi_entry(doc: dict, section: str, name: str | None = None, *, create: bool = True) -> dict | None:
    entries = doc.setdefault(section, [])
    if isinstance(entries, dict):
        entries = [entries]
        doc[section] = entries
    target = name or (entries[0].get("name") if entries and isinstance(entries[0], dict) else "default")
    match = next((e for e in entries if isinstance(e, dict) and e.get("name") == target), None)
    if match is None and create:
        match = {"name": target}
        entries.append(match)
    return match


def set_in_doc(doc: dict, override: str) -> None:
    path, _, value = override.partition("=")
    parts = path.split(".")
    value = matformer_assets.shrink(yaml.safe_load(value))
    section, rest = parts[0], parts[1:]
    if section in registry.list_categories(multi_only=True):
        entry_name = rest[0] if rest else "default"
        node = ensure_multi_entry(doc, section, entry_name, create=True)
        rest = rest[1:]
    else:
        node = doc.setdefault(section, {})
    for part in rest[:-1]:
        node = node.setdefault(part, {})
    if rest:
        node[rest[-1]] = value


def format_sweep_header(index: int, total: int, point: SweepPoint | None) -> str:
    desc = point.describe() if point is not None else ""
    return f"\n=== Run {index}/{total} of the sweep ===  {desc}".rstrip()


def iter_sweep_variants(
    configs: MatformerConfigs,
    selection: Any = None,
    *,
    announce: bool = True,
) -> Iterator[tuple[int, int, SweepPoint | None, MatformerConfigs]]:
    """Yield ``(index, total, point, variant_configs)`` for a training or config sweep."""
    variants = configs.sweep_variants(selection)
    total = len(variants)
    if announce and total > 1:
        summarize_sweep([v.active_sweep for v in variants if v.active_sweep is not None])
    for index, variant in enumerate(variants, 1):
        point = variant.active_sweep
        if announce and total > 1:
            print(format_sweep_header(index, total, point), flush=True)
        yield index, total, point, variant


def iter_sweep_models(
    configs: MatformerConfigs,
    *,
    model: str | None = None,
    selection: Any = None,
    map_location: Any = "cpu",
    dtype: Any = None,
    inference: bool = True,
    announce: bool = True,
) -> Iterator[tuple[int, int, SweepPoint | None, dict, MatformerConfigs]]:
    """Yield ``(index, total, point, loaded, run_configs)`` across a sweep, reusing the loaded
    model when the sweep does not cross model/checkpoint sections and freeing GPU memory cleanly
    between rebuilds."""
    import gc
    import torch
    from matformer.matformer_wrapper import load_model

    if dtype is None:
        dtype = torch.bfloat16
    points = configs.sweep_points(selection)
    items = points or [None]
    total = len(items)
    if announce and total > 1:
        summarize_sweep(points)
    rebuild, loaded = configs.crosses_model(), None
    for index, point in enumerate(items, 1):
        if loaded is None or rebuild:
            if loaded is not None:
                prev = loaded
                loaded = None
                del prev
                gc.collect()
                from matformer.utils.gpu import accelerator
                accelerator.empty_cache()
            target_cfg = configs if point is None else configs.sweep_variant(point)
            loaded = load_model(
                path=model,
                map_location=map_location,
                dtype=dtype,
                inference=inference,
                configs=target_cfg,
            )
            run = loaded["configs"]
            if point is not None and getattr(run, "active_sweep", None) is None:
                run.active_sweep = point
        else:
            run = loaded["configs"].sweep_variant(point)
        if announce and total > 1:
            print(format_sweep_header(index, total, point), flush=True)
        yield index, total, point, loaded, run

