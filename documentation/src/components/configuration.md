---
title: Configuration
short_description: How the configuration system of Matformer works and how the YAML file are parsed.
sources:
  - matformer/matformer_configs.py
  - matformer/dataclasses/matformer_config.py
  - matformer/utils/matformer_assets.py
  - matformer/sweeps.py
---
# Configuration

Matformer contains a complex configuration system that is able to control in an integrated manner all the framework's components.
Classes that requires a configuration must have their dataclass. This dataclass is automatically discovered by the [[components/registry | MatformerRegistry]] with the [[components/registry#linking-config-dataclasses | decorator]] `@register_dataclass`. (which automatically links a dataclass with its implementation(s))

The [[file:matformer/matformer_configs.py:MatformerConfigs | MatformerConfigs]] class is then able to load YAML/JSON config file(s) into a tree of typed `MatformerConfig` dataclasses which are then used by the actual components. Matformer tries to avoid big argument passing to classes and methods: the framework is rich of dataclasses to keep the code easier to read and better organised.

Because dataclasses are very flexible and able to configure almost every aspect of the framework, you can use the [[configuration/index | configuration reference]] to explore all the configuration's options for anything registered in the [[components/registry | MatformerRegistry]]. This is also the best way to understand all the options supported by the framework.

## How MatformerConfigs works

For example, let's assume the YAML contains:

```yaml
data:
  - name: train
    type: HFDataset
  - name: test
    type: HFDataset
```

This means that `MatformerConfigs` will look in the registry for a dataclass for the category `data` and of variant `HFDataset`, which is addressed by the special `type` key. If the `type` key is missing, `MatformerConfigs` will use the category's default (`default=True` in the registry).

Another special, optional, key is `name`, as it is specialized for giving a unique alias to a specific object in the Configs system: this is necessary when the objects present in the configuration compose with each other, for example when a specific [[MatformerTask | evaluation task]] refers to a specific dataset on which the task is evaluated.

### Includes
When a `MatformerConfigs` is created or updated, it is possible to provide several files (ex. a list of YAMLs). In this case, the order may be important: if a section is declared more than once, its existing fields are patched from left to right, the latest imported file wins. Files may also include other files by declaring a special section `includes`. Includes are the first element resolved, so they are lowest priority. Highest priority are `overrides`, which can be set at any moment and give the user a final decision over the `MatformerConfigs` object.

### Listed ("Multi") configuration objects
An important distinction is that some categories only allow for a single configuration object; for example, it is possible to have only a single `model` section and so if more than one `model` section is present, their content get merged as explained above. Some categories, however, may allow for more than one configured object, as it is the case for the [[data/data-module | data]] and [[tasks/index | task]] sections. They are distinguished because their dataclass inherit from `MatformerMultiConfig` instead of `MatformerConfig`. When it is initialized, `MatformerConfigs` automatically checks if there are inconsistencies (clearly, all the variants of a category must either be all grouped or all listed).

### Linked configs
It is particularly for `MultiConfigs` dataclasses that the `name` field exists, in order to avoid ambiguities. In this way, it is possible to have named object in the configuration tree, and those objects can refer to each other. This behaviour is governed by the dataclass itself, thanks to three `ClassVar`:

```python
_ref_fields: ClassVar[dict] = {"ref_section": "section_name"}
```

`_ref_fields` in this case is saying to `MatformerConfigs` that the configuration's key `ref_section` must contain the reference to an object registered in the section `section_name`. For example, `_ref_fields: ClassVar[dict] = {"ref_data": "data"}` means that the configuration of this object should contain a field called `ref_data` containing the name of a (named) object insterted in the `data` section.

If this is the data section:

```yaml
data:
  - name: train
    type: HFDataset
  - name: test
    type: HFDataset
```

this means that this config should contain a `ref_data` key with either `train` or `test` as a value.
The referenced object is automatically looked for by the `MatformerConfigs` systems. If it missing, no errors are raised if the key doesn't appear in the `_mandatory_references: ClassVar[list] = []` classvar; in the counter case, an exception is raised. After the object is looked for, it is automatically linked: this means that calling `my_section.ref_data` will resolve to `data.train`.

```yaml
my_section:
  my_value: 1
  foo_value: bar
  ref_data: train
```

Because this `linking` capability can be useful in some cases, the `linked_fields` classvar acts a syntactic sugar to directly have a specific section linked inside the configuration object.

### Direct instantiation of the object
A `MatformerConfig` object can also be used to rapidly instantiate the configured object. For example, if we have loaded a [[registry_category:tokenizer | tokenizer]]'s configuration:

```yaml
tokenizer:
  type: huggingface
  pretrained_name: mrinaldi/Gettone
```

we can get an instance of the actual tokenizer with `configs.tokenizer.instantiate()`. By default, re-instantiating the same dataclass (ex. configs.tokenizer.instantiate() will return the same object, instantiated through the [[components/registry | registry]] and cached. If a fresh object is needed, instantiate should be called with the parameter use_cache set to False (or refresh=True to refresh the cached instance for later re-use).

## Sweeps

A value can declare several candidates separated by a pipe (`|`): in this case the configuration describes a "sweep":

```yaml
training:
  lr: 2e-3 | 1e-4 | 5e-5
model:
  pooling_type: attention | mean
task:
  - name: test
    topk: false | true
```

When `MatformerConfigs` loads a configuration, it scans every scalar field for unescaped pipes (if you need a pipe character in a string, escape it with `\|`), parses each candidate as YAML, removes duplicates, and records the field as a sweep axis. Sweeps can also be declared directly from the command line without editing any file, using `--override 'training.lr=5e-4|1e-4'`. Two structural keys, `type` and `name`, cannot be swept because they decide which dataclass an entry is in the first place. On top of explicit pipe-separated values, a `checkpoint` entry that expands to multiple files (for example, evaluating every N-th saved step of a run) automatically becomes a sweep axis too.

Each combination in the Cartesian product of all axes becomes a `SweepPoint` with a 1-based index and a readable short name derived from the varied fields (hashed if the name gets too long). The planned expansion can be checked before launching the job with `--sweeps`:

```bash
python3 train_model.py --cfg exp.yaml --sweeps
python3 run_task.py --cfg exp.yaml --sweeps
```

This prints every point, its index, its generated name, and the fields it overridesn. If you only want to execute one point, or a subset of them, pass `--sweep` with 1-based indices, name globs, or a comma-separated list of both:

```bash
python3 train_model.py --cfg exp.yaml --sweep 2
python3 run_task.py --cfg exp.yaml --sweep "1,3"
python3 train_model.py --cfg exp.yaml --sweep "*lr-1e-4*"
```

You can combine `--sweeps` and `--sweep` to verify that a filter selects the points you expect before committing to the run.

Any dataclass can declare `_sweep_scoped` fields (for instance, `run_name` and `checkpoint_name` on `TrainingConfig`): when `MatformerConfigs` builds the variant for a sweep point, those artifact names are tagged with the point's name, so different points never overwrite each other's checkpoints or logs, and [[training/checkpointing | CheckpointDirectoryManager]] keeps them organized under their own sweep folder and annotated in [[training/logger | RunDB]]. When running tasks across a sweep that does not touch model, tokenizer, checkpoint, weight, or plugin sections, the runner keeps the model loaded in memory and reuses it across points to avoid wasteful reloads.
