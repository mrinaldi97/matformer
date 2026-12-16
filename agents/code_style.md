# Code style

Matformer is a highly modular, DRY and hand-crafted library. Lean, compact code is better than spaghetti or feature creep. A single line that does the job beats a hundred.

## Principles

- **DRY above all.** Before writing code, look for a similar pattern already in the codebase, abstract it a bit more and recycle it. If two components do similar things, build a more abstract component and use it for both. Do not create hundreds of narrow siblings: widen a concept (a flag, a column, a parameter) instead. Exploit live registry discovery and architecture map before ingesting great amounts of LOCs.
- **Simple over exhaustive.** Prefer smaller, simpler, easier-to-test code, over code that tries to cover every strange combination of options. Cover the common scenario; support exotic settings only when they are "free".
- **Targeted edits.** Change only what the task needs. No scope creep, no refactor of untouched parts, no rewriting whole files or large chunks. Preserve existing comments, style and structure.
- **Fix at the root, at the highest possible level.** No hacky workarounds, no band-aids that only make a test pass. NEVER EMBED important logic inside commands or, even worst, GUI components. Always find what is the "real root" of what you are adding, and do the extension there, recycling and expanding the existing logic, not directly downstreams. Fix a problem consistently (e.g. a dtype bug is fixed where the dtype is decided, not by casting downstream).
- **Fail loudly.** A missing socket, a missing implementation, a bad config or a wrong kernel argument must raise, never be ignored silently. Tracebacks must be informative and point to the user's problem, not to the registry. Pass all arguments to kernels: if one does not support them it crashes, which is intended.
- **No magic.** No magic numbers or hardcoded paths! Each single constant MUST live in `env_vars.py`. Paths are relative or use the `MATFORMER_ASSETS` folder. Whenever you find magics scattered around move to env_vars.py, document it and assign to an environment variable.

## Framework idioms
- **Configs are dataclasses.** Add an option with a sensible default instead of `if getattr(...)` checks. Unneeded parameters must default to the plain behaviour (e.g. no `num_key_value_heads` means MHA). Never parse raw YAML: use `MatformerConfigs` (overrides, linked fields, `set_override`). One concept gets one name across the repo.
- **Plugins, sockets, stream, register...** Don't be confused about those term. Be sure you understand them fully. New model logic follows the existing pattern (see `heads.py`, `norm_positions.py`, `stream.py`). An empty socket is an identity, so use sockets instead of branching. Per-layer variation goes through `custom_layers`, and new norm positions go in the norm position declaration file.
- **Config conflicts.** Cheap conflicts (data vs model vs training, e.g. batch size, number of classes) are resolved with an override plus a warning, with no helper function and very few lines. If resolving needs a dataset scan or a rethink of the framework, raise and stop.
- **Everything goes through the registry**, including linear layers inside kernels (never instantiate `nn.Linear` directly), tokenizers, splitters and kernels. Implementations may expose `_test` (cheap check run at instantiation, failure stored globally). Use *constraints* (e.g. `is_training`, softcap, offset mappings) for what selects or excludes an implementation, and *metadata* (e.g. `is_interpretable`) for descriptive facts. Do not let the two concepts overlap. Prefer forcing behaviour through constraints over extra arguments or delegate hacks.
- **TensorDC everywhere.** The framework runs only on `TensorDC` (`NormalTensor`, `PaddedTensor`, `UnpaddedTensor`). Kernels receive tensor dataclasses, not bare tensors, and use the ".apply" sugar defined in `tensors_dataclasses.py`.
- **Use the library's own sugar.** Reach parameters through `ParameterEditor`, `_p` (wildcards included), the plugin system and socket APIs, never through fragile name mappings like `inner.weight`. If the sugar is missing, add a tiny method to the base class.
- **Reuse existing components.** Cache and collect activations with the activation store (a plugin) and `VirtualModel`, not custom code. Tasks are the generic execution unit (also used for evaluation during training). Extend and abstract what exists: one weights-selection mechanism (`wanted`/`discard`) serves every loading path.
- **Plugins** are mountable and removable at runtime. Distinguish plugins that belong to the model from temporary additions.


## Architecture of entry points and interfaces

- Scripts in the repo root (`train_model.py`, `run_task.py`, `cli.py`) are thin: argparse and a `main`. Logic lives inside `matformer/`.
- Interactive behaviour is built on registered command sets (`MatformerCommands`). Subcommands are autodiscovered by the registry. If a command is missing, add it so every interface (cmd2, GUI, scripts, MCP) shares it.
- Server, commands, GUI features and GUI rendering are separate layers. Heavy lifting stays in the backend and returns structured objects (`Table`, presentation objects).

## GUI
Strictly follow the gui/agents.md file!
Three layers with strict separation:

1. **TOML** defines everything declarative: pages, tables, buttons, menus, context menus, wizards, user-facing strings, file filters and actions (mostly commands).
2. **Frontend-independent translation layer** holds the Python logic (exports, computations, turning TOML into a small set of primitives).
3. **Renderer** (Tk today) only implements abstract primitives (file manager, table, plot, form, dialog). No Matformer-specific logic, strings, menus or wizards in it.

Ask of every component: could a ncurses, web or other-toolkit renderer reuse this, and could the primitive be used in an unrelated program? Primitives are called by generic names from TOML (`file-manager`), never by `gui.tk...`. Extend the DSL when expressiveness is missing. Keep few files and little code.

## Writing

- No docstrings and explanatory comment slop; the maintainer will comment himself in case. Never use long decorative comments.
- User-facing strings are short and plain: no chatty subtitles, no implementation details, no rhetorical filler, no "it's not X, it's Y", no em dashes.


## Other things to remember

- **HF models** are loaded with `hf://` as the model path; the prefix is stripped only for the tokenizer. Adapters are resolved by a YAML with the exact model name (use a YAML with `alias:` for variants). 
- **Unpadded tensors.** Training uses `UnpaddedTensor` by default, so the unpadded path must be efficient and the padded path only needs to work. Avoid `pad()`/`unpad()` round trips and `.to(device)` of `cu_seqlens` in hot paths. Learned positional embeddings (BERT) must work with unpadded input. Single sequences must be wrapped in `NormalTensor` never passed as plain tensors.
- **Registry.** Overrides like `MATFORMER_ATTENTION_NORMAL=sdpa` or `MATFORMER_MLP_SWIGLU=torch` pick implementations. Fast kernels (liger, flash) expose no sockets, so interpretability work (probes, SAEs, hooks inside MLPs) needs implementations with `is_interpretable` and must verify that. The trainer must pass the `is_training` constraint so inference-only kernels (kv-cache, FlashInfer) are never selected. Attaching to a non-existent socket or getting no implementation must fail loudly. 
- **Training.** `batch_size: auto` triggers the memory probe. Run names, saver paths and activation stores must be unique per model and sweep so runs and artifacts do not overwrite each other. Summary files must record the real epoch.
- **Docs.** Ask if you are allowed to add or edit documentation

