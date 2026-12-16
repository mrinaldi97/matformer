# Scope III: Developing & Extending Matformer (SCOP3)

Before modifying core library code, read:
- `agents/architecture.md` (non-standard core abstractions & compact module map)
- `agents/code_style.md` (strict DRY, fail-loudly, no-magic, and framework idioms)
- `agents/develop/gui/agents.md` (mandatory 3-layer separation whenever touching GUI code)
- `agents/develop/create_wizard.md` (declarative TOML wizard & fragment system)

## Core Development Rules
- **Core first, then UX & integration**: Implement and test the core functionality thoroughly first, then add helpful user-facing sugars, GUI TOML integration (`matformer/interface/gui/toml/`), and wizard updates (`matformer/wizards/definitions/`). Keep GUI/wizard integrations clean and compact — avoid overcomplicating them or ingesting huge code blocks.
- **Minimize LOC and enforce DRY**: Before adding new code paths, helpers, or sibling classes, check `matformer/utils/` (`key_templates.py`, `schema.py` + `schema.yaml`, `preferences.py`, `presentations/`, `tensor_stats.py`), `matformer/logging/` (`run_db.py`), `matformer/training/control.py` (`read_json`, `write_atomic_json`, `datetime_now`, `arm_pdeathsig`), and `matformer/interface/server/` (`client.request`/`probe_rpc`, `ssh.wait_until`) first — widen and reuse existing utilities instead of writing local parsers, socket clients, atomic JSON writers, or polling loops.
- **Presentations, schema & flat server idioms**:
  - New wire-renderable objects MUST be `@dataclass` subclasses of `PresentationObject` (`matformer/utils/presentations/base.py`) declaring `_payload_marker = "__...__"` — they inherit generic `asdict()`/`from_dict()`, MRO marker emission, `from_payload()`, and automatic server `_encode` with zero boilerplate.
  - Config UI field metadata (`basic_fields`, `registry_fields`, `allow_nope`, `path_hints`, `radio_options`) belongs declaratively in `matformer/utils/schema.yaml`, never hardcoded in Python.
  - All server/client/SSH/fleet/job/machine code lives flat under `matformer/interface/server/` (`core`, `client`, `ssh`, `fleet`, `jobs`, `machine`); never reintroduce separate `remote/` or nested `jobs/` packages or duplicate NDJSON socket clients.
- **Avoid command-creep & keep `matformer/interface/commands/` thin**: All `MatformerCommands` subclasses live in `matformer/interface/commands/` and reuse `command_utils.py`. Commands only parse/jail inputs, delegate to core classes, and format outputs — never embed domain logic, raw SQL, private `_` access, or eager top-level `torch`/`mdat` imports in command modules (add/widen the owning core class first). Extend existing commands with optional params instead of adding narrow siblings; keep generic dataset commands in `data.py` and MDAT commands in `mdat.py`.
- **Widen existing methods; zero slop helpers or magic numbers**: Before adding a new core method or utility, check whether an existing method can express the feature with an optional argument/mode (e.g. `find_plugin(..., as_list=True)`, `downsampling_needed(..., mode=...)`, `export_view(..., format=...)`). Do not create trivial wrapper helpers for string stripping, dict filtering, or single-call file I/O. Every numeric default, limit, timeout, or chunk size must live in `matformer/utils/env_variables.py` with a documented `MATFORMER_*` env var.
- **Parallelize disjoint work**: When a request contains cleanly disjoint sub-tasks, delegating independent file sets to a couple of subagents is encouraged.
- **Care for UX and documentation**: Populate GUI/wizard dropdowns from live server state where applicable, keep new features easy to inspect/preview interactively, and run relevant `tests/` (plus `.venv/bin/python tools/speccheck.py` for GUI TOML changes) before finishing.
