# Matformer GUI Development Rules

Every GUI change **MUST** preserve the strict 3-layer architecture enforced automatically by `python3 tools/speccheck.py` (hard-fail gate).

---

## 1. Strict 3-Layer Architecture

### Layer 1 — Declarative Definitions (`matformer/interface/gui/toml/` + `matformer/interface/gui/i18n/`)
- **`toml/app.toml`**: Shell navigation, menus, toolbar, contextual `page_menus`, file-extension routing, and shell-level dialogs (`sync_assets`, `local_setup`, `server_setup`).
- **`toml/ui_tokens.toml`**: Centralized design tokens — theme palettes (`[themes.classic]`, `[themes.dark]`), typography (`[typography]`), spacing/indicator sizing (`[spacing]`), and plot series colors (`[plot]`). Edit visual tokens here, never hardcode hex colors or font lists in Python.
- **`toml/pages/*.toml`**: Declarative page specs (sources, views, menus, actions, dialogs).
- **`toml/_fragments/*.toml`**: Shared reusable TOML fragments included via `[page] include = ["store_dialogs"]` or `{ include = "fragment", params = { ... } }`.
- **`i18n/en/*.yaml`**: Language packs (`common.yaml`, `shell.yaml`, `pages.yaml`). Reference keys via `@t:namespace.key` in TOML or `i18n.t("namespace.key")` in Python. Never hardcode user-facing strings in Layer 3.
- **Plugin GUI panels**: Plugins may ship declarative `gui_panels/*.toml` panels discovered via `plugin.gui_panels` and mounted dynamically inside `panel_slot` widgets.

**Use the declarative TOML verbs before writing a single line of Layer-2 Python:**
- RPC steps support `omit_empty = true`, `keep = [...]`, `require = { expr = "...", error = "..." }`, `toast`, `error_dialog`, `refresh`, `set_value = { target = "{result.field}" }`, `into_table = { target = "...", at = "...", empty = "..." }`, `window = "..."` (with `exportable = true/false`, `copyable = true/false`), `at = "..."`, `then = [...]`.
- Actions: `rpc`, `cmd`, `dialog`, `wizard`, `nav` (supports `{ page = "...", tab = N, params = {...} }`), `confirm`, `ask`, `pick`, `set`, `set_value`, `insert_text`, `widget_call` (`{ target = "...", method = "...", args = [...] }`), `show_data`, `export`, `export_text`, `copy`, `copy_row`, `select_tab`, `refresh`, `toast`.
- Expression filters (`core/expr.py`): `yesno`, `join`, `trim`, `round`, `g`, `pct`, `lower`, `text`, `json`, `split`, `splitlines`, `lines`, `without`, `only`, `int`, `float`, `opt`, `opt_int`, `opt_float`, `csv`, `csv_int`, `csv_id`, `slice`, `pluck`, `pluck_if`, `len`, `bytes`, plus `a ?? b` fallback and `when` conditions (`is`, `in`, `not_in`, `truthy`, `not_truthy`, `contains`, `exists`, `all`, `any`, `not`).
- Dialogs support `fetch` (async option loading), `fields_from` (reactive dynamic subforms with `on_change`), `when` conditional field/section visibility, `extra_buttons` (`action`, `keep_open`, `validate`), and field kinds `text`, `int`, `float`, `sci`, `bool`, `choice`, `radio`, `slider`, `json`, `path`, `paths`, `local_file`, `local_dir`, `multi`, `mapping`, `tasks`, `textarea`, `dual_list`.
- **Declarative panel docking & detachment**: Mark any view node with `closable = true` (hide/restore in-place from the `View` menu), `detachable = true` (pop out into a floating `DetachedPanelWindow` usable across pages), optional `panel_title = "..."`, `panel_id = "..."`, `panel_size = [w, h]`. Declare standalone floating action views on a page via `[[page.views]]` (`id`, `title`, `do = [...]`). Layer-2 `PanelManager` (`core/panel_manager.py`) discovers these automatically and builds the hierarchical `View` menu (`Section ▸ Page ▸ Panel`) without hardcoded page rules.

### Layer 2 — Frontend-Independent OOP & Logic (`matformer/interface/gui/core/`)
- **ZERO `tkinter` imports** (not even lazy imports inside functions) — enforced by `tools/speccheck.py`.
- **Keep Layer 2 clean, OOP, and non-redundant** — do NOT treat `gui/core/` as a dumping ground for 5-line RPC wrappers:
  - Prefer pure TOML steps (`rpc` + `omit_empty` + `require` + `then` + `widget_call` + `show_data`) or server-side RPC parameters (which also benefit MCP tools!).
  - Reuse shared helpers/controllers: `page.val(name, default)` (`core/page.py`), `PanelManager` (`core/panel_manager.py`), `expr.format_bytes`, `Paginator` / `TableFilter` / `NavHistory` / `ClusterGridController` (`core/controllers.py`), `RemoteFSProvider` (`core/files.py`), `AppController` (`core/app.py`), `TaskSessionController` (`core/task.py`), `ParamChannelController` (`core/interp.py`), `WizardSession` (`core/wizard.py`).
  - Never add pointless 2-line static-method wrappers around `app.server.call(...)`.

### Layer 3 — Domain-Agnostic Tk Renderer (`matformer/interface/gui/tk/`)
Every class in `gui/tk/` MUST pass the **"unrelated desktop app test"**: could a generic spreadsheet, log viewer, or file browser reuse this exact class without renaming anything?
- **FORBIDDEN in `gui/tk/`** (hard-failed by `tools/speccheck.py`):
  - Domain imports (`matformer_registry`, `key_templates`, `interface.server.fleet`, `interface.server.client`, `logging.run_db`).
  - Hardcoded domain RPC strings (`task.*`, `plugin.*`, `param.*`, `store.*`, `vectors.*`, `runs.*`, `mdat.*`, `fs.*`, `checkpoints.*`, `config.*`, etc.).
  - `@handler(...)` definitions.
  - Domain-named classes (`Task*`, `Plugin*`, `Mdat*`, `ChannelEditor*`, `ClusterMap*`, `RunDataset*`, `Masking*`, `CustomLayers*`, `ServerSetup*`, `ServerPicker*`, `LocalSetup*`, `Matformer*`).
  - Page-specific `.py` files (never create `foo_page.py` in `gui/tk/`).
- **Reusable Layer-3 component inventory** (registered in `tk/components.py` and `tk/render.py`):
  - `widgets.py`: `Console`, `TableList`, `SearchableCombobox`, `ScrollBox`, `CollapsibleSection`, `WrapFrame`, `Page`, `CollapsibleTreeTable`, `DualList`, `Form`, `SpecDialog`, `ColumnsDialog`, `ActionHub`, `StreamingCommandDialog`, `ItemPickerDialog`.
  - `rich_stream.py`: `RichStreamView` (streaming console + interactive colored spans + collapsible progress bar + declarative toolbar toggles).
  - `panel_host.py`: `LiveFormPanel`, `TabbedPanelHost`, `build_dynamic_menu`.
  - `cell_grid.py`: `BlockMapDialog`, `PagedTableMapEditor`.
  - `workbook.py`: `SchemaWorkbook`, `PatternOverridesDialog`.
  - `analysis_view.py`: `DataAnalysisView`, `build_slider_list`.
  - `panels.py` & `scatter_viz.py`: `PlotGrid`, `TkPlotCanvas`, `MiniPlot`, `InteractivePlotCanvas` (pure math in `core/plot_math.py`).
  - `explorer.py`: `Explorer`, `FileGrid`, `RsyncDialog` (wired via `core/files.py:RemoteFSProvider`).
- Support subtle UX variations via **explicit declarative options** (e.g., `exportable=False`, `copyable=False` on `result_window` for Properties dialogs; `when` on fields/rows; `static_tabs`, `section_actions`, `toggles`) rather than duplicating widget classes.

---

## 2. Verification Gate (Required Before Finishing Any GUI Change)

1. **Static & 3-layer gate** (checks all TOML specs, zero `tkinter` in `core/`, zero domain leaks in `tk/`, zero unresolved `i18n` keys):
   ```bash
   python3 tools/speccheck.py
   ```
2. **Unit tests** (run `test_tkplot.py` separately from torch-importing unit tests):
   ```bash
   .venv/bin/pytest -q tests/test_tkplot.py
   .venv/bin/pytest -q tests/unit/test_gui_core_and_interp.py tests/unit/test_gui_panel_manager.py tests/unit/test_gui3_gui_core.py tests/unit/test_gui_plugin_panels.py tests/unit/test_gui4_task_steering_inspector.py tests/unit/test_utils.py
   ```
3. **Visual check**: When changing layouts, dialogs, or theme styling, verify live screenshots (local GUI connected to a running `python3 -m matformer.interface.server`) and always shut down any temporary/remote server afterward.
