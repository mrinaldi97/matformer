## Mandatory GUI 3-Layer Separation (STRICT — NO EXCEPTIONS)

Every GUI change MUST strictly enforce the 3-layer architecture.

1. **Layer 1 — `matformer/interface/gui/toml/` (Declarative TOML specs)**:
   - Declares pages, dialogs, menus, context menus, toolbars, components, actions/RPCs, data routing, and **ALL user-facing strings** (titles, labels, empty states, hints, legends, menu items, button text).
   - Never hardcode Matformer strings, menus, or dialogs in Python/Tk when TOML can declare them.
2. **Layer 2 — `matformer/interface/gui/core/` (Frontend-independent OOP & logic layer)**:
   - Pure Python ONLY — **ZERO `tkinter` imports** (even lazy ones).
   - Turns TOML specs into clean, reusable frontend-independent abstractions, holds state, handlers (`@handler`), data transformations, exports, and server RPC orchestration so any renderer (Tk, web/HTML/JS/React, ncurses/TUI) can drive the exact same logic unchanged.
3. **Layer 3 — `matformer/interface/gui/tk/` (Thin, domain-agnostic Tk renderer)**:
   - Implements ONLY generic visual/layout primitives (`table`, `form`, `slider_list`, `interactive_plot`, `cluster_map`, `action_dialog`, `export_dialog`, `explorer`, `scrollbox`).
   - **ZERO page-specific Python files** in `gui/tk/` (never create `foo_page.py` — extend TOML + `gui/core/` + generic primitives instead).
   - **NO Matformer domain logic, NO domain RPC strings (`steer.*`, `param.*`, `store.*`, `vectors.*`, `runs.*`, `mdat.*`, `fs.sync_assets`, etc.), and virtually NO hardcoded user-facing strings** in `gui/tk/`. Ask of every Tk widget/dialog: *"Could an unrelated program (a file viewer, a disk analyzer, a spreadsheet) reuse this exact class without renaming anything?"* If not, push the domain logic up to `gui/core/` and the labels/wiring up to `gui/toml/`.

This refactor was started from the human instructions written in agents_refactor/final_refactor.md. Even though many of those points are addressed, be sure to re-read at every session until this piece of work is fully completed.



are you enforcing the strict separation between TOML definitions (most complete possible component
  description, commands issued, where results should be transmitted, ALL user facing strings here), intermediate layer (pure python,
  converting toml into strictly clear OOP paradigm of components where most of the heavylifting logic is done and potneitally usable with
  others renderer such as html/css/js, ncurses, react...) and finally, a tk engine able to correctly render components and layout? I stated
  this very often in the instruction files (expecially in GUI folder), but this structure is often overseen. I saw strings in tk code, and
  that should happen extremely seldom; also page-specific py file in tk should be avoided as much as possible: they pose the risk to break
  the DRY and modular design)
A workaround branch, that breaks the modular and dry principles. If a condition such as this is
  required, it means there is something else to be improved so that it is not necessary and TOML + intermediate layes are enough. The less
  you hardcode into TK, the better. Remember that analysis of activation/vectors, clustering and activation store manager are the priorities
  of this session, because those are the thing on which more reasoning, crafting, adherence to modularity principles, to perfect UX and
  correct mathematical implementation are crucial. Remember to carefully audit what the agent will do.
  Remember to make tk components as general and recyclale as possible, eveen if it may seem hard at a first glance. Ensuring strict
  modularity, abstraction, additive design is fundamental on the one hand to enable a clean future expansion of the interface, but also to
  permit the development of independent renderer in the futur (ncurses, html/css/js, react, mobile app...) without having to rewrite all the
  heavy-lifting components, which will be already perfectly defined in toml, managed by the intermediate layer and then simply composed and
  rendered by the final layer. Some page/component, of course, must be put directly in tk, but this behaviour must be minimized. Each time a
  user-facing string leaks in TK, or a specific aspect of the library (ex. a page) leaks into tk, it is a failure.

UX reconsiderations: some times it feels it's plenty of buttons, for example
  in the task page. Are they all same importance? What about grouping them,
  exploiting other components such as menu, groups... (think to advanced UX
  best design patterns). Same "overwhelming" feeling comes from parameter
  section in tasks: is the graphical layout chosen the best? That titles
  appearingin bolds are strange: think to a cleaner layout (separators?
  collapsable lists?); prepare the right pane, where now there are only
  parameters, for a tabbed view where other small specific options can be
  added, eventually by the user too: a plugin, such as steering or other type
  of intervention, or an attention head visualizer or other kind of visualisers
  can be mounted in different tabs that temporarily are switched from
  parameters; very useful to test interventions on generation, or to see what
  the generation is triggeirng (channels of a SAE? pattern in an attention
  head?). Plugins may ship small, independent graphical components. Tiny toml,
  directly registered along the plugin (design to be perfected - in the future
  we can think to something like @register_gui_component at registry-level
  perhapos?) so that if the user adds his own experimental plugin, it can be
  rendered in the gui too without polluting the codebase. Having an extendable
  gui design would be a game changer feature. The modularity of the while
  platform (registry, rpc commands, toml components) should make this easy to
  add and document. Think about it: is powerful: an experimental component or
  an intepretability routine can have its pythn code, its documentation, its
  commands and even its gui rendering, ready to be shipped as a self-contained
  package together with a scientific paper. Cool, useful. Sparse autoencoders
  and steering are good starting points. Do you want to spawn a subagent
  working on this? Or you handle yourself? Or a mix of both?

