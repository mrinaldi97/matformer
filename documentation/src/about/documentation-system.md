---
title: Documentation system
sources:
  - documentation/scripts/build.py
  - documentation/scripts/import_manual.py
  - documentation/templates/header.html
  - documentation/templates/footer.html
  - documentation/nav.yaml
  - documentation/links.yaml
  - documentation/repo.yaml
---
# Documentation system

The documentation is a static site generated from Markdown and from the code itself. To be sure that the site is always synced with the repo and to avoid duplication, several parts are automatically generated from actual library's components, such as the [[components/registry | Registry]], which provides category/variants and configuration options, the [[tools/commands | RPC commands]], the [[intro/env-vars | environmental variables]] and the [[tools/wizards | wizards]].

## Build

```bash
python3 documentation/scripts/build.py
```

The script writes the site to `documentation/site`.`Pygments` is required to generate the docs.

## Sources

```
documentation/
  src/                      Markdown pages by section
  templates/                header.html, footer.html, style.css, yaml-editor.js
  nav.yaml                  sections, groups and pages
  links.yaml                short names for the [[...]] linker
  repo.yaml                 GitHub URL and branch
  scripts/build.py          generator
  scripts/import_manual.py  migration of the original manual
  backup/                   original documents
  site/                     generated site
```

A page has optional front matter:

```yaml
---
title: Registry
sources:
  - matformer/matformer_registry.py
registry_docs: plugin.classification
category_docs: plugin
short_description: mount a probe on a socket.
tutorial: write-a-plugin
---
```

`sources` becomes the Python source row; if any listed source file no longer exists in the repository (or if `out_of_sync: "reason"` is set in front matter), a sync notice is displayed at the top of the page (set `sync_ignore: true` to opt out). `registry_docs` attaches the page to a registry variant. `category_docs` attaches it to a category. `description` (or `short_description`) sets the one-line description shown next to the page title in automatically generated section and category indexes (falling back to the opening text when omitted; see [[about/documentation-system#navigation | Navigation]]). `tutorial` names one or more tutorials (bare file name under `tutorials/`, or a full page key); the page then shows an invitation to them right under its source row. `collapse_sections: true` defaults every `##` section on the page to collapsed when JavaScript is enabled (while keeping all sections open without JavaScript).

### Collapsible sections in Markdown

Any `##` heading can be made collapsible with a default collapsed or expanded state (always rendered open in HTML so no-JS readers see everything):

* Page-wide default in front matter: `collapse_sections: true`
* Per-section comment right above a heading: `<!-- collapse -->` or `<!-- expand -->`
* Toggle the default for all following sections: `<!-- collapse: default -->` / `<!-- expand: default -->`
* Inline heading attribute: `## Section title {.collapsed}` or `## Section title {.expanded}`

## Navigation

[[file:documentation/nav.yaml | nav.yaml]] lists `sections`, each with a flat list of `pages` or, for a deeper tree, `groups`. A group is a category that sits between the section and its pages (the third level): the sidebar renders it as an expandable node, and the build generates an index page for it automatically.

```yaml
sections:
  - title: Tutorials
    groups:
      - title: Training
        pages:
          - tutorials/train-and-run
          - {page: tutorials/use-matformer-model, title: Use a model}
      - title: Interpretability
        pages: []
```

No `index.md` file is needed: each group gets an index at `<folder>/<group>/index.html` listing its pages (title linked, plus the page's `short_description` when present), and the section gets an index listing its groups. The folder is derived from the pages' own path, falling back to the section title, so an empty category still resolves. To move a page between categories just move its line. A `group` is optional: a section with only `pages` behaves exactly as before.

## Configuration pages

The [[components/configuration | configuration reference]] (the `configuration/...` pages) is read from the dataclasses' own source through the registry's AST scan ([[file:matformer/utils/matformer_registry_implementation.py:ast_dataclass_fields | ast_dataclass_fields]]), never by importing them. So a configuration page is identical on every machine regardless of which optional dependencies (torch, fla, transformers...) are installed, and building the docs does not load them. Each page lists the fields grouped by their `# Section` comments, distinguishes the fields the class declares from those it inherits (with the defining class), shows a complete YAML skeleton (every field with its default or `null`), and offers a small [[file:documentation/templates/yaml-editor.js | JavaScript builder]] that turns the dataclass into a copyable YAML section.

## Links

The custom syntax is `[[target | text]]`.

| Target | Destination |
|--------|-------------|
| `page:components/registry` | a Markdown page |
| `components/registry` | the same page, by key |
| `tutorial:add-a-task` | a page under `tutorials/` |
| `file:matformer/wrapper.py` | the source page of a file |
| `file:matformer/wrapper.py:Class.method` | the source page at a line |
| `dir:matformer/transformer_blocks` | a folder listing |
| `registry` | the registry index |
| `registry:model.classification` | a registry variant |
| `registry_category:task` | a registry category |
| `dataclass:model.default` | a configuration page |
| `configuration:task.generation` | the same page |
| `env_vars:MATFORMER_ASSETS` | an entry in the environment variable table |
| `https://...` | an external link |

## Registry variant documentation (`@register_documentation`)

Any registered `(category, variant)` can attach inline documentation directly beside its Python code using `@registry.register_documentation(category, variant)` on a small class declaring `short_description` and `docstring`:

```python
@registry.register_documentation("task", "generation")
class GenerationTaskDoc:
    short_description = """Autoregressive text generation and interactive chat with streaming and optional paged KV cache."""
    docstring = """
    Full Markdown description, including `[[...]]` documentation links and YAML snippets.
    """
```

Just like `@registry.register_dataclass`, the registry reads both strings directly from the AST without importing the module. When present, the category table (e.g. `registry/task.html`) automatically gains a **Description** column showing each variant's `short_description`, and the variant page (e.g. `registry/task/generation.html`) renders both `short_description` and the Markdown `docstring` right above the configuration dataclass and implementation table. Variants without a documentation object keep the standard layout unchanged.

## Adding a page

1. Create `documentation/src/<section>/<name>.md` with a `title` and, when relevant, `sources`.
2. Add the page key to `nav.yaml`.
3. Add `registry_docs: category.variant` or `category_docs: category` when the page describes a registry entry.
4. Build

