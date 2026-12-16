---
title: Wizards
sources:
  - matformer/wizards/
---
# Wizards

Considered the extension of different things that it is possible to do with Matformer, it is easy to get lost in the many different functionalities offered by the framework. Wizards are designed to address this problem, by providing a set of common routines that help the user in perform typical operation with the library.
Wizards, other that usable as documentation helpers, guide the user throughout specific workflow providing them with the most common option to use and serving as a translation layer between the user's whishes and the library's configuration systems and commands. Wizards are accessible from the GUI, the CLI and even by agents through the MCP server. 

A wizard is a self-contained TOML definition that describes a guided multi-step workflow for
training, data management, interpretability and other tasks.

In the documentation, every wizard has its own interactive page where you can walk through its steps, toggle options, and inspect the exact YAML configuration and command sequence it generates.

## Wizard catalog

The catalog below is generated directly from [[dir:matformer/wizards/definitions | matformer/wizards/definitions]].
You can also browse the dedicated [[wizards/index | Wizards Explorer]] with live search and category filters.

{{ wizard_catalog }}
