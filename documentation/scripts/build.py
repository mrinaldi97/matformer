#!/usr/bin/env python3
"""Build the Matformer documentation.

Sources are Markdown files in documentation/src, plus pages generated from the registry,
configuration dataclasses, environment variables, commands, wizards, and repository files.

Usage:
    python documentation/scripts/build.py [--clean] [--no-cache] [--profile]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]


def _ensure_dependencies() -> None:
    """Re-exec inside the repo virtualenv when needed for optional command/wizard introspection."""
    if os.environ.get("MATFORMER_DOCS_REEXEC"):
        return
    venv = REPO_ROOT / ".venv" / "bin" / "python"
    if venv.exists() and importlib.util.find_spec("torch") is None:
        os.environ["MATFORMER_DOCS_REEXEC"] = "1"
        os.execv(str(venv), [str(venv), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> None:
    _ensure_dependencies()
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from docgen import DocumentationBuilder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="remove the previous site and build cache first")
    parser.add_argument("--no-cache", action="store_true", help="disable reading/writing the incremental build cache")
    parser.add_argument("--profile", action="store_true", help="print per-phase build timings")
    args = parser.parse_args()

    DocumentationBuilder(use_cache=not args.no_cache, profile=args.profile).build(clean=args.clean)


if __name__ == "__main__":
    main()
