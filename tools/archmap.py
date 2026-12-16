#!/usr/bin/env python3
import ast
from pathlib import Path
from typing import Iterator

IGNORE_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox", "build", "dist"}


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    return ""


def _is_exception_def(node: ast.ClassDef) -> bool:
    if node.name.endswith(("Error", "Exception")):
        return True
    for base in node.bases:
        name = _base_name(base)
        if name in {"Exception", "BaseException"} or name.endswith(("Error", "Exception")):
            return True
    return False


def _loc_tag(loc: int) -> str:
    if loc >= 500:
        return "[H]"
    if loc >= 200:
        return "[M]"
    return "[L]"


def iter_python_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        if any(part in IGNORE_DIRS or part.startswith(".") for part in path.parts[:-1]):
            continue
        yield path


def analyze_file(path: Path) -> tuple[str, int, str, str, str] | None:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None

    loc = len(source.splitlines())

    # Shallow AST scan: inspect top-level class definitions only
    classes = [
        f"`{node.name}`"
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not _is_exception_def(node)
    ]

    docstring = ast.get_docstring(tree)
    annotation = docstring.splitlines()[0].strip() if docstring else ""

    return (
        f"`{path.as_posix()}`",
        loc,
        _loc_tag(loc),
        ", ".join(classes) if classes else "—",
        annotation,
    )


def main() -> None:
    print("| File | LOC | Tag | Classes | Annotation |")
    print("|---|---:|---|---|---|")

    for py_file in iter_python_files(Path(".")):
        row = analyze_file(py_file)
        if row is not None:
            file_col, loc, tag, classes, annotation = row
            print(f"| {file_col} | {loc} | {tag} | {classes} | {annotation} |")


if __name__ == "__main__":
    main()
