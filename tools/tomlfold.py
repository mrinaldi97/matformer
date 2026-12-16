"""Fold any inline table that a spec accidentally split over several lines back onto one line.

TOML allows arrays to span lines but not inline tables, and a page spec is a tree of inline tables,
so this is the one mechanical mistake worth having a tool for.

    python3 tools/tomlfold.py [path ...]
"""
import glob
import sys
import tomllib

paths = sys.argv[1:] or sorted(glob.glob("matformer/interface/gui/toml/pages/*.toml"))
for path in paths:
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    out, index = [], 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        depth = stripped.count("{") - stripped.count("}") + stripped.count("[") - stripped.count("]")
        if stripped.startswith("{") and depth > 0:
            joined = stripped
            while depth > 0 and index + 1 < len(lines):
                index += 1
                nxt = lines[index].strip()
                joined = f"{joined} {nxt}"
                depth += nxt.count("{") - nxt.count("}") + nxt.count("[") - nxt.count("]")
            indent = " " * (len(line) - len(line.lstrip()))
            out.append(indent + joined)
        else:
            out.append(line)
        index += 1
    folded = "\n".join(out)
    try:
        tomllib.loads(folded)
        status = "ok"
    except Exception as problem:
        status = f"STILL BROKEN: {problem}"
    if folded != "\n".join(lines):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(folded)
    print(f"{path}: {status}")
