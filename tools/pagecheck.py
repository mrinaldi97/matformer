"""Dump the structure of every GUI page to text, so a rewrite can be compared exactly.

    python3 tools/pagecheck.py <outfile> [page-id ...]

Run once with MATFORMER_GUI_PY=1 (hand-written pages) and once without (TOML pages), then diff:
class, header, every control's text and geometry-ish hints, table columns and first rows, notebook
tabs, console contents.
"""
import os
import sys
import time

sys.path.insert(0, "/home/matteo/Ricerca/miei_progetti/matformer")
os.environ["MATFORMER_SERVER"] = "0"

import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402

from matformer.interface.gui.tk.shell import App  # noqa: E402

OUT = sys.argv[1]
WANTED = sys.argv[2:]
LINES = []


def emit(text=""):
    LINES.append(text)


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.03)


def dump(widget, depth=0):
    pad = "  " * depth
    kind = type(widget).__name__
    bits = [kind]
    try:
        text = str(widget.cget("text"))
        if text and kind != "Menubutton":
            bits.append(f"text={text!r}")
        elif text:
            bits.append(f"menu={text!r}")
    except (tk.TclError, KeyError):
        pass
    for attr in ("style",):
        try:
            value = str(widget.cget(attr))
            if value:
                bits.append(f"{attr}={value}")
        except (tk.TclError, KeyError):
            pass
    if kind == "Treeview":
        try:
            cols = list(widget.cget("columns"))
            bits.append(f"cols={cols}")
            kids = widget.get_children()
            bits.append(f"rows={len(kids)}")
            for iid in kids[:3]:
                bits.append(f"\n{pad}    {[widget.set(iid, c) for c in cols] or widget.item(iid, 'text')}")
        except tk.TclError:
            pass
    if kind == "Text":
        try:
            value = widget.get("1.0", "end-1c")
            bits.append(f"content={value[:120]!r}")
        except tk.TclError:
            pass
    if kind == "Notebook":
        try:
            bits.append(f"tabs={[widget.tab(t, 'text') for t in widget.tabs()]}")
        except tk.TclError:
            pass
    if kind == "Combobox":
        try:
            bits.append(f"values={list(widget.cget('values'))[:8]}")
        except tk.TclError:
            pass
    emit(f"{pad}{' '.join(bits)}")
    for child in widget.winfo_children():
        dump(child, depth + 1)


def main():
    app = App()
    pump(app, 8)
    for page_id in (WANTED or list(app.pages)):
        if page_id not in app.pages:
            emit(f"### {page_id}: MISSING")
            continue
        app.select_page(page_id)
        pump(app, 2.5)
        page = app.pages[page_id]
        widget = getattr(page, "view", page)
        emit("=" * 70)
        emit(f"### {page_id}   class={type(page).__name__}")
        try:
            emit(f"    title={widget.title_lbl.cget('text')!r} "
                 f"subtitle={widget.subtitle.cget('text')!r}")
        except (AttributeError, tk.TclError):
            pass
        dump(widget)
    app.destroy()
    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(LINES) + "\n")
    print(f"wrote {OUT} ({len(LINES)} lines)")


main()
