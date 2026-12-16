"""Drive a task page the way a person does, and photograph the result.

    python3 tools/tasktest.py <outdir> [model]

Buttons are pressed by label and text is typed into the real prompt box, so this exercises the page
as shipped: load, feed, stream, the coloured strip, hover and click detail, the Table tab, and the
masking and evaluation presentations. It never unloads the session and never starts a job.
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/home/matteo/Ricerca/miei_progetti/matformer")
os.environ["MATFORMER_SERVER"] = "0"

import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402

from matformer.interface.gui.tk.shell import App  # noqa: E402

OUT = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "hf://Qwen/Qwen3-0.6B"
os.makedirs(OUT, exist_ok=True)


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.03)


def shot(app, name):
    app.update()
    time.sleep(0.8)
    subprocess.run(["scrot", "-o", f"{OUT}/{name}.png"], check=False)
    print("shot", name, flush=True)


def find(widget, label, found=None):
    found = [] if found is None else found
    for child in widget.winfo_children():
        try:
            if str(child.cget("text")) == label:
                found.append(child)
        except (tk.TclError, KeyError):
            pass
        find(child, label, found)
    return found


def press(app, label, root=None):
    hits = find(root or app, label)
    for widget in hits:
        if widget.winfo_ismapped() and str(widget.cget("state")) != "disabled":
            widget.event_generate("<ButtonRelease-1>")
            pump(app, 0.5)
            return True
    print("  NOT PRESSED:", label, flush=True)
    return False


def main():
    app = App()
    pump(app, 8)
    page_id = next(p for p in app.pages if p.startswith("task:generation"))
    app.select_page(page_id)
    pump(app, 3)
    shot(app, "00_generation_empty")

    stream = app.pages[page_id].refs.get("stream")
    pump(app, 3)
    if stream is not None and stream.has_model:
        print("session already has a model:", MODEL, flush=True)
    else:
        for widget in find(app.pages[page_id], ""):
            if isinstance(widget, ttk.Entry):
                widget.insert(0, MODEL)
                break
        press(app, "Load model")
        end = time.time() + 180
        while time.time() < end and not (stream and stream.has_model):
            pump(app, 1)
    shot(app, "01_generation_loaded")

    prompt = app.pages[page_id].refs.get("prompt")
    if prompt is not None:
        prompt.insert("1.0", "The capital of Italy is")
        press(app, "Send")
        pump(app, 25)
        shot(app, "02_generation_streamed")
        cells = getattr(stream, "cells", [])
        print("cells:", len(cells), flush=True)
        if cells:
            box = stream.view.text.bbox("cell0")
            if box:
                stream.view.text.tag_bind("cell0", "<Button-1>", lambda e: None)
                stream.cell_detail(0)
                pump(app, 3)
                shot(app, "03_cell_distribution")
                for top in app.winfo_children():
                    if isinstance(top, tk.Toplevel) and "→" in str(top.title()):
                        top.destroy()
        press(app, "Table")
        pump(app, 1.5)
        shot(app, "04_generation_table")

    for task, text in (("masking", "The [MASK] cat sat on the [MASK]"),
                       ("evaluation", "I love this film")):
        page = next((p for p in app.pages if p == f"task:{task}"), None)
        if page is None:
            continue
        app.select_page(page)
        pump(app, 4)
        stream = app.pages[page].refs.get("stream")
        box = app.pages[page].refs.get("prompt")
        if box is not None:
            box.insert("1.0", text)
            press(app, "Send")
            pump(app, 12)
            shot(app, f"05_{task}")
            print(task, "cells:", len(getattr(stream, "cells", [])), flush=True)

    app.destroy()


main()
