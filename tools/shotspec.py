"""Screenshot the GUI dialogs and interaction states that page-walking cannot reach.

    python3 tools/shotspec.py <outdir>

Each step is a named callable; after it runs the frame is captured, then every transient window is
closed again. Nothing here submits work: dialogs are opened and photographed, never confirmed.
"""
import os
import subprocess
import sys
import time
import tkinter as tk
from tkinter import ttk

sys.path.insert(0, "/home/matteo/Ricerca/miei_progetti/matformer")
os.environ["MATFORMER_SERVER"] = "0"

from matformer.interface.gui.tk.shell import App  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.03)


def shot(app, name):
    app.update()
    pump(app, 0.9)
    subprocess.run(["scrot", "-o", f"{OUT}/{name}.png"], check=False)
    print("shot", name, flush=True)


def close_dialogs(app):
    for w in list(app.winfo_children()):
        if isinstance(w, tk.Toplevel):
            try:
                w.destroy()
            except tk.TclError:
                pass


def walk_widgets(widget, found):
    for child in widget.winfo_children():
        found.append(child)
        walk_widgets(child, found)
    return found


def click(app, text, root=None):
    """Press the first button-ish widget whose label matches, so dialogs are driven the way a
    person drives them instead of by calling their internals."""
    widgets = walk_widgets(root or app, [])
    for w in widgets:
        try:
            label = str(w.cget("text"))
        except tk.TclError:
            continue
        if label == text and w.winfo_ismapped() and str(w.cget("state")) != "disabled":
            w.event_generate("<ButtonRelease-1>")
            pump(app, 0.6)
            return True
    print("  no widget labelled", text, flush=True)
    return False


def main():
    app = App()
    pump(app, 9)

    steps = []

    def step(name, fn):
        steps.append((name, fn))

    step("00_wizards", lambda: None)

    page = app.pages.get("files")
    if page:
        step("01_files", lambda: None)

    def open_cfg():
        app.select_page("config")
        for probe in ("configs", "matformer/configs", "."):
            base = os.path.join("/home/matteo/Ricerca/miei_progetti/matformer", probe)
            if os.path.isdir(base):
                for dirpath, _, names in os.walk(base):
                    yamls = [os.path.join(dirpath, n) for n in names
                             if n.endswith((".yaml", ".yml"))]
                    if yamls:
                        app.open_config(sorted(yamls)[0])
                        return
    step("02_config_open", open_cfg)
    step("03_training", lambda: app.select_page("training"))
    step("04_jobs", lambda: app.select_page("jobs"))
    step("05_cluster", lambda: app.select_page("cluster"))
    step("06_runs", lambda: app.select_page("runs"))
    step("07_mdat", lambda: app.select_page("mdat"))
    step("08_favs", lambda: app.select_page("favs"))
    step("09_server", lambda: app.select_page("server"))
    step("10_commands", lambda: app.select_page("commands"))
    step("11_machine", lambda: app.select_page("system"))
    step("12_internals", lambda: app.select_page("internals"))
    step("13_activations", lambda: app.select_page("activations"))
    step("14_steering", lambda: app.select_page("steering"))
    step("15_registry", lambda: app.select_page("registry"))
    step("16_local", lambda: app.select_page("local"))
    step("17_task_generation", lambda: app.select_page("task:generation"))
    step("18_task_masking", lambda: app.select_page("task:masking"))
    step("19_task_evaluation", lambda: app.select_page("task:evaluation"))

    def dock():
        app.toggle_dock(force=True)
        pump(app, 1.0)
        shot(app, "20_dock_jobs")
        for tab in app.dock.tabs():
            app.dock.select(tab)
            shot(app, f"2d_dock_{app.dock.tab(tab, 'text').lower().replace(' ', '_')}")
    step("20_dock", dock)

    step("21_prefs", lambda: app.do_settings())
    step("22_palette", lambda: app.do_command_palette())

    def wizard_dialogs():
        app.select_page("wizards")
        pump(app, 3)
        rows = list(getattr(app.pages["wizards"], "rows", []))
        print("wizards on page:", [r["id"] for r in rows], flush=True)
        for row in rows:
            wid = row["id"]
            from matformer.interface.gui.tk.wizard import WizardDialog
            dlg = WizardDialog(app, wid)
            pump(app, 3.0)
            shot(app, f"30_wizard_{wid}")
            close_dialogs(app)
            pump(app, 0.4)
    step("30_wizards_dialogs", wizard_dialogs)

    def picker():
        pass
    step("40_file_picker", picker)

    def menus():
        for child in app.menubar.winfo_children():
            child.event_generate("<ButtonRelease-1>")
            pump(app, 1.0)
            shot(app, f"50_menu_{child.cget('text')}")
            app.event_generate("<Escape>")
            pump(app, 0.3)
    step("50_menus", menus)

    for name, fn in steps:
        fn()
        if name.startswith(("21", "22")):
            pump(app, 2.0)
        shot(app, name)
        close_dialogs(app)
        pump(app, 0.4)

    app.destroy()


main()
