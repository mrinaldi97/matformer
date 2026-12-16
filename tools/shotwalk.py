"""Walk every GUI page and screenshot it on the current i3 workspace.

    python3 tools/shotwalk.py <outdir> [delay] [--only substr]
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/home/matteo/Ricerca/miei_progetti/matformer")
os.environ["MATFORMER_SERVER"] = "0"

from matformer.interface.gui.tk.shell import App  # noqa: E402

OUT = sys.argv[1]
DELAY = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
ONLY = [v for a, v in zip(sys.argv[3:], sys.argv[4:]) if a == "--only"]


def shot(app, name):
    """No window manipulation: the console is already the only thing on the workspace."""
    app.update()
    time.sleep(0.7)
    subprocess.run(["scrot", "-o", f"{OUT}/{name}.png"], check=False)


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.05)


def main():
    app = App()
    app.update_idletasks()
    pump(app, 6)
    for i, pid in enumerate(list(app.pages)):
        if ONLY and not any(o in pid for o in ONLY):
            continue
        app.select_page(pid)
        shot(app, f"{i:02d}_{pid.replace(':', '_')}")
    app.destroy()


main()
