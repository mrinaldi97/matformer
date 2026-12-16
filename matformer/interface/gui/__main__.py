# matformer/interface/gui/__main__.py
"""`python -m matformer.interface.gui`.

If launched from a standalone/venv Python whose Tk lacks Xft fonts (e.g. uv python-build-standalone
with only bitmap 'fixed'), automatically re-execs into a system Python with antialiased Xft Tk
while preserving the caller's Python in MATFORMER_LOCAL_PYTHON for starting local servers.
The __main__ guard also ensures spawned training child processes never launch a GUI.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _has_xft_tk() -> bool:
    try:
        import tkinter as tk
        from tkinter import font as tkfont
        r = tk.Tk()
        r.withdraw()
        fams = set(tkfont.families(r))
        r.destroy()
        return len(fams) > 4
    except Exception:
        return True


def _find_xft_python() -> str | None:
    preferred = os.environ.get("MATFORMER_GUI_PYTHON")
    candidates = [
        preferred,
        "/usr/bin/python3",
        "/usr/local/bin/python3",
        shutil.which("python3"),
    ]
    seen = {os.path.realpath(sys.executable)}
    probe = "import tkinter as tk, tkinter.font as f; r=tk.Tk(); r.withdraw(); n=len(f.families(r)); r.destroy(); print(n)"
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        try:
            out = subprocess.check_output([cand, "-c", probe], stderr=subprocess.DEVNULL, timeout=4)
            if int(out.decode().strip() or 0) > 10:
                return cand
        except Exception:
            continue
    return None


def _maybe_reexec_xft():
    if os.environ.get("MATFORMER_GUI_NO_REEXEC"):
        return
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return
    if _has_xft_tk():
        return
    alt = _find_xft_python()
    if not alt:
        return
    repo = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env["MATFORMER_GUI_NO_REEXEC"] = "1"
    env.setdefault("MATFORMER_LOCAL_PYTHON", sys.executable)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo}:{old_pp}" if old_pp else repo
    os.execve(alt, [alt, "-m", "matformer.interface.gui", *sys.argv[1:]], env)


def main() -> None:
    _maybe_reexec_xft()
    from matformer.interface.gui.tk.shell import main as tk_main
    tk_main()


if __name__ == "__main__":
    main()
