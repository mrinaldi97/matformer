# matformer/interface/gui/theme.py
"""The design system. Everything visual flows from here: token palettes in app.toml, three button
tiers (Accent / Default / Ghost / Danger), flat surfaces raised by tone not bevel (lightcolor ==
darkcolor == background), hairlines instead of grooves, focus rings on inputs, slim arrow-less
scrollbars, custom rounded check/radio indicators, and a central THEMED registry so a theme switch
re-paints literally everything (tags, dots, menus, popdowns included — dark mode is fully applied
or it is a lie).

Keys: pages use the semantic tokens (bg sidebar surface hover zebra border border_strong text
muted faint accent accent_soft accent_fg ok warn err err_soft). app.toml [themes.*] may define any
subset; aliases (panel->sidebar, field->surface, fg->text, sel->accent, on_accent->accent_fg)
keep older widgets working."""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

FAMILIES = ("Inter", "Noto Sans", "Segoe UI", "DejaVu Sans", "TkDefaultFont")
MONOS = ("DejaVu Sans Mono", "Liberation Mono", "Consolas", "TkFixedFont")
ALIASES = {"panel": "sidebar", "field": "surface", "fg": "text", "sel": "accent",
           "on_accent": "accent_fg", "grid": "zebra"}

THEMED = []           # (widget, fn(widget, palette)) — re-applied on every theme switch


def themed(widget, fn):
    THEMED.append((widget, fn))
    return widget


def palette_of(cfg, name):
    """A theme table from app.toml, alias-expanded with sane fallbacks."""
    raw = dict(cfg["themes"].get(name) or {})
    p = {"name": name}
    p.update({k: raw.get(k) for k in
              ("bg sidebar surface sunken border border_strong hover zebra text muted faint"
               " accent accent_hover accent_soft accent_fg ok warn err err_soft").split()})
    for k, v in raw.items():
        p[ALIASES.get(k, k)] = v
    p = {k: v for k, v in p.items() if v is not None}          # setdefault would not replace None
    p.setdefault("surface", "#ffffff"); p.setdefault("bg", "#f4f4f2"); p.setdefault("sidebar", "#ecebe8")
    p.setdefault("text", "#1d1c1a"); p.setdefault("accent", "#2f5fd0"); p.setdefault("accent_fg", "#ffffff")
    p.setdefault("accent_soft", "#e4ebfb"); p.setdefault("border", "#d9d7d2")
    p.setdefault("border_strong", "#bdbab3"); p.setdefault("hover", "#e9e8e4"); p.setdefault("zebra", "#fafaf9")
    p.setdefault("muted", "#6a6760"); p.setdefault("faint", "#9b988f"); p.setdefault("ok", "#1f8a4c")
    p.setdefault("warn", "#b7791f"); p.setdefault("err", "#c0392b"); p.setdefault("err_soft", "#fbeceb")
    p.setdefault("sunken", p["surface"]); p.setdefault("accent_hover", p["accent"])
    for old, new in ALIASES.items():                       # keep old key names alive for widgets
        if old not in p or p.get(old) is None:
            p[old] = p.get(new)
    return p


def pick_family(root, override=None, mono=False):
    available = set(tkfont.families(root))
    if override and override in available:
        return override
    chosen = next((f for f in (MONOS if mono else FAMILIES) if f in available), None)
    if chosen:
        return chosen
    # A Tk build without Xft (some uv/standalone builds) advertises only "fixed". Using it
    # explicitly keeps the requested size and avoids configuring a font *name* as a family.
    if "fixed" in available:
        return "fixed"
    return "TkFixedFont" if mono else "TkDefaultFont"


# ── drawn indicators (14px rounded boxes/circles, check/dot inside) ───────────────────────────
def _fill(im, painter, d, blank="#ffffff"):
    """Repaint an existing PhotoImage in place. Theme switches mutate the images ttk already
    references, so `blank` (the surrounding widget background) is always the current palette's."""
    im.put([[painter(x, y) or blank for x in range(d)] for y in range(d)])


def _inside_round(x, y, d, r=3):
    """True if (x, y) is inside the rounded-rect shape. Only the four corner squares are cut by
    a circle; the middle of an edge is straight, which is what makes the outline read as a box
    instead of an X."""
    if x < 0 or y < 0 or x >= d or y >= d:
        return False
    cx = r if x < r else (d - 1 - r if x > d - 1 - r else None)
    cy = r if y < r else (d - 1 - r if y > d - 1 - r else None)
    if cx is None or cy is None:
        return True
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def _border(x, y, d):
    """True on the one-pixel outline of the rounded box: the interior stays the widget's own
    background, so an unchecked box reads as an empty square, not as a filled glyph."""
    if not _inside_round(x, y, d):
        return False
    return not all(_inside_round(nx, ny, d) for nx, ny in
                   ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))


def _segment(x, y, x1, y1, x2, y2):
    """Distance from (x, y) to a segment, used to draw a checkmark that stays legible at 14px."""
    dx, dy = x2 - x1, y2 - y1
    if dx or dy:
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
        x1, y1 = x1 + t * dx, y1 + t * dy
    return ((x - x1) ** 2 + (y - y1) ** 2) ** .5


_ELEMENTS_MADE = set()


def build_images(p):
    """Check/radio indicators + status dots for one palette, stored on theme.IND. Images are
    created once per process and repainted on every theme switch."""
    d = 14
    specs = {
        "check": lambda x, y: p["border_strong"] if _border(x, y, d) else p["bg"],
        "check_on": lambda x, y: _checked_paint(x, y, p),
        "radio": lambda x, y: _radio_paint(x, y, p, on=False),
        "radio_on": lambda x, y: _radio_paint(x, y, p, on=True),
        "dot_none": lambda x, y: None,
    }
    for name, color in (("ok", p["ok"]), ("err", p["err"]), ("warn", p["warn"]),
                        ("muted", p["muted"]), ("accent", p["accent"])):
        specs["dot_" + name] = (lambda c: (lambda x, y:
                                           c if (x - 5 + .5) ** 2 + (y - 5 + .5) ** 2 <= 16
                                           else None))(color)
    for key, painter in specs.items():
        if key not in IND:
            size = d if key.startswith(("check", "radio")) else 10
            IND[key] = tk.PhotoImage(name=f"mtind_{key}", width=size, height=size)
        blank = p["bg"] if key.startswith(("check", "radio")) else p["surface"]
        _fill(IND[key], painter, IND[key].width(), blank)
    return IND


def _checked_paint(x, y, p):
    if not _inside_round(x, y, 14):
        return None
    if min(_segment(x, y, 3.5, 7, 6, 10), _segment(x, y, 6, 10, 10.5, 4)) <= 1.1:
        return p["accent_fg"]
    return p["accent"]


def _radio_paint(x, y, p, on):
    dx, dy = x - 6.5, y - 6.5
    r2 = dx * dx + dy * dy
    if r2 > 49:
        return None
    if r2 > 36:
        return p["border_strong"]
    if on:
        return p["accent"] if r2 <= 16 else p["surface"]
    return p["surface"]


IND = {}


# ── the style pass ─────────────────────────────────────────────────────────────────────────────
def apply(root, name, p, fonts=None):
    fonts = fonts or {}
    fam, mfam = pick_family(root, fonts.get("family") or None), pick_family(root, None, mono=True)
    ui, mono = int(fonts.get("ui", 9)), int(fonts.get("mono", 9))
    for named in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkIconFont", "TkCaptionFont",
                  "TkSmallCaptionFont", "TkTooltipFont"):
        try:
            tkfont.nametofont(named).configure(family=fam, size=ui)
        except tk.TclError:
            pass
    tkfont.nametofont("TkHeadingFont").configure(family=fam, size=ui, weight="normal")
    tkfont.nametofont("TkFixedFont").configure(family=mfam, size=mono)
    root.configure(bg=p["bg"])
    build_images(p)

    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=p["bg"], foreground=p["text"], fieldbackground=p["surface"],
                bordercolor=p["border"], lightcolor=p["bg"], darkcolor=p["bg"],
                troughcolor=p["bg"], focuscolor=p["accent"], font=(fam, ui), relief="flat")

    for w in ("TFrame", "TLabel", "TPanedwindow", "TNotebook"):
        s.configure(w, background=p["bg"], relief="flat")
    s.configure("Surface.TFrame", background=p["surface"])

    # buttons: three tiers, all flat (elevation by tone)
    s.configure("TButton", background=p["surface"], foreground=p["text"], bordercolor=p["border"],
                lightcolor=p["surface"], darkcolor=p["surface"], borderwidth=1, relief="flat",
                padding=(12, 5), focusthickness=0, focuscolor=p["accent"])
    s.map("TButton", background=[("pressed", p["border"]), ("active", p["hover"]), ("disabled", p["bg"])],
          foreground=[("disabled", p["faint"])], bordercolor=[("focus", p["accent"]), ("active", p["border_strong"])])
    s.configure("Accent.TButton", background=p["accent"], foreground=p["accent_fg"],
                bordercolor=p["accent"], lightcolor=p["accent"], darkcolor=p["accent"])
    s.map("Accent.TButton", background=[("active", p["accent_hover"]), ("pressed", p["accent_hover"]),
                                        ("disabled", p["border"])], foreground=[("disabled", p["bg"])])
    s.configure("MenuBar.TFrame", background=p["bg"])
    s.configure("Menu.TMenubutton", background=p["bg"], foreground=p["text"],
                relief="flat", padding=(7, 3), borderwidth=0)
    s.map("Menu.TMenubutton", background=[("active", p["hover"])],
          foreground=[("active", p["text"])])
    s.layout("Menu.TMenubutton", [("Menubutton.padding", {
        "sticky": "nswe", "children": [("Menubutton.label", {"sticky": ""})]})])
    s.configure("Ghost.TButton", background=p["bg"], bordercolor=p["bg"], lightcolor=p["bg"],
                darkcolor=p["bg"], padding=(8, 4))
    s.map("Ghost.TButton", background=[("active", p["hover"])])
    s.configure("Danger.TButton", background=p["surface"], foreground=p["err"],
                bordercolor=p["border"])
    s.map("Danger.TButton", background=[("active", p["err_soft"])])

    # inputs with focus ring
    for w in ("TEntry", "TSpinbox", "TCombobox"):
        s.configure(w, fieldbackground=p["surface"], foreground=p["text"], insertcolor=p["text"],
                    arrowcolor=p["muted"], background=p["surface"], bordercolor=p["border"],
                    lightcolor=p["surface"], darkcolor=p["surface"], borderwidth=1, relief="flat",
                    padding=(6, 4), arrowsize=14)
        s.map(w, bordercolor=[("focus", p["accent"]), ("disabled", p["border"])],
              lightcolor=[("focus", p["accent"])], darkcolor=[("focus", p["accent"])],
              fieldbackground=[("readonly", p["surface"]), ("disabled", p["bg"])],
              foreground=[("disabled", p["faint"])])
    root.option_add("*TCombobox*Listbox.background", p["surface"])
    root.option_add("*TCombobox*Listbox.foreground", p["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", p["accent_soft"])
    root.option_add("*TCombobox*Listbox.selectForeground", p["text"])
    root.option_add("*TCombobox*Listbox.border*", p["border"])

    # indicators: custom rounded images
    if "mt.check" not in _ELEMENTS_MADE:
        s.element_create("mt.check", "image", IND["check"], ("selected", IND["check_on"]),
                         border=2, sticky="w")
        s.element_create("mt.radio", "image", IND["radio"], ("selected", IND["radio_on"]),
                         border=2, sticky="w")
        _ELEMENTS_MADE.update({"mt.check", "mt.radio"})
    s.layout("TCheckbutton", [("mt.check", {"side": "left", "sticky": ""}),
                              ("Checkbutton.label", {"sticky": "nswe"})])
    s.layout("TRadiobutton", [("mt.radio", {"side": "left", "sticky": ""}),
                              ("Radiobutton.label", {"sticky": "nswe"})])
    s.configure("TCheckbutton", background=p["bg"], foreground=p["text"], padding=(0, 3))
    s.configure("TRadiobutton", background=p["bg"], foreground=p["text"], padding=(0, 3))

    # tabs: flat, underline-ish selection
    s.configure("TNotebook", tabmargins=(6, 3, 6, 0), borderwidth=0)
    s.configure("TNotebook.Tab", background=p["bg"], foreground=p["muted"], padding=(12, 6),
                borderwidth=0)
    s.map("TNotebook.Tab", background=[("selected", p["surface"])],
          foreground=[("selected", p["text"]), ("active", p["text"])])

    # tables: borderless, 26px rows, muted flat headers
    s.configure("Treeview", background=p["surface"], fieldbackground=p["surface"], foreground=p["text"],
                rowheight=26, borderwidth=0, relief="flat")
    s.configure("Treeview.Heading", background=p["bg"], foreground=p["muted"], relief="flat",
                font=(fam, ui), padding=(8, 5))
    s.map("Treeview.Heading", background=[("active", p["hover"])], foreground=[("active", p["text"])])
    s.map("Treeview", background=[("selected", p["accent_soft"])], foreground=[("selected", p["text"])])
    try:
        s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    except Exception:
        pass

    # clearly visible, high-contrast vertical & horizontal scrollbars (both light & dark)
    is_dark = name == "dark"
    sb_trough = "#1b1c20" if is_dark else "#dfddd7"
    sb_thumb = "#686c78" if is_dark else "#8c8980"
    sb_hover = "#8e94a4" if is_dark else "#5e5b54"
    sb_border = "#4a4d55" if is_dark else "#a8a59c"
    for orient, sname in (("vertical", "Vertical"), ("horizontal", "Horizontal")):
        s.layout(f"{sname}.TScrollbar",
                 [(f"{sname}.Scrollbar.trough", {"sticky": "nswe",
                   "children": [(f"{sname}.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        s.configure(f"{sname}.TScrollbar", width=7, arrowsize=5, borderwidth=1, relief="raised",
                    bordercolor=sb_border, troughcolor=sb_trough, background=sb_thumb,
                    lightcolor=sb_thumb, darkcolor=sb_border, gripcount=3)
        s.map(f"{sname}.TScrollbar",
              background=[("pressed", p["accent"]), ("active", sb_hover)],
              lightcolor=[("pressed", p["accent"]), ("active", sb_hover)],
              darkcolor=[("pressed", p["accent"]), ("active", sb_hover)])

    # progress + scale
    s.configure("TProgressbar", background=p["accent"], troughcolor=p["hover"], borderwidth=0,
                lightcolor=p["accent"], darkcolor=p["accent"], thickness=6)
    s.configure("TScale", background=p["bg"], troughcolor=p["hover"], sliderrelief="flat",
                sliderlength=14, borderwidth=0)
    s.configure("Horizontal.TScale", background=p["bg"], gripcount=0)

    # labels
    s.configure("Head.TLabel", background=p["bg"], foreground=p["text"], font=(fam, 10, "bold"),
                padding=(0, 2))
    s.configure("Muted.TLabel", foreground=p["muted"], font=(fam, max(7, ui - 1)))
    s.configure("Faint.TLabel", foreground=p["faint"], font=(fam, max(7, ui - 1)))
    s.configure("Title.TLabel", font=(fam, 14, "bold"), background=p["bg"], foreground=p["text"])
    s.configure("Subtitle.TLabel", font=(fam, ui), background=p["bg"], foreground=p["muted"])
    s.configure("Warn.TLabel", font=(fam, ui, "bold"), background=p["bg"], foreground=p["warn"])

    # sashes: flat hairlines
    for sp in ("Horizontal.TSash", "Vertical.TSash"):
        s.configure(sp, background=p["bg"], sashwidth=5, sashpad=0, relief="flat", gripcount=0,
                    lightcolor=p["bg"], darkcolor=p["bg"])

    THEMED[:] = [(w, fn) for (w, fn) in THEMED if w.winfo_exists()]


def menu_colors(p):
    return dict(bg=p["surface"], fg=p["text"], activebackground=p["accent"],
                activeforeground=p["accent_fg"], borderwidth=1, relief="solid",
                activeborderwidth=0, selectcolor=p["accent"])


def text_colors(widget, p, mono=True):
    """Repaint a plain tk.Text / tk.Canvas / tk.Listbox content well."""
    widget.configure(bg=p["surface"], fg=p["text"], insertbackground=p["text"], relief="flat",
                     borderwidth=0, highlightthickness=0, selectbackground=p["accent_soft"],
                     selectforeground=p["text"],
                     font=(pick_family(widget, None, True), 9) if mono else widget.cget("font"))


# matformer/interface/gui/icons.py
"""Icons from the system's freedesktop icon themes (/usr/share/icons/...).

GTK/Qt/KDE apps resolve icons through a named, inheritable theme ("folder", "view-refresh",
"text-x-generic"...). The same directories work for Tk: we walk the theme inheritance chain
(chosen theme -> inherits -> hicolor), pick the PNG closest to the requested size, subsample if
bigger, and cache PhotoImages. Tk 8.6 cannot render SVG, so PNG sizes win; scalable-only icons
fall back gracefully.

If nothing is installed (bare window, headless tests) the bundled programmatic shapes render —
the GUI never shows empty squares. Selection persists in Preferences ("icon_theme": "auto",
"none", or any installed theme name)."""
import configparser
import os
import tkinter as tk
from pathlib import Path

SEARCH_DIRS = ["/usr/share/icons", "/usr/local/share/icons",
               str(Path.home() / ".local" / "share" / "icons"), "/usr/share/pixmaps"]

# canonical app concept -> freedesktop name candidates, in priority order
NAMES = {
    "dir":     ["folder", "inode-directory", "text-directory", "folder-sound"],
    "file":    ["text-x-generic", "empty", "document"],
    "config":  ["text-x-yaml", "application-x-yaml", "text-x-generic", "preferences-other"],
    "model":   ["application-x-object", "package-x-generic", "drive-harddisk", "text-x-generic"],
    "dataset": ["x-office-spreadsheet", "text-x-generic", "database", "folder"],
    "run":     ["system-run", "media-playback-start", "application-x-executable"],
    "server":  ["network-server", "computer", "drive-harddisk"],
    "plot":    ["office-chart-line", "accessories-dictionary", "image-x-generic"],
    "fav":     ["user-bookmarks", "bookmark-new", "emblem-default"],
    "up":      ["go-up", "go-top"],
    "refresh": ["view-refresh", "gtk-refresh"],
    "open":    ["document-open", "folder-open"],
    "save":    ["document-save", "media-floppy"],
    "delete":  ["edit-delete", "user-trash"],
    "rename":  ["edit-rename", "document-edit"],
    "copy":    ["edit-copy"],
    "newfolder": ["folder-new"],
    "stop":    ["media-playback-stop", "process-stop"],
    "registry": ["application-x-addon", "preferences-system", "text-x-generic"],
    "log":     ["text-x-log", "utilities-terminal", "text-x-generic"],
}
_EXT = {".yaml": "config", ".yml": "config", ".json": "dataset", ".jsonl": "dataset",
        ".csv": "dataset", ".ckpt": "model", ".pt": "model", ".safetensors": "model",
        ".bin": "model", ".log": "log", ".txt": "file", ".md": "file", ".py": "file"}

# ── programmatic fallback (12x12 blocks, painted at any size) ────────────────────────────────
_SHAPES = {
    "dir":     [(0, 3, 2, 5, "#c8a030"), (0, 4, 12, 12, "#e8b840"), (1, 5, 11, 11, "#f8d878")],
    "file":    [(1, 0, 11, 14, "#f8f8f8"), (0, 0, 12, 1, "#808080"), (0, 13, 12, 14, "#808080"),
                (2, 3, 10, 4, "#b0b0b0"), (2, 6, 10, 7, "#b0b0b0"), (2, 9, 8, 10, "#b0b0b0")],
    "model":   [(3, 3, 9, 9, "#405080"), (4, 4, 8, 8, "#7890c0"), (0, 4, 3, 5, "#808080"),
                (0, 7, 3, 8, "#808080"), (9, 4, 12, 5, "#808080"), (9, 7, 12, 8, "#808080"),
                (4, 0, 5, 3, "#808080"), (7, 0, 8, 3, "#808080"), (4, 9, 5, 12, "#808080"),
                (7, 9, 8, 12, "#808080")],
    "dataset": [(2, 2, 10, 4, "#3f8f6f"), (2, 5, 10, 7, "#4fa883"), (2, 8, 10, 10, "#3f8f6f"),
                (2, 1, 10, 2, "#5fc89f"), (2, 10, 10, 11, "#2f7059")],
    "config":  [(1, 0, 11, 14, "#f8f8f8"), (2, 2, 4, 4, "#c05020"), (5, 3, 10, 4, "#b0b0b0"),
                (2, 6, 4, 8, "#c05020"), (5, 7, 10, 8, "#b0b0b0"), (2, 10, 4, 12, "#c05020"),
                (5, 11, 10, 12, "#b0b0b0")],
    "run":     [(1, 10, 3, 12, "#0a246a"), (4, 7, 6, 12, "#0a246a"), (7, 4, 9, 12, "#0a246a"),
                (10, 2, 12, 12, "#0a246a")],
}


def _shape(name, size):
    im = tk.PhotoImage(name=f"mt_{name}_{size}", width=size, height=size)
    k = max(1, size // 12)
    for x0, y0, x1, y1, color in _SHAPES.get(name, _SHAPES["file"]):
        im.put(color, (x0 * k, y0 * k, x1 * k, y1 * k))
    return im


def installed_themes():
    out = []
    for base in SEARCH_DIRS:
        try:
            for entry in sorted(os.scandir(base), key=lambda e: e.name):
                if entry.is_dir() and (Path(entry.path) / "index.theme").exists():
                    out.append(entry.name)
        except OSError:
            continue
    return sorted(set(out))


def _chain(theme):
    """theme + its `Inherits` closure + hicolor, deduped, depth-limited."""
    seen, chain, stack = set(), [], [theme, "hicolor"]
    while stack:
        name = stack.pop(0)
        if name in seen or len(chain) > 8:
            continue
        seen.add(name)
        chain.append(name)
        for base in SEARCH_DIRS:
            index = Path(base) / name / "index.theme"
            if index.exists():
                try:
                    cp = configparser.ConfigParser()
                    cp.read(index, encoding="utf-8")
                    stack = [t.strip() for t in cp.get("Icon Theme", "Inherits", fallback="").split(",")] + stack
                except configparser.Error:
                    pass
                break
    return chain


class IconManager:
    """icon(key, size) -> PhotoImage. `key` is a canonical concept from NAMES (dir, config, ...);
    unknown keys render as 'file'. Theme resolution is lazy and cached per (key,size)."""

    def __init__(self):
        self.theme = "auto"
        self.cache = {}
        self._miss = set()

    def set_theme(self, name):
        if name != self.theme:
            self.theme = name or "auto"
            self.cache.clear()
            self._miss.clear()

    def _candidates(self):
        if self.theme in ("", "none"):
            return []
        if self.theme == "auto":
            return [t for t in ("Adwaita", "Yaru", "breeze", "Breeze", "Papirus", "Numix",
                                "gnome", "hicolor") if t in installed_themes()] or installed_themes()
        return [self.theme]

    def _find_file(self, fname, size):
        """The PNG in the theme chain closest to `size` (exact wins), or None."""
        best, best_delta = None, 10 ** 9
        for theme in self._candidates():
            for th in _chain(theme):
                root = None
                for base in SEARCH_DIRS:
                    if (Path(base) / th).is_dir():
                        root = Path(base) / th
                        break
                if root is None:
                    continue
                for d in root.iterdir() if root.is_dir() else []:
                    if not d.is_dir() or d.name in ("scalable", "symbolic"):
                        continue
                    if "x" in d.name:
                        try:
                            s = int(d.name.split("x")[0])
                        except ValueError:
                            continue
                        for cat in ("", "actions/", "places/", "mimetypes/", "status/", "apps/",
                                    "devices/", "emblems/", "categories/"):
                            hit = d / cat / f"{fname}.png"
                            if hit.exists():
                                delta = abs(s - size)
                                if delta < best_delta:
                                    best, best_delta = hit, delta
                                    if delta == 0:
                                        return best
        return best

    def resolve(self, key, size=16):
        """Agnostic half: a filesystem Path to the best PNG for a canonical key, or None.
        Any renderer (web serving the file, ncurses ignoring icons, Tk drawing PhotoImage)
        starts here."""
        for fname in NAMES.get(key, NAMES["file"]):
            found = self._find_file(fname, size)
            if found:
                return found
        return None

    def get(self, key, size=16):
        im = self.cache.get((key, size))
        if im is not None:
            return im
        found = self.resolve(key, size)
        if found is not None:
            try:
                im = tk.PhotoImage(name=f"mti_{found.stem}_{size}", file=str(found))
                if im.width() < size or im.height() < size:
                    raise tk.TclError("icon smaller than requested")
                k = im.width() // size
                if k > 1:
                    im = im.subsample(k, k)
                self.cache[(key, size)] = im
                return im
            except tk.TclError:
                pass
        im = _shape(key if key in _SHAPES else "file", size)
        self.cache[(key, size)] = im
        return im


ICONS = IconManager()


def icon(key, size=16):
    return ICONS.get(key, size)


def icon_for(row):
    if row["kind"] == "dir":
        return "dataset" if row.get("mdat") else "dir"
    return _EXT.get("." + row["name"].rsplit(".", 1)[-1].lower() if "." in row["name"] else "", "file")
