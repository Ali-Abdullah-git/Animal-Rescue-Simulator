"""
Animal Rescue Planner - launcher.

Pick a scenario on the left. The preview on the right draws the map the
visualizer will use (seed 42) and resizes with the window. Press Run, or
Enter, to open the visualizer in its own window.

Animals, shelters and the base are drawn by icons.py, the same module the
visualizer uses, so both windows show identical symbols.

Every control is drawn on a canvas, so the look is the same on every
Windows theme: a dark scrollbar, symmetric steppers and a dark slider.
Only the settings column scrolls. The Run button always stays visible.

Run with:  python launcher.py
"""

import os
import subprocess
import sys
import tkinter as tk
import tkinter.font as tkfont
from collections import deque
from functools import lru_cache

from interfaces import Config, Map, ROAD, ROUGH_ROAD, WALL, BASE, SHELTER, OVERFLOW
from instance import generate_instance, load_grid, reachable_from
from icons import SPECIES_COLORS, draw_paw, draw_house, draw_star

HERE = os.path.dirname(os.path.abspath(__file__))
VISUALIZER = os.path.join(HERE, "visualize.py")

SEED = 42
MAX_VEHICLES = 6
HISTORY_LIMIT = 5
MIN_WINDOW = (1000, 660)
LEFT_WIDTH = 372                # settings column; wide enough for every stepper row
BOARD_INSET = 22                # room around the map inside the preview
BOARD_FRAME = 8                 # thickness of the dark frame around the map
MAX_CELL_PX = 96                # keeps small maps from looking oversized
INTERVAL_MIN, INTERVAL_MAX, INTERVAL_STEP = 20, 3000, 10
STEP_BTN = 34                   # size of the - and + buttons
STEP_VALUE_W = 58               # width of the value box between them
STEP_GAP = 6                    # space between buttons and value box

MAP_CHOICES = (("5 x 5", "5"), ("25 x 25", "25"), ("30 x 30", "30"))
MAP_NOTES = {
    5: "Small map. The exact optimum is computed, so heuristics can be scored against it.",
    25: "Large map. Methods are compared with each other, not with an exact optimum.",
    30: "Largest map. Methods are compared with each other, not with an exact optimum.",
}
ASSIGN_CHOICES = (("CSP solver", "csp"), ("Greedy", "greedy"))
ASSIGN_LABEL = {value: label for label, value in ASSIGN_CHOICES}
ASSIGN_NOTES = {
    "csp": "Fewest overflow placements first, then the shortest distances.",
    "greedy": "Most severe animals first, each to the nearest shelter with room.",
}
ROUTING_NOTE = "Routing uses hill climbing with random restarts."
SPECIES_ORDER = ("dog", "cat", "bird")

# Palette: deep slate with signal orange, the colour of a rescue vest
BG = "#0c121a"
SURFACE = "#141d29"
SURFACE_2 = "#1b2634"
SURFACE_3 = "#233142"
TRACK = "#0a1017"
BORDER = "#24324a"
TEXT = "#eef3f8"
MUTED = "#90a1b5"
FAINT = "#5f7086"
ACCENT = "#ff7a2f"
ACCENT_HOVER = "#ff9559"
ACCENT_INK = "#1a0f06"
OK = "#3fd29a"
DANGER = "#ff6b6b"
BOARD_BG = "#070c12"

STATUS_COLORS = {"muted": MUTED, "accent": ACCENT, "error": DANGER, "ok": OK}

# Map preview colours. The terrain is dark here, so the shelter and base
# symbols use lighter tints than the visualizer, with the same shapes.
PV_ROAD = "#6f9f6a"
PV_ROUGH = "#8c6d46"
PV_WALL = "#3a4a5e"
PV_TILE = "#1f2e40"
PV_BASE = "#6cc0ff"
PV_SHELTER = "#5fd39a"
PV_OVERFLOW = "#c3a2ff"

TERRAIN_FACE = {
    ROAD: PV_ROAD,
    ROUGH_ROAD: PV_ROUGH,
    WALL: PV_WALL,
    BASE: PV_TILE,
    SHELTER: PV_TILE,
    OVERFLOW: PV_TILE,
}

# (kind, label). Labels are always drawn in TEXT for readability.
LEGEND_ITEMS = (
    ("road", "Road"), ("rough", "Rough road"), ("wall", "Wall"),
    ("base", "Base"), ("shelter", "Shelter"), ("overflow", "Overflow"),
    ("dog", "Dog"), ("cat", "Cat"), ("bird", "Bird"),
)


# ---------------------------------------------------------------------------
# Fonts: Bahnschrift for display, Segoe UI for body text. Both fall back to
# Helvetica where they are not installed.
# ---------------------------------------------------------------------------

_FAMILIES = None


def _family(preferred, fallback="Helvetica"):
    global _FAMILIES
    if _FAMILIES is None:
        try:
            _FAMILIES = set(tkfont.families())
        except tk.TclError:
            _FAMILIES = set()
    return preferred if preferred in _FAMILIES else fallback


def display_font(size, weight="bold"):
    return (_family("Bahnschrift", "Helvetica"), size, weight)


def body_font(size, weight="normal"):
    return (_family("Segoe UI", "Helvetica"), size, weight)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def max_animals(map_size):
    """Reachable road cells on the map: the most animals it can hold.
    This is the same limit generate_instance enforces."""
    grid = load_grid(map_size)
    map_instance = Map(grid)
    reachable = reachable_from(map_instance, map_instance.base_node)
    return sum(1 for r, c in reachable if grid[r][c] == ROAD)


@lru_cache(maxsize=64)
def preview_problem(map_size, num_animals):
    """The instance the visualizer will build for these settings. Vehicles do
    not change the instance, so one vehicle is enough here."""
    return generate_instance(Config(map_size=map_size, num_animals=num_animals,
                                    num_vehicles=1, seed=SEED))


def _int_or(value, default):
    try:
        return int(str(value).strip())
    except ValueError:
        return default


def round_rect(canvas, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


def _legend_icon(canvas, kind):
    """Draws one legend symbol on a 16 x 16 canvas. The shapes match the
    preview and the visualizer."""
    c = 8
    if kind in ("road", "rough", "wall"):
        face = {"road": PV_ROAD, "rough": PV_ROUGH, "wall": PV_WALL}[kind]
        canvas.create_rectangle(2, 3, 14, 13, fill=face, outline="")
    elif kind == "base":
        draw_star(canvas, c, c, 6.5, PV_BASE)
    elif kind == "shelter":
        draw_house(canvas, c, c, 6, PV_SHELTER)
    elif kind == "overflow":
        draw_house(canvas, c, c, 6, PV_OVERFLOW)
    else:
        draw_paw(canvas, c, c, 5.2, SPECIES_COLORS[kind])


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class SlimScrollbar(tk.Canvas):
    """A dark, rounded scrollbar drawn on a canvas. Native scrollbars take the
    operating system's colours, which is why they looked white on Windows.

    Attributes use the _sb_ prefix so they never clash with tkinter's own."""

    def __init__(self, parent, command):
        super().__init__(parent, width=8, bg=BG, highlightthickness=0, bd=0)
        self._sb_cmd = command          # called with the new top fraction (0 to 1)
        self._sb_first = 0.0
        self._sb_last = 1.0
        self._sb_color = BORDER
        self._sb_drag = None
        self.bind("<Configure>", lambda e: self._sb_draw())
        self.bind("<Button-1>", self._sb_press)
        self.bind("<B1-Motion>", self._sb_move)
        self.bind("<ButtonRelease-1>", self._sb_release)
        self.bind("<Enter>", lambda e: self._sb_hover(True))
        self.bind("<Leave>", lambda e: self._sb_hover(False))

    def _sb_set(self, first, last):
        """Receives the canvas's view range (yscrollcommand)."""
        self._sb_first = float(first)
        self._sb_last = float(last)
        self._sb_draw()

    def _sb_geom(self):
        h = max(1, self.winfo_height())
        pad = 2
        track = max(1, h - 2 * pad)
        size = max(0.0, self._sb_last - self._sb_first)
        thumb = max(32.0, size * track)
        top = pad + self._sb_first * track
        return h, pad, track, thumb, top

    def _sb_draw(self):
        self.delete("all")
        w = self.winfo_width()
        if w < 4 or self.winfo_height() < 20:
            return
        h, pad, track, thumb, top = self._sb_geom()
        top = min(top, h - pad - thumb)
        round_rect(self, 1, top, w - 1, top + thumb, 3, fill=self._sb_color, outline="")

    def _sb_hover(self, on):
        self._sb_color = MUTED if on else BORDER
        self._sb_draw()

    def _sb_press(self, event):
        _, _, _, thumb, top = self._sb_geom()
        if top <= event.y <= top + thumb:
            self._sb_drag = event.y - top
        else:
            self._sb_drag = thumb / 2
            self._sb_move_to(event.y)

    def _sb_move(self, event):
        if self._sb_drag is not None:
            self._sb_move_to(event.y)

    def _sb_release(self, _event):
        self._sb_drag = None

    def _sb_move_to(self, y):
        _, pad, track, _, _ = self._sb_geom()
        size = self._sb_last - self._sb_first
        first = (y - self._sb_drag - pad) / track
        first = min(max(first, 0.0), max(0.0, 1.0 - size))
        self._sb_cmd(first)


class ScrollArea(tk.Frame):
    """A vertical scroll area whose `inner` frame holds the content.

    The dark scrollbar appears only while the content is taller than the area.
    The mouse wheel scrolls this area only while the pointer is over it."""

    def __init__(self, parent, bg, width, height=400):
        super().__init__(parent, bg=bg, width=width, height=height)
        self.pack_propagate(False)      # keep the requested width and height
        self._sa_on = False

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, width=width)
        self.bar = SlimScrollbar(self, self.canvas.yview_moveto)
        self.canvas.configure(yscrollcommand=self.bar._sb_set)
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._sa_win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")

        self.canvas.bind("<Configure>", self._sync)
        self.inner.bind("<Configure>", self._sync)

        self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.bind_all("<Button-4>", self._on_wheel, add="+")
        self.bind_all("<Button-5>", self._on_wheel, add="+")

    def _sync(self, _event=None):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        need = self.inner.winfo_reqheight()
        scrollable = need > ch
        if scrollable and not self._sa_on:
            self.bar.pack(side="right", fill="y", padx=(6, 0), before=self.canvas)
            self._sa_on = True
        elif not scrollable and self._sa_on:
            self.bar.pack_forget()
            self._sa_on = False
        total = max(ch, need)
        self.canvas.itemconfigure(self._sa_win, width=cw, height=total)
        self.canvas.configure(scrollregion=(0, 0, cw, total))
        if not scrollable:
            self.canvas.yview_moveto(0)

    def _owns(self, widget):
        while widget is not None:
            if widget is self:
                return True
            widget = widget.master
        return False

    def _on_wheel(self, event):
        if not self._sa_on:
            return
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        if not self._owns(widget):
            return
        if event.num == 4:
            step = -1
        elif event.num == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step, "units")


class Segmented(tk.Frame):
    """A row of options where exactly one is selected. Writes the value to a StringVar."""

    def __init__(self, parent, options, variable):
        super().__init__(parent, bg=TRACK, padx=4, pady=4)
        self._seg_var = variable
        self._cells = {}
        for col, (label, value) in enumerate(options):
            cell = tk.Label(self, text=label, font=body_font(10, "bold"),
                            padx=10, pady=8, cursor="hand2")
            cell.grid(row=0, column=col, sticky="nsew", padx=2)
            self.columnconfigure(col, weight=1)
            cell.bind("<Button-1>", lambda e, v=value: self._seg_var.set(v))
            self._cells[value] = cell
        variable.trace_add("write", lambda *_: self._paint())
        self._paint()

    def _paint(self):
        current = self._seg_var.get()
        for value, cell in self._cells.items():
            on = value == current
            cell.configure(bg=ACCENT if on else TRACK,
                           fg=ACCENT_INK if on else MUTED)


class IconButton(tk.Canvas):
    """A square, rounded button with a drawn minus or plus sign.
    Drawing the sign keeps both buttons exactly the same size and centred."""

    def __init__(self, parent, kind, command, size=STEP_BTN):
        super().__init__(parent, width=size, height=size, bg=SURFACE,
                         highlightthickness=0, cursor="hand2")
        self._ib_kind = kind
        self._ib_cmd = command
        self._ib_size = size
        self.bind("<Button-1>", lambda e: self._ib_cmd())
        self.bind("<Enter>", lambda e: self._ib_paint(True))
        self.bind("<Leave>", lambda e: self._ib_paint(False))
        self._ib_paint(False)

    def _ib_paint(self, hover):
        self.delete("all")
        s = self._ib_size
        round_rect(self, 1, 1, s - 1, s - 1, 9,
                   fill=BORDER if hover else SURFACE_3, outline="")
        c = s / 2
        arm = 6.5
        color = ACCENT if hover else TEXT
        self.create_line(c - arm, c, c + arm, c, fill=color, width=2, capstyle="round")
        if self._ib_kind == "plus":
            self.create_line(c, c - arm, c, c + arm, fill=color, width=2, capstyle="round")


class ValueBox(tk.Canvas):
    """A rounded box that shows the current value of a variable."""

    def __init__(self, parent, variable, width=STEP_VALUE_W, height=STEP_BTN):
        super().__init__(parent, width=width, height=height, bg=SURFACE,
                         highlightthickness=0)
        self._vb_var = variable
        self._vb_w = width
        self._vb_h = height
        variable.trace_add("write", lambda *_: self._vb_draw())
        self._vb_draw()

    def _vb_draw(self):
        self.delete("all")
        w, h = self._vb_w, self._vb_h
        round_rect(self, 0, 0, w, h, 9, fill=TRACK, outline="")
        self.create_text(w / 2, h / 2, text=str(self._vb_var.get()), fill=TEXT,
                         font=display_font(13))


class Stepper(tk.Frame):
    """[ - ] value [ + ] with clamped bounds. The bounds are read on every click,
    so the animal limit follows the selected map. All three parts have fixed
    sizes, so every stepper in the panel has the same shape."""

    def __init__(self, parent, variable, bounds):
        super().__init__(parent, bg=SURFACE)
        self._st_var = variable
        self._st_bounds = bounds
        IconButton(self, "minus", lambda: self._bump(-1)).grid(row=0, column=0)
        ValueBox(self, variable).grid(row=0, column=1, padx=STEP_GAP)
        IconButton(self, "plus", lambda: self._bump(1)).grid(row=0, column=2)

    def _bump(self, step):
        low, high = self._st_bounds()
        current = _int_or(self._st_var.get(), low)
        self._st_var.set(str(min(max(current + step, low), high)))


class Toggle(tk.Canvas):
    """An on/off switch drawn on a canvas."""

    def __init__(self, parent, variable):
        super().__init__(parent, width=44, height=24, bg=SURFACE,
                         highlightthickness=0, cursor="hand2")
        self._tg_var = variable
        self.bind("<Button-1>", lambda e: self._tg_var.set(not self._tg_var.get()))
        variable.trace_add("write", lambda *_: self._tg_paint())
        self._tg_paint()

    def _tg_paint(self):
        self.delete("all")
        on = bool(self._tg_var.get())
        round_rect(self, 1, 1, 43, 23, 11, fill=ACCENT if on else TRACK, outline="")
        x = 32 if on else 12
        self.create_oval(x - 9, 3, x + 9, 21, fill=TEXT, outline="")


class Slider(tk.Canvas):
    """A dark slider with an orange fill and a round knob. It replaces tk.Scale,
    whose trough and knob take the operating system's colours on Windows."""

    def __init__(self, parent, variable, low, high, step):
        super().__init__(parent, height=24, bg=SURFACE, highlightthickness=0, cursor="hand2")
        self._sl_var = variable
        self._sl_lo = low
        self._sl_hi = high
        self._sl_step = step
        self._sl_pad = 10
        self.bind("<Configure>", lambda e: self._sl_draw())
        self.bind("<Button-1>", self._sl_pick)
        self.bind("<B1-Motion>", self._sl_pick)
        variable.trace_add("write", lambda *_: self._sl_draw())

    def _sl_value(self):
        try:
            return int(self._sl_var.get())
        except (ValueError, tk.TclError):
            return self._sl_lo

    def _sl_pick(self, event):
        span = max(1, self.winfo_width() - 2 * self._sl_pad)
        frac = min(1.0, max(0.0, (event.x - self._sl_pad) / span))
        raw = self._sl_lo + frac * (self._sl_hi - self._sl_lo)
        steps = round((raw - self._sl_lo) / self._sl_step)
        value = min(self._sl_hi, self._sl_lo + steps * self._sl_step)
        if value != self._sl_value():
            self._sl_var.set(int(value))

    def _sl_draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 40:
            return
        pad = self._sl_pad
        cy = h / 2
        frac = (self._sl_value() - self._sl_lo) / (self._sl_hi - self._sl_lo)
        x = pad + frac * (w - 2 * pad)
        round_rect(self, pad, cy - 3, w - pad, cy + 3, 3, fill=TRACK, outline="")
        if x - pad > 6:
            round_rect(self, pad, cy - 3, x, cy + 3, 3, fill=ACCENT, outline="")
        self.create_oval(x - 8, cy - 8, x + 8, cy + 8, fill=TEXT, outline=ACCENT, width=2)


class PillButton(tk.Canvas):
    """A rounded button with a play triangle and a hover colour.

    Attributes use the _pb_ prefix on purpose. tkinter's Canvas already uses
    self._w for the widget's Tcl path, so reusing that name breaks every call."""

    def __init__(self, parent, text, command, width, height, bg, fill, hover, fg):
        super().__init__(parent, width=width, height=height, bg=bg,
                         highlightthickness=0, cursor="hand2")
        self._pb_text = text
        self._pb_cmd = command
        self._pb_width = width
        self._pb_height = height
        self._pb_fill = fill
        self._pb_hover = hover
        self._pb_fg = fg
        self.bind("<Button-1>", lambda e: self._pb_cmd())
        self.bind("<Enter>", lambda e: self._pb_paint(self._pb_hover))
        self.bind("<Leave>", lambda e: self._pb_paint(self._pb_fill))
        self._pb_paint(fill)

    def _pb_paint(self, color):
        self.delete("all")
        w, h = self._pb_width, self._pb_height
        round_rect(self, 1, 1, w - 1, h - 1, h / 2 - 1, fill=color, outline="")
        cx, cy = w / 2, h / 2
        self.create_polygon(cx - 24, cy - 8, cx - 24, cy + 8, cx - 12, cy,
                            fill=self._pb_fg, outline="")
        self.create_text(cx - 6, cy, text=self._pb_text, anchor="w", fill=self._pb_fg,
                         font=display_font(12))


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Animal Rescue Planner")
        self.configure(bg=BG)
        self.minsize(*MIN_WINDOW)
        self._fullscreen = False
        self._legend_cols = 0
        self._legend_items = []
        self.history = deque(maxlen=HISTORY_LIMIT)

        self.map_var = tk.StringVar(value="5")
        self.animals_var = tk.StringVar(value="6")
        self.vehicles_var = tk.StringVar(value="2")
        self.assign_var = tk.StringVar(value="csp")
        self.cell_var = tk.StringVar(value="")
        self.interval_var = tk.IntVar(value=150)
        self.routes_var = tk.BooleanVar(value=True)

        # The header and footer are packed before the body, so the body can
        # never push them off screen.
        self._build_header()
        self._build_footer()

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(18, 18))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.left = ScrollArea(body, bg=BG, width=LEFT_WIDTH)
        self.left.grid(row=0, column=0, sticky="ns", padx=(0, 20))
        self.right = tk.Frame(body, bg=BG)
        self.right.grid(row=0, column=1, sticky="nsew")

        self._build_controls(self.left.inner)
        self._build_preview(self.right)

        # Traces are attached after the widgets exist, so no callback runs early
        self.map_var.trace_add("write", lambda *_: self._on_map_change())
        self.animals_var.trace_add("write", lambda *_: self._refresh())
        self.vehicles_var.trace_add("write", lambda *_: self._refresh())
        self.assign_var.trace_add("write", lambda *_: self.assign_note.config(
            text=ASSIGN_NOTES.get(self.assign_var.get(), "")))
        self.interval_var.trace_add("write", lambda *_: self.interval_label.config(
            text=f"{self.interval_var.get()} ms"))

        self.bind("<Return>", lambda e: self.run())
        self.bind("<F11>", lambda e: self.set_fullscreen(not self._fullscreen))
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))

        self._on_map_change()
        self._render_history()
        self.set_status("Ready. Pick a scenario, then press Run.", "muted")
        self._place_window()

    # ----- window -----

    def _place_window(self):
        self.update_idletasks()
        try:
            self.state("zoomed")
        except tk.TclError:
            self.geometry(f"{self.winfo_screenwidth()}x"
                          f"{self.winfo_screenheight() - 60}+0+0")

    def set_fullscreen(self, on):
        self._fullscreen = on
        self.attributes("-fullscreen", on)

    # ----- header and footer -----

    def _build_header(self):
        head = tk.Frame(self, bg=BG)
        head.pack(side="top", fill="x", padx=24, pady=(20, 18))

        logo = tk.Canvas(head, width=42, height=42, bg=BG, highlightthickness=0)
        logo.pack(side="left")
        round_rect(logo, 0, 0, 42, 42, 12, fill=ACCENT, outline="")
        draw_star(logo, 21, 22, 13, ACCENT_INK)

        titles = tk.Frame(head, bg=BG)
        titles.pack(side="left", padx=(14, 0))
        tk.Label(titles, text="Animal Rescue Planner", font=display_font(20),
                 fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(titles, text="Assign animals to shelters, then route the vehicles to collect them.",
                 font=body_font(10), fg=MUTED, bg=BG).pack(anchor="w", pady=(1, 0))

        pills = tk.Frame(head, bg=BG)
        pills.pack(side="right", anchor="n", pady=4)
        tk.Label(pills, text=f"Seed {SEED}", font=body_font(9, "bold"),
                 fg=MUTED, bg=SURFACE_2, padx=12, pady=6).pack(side="left")

    def _build_footer(self):
        # Packed bottom-first: the bar goes to the very bottom, then the rule
        # sits on top of it.
        bar = tk.Frame(self, bg=SURFACE)
        bar.pack(side="bottom", fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(side="bottom", fill="x")

        inner = tk.Frame(bar, bg=SURFACE)
        inner.pack(fill="x", padx=24, pady=12)

        # Right-hand items are packed first, so they keep their place when the
        # status text is long.
        self.run_btn = PillButton(inner, "Run", self.run, width=148, height=44,
                                  bg=SURFACE, fill=ACCENT, hover=ACCENT_HOVER,
                                  fg=ACCENT_INK)
        self.run_btn.pack(side="right")
        tk.Label(inner, text="Enter runs   \u00B7   F11 fullscreen   \u00B7   Esc leaves fullscreen",
                 font=body_font(9), fg=FAINT, bg=SURFACE).pack(side="right", padx=(0, 20))

        status = tk.Frame(inner, bg=SURFACE)
        status.pack(side="left", fill="x", expand=True)
        self.status_dot = tk.Canvas(status, width=10, height=10, bg=SURFACE,
                                    highlightthickness=0)
        self.status_dot.pack(side="left", pady=1)
        self.status_label = tk.Label(status, text="", font=body_font(10), fg=MUTED,
                                     bg=SURFACE, anchor="w", justify="left", wraplength=560)
        self.status_label.pack(side="left", padx=(10, 0))

    def set_status(self, text, kind="muted"):
        color = STATUS_COLORS[kind]
        self.status_label.config(text=text, fg=color)
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 9, 9, fill=color, outline="")

    # ----- controls (left column) -----

    def _card(self, parent, title, note=None):
        """Returns (outer frame, body frame) for a settings card."""
        outer = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        outer.pack(fill="x", pady=(0, 12))
        head = tk.Frame(outer, bg=SURFACE)
        head.pack(fill="x", padx=16, pady=(14, 12))
        tk.Label(head, text=title, font=display_font(11), fg=TEXT, bg=SURFACE).pack(side="left")
        if note:
            tk.Label(head, text=note, font=body_font(9), fg=FAINT, bg=SURFACE).pack(side="right")
        body = tk.Frame(outer, bg=SURFACE)
        body.pack(fill="x", padx=16, pady=(0, 16))
        return outer, body

    def _stepper_row(self, parent, title, hint, var, bounds, first=False):
        """Title and hint on the left, stepper on the right.

        The stepper gets its own fixed grid column, so it can never be pushed
        out of view. The hint wraps to whatever width is left over, measured
        again every time the row changes size. Returns the hint label."""
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill="x", pady=(0 if first else 14, 0))
        row.columnconfigure(0, weight=1)

        text = tk.Frame(row, bg=SURFACE)
        text.grid(row=0, column=0, sticky="w")
        tk.Label(text, text=title, font=body_font(11, "bold"), fg=TEXT,
                 bg=SURFACE, anchor="w").pack(anchor="w")
        hint_label = tk.Label(text, text=hint, font=body_font(9), fg=MUTED, bg=SURFACE,
                              anchor="w", justify="left", wraplength=180)
        hint_label.pack(anchor="w", pady=(2, 0))

        stepper = Stepper(row, var, bounds)
        stepper.grid(row=0, column=1, sticky="e", padx=(12, 0))

        def fit_hint(_event=None):
            avail = row.winfo_width() - stepper.winfo_reqwidth() - 12 - 4
            wrap = max(120, avail)
            if hint_label.cget("wraplength") != wrap:
                hint_label.config(wraplength=wrap)

        row.bind("<Configure>", fit_hint)
        return hint_label

    def _build_controls(self, parent):
        _, map_body = self._card(parent, "Map", "Grid size")
        Segmented(map_body, MAP_CHOICES, self.map_var).pack(fill="x")
        self.map_note = tk.Label(map_body, text="", font=body_font(9), fg=MUTED, bg=SURFACE,
                                 anchor="w", justify="left", wraplength=300)
        self.map_note.pack(anchor="w", pady=(10, 0))

        _, fleet = self._card(parent, "Fleet and animals")
        self.animal_hint = self._stepper_row(
            fleet, "Animals", "Animals that need a shelter.",
            self.animals_var, self._animal_bounds, first=True)
        self._stepper_row(
            fleet, "Vehicles", f"Vans that collect and deliver, 1 to {MAX_VEHICLES}.",
            self.vehicles_var, lambda: (1, MAX_VEHICLES))

        _, assign = self._card(parent, "Assignment")
        Segmented(assign, ASSIGN_CHOICES, self.assign_var).pack(fill="x")
        self.assign_note = tk.Label(assign, text=ASSIGN_NOTES[self.assign_var.get()],
                                    font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w",
                                    justify="left", wraplength=300)
        self.assign_note.pack(anchor="w", pady=(10, 0))
        tk.Label(assign, text=ROUTING_NOTE, font=body_font(9), fg=FAINT, bg=SURFACE,
                 anchor="w", justify="left", wraplength=300).pack(anchor="w", pady=(4, 0))

        _, display = self._card(parent, "Display")

        cell_row = tk.Frame(display, bg=SURFACE)
        cell_row.pack(fill="x")
        cell_text = tk.Frame(cell_row, bg=SURFACE)
        cell_text.pack(side="left", fill="x", expand=True)
        tk.Label(cell_text, text="Cell size", font=body_font(11, "bold"), fg=TEXT,
                 bg=SURFACE, anchor="w").pack(anchor="w")
        tk.Label(cell_text, text="Inches per cell. Blank fits the window.",
                 font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w").pack(anchor="w", pady=(2, 0))
        tk.Entry(cell_row, textvariable=self.cell_var, width=8, font=body_font(11),
                 bg=TRACK, fg=TEXT, insertbackground=TEXT, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT).pack(side="right", ipady=5)

        interval_head = tk.Frame(display, bg=SURFACE)
        interval_head.pack(fill="x", pady=(18, 0))
        tk.Label(interval_head, text="Frame interval", font=body_font(11, "bold"), fg=TEXT,
                 bg=SURFACE).pack(side="left")
        self.interval_label = tk.Label(interval_head, text="", font=display_font(11),
                                       fg=ACCENT, bg=SURFACE)
        self.interval_label.pack(side="right")
        Slider(display, self.interval_var, INTERVAL_MIN, INTERVAL_MAX,
               INTERVAL_STEP).pack(fill="x", pady=(8, 0))
        tk.Label(display, text="Time between frames. Higher is slower.", font=body_font(9),
                 fg=MUTED, bg=SURFACE, anchor="w").pack(anchor="w", pady=(2, 0))

        route_row = tk.Frame(display, bg=SURFACE)
        route_row.pack(fill="x", pady=(18, 0))
        tk.Label(route_row, text="Show full route lines", font=body_font(11, "bold"),
                 fg=TEXT, bg=SURFACE).pack(side="left")
        Toggle(route_row, self.routes_var).pack(side="right")

        # Shown only once a run has been started
        self.recent_outer, self.recent_body = self._card(parent, "Recent runs", "Click to reuse")
        self.recent_outer.pack_forget()

    def _animal_bounds(self):
        return (1, max_animals(self._map_size()))

    # ----- preview and stats (right column) -----

    def _build_preview(self, parent):
        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="both", expand=True)

        head = tk.Frame(card, bg=SURFACE)
        head.pack(fill="x", padx=20, pady=(16, 12))
        tk.Label(head, text="Preview", font=display_font(13), fg=TEXT, bg=SURFACE).pack(side="left")
        self.preview_title = tk.Label(head, text="", font=body_font(9, "bold"),
                                      fg=MUTED, bg=SURFACE)
        self.preview_title.pack(side="right")

        tiles = tk.Frame(card, bg=SURFACE)
        tiles.pack(fill="x", padx=20, pady=(0, 14))
        self.tile_values = {}
        items = (("animals", "Animals"), ("vehicles", "Vehicles"),
                 ("shelters", "Shelters"), ("roads", "Road cells"))
        for col, (key, caption) in enumerate(items):
            tiles.columnconfigure(col, weight=1, uniform="tiles")
            tile = tk.Frame(tiles, bg=SURFACE_2)
            tile.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
            value = tk.Label(tile, text="0", font=display_font(18), fg=ACCENT, bg=SURFACE_2)
            value.pack(anchor="w", padx=14, pady=(10, 0))
            tk.Label(tile, text=caption, font=body_font(9), fg=MUTED,
                     bg=SURFACE_2).pack(anchor="w", padx=14, pady=(0, 10))
            self.tile_values[key] = value

        self.preview = tk.Canvas(card, bg=SURFACE, highlightthickness=0)
        self.preview.pack(fill="both", expand=True, padx=20)
        self.preview.bind("<Configure>", lambda e: self._refresh())

        legend = tk.Frame(card, bg=SURFACE)
        legend.pack(fill="x", padx=20, pady=(12, 18))
        self.legend_frame = legend
        for kind, text in LEGEND_ITEMS:
            item = tk.Frame(legend, bg=SURFACE)
            icon = tk.Canvas(item, width=16, height=16, bg=SURFACE, highlightthickness=0)
            icon.pack(side="left")
            _legend_icon(icon, kind)
            tk.Label(item, text=text, font=body_font(9), fg=TEXT,
                     bg=SURFACE).pack(side="left", padx=(6, 0))
            self._legend_items.append(item)
        legend.bind("<Configure>", lambda e: self._layout_legend(e.width))

    def _layout_legend(self, width):
        """Reflows the legend into as many columns as the width allows."""
        total = len(self._legend_items)
        cols = max(2, min(total, width // 130))
        if cols == self._legend_cols:
            return
        self._legend_cols = cols
        for c in range(total):
            if c < cols:
                self.legend_frame.columnconfigure(c, weight=1, uniform="legend")
            else:
                self.legend_frame.columnconfigure(c, weight=0, uniform="")
        for i, item in enumerate(self._legend_items):
            item.grid(row=i // cols, column=i % cols, sticky="w", padx=(0, 12), pady=2)

    def _render_history(self):
        for child in self.recent_body.winfo_children():
            child.destroy()
        if not self.history:
            self.recent_outer.pack_forget()
            return
        self.recent_outer.pack(fill="x", pady=(0, 12))
        for entry in self.history:
            m = entry["map"]
            text = (f"{m} x {m}  \u00B7  {entry['animals']} animals  \u00B7  "
                    f"{entry['vehicles']} van(s)  \u00B7  {ASSIGN_LABEL[entry['assign']]}")
            item = tk.Label(self.recent_body, text=text, font=body_font(9), fg=TEXT,
                            bg=SURFACE_2, anchor="w", justify="left", padx=10, pady=7,
                            wraplength=300, cursor="hand2")
            item.pack(fill="x", pady=(0, 6))
            item.bind("<Button-1>", lambda e, en=entry: self._apply(en))
            item.bind("<Enter>", lambda e, w=item: w.configure(bg=SURFACE_3))
            item.bind("<Leave>", lambda e, w=item: w.configure(bg=SURFACE_2))

    # ----- behaviour -----

    def _map_size(self):
        return _int_or(self.map_var.get(), 5)

    def _on_map_change(self):
        size = self._map_size()
        cap = max_animals(size)
        self.animal_hint.config(text=f"Animals that need a shelter. 1 to {cap} on this map.")
        self.map_note.config(text=MAP_NOTES.get(size, ""))
        if _int_or(self.animals_var.get(), 1) > cap:
            self.animals_var.set(str(cap))  # the trace refreshes the preview
        self._refresh()

    def _refresh(self):
        """Redraws the preview and the stat tiles for the current settings."""
        size = self._map_size()
        animals = _int_or(self.animals_var.get(), 1)
        vehicles = _int_or(self.vehicles_var.get(), 1)

        self.tile_values["animals"].config(text=str(animals))
        self.tile_values["vehicles"].config(text=str(vehicles))
        self.tile_values["roads"].config(text=str(max_animals(size)))
        base_title = f"{size} x {size}  \u00B7  seed {SEED}"

        try:
            problem = preview_problem(size, animals)
        except ValueError as err:
            self._draw_preview(size, None, str(err))
            self.tile_values["shelters"].config(text="-")
            self.preview_title.config(text=base_title)
            return

        self._draw_preview(size, problem, None)
        self.tile_values["shelters"].config(text=str(len(problem.shelters) - 1))

        counts = {}
        for animal in problem.animals:
            if animal.needs_shelter:
                counts[animal.species] = counts.get(animal.species, 0) + 1
        mix = "   ".join(f"{sp.title()} {counts[sp]}" for sp in SPECIES_ORDER if sp in counts)
        self.preview_title.config(text=f"{mix}   \u00B7   {base_title}" if mix else base_title)

    def _draw_preview(self, size, problem, error):
        cv = self.preview
        cv.delete("all")
        w, h = cv.winfo_width(), cv.winfo_height()
        if w < 80 or h < 80:
            return

        grid = load_grid(size)
        rows, cols = len(grid), len(grid[0])
        fit = min((w - 2 * BOARD_INSET) // cols, (h - 2 * BOARD_INSET) // rows)
        cell = max(3, min(MAX_CELL_PX, fit))
        map_w, map_h = cols * cell, rows * cell
        ox = (w - map_w) // 2
        oy = (h - map_h) // 2

        round_rect(cv, ox - BOARD_FRAME, oy - BOARD_FRAME,
                   ox + map_w + BOARD_FRAME, oy + map_h + BOARD_FRAME,
                   14, fill=BOARD_BG, outline="")

        edge = BOARD_BG if cell >= 7 else ""
        line = 1 if edge else 0
        for r in range(rows):
            for c in range(cols):
                x0 = ox + c * cell
                y0 = oy + r * cell
                cv.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                    fill=TERRAIN_FACE.get(grid[r][c], PV_ROAD),
                                    outline=edge, width=line)

        if error:
            cv.create_text(w // 2, h // 2, text=error, fill=DANGER,
                           font=body_font(11, "bold"), width=w - 80, justify="center")
            return
        if problem is None:
            return

        def center(node):
            r, c = node
            return ox + c * cell + cell / 2, oy + r * cell + cell / 2

        bx, by = center(problem.map_instance.base_node)
        draw_star(cv, bx, by, 0.42 * cell, PV_BASE)
        for shelter in problem.shelters:
            cx, cy = center(shelter.node)
            color = PV_OVERFLOW if shelter.is_overflow else PV_SHELTER
            draw_house(cv, cx, cy, 0.38 * cell, color)

        paw = max(3.0, 0.36 * cell)
        for animal in problem.animals:
            if not animal.needs_shelter:
                continue
            cx, cy = center(animal.node)
            draw_paw(cv, cx, cy, paw, SPECIES_COLORS.get(animal.species, TEXT))

    def _read_options(self):
        """Returns (map_size, animals, vehicles, cell, interval), or raises ValueError
        with a message to show in the status line."""
        size = self._map_size()
        try:
            animals = int(self.animals_var.get())
            vehicles = int(self.vehicles_var.get())
            interval = int(self.interval_var.get())
        except (ValueError, tk.TclError):
            raise ValueError("Animals, vehicles and interval must be whole numbers.")

        cap = max_animals(size)
        if not 1 <= animals <= cap:
            raise ValueError(f"A {size} x {size} map holds 1 to {cap} animals.")
        if not 1 <= vehicles <= MAX_VEHICLES:
            raise ValueError(f"Vehicles must be between 1 and {MAX_VEHICLES}.")
        if interval < 20:
            raise ValueError("Frame interval must be at least 20 ms.")

        cell = None
        text = self.cell_var.get().strip()
        if text:
            try:
                cell = float(text)
            except ValueError:
                raise ValueError("Cell size must be a number, or blank for automatic.")
            if cell <= 0:
                raise ValueError("Cell size must be greater than zero.")

        return size, animals, vehicles, cell, interval

    def _check_started(self, proc, log_path):
        """Shows an error in the status line if the visualizer exited straight away."""
        code = proc.poll()
        if code is None or code == 0:
            return
        try:
            with open(log_path) as f:
                lines = [line for line in f.read().splitlines() if line.strip()]
        except OSError:
            lines = []
        reason = lines[-1] if lines else f"exit code {code}"
        self.set_status(f"The visualizer stopped: {reason}. Details are in visualizer.log.", "error")

    def _apply(self, entry):
        """Restores the settings of a recent run."""
        self.map_var.set(entry["map"])
        self.animals_var.set(str(entry["animals"]))
        self.vehicles_var.set(str(entry["vehicles"]))
        self.assign_var.set(entry["assign"])
        self.cell_var.set(entry["cell"])
        self.interval_var.set(entry["interval"])
        self.routes_var.set(entry["routes"])
        self.set_status("Settings restored from a recent run.", "muted")

    def run(self):
        try:
            size, animals, vehicles, cell, interval = self._read_options()
            preview_problem(size, animals)  # confirms the map can hold these animals
        except ValueError as err:
            self.set_status(str(err), "error")
            return

        assign = self.assign_var.get()
        args = [sys.executable, VISUALIZER,
                "--map-size", str(size),
                "--animals", str(animals),
                "--vehicles", str(vehicles),
                "--assignment", assign,
                "--interval", str(interval)]
        if cell is not None:
            args += ["--cell-size", str(cell)]
        if not self.routes_var.get():
            args.append("--no-paths")

        # The visualizer runs as its own process. Its output goes to a log file,
        # so a startup error can be shown in the status line.
        log_path = os.path.join(HERE, "visualizer.log")
        try:
            with open(log_path, "w") as log:
                proc = subprocess.Popen(args, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        except OSError as err:
            self.set_status(f"Could not start the visualizer: {err}", "error")
            return
        self.after(1500, lambda: self._check_started(proc, log_path))

        self.history.appendleft({
            "map": str(size), "animals": animals, "vehicles": vehicles,
            "assign": assign, "cell": self.cell_var.get().strip(),
            "interval": interval, "routes": self.routes_var.get(),
        })
        self._render_history()
        self.set_status(f"Opened {size} x {size}  \u00B7  {animals} animals  \u00B7  "
                        f"{vehicles} vehicle(s)  \u00B7  {ASSIGN_LABEL[assign].lower()} then routing.",
                        "accent")


if __name__ == "__main__":
    Launcher().mainloop()