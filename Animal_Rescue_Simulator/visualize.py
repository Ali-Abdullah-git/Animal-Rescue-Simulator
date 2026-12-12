"""
Visualizer: a two-phase animation of one run, drawn on a Tk canvas.

Phase 1 (assignment) replays how the shelter assignment was made. For the CSP
solver, each decision is shown: a dashed orange link to the shelter being tried,
a solid link once the placement is kept, and no link once it is undone
(backtrack). Greedy is replayed with its placements only. Links are straight
lines, not road routes.

Phase 2 (routing) drives the vans along their routes on the stored A* paths,
one cell per frame. Picked-up animals ride in the van, and delivered animals
are counted at their shelter. Each van turns to face the way it is moving.

Symbols (animals, houses, the base star) come from icons.py, the same module
the launcher uses, so both windows look the same.

Layout: the map takes the room the window leaves. The side panel scrolls on
its own with a dark scrollbar. The frame-delay control is a dark slider.
Each shelter shows a house and a small count badge. Shelter names are listed
in the Shelters table, so the map stays uncluttered.

Controls (also shown under the map):
  Space          play or pause (after the end, replays)
  Left / Right   step back or forward one frame (this pauses playback)
  R              restart
  F11            toggle fullscreen; Escape leaves fullscreen
After the animation finishes, any other key closes the window.
"""

import argparse
import math
import sys
import time
import tkinter as tk
import tkinter.font as tkfont

from interfaces import (ROAD, WALL, BASE, SHELTER, OVERFLOW, ROUGH_ROAD,
                        ROUGH_COST, PICKUP, DROP, RETURN, Config, Solution)
from distance import build_distance_matrix, build_path_matrix
from csp import TRACE_TRY, TRACE_ASSIGN, TRACE_REJECT, TRACE_UNDO, TRACE_SOLUTION
from icons import (SPECIES_COLORS, ICON_OUTLINE, BASE_FILL, SHELTER_FILL,
                   OVERFLOW_FILL, draw_paw, draw_house, draw_star)


# ---------------------------------------------------------------------------
# Delivery van, facing east (+x). Each part is a polygon in unit coordinates.
# ---------------------------------------------------------------------------

def _ellipse(cx, cy, rx, ry, n=12):
    return [(cx + rx * math.cos(2 * math.pi * i / n),
             cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


VAN_SHADOW = _ellipse(0.0, -0.66, 1.2, 0.16, 14)
VAN_BODY = [(-1.0, -0.5), (0.25, -0.5), (0.25, 0.42), (-1.0, 0.42)]
VAN_CAB = [(0.25, -0.5), (0.9, -0.5), (1.0, -0.12), (1.0, 0.22), (0.25, 0.22)]
VAN_WINDSHIELD = [(0.36, -0.4), (0.84, -0.4), (0.93, -0.14), (0.36, -0.14)]
VAN_CROSS_V = [(-0.48, 0.2), (-0.36, 0.2), (-0.36, -0.16), (-0.48, -0.16)]
VAN_CROSS_H = [(-0.62, -0.04), (-0.22, -0.04), (-0.22, 0.08), (-0.62, 0.08)]
VAN_HEADLIGHT = [(0.9, 0.03), (1.0, 0.03), (1.0, 0.14), (0.9, 0.14)]
VAN_BEACON = _ellipse(-0.2, 0.5, 0.1, 0.1, 8)
VAN_WHEELS = ((-0.6, -0.5), (0.6, -0.5))
VAN_FIT = 0.36                  # the van's half-length, as a fraction of a cell


# ---------------------------------------------------------------------------
# Palette: the launcher's slate with signal orange
# ---------------------------------------------------------------------------

BG = "#0c121a"
PANEL = "#141d29"
PANEL_HI = "#1b2634"
PANEL_TOP = "#233142"
TRACK = "#0a1017"
BORDER = "#24324a"
TEXT = "#eef3f8"
MUTED = "#90a1b5"
FAINT = "#5f7086"
ACCENT = "#ff7a2f"
ACCENT_HOVER = "#ff9559"
ACCENT_INK = "#1a0f06"
GOOD = "#3fd29a"
FULL = "#ffb547"

BOARD_BG = "#0b1119"
MAP_FRAME = "#233142"
CASING = ICON_OUTLINE           # dark outline under routes and vans

# Terrain. Roads are a soft green and walls a calm slate, so the map reads quickly.
ROAD_FACE = "#bfe0b5"
ROAD_EDGE = "#a9cf9b"
ROUGH_FACE = "#e0c596"
ROUGH_EDGE = "#c9a870"
WALL_FACE = "#2a3442"
WALL_EDGE = "#222b38"
BASE_TILE = "#cfe6ff"
BASE_TILE_EDGE = "#8fbde6"
SHELTER_TILE = "#c4e9d0"
SHELTER_TILE_EDGE = "#3fa86c"
OVERFLOW_TILE = "#e5daf7"
OVERFLOW_TILE_EDGE = "#8f6fd0"

LEGEND_TILE_EDGE = "#5b6b7e"
LEGEND_LINK = "#9fb3c8"

CELL_FACES = {ROAD: ROAD_FACE, ROUGH_ROAD: ROUGH_FACE, WALL: WALL_FACE,
              BASE: BASE_TILE, SHELTER: SHELTER_TILE, OVERFLOW: OVERFLOW_TILE}
CELL_EDGES = {ROAD: ROAD_EDGE, ROUGH_ROAD: ROUGH_EDGE, WALL: WALL_EDGE,
              BASE: BASE_TILE_EDGE, SHELTER: SHELTER_TILE_EDGE,
              OVERFLOW: OVERFLOW_TILE_EDGE}

VEHICLE_COLORS = ["#e8473f", "#2f80ed", "#18a57a", "#8e5cf0", "#f2a50c", "#0fb5c4"]
LINK_COLOR = "#1b2735"          # kept assignment link
LINK_HALO = "#f4faf0"           # light outline under links, so they show on roads and walls
TRY_COLOR = ACCENT              # the placement being tried
CHIP_EMPTY = "#2a3442"          # count badge for a shelter with no animals
CHIP_EMPTY_TEXT = "#90a1b5"
CHIP_FULL_TEXT = "#06241a"      # badge text when the shelter holds animals

LEGEND_ITEMS = (
    ("base", "Base"), ("shelter", "Shelter"), ("overflow", "Overflow"),
    ("vehicle", "Van"), ("assigned", "Assigned"), ("trying", "Trying"),
    ("dog", "Dog"), ("cat", "Cat"), ("bird", "Bird"),
    ("road", "Road"), ("rough", "Rough road"), ("wall", "Wall"),
)


# ---------------------------------------------------------------------------
# Layout and timing
# ---------------------------------------------------------------------------

PX_PER_INCH = 96                # converts --cell-size (inches) to pixels
MIN_CELL_PX = 6
BOARD_PAD_X = 26                # room for the map frame beside the map
BOARD_PAD_TOP = 14
BOARD_PAD_BOTTOM = 18
MAP_FRAME_PAD = 10
HOUSE_FIT = 0.36                # house half-height, as a fraction of a cell
PAW_FIT = 0.36                  # paw unit size, as a fraction of a cell
BADGE_FIT = 0.2                 # count badge radius, as a fraction of a cell
BASE_FIT = 0.4                  # base star radius, as a fraction of a cell
SIDE_PX = 400                   # width of the side panel
SCROLL_GAP = 8                  # space between the panel and its scrollbar
BAR_W = 70                      # shelter load bar width
LANE_FRACTION = 0.25            # gap between shared lanes, as a fraction of the cell
LANE_MIN_PX = 4
ROUTE_WIDTH_FRACTION = 0.13
LINK_PAW_TRIM = 0.35            # a link starts this far from the animal's centre (in cells)
LINK_HOUSE_TRIM = 0.40          # and stops this far from the shelter's centre (in cells)
LINK_CURVE = 0.08               # how far a link bows sideways, as a fraction of its length
DELAY_MIN = 20
DELAY_MAX = 3000
DELAY_STEP = 10
TICK_MS = 10                    # how often the clock is checked
RELAYOUT_MS = 30                # debounce for window resizes
ROUTING_SUBTITLE = "Hill climbing with random restarts"

ASSIGN_MAX_FRAMES = 150         # longest phase 1 in frames; longer traces are sampled evenly
ASSIGN_HOLD_FRAMES = 6          # frames that keep the final assignment on screen

PX_PER_INCH = 96                # converts --cell-size (inches) to pixels
MIN_CELL_PX = 6

# ---------------------------------------------------------------------------
# Fonts: Bahnschrift for display text, Segoe UI for body text. Both fall back
# to Helvetica where they are missing. These need a Tk window to exist, so they
# are only called once the window has been created.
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


def display_font(size):
    return (_family("Bahnschrift"), size, "bold")


def body_font(size, weight="normal"):
    return (_family("Segoe UI"), size, weight)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _accept_text(shelter):
    """'dog:2 cat:1' for a real shelter, 'all species' for the overflow site."""
    if shelter.is_overflow:
        return "all species"
    return " ".join(f"{sp}:{cap}" for sp, cap in sorted(shelter.initial.items()))


def _shelter_name(shelter):
    return "Overflow" if shelter.is_overflow else f"Shelter {shelter.id}"


def _describe(problem, animal_id, shelter_id):
    animal = problem.animal_map[animal_id]
    shelter = problem.shelter_map[shelter_id]
    return f"{animal.species} #{animal_id} -> {_shelter_name(shelter)}"


def _fmt_int(value):
    return "-" if value is None else f"{value:,}"


def _fmt_num(value):
    return "-" if value is None else f"{value:.1f}"


def _fmt_time(value):
    return "-" if value is None else f"{value:.4f} s"


# ---------------------------------------------------------------------------
# Replay data: timelines for routes, and frames for the assignment trace
# ---------------------------------------------------------------------------

def _cell_cost(grid, cell):
    """Cost of entering a cell, the same rule Map uses for edges."""
    r, c = cell
    return ROUGH_COST if grid[r][c] == ROUGH_ROAD else 1.0


def _event_node(problem, event, assignment):
    if event.kind == PICKUP:
        return problem.animal_map[event.animal_id].node
    if event.kind == DROP:
        return problem.shelter_map[assignment[event.animal_id]].node
    return problem.map_instance.base_node


def _timeline(problem, route, assignment, paths):
    """One frame per cell a vehicle occupies. Each frame is
    (cell, onboard animal ids, delivered animal ids, distance so far).
    Moves go one cell at a time along the stored path. Each PICKUP and DROP
    adds one frame on its node, for the service time."""
    grid = problem.map_instance.grid
    loc = problem.map_instance.base_node
    onboard = set()
    delivered = set()
    distance = 0.0
    frames = [(loc, frozenset(onboard), frozenset(delivered), distance)]
    for event in route:
        target = _event_node(problem, event, assignment)
        for cell in paths[loc][target][1:]:
            distance += _cell_cost(grid, cell)
            frames.append((cell, frozenset(onboard), frozenset(delivered), distance))
        loc = target
        if event.kind == PICKUP:
            onboard.add(event.animal_id)
        elif event.kind == DROP:
            onboard.discard(event.animal_id)
            delivered.add(event.animal_id)
        if event.kind != RETURN:
            frames.append((loc, frozenset(onboard), frozenset(delivered), distance))
    return frames


def _compress(timeline):
    """The distinct cells a vehicle passes through, in order. Frames that stay on
    one cell (service times) are merged, so each step is a real move."""
    cells = []
    for frame in timeline:
        cell = frame[0]
        if not cells or cells[-1] != cell:
            cells.append(cell)
    return cells


def _assignment_frames(problem, trace, final_assignment, max_frames):
    """Replays an assignment trace (see csp.py) and returns one state per kept step.
    Each state is a dict with:
        committed  {animal_id: shelter_id} placed at that moment
        tentative  (animal_id, shelter_id) being tried, or None
        tries      number of TRACE_TRY records so far
        undone     number of TRACE_UNDO records so far
        best       (overflow, distance) of the best complete assignment so far, or None
        note       text describing the step
    Long traces are sampled evenly. The last state is always the returned
    final assignment, because the search itself ends with every placement undone."""
    n = len(trace)
    max_frames = max(2, max_frames)
    if n <= max_frames:
        keep = set(range(n))
    else:
        keep = {round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)}

    committed = {}
    tentative = None
    tries = 0
    undone = 0
    best = None
    states = []

    for index, (kind, aid, sid, cost) in enumerate(trace):
        if kind == TRACE_TRY:
            tentative = (aid, sid)
            tries += 1
            note = f"Trying {_describe(problem, aid, sid)}"
        elif kind == TRACE_ASSIGN:
            committed[aid] = sid
            tentative = None
            note = f"Placed {_describe(problem, aid, sid)}"
        elif kind == TRACE_REJECT:
            tentative = None
            note = f"Refused {_describe(problem, aid, sid)}"
        elif kind == TRACE_UNDO:
            committed.pop(aid, None)
            tentative = None
            undone += 1
            note = f"Backtrack: removed {_describe(problem, aid, sid)}"
        elif kind == TRACE_SOLUTION:
            best = cost
            note = f"Complete assignment: overflow {cost[0]}, distance {cost[1]:.1f}"
        else:
            note = ""

        if index in keep:
            states.append({"committed": dict(committed), "tentative": tentative,
                           "tries": tries, "undone": undone, "best": best,
                           "note": note})

    states.append({"committed": dict(final_assignment), "tentative": None,
                   "tries": tries, "undone": undone, "best": best,
                   "note": "Final assignment"})
    return states


# ---------------------------------------------------------------------------
# Canvas drawing helpers
# ---------------------------------------------------------------------------

def round_rect(canvas, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


def _flat(points, cx, cy, s):
    """Scales unit points to canvas coordinates around (cx, cy). The canvas y axis
    points down, so the unit y axis is flipped to keep vans upright."""
    out = []
    for x, y in points:
        out.append(cx + x * s)
        out.append(cy - y * s)
    return out


class _Van:
    """A delivery van drawn from several canvas parts. It turns to face the way it
    moves. Every part shares one tag, so the whole van can be shown or hidden."""

    def __init__(self, canvas, tag, color, cx, cy, s):
        self.canvas = canvas
        self.tag = tag
        self.s = s
        self.x = cx
        self.y = cy
        self.facing = "E"

        parts = [
            (VAN_SHADOW, "#557a4f", ""),
            (VAN_BODY, color, CASING),
            (VAN_CAB, color, CASING),
            (VAN_WINDSHIELD, "#cfeeff", ""),
            (VAN_CROSS_V, "#ffffff", ""),
            (VAN_CROSS_H, "#ffffff", ""),
            (VAN_HEADLIGHT, "#fff1a8", ""),
            (VAN_BEACON, "#ffb020", CASING),
        ]
        for wx, wy in VAN_WHEELS:
            parts.append((_ellipse(wx, wy, 0.22, 0.22, 10), "#1b2530", ""))
            parts.append((_ellipse(wx, wy, 0.09, 0.09, 8), "#c9d3dd", ""))

        self._items = []
        for pts, fill, outline in parts:
            item = canvas.create_polygon(0, 0, 0, 0, 0, 0, fill=fill, outline=outline,
                                         width=1, tags=(tag,))
            self._items.append((item, pts))
        self._draw()

    def _turn(self, pts):
        """Rotates unit points so the van's front points in its facing direction."""
        f = self.facing
        if f == "E":
            return pts
        if f == "W":
            return [(-x, y) for x, y in pts]
        if f == "N":
            return [(-y, x) for x, y in pts]
        return [(y, -x) for x, y in pts]        # S

    def _draw(self):
        for item, pts in self._items:
            self.canvas.coords(item, *_flat(self._turn(pts), self.x, self.y, self.s))

    def place(self, x, y):
        dx, dy = x - self.x, y - self.y
        if dx > 0:
            self.facing = "E"
        elif dx < 0:
            self.facing = "W"
        elif dy < 0:
            self.facing = "N"
        elif dy > 0:
            self.facing = "S"
        self.x, self.y = x, y
        self._draw()


def _legend_icon(canvas, kind, x, y):
    if kind == "base":
        draw_star(canvas, x, y, 9, BASE_FILL)
    elif kind == "shelter":
        draw_house(canvas, x, y, 8, SHELTER_FILL)
    elif kind == "overflow":
        draw_house(canvas, x, y, 8, OVERFLOW_FILL)
    elif kind == "vehicle":
        _Van(canvas, "legend_van", VEHICLE_COLORS[0], x, y, 5.5)
    elif kind in SPECIES_COLORS:
        draw_paw(canvas, x, y, 6, SPECIES_COLORS[kind])
    elif kind == "assigned":
        canvas.create_line(x - 11, y, x + 11, y, fill=LEGEND_LINK, width=2)
    elif kind == "trying":
        canvas.create_line(x - 11, y, x + 11, y, fill=TRY_COLOR, width=3, dash=(6, 4))
    else:
        face = {"road": ROAD_FACE, "rough": ROUGH_FACE, "wall": WALL_FACE}[kind]
        canvas.create_rectangle(x - 11, y - 6, x + 11, y + 6, fill=face,
                                outline=LEGEND_TILE_EDGE)


# ---------------------------------------------------------------------------
# Widgets: a dark scrollbar, a scrollable panel and a dark slider
# ---------------------------------------------------------------------------

class _SlimBar(tk.Canvas):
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


class _ScrollPanel(tk.Frame):
    """A vertical scroll area whose `inner` frame holds the content.

    The dark scrollbar appears only while the content is taller than the area.
    The mouse wheel scrolls the panel only while the pointer is over it."""

    def __init__(self, parent, bg):
        super().__init__(parent, bg=bg)
        self._sp_on = False
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.bar = _SlimBar(self, self.canvas.yview_moveto)
        self.canvas.configure(yscrollcommand=self.bar._sb_set)
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._sp_win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")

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
        if scrollable and not self._sp_on:
            self.bar.pack(side="right", fill="y", padx=(SCROLL_GAP, 0), before=self.canvas)
            self._sp_on = True
        elif not scrollable and self._sp_on:
            self.bar.pack_forget()
            self._sp_on = False
        total = max(ch, need)
        self.canvas.itemconfigure(self._sp_win, width=cw, height=total)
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
        if not self._sp_on:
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


class _DarkSlider(tk.Canvas):
    """A dark slider with an orange fill and a round knob, bound to an IntVar.
    It replaces tk.Scale, whose trough and knob take the operating system's
    colours on Windows."""

    def __init__(self, parent, variable, low, high, step, width=200):
        super().__init__(parent, width=width, height=22, bg=BG,
                         highlightthickness=0, cursor="hand2")
        self._sl_var = variable
        self._sl_lo = low
        self._sl_hi = high
        self._sl_step = step
        self._sl_pad = 9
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
        self.create_oval(x - 7, cy - 7, x + 7, cy + 7, fill=TEXT, outline=ACCENT, width=2)


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------

class _Window:
    """The Tk window for one run.

    The board is redrawn whenever its size changes, at the cell size that fits.
    Each frame moves the items that changed and updates the side panel. The
    current frame is kept in self.index, so a resize redraws the same frame."""

    def __init__(self, viz, problem, solution, dist, trace, label,
                 assign_stats, routing_stats):
        self.viz = viz
        self.problem = problem
        self.solution = solution
        self.label = label
        self.assign_stats = assign_stats or {}
        self.routing_stats = routing_stats or {}
        grid = problem.map_instance.grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        self.needing = [a for a in problem.animals if a.needs_shelter]

        paths = viz._path_matrix(problem)
        self.states = []
        if trace:
            self.states = _assignment_frames(problem, trace, solution.assignment,
                                             viz.assign_max_frames)
        self.n_assign = len(self.states) + ASSIGN_HOLD_FRAMES if self.states else 0
        self.timelines = [_timeline(problem, r, solution.assignment, paths)
                          for r in solution.routes]
        self.n_route = max((len(t) for t in self.timelines), default=0)
        self.n_frames = self.n_assign + self.n_route
        viz.frame_count = self.n_frames

        # Route cells per vehicle, and which vehicles use each road segment
        self._cells = [_compress(t) for t in self.timelines]
        self._edge_users = {}
        for k, cells in enumerate(self._cells):
            for a, b in zip(cells, cells[1:]):
                self._edge_users.setdefault(frozenset((a, b)), set()).add(k)

        self.final = problem.evaluate(solution, dist)
        self.shelter_by_id = {s.id: s for s in problem.shelters}
        self.shelter_order = [s.id for s in sorted(problem.shelters,
                                                   key=lambda s: (s.is_overflow, s.id))]
        # Real shelters have a capacity, which can be zero; the overflow site has none
        self.capacity = {s.id: sum(s.initial.values())
                         for s in problem.shelters if not s.is_overflow}

        self.index = None
        self.finished = self.n_frames == 0
        self.paused = False
        self.closing = False
        self.fullscreen = False
        self.delay_ms = max(DELAY_MIN, min(DELAY_MAX, int(viz.interval)))
        self.last_step = None

        self.cell = MIN_CELL_PX
        self.ox = 0
        self.oy = 0
        self._lane_gap = LANE_MIN_PX
        self._badges = {}
        self._shelter_rows = {}
        self._progress_frac = 0.0
        self._tick_id = None
        self._relayout_id = None
        self._phase_shown = None
        self.route_items = []
        self.link_items = {}
        self.try_item = None
        self.animal_tags = {}
        self.vans = []
        self._a = {}
        self._van_rows = []
        self._r_delivered = None
        self.delay_var = None
        self.delay_label = None
        self._build()

    # ----- window structure -----

    def _build(self):
        root = tk.Tk()
        self.root = root
        root.title(f"Animal Rescue Planner - {self.rows} x {self.cols} map")
        root.configure(bg=BG)
        root.minsize(980, 640)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.bind("<Key>", self._on_key)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.delay_var = tk.IntVar(value=self.delay_ms)
        self.delay_var.trace_add("write", self._on_delay_var)

        self._build_header(root)
        main = tk.Frame(root, bg=BG)
        main.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 20))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        self._build_board(main)
        self._build_side(main)

        self._apply_start_mode()
        self._render_state_labels()
        self._tick_id = root.after(50, self._tick)

    def _build_header(self, parent):
        head = tk.Frame(parent, bg=BG)
        head.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 16))
        head.columnconfigure(0, weight=1)

        titles = tk.Frame(head, bg=BG)
        titles.grid(row=0, column=0, sticky="w")
        tk.Label(titles, text="Animal Rescue Planner", font=display_font(20),
                 fg=TEXT, bg=BG).pack(anchor="w")
        subtitle = (f"{self.label}, {self.rows} x {self.cols} map, "
                    f"{len(self.needing)} animals, {len(self.problem.vehicles)} vehicle(s)")
        tk.Label(titles, text=subtitle, font=body_font(10), fg=MUTED,
                 bg=BG).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(head, bg=BG)
        right.grid(row=0, column=1, sticky="e")
        self.state_label = tk.Label(right, text="", font=body_font(10, "bold"),
                                    fg=MUTED, bg=BG)
        self.state_label.pack(side="left", padx=(0, 18))
        self.pill_assign = tk.Label(right, text="1   Assignment",
                                    font=body_font(10, "bold"), padx=14, pady=6)
        self.pill_assign.pack(side="left")
        self.pill_route = tk.Label(right, text="2   Routing",
                                   font=body_font(10, "bold"), padx=14, pady=6)
        self.pill_route.pack(side="left", padx=(6, 0))

    def _build_board(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.grid(row=0, column=0, sticky="nsew", padx=(0, 24))
        col.columnconfigure(0, weight=1)
        col.rowconfigure(0, weight=1)

        self.board = tk.Canvas(col, bg=BOARD_BG, highlightthickness=0)
        self.board.grid(row=0, column=0, sticky="nsew")
        self.board.bind("<Configure>", self._on_board_configure)

        legend = tk.Frame(col, bg=BG)
        legend.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        for i, (kind, text) in enumerate(LEGEND_ITEMS):
            item = tk.Frame(legend, bg=BG)
            item.grid(row=i // 6, column=i % 6, sticky="w", padx=(0, 18), pady=2)
            icon = tk.Canvas(item, width=28, height=18, bg=BG, highlightthickness=0)
            icon.pack(side="left")
            _legend_icon(icon, kind, 14, 9)
            tk.Label(item, text=text, font=body_font(9), fg=MUTED,
                     bg=BG).pack(side="left", padx=(6, 0))

        bar = tk.Frame(col, bg=BG)
        bar.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        bar.columnconfigure(0, weight=1)

        self.progress = tk.Canvas(bar, height=4, bg=BG, highlightthickness=0)
        self.progress.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.progress.bind("<Configure>", lambda e: self._draw_progress())

        ctrl = tk.Frame(bar, bg=BG)
        ctrl.grid(row=1, column=0, sticky="ew")
        self.play_btn = self._button(ctrl, "Pause", self.toggle_pause, primary=True)
        self.play_btn.pack(side="left")
        self._button(ctrl, "Back", self.step_back).pack(side="left", padx=(8, 0))
        self._button(ctrl, "Next", self.step_forward).pack(side="left", padx=(8, 0))
        self._button(ctrl, "Restart", self.restart).pack(side="left", padx=(8, 0))

        speed = tk.Frame(ctrl, bg=BG)
        speed.pack(side="right")
        tk.Label(speed, text="Frame delay", font=body_font(10), fg=MUTED,
                 bg=BG).pack(side="left", padx=(0, 12))
        _DarkSlider(speed, self.delay_var, DELAY_MIN, DELAY_MAX, DELAY_STEP,
                    width=200).pack(side="left")
        self.delay_label = tk.Label(speed, text="", font=display_font(11), fg=TEXT,
                                    bg=BG, width=7, anchor="e")
        self.delay_label.pack(side="left", padx=(12, 0))
        self._on_delay_var()

    def _button(self, parent, text, command, primary=False):
        base = ACCENT if primary else PANEL_HI
        hover = ACCENT_HOVER if primary else BORDER
        fg = ACCENT_INK if primary else TEXT
        b = tk.Label(parent, text=text, font=body_font(10, "bold"), bg=base, fg=fg,
                     padx=16, pady=7, cursor="hand2")
        b.bind("<Button-1>", lambda e: command())
        b.bind("<Enter>", lambda e: b.configure(bg=hover))
        b.bind("<Leave>", lambda e: b.configure(bg=base))
        return b

    @staticmethod
    def _card(parent, title):
        outer = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        outer.pack(fill="x", pady=(0, 12))
        tk.Label(outer, text=title, font=display_font(12), fg=TEXT, bg=PANEL,
                 anchor="w").pack(fill="x", padx=18, pady=(14, 10))
        body = tk.Frame(outer, bg=PANEL)
        body.pack(fill="x", padx=18, pady=(0, 16))
        return body

    @staticmethod
    def _kv_rows(parent, keys):
        """A label on the left and a value on the right for each key.
        Returns {key: value label}."""
        labels = {}
        for key in keys:
            row = tk.Frame(parent, bg=PANEL)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=key, font=body_font(10), fg=MUTED, bg=PANEL).pack(side="left")
            value = tk.Label(row, text="-", font=body_font(10, "bold"), fg=TEXT, bg=PANEL)
            value.pack(side="right")
            labels[key] = value
        return labels

    @staticmethod
    def _stat_block(parent, title, subtitle, rows):
        tk.Label(parent, text=title, font=display_font(11), fg=TEXT, bg=PANEL,
                 anchor="w").pack(fill="x")
        tk.Label(parent, text=subtitle, font=body_font(9), fg=MUTED, bg=PANEL,
                 anchor="w", justify="left", wraplength=160).pack(fill="x", pady=(0, 8))
        for key, value in rows:
            row = tk.Frame(parent, bg=PANEL)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=key, font=body_font(9), fg=MUTED, bg=PANEL).pack(side="left")
            tk.Label(row, text=value, font=body_font(10, "bold"), fg=TEXT,
                     bg=PANEL).pack(side="right")

    def _build_side(self, parent):
        host = tk.Frame(parent, bg=BG, width=SIDE_PX)
        host.grid(row=0, column=1, sticky="ns")
        host.grid_propagate(False)
        self.side = _ScrollPanel(host, bg=BG)
        self.side.pack(fill="both", expand=True)
        inner = self.side.inner

        self._build_totals(inner)
        self._build_now(inner)
        self._build_solver(inner)
        self._build_shelters(inner)

    def _build_totals(self, inner):
        totals = self._card(inner, f"Totals, {len(self.problem.vehicles)} vehicle(s)")
        grid = tk.Frame(totals, bg=PANEL)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        f = self.final
        items = (("Distance", f"{f.distance:.1f}"),
                 ("Severity delay", f"{f.severity_delay:.1f}"),
                 ("Overflow", f"{f.overflow_count}"),
                 ("Total cost", f"{f.total:.1f}"))
        for i, (caption, value) in enumerate(items):
            chip = tk.Frame(grid, bg=PANEL_HI)
            chip.grid(row=i // 2, column=i % 2, sticky="nsew",
                      padx=(0 if i % 2 == 0 else 6, 0),
                      pady=(0 if i < 2 else 6, 0))
            tk.Label(chip, text=value, font=display_font(16),
                     fg=ACCENT if caption == "Total cost" else TEXT,
                     bg=PANEL_HI).pack(anchor="w", padx=12, pady=(10, 0))
            tk.Label(chip, text=caption, font=body_font(9), fg=MUTED,
                     bg=PANEL_HI).pack(anchor="w", padx=12, pady=(0, 10))

    def _build_now(self, inner):
        now = self._card(inner, "Now")
        self.now_step = tk.Label(now, text="", font=body_font(11, "bold"), fg=TEXT,
                                 bg=PANEL, anchor="w")
        self.now_step.pack(fill="x")

        # Two blocks share one slot: the assignment numbers in phase 1, the
        # delivery numbers in phase 2. Only one is shown at a time.
        self.now_assign = tk.Frame(now, bg=PANEL)
        self._a = self._kv_rows(self.now_assign, ["Placed", "Tries", "Undone",
                                                  "Best overflow", "Best distance"])
        self.now_route = tk.Frame(now, bg=PANEL)
        self._build_now_route(self.now_route)

        self.now_note = tk.Label(now, text="", font=body_font(10), fg=MUTED, bg=PANEL,
                                 anchor="w", justify="left", wraplength=SIDE_PX - 100)
        self.now_note.pack(fill="x", pady=(10, 0))

    def _build_now_route(self, parent):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=1)
        tk.Label(row, text="Delivered", font=body_font(10), fg=MUTED, bg=PANEL).pack(side="left")
        self._r_delivered = tk.Label(row, text="-", font=body_font(10, "bold"),
                                     fg=TEXT, bg=PANEL)
        self._r_delivered.pack(side="right")

        self._van_rows = []
        for k in range(len(self.timelines)):
            color = VEHICLE_COLORS[k % len(VEHICLE_COLORS)]
            vrow = tk.Frame(parent, bg=PANEL)
            vrow.pack(fill="x", pady=3)
            dot = tk.Canvas(vrow, width=12, height=12, bg=PANEL, highlightthickness=0)
            dot.pack(side="left")
            dot.create_oval(1, 1, 11, 11, fill=color, outline="")
            tk.Label(vrow, text=f"Van {k + 1}", font=body_font(10, "bold"), fg=TEXT,
                     bg=PANEL).pack(side="left", padx=(6, 0))
            dist = tk.Label(vrow, text="0.0", font=body_font(10, "bold"), fg=TEXT, bg=PANEL)
            dist.pack(side="right")
            tk.Label(vrow, text="distance", font=body_font(9), fg=MUTED,
                     bg=PANEL).pack(side="right", padx=(0, 8))
            aboard = tk.Label(vrow, text="0", font=body_font(10, "bold"), fg=TEXT, bg=PANEL)
            aboard.pack(side="right", padx=(0, 18))
            tk.Label(vrow, text="aboard", font=body_font(9), fg=MUTED,
                     bg=PANEL).pack(side="right", padx=(0, 8))
            self._van_rows.append((aboard, dist))

    def _build_solver(self, inner):
        solver = self._card(inner, "Solver statistics")
        cols = tk.Frame(solver, bg=PANEL)
        cols.pack(fill="x")
        cols.columnconfigure(0, weight=1)
        cols.columnconfigure(1, weight=1)

        a = self.assign_stats
        assign_rows = [
            ("Nodes explored", _fmt_int(a.get("nodes"))),
            ("Backtracks", _fmt_int(a.get("backtracks"))),
            ("Runtime", _fmt_time(a.get("runtime"))),
        ]
        left = tk.Frame(cols, bg=PANEL)
        left.grid(row=0, column=0, sticky="nw", padx=(0, 12))
        self._stat_block(left, "Assignment", self.label, assign_rows)

        r = self.routing_stats
        start = r.get("start_cost")
        final = r.get("final_cost")
        if start and final is not None:
            improve = f"{(start - final) / start * 100:.1f} %"
        else:
            improve = "-"
        route_rows = [
            ("Evaluations", _fmt_int(r.get("evaluations"))),
            ("Runtime", _fmt_time(r.get("runtime"))),
            ("Start cost", _fmt_num(start)),
            ("Final cost", _fmt_num(final)),
            ("Improvement", improve),
        ]
        right = tk.Frame(cols, bg=PANEL)
        right.grid(row=0, column=1, sticky="nw")
        self._stat_block(right, "Routing", ROUTING_SUBTITLE, route_rows)

    def _build_shelters(self, inner):
        shelters = self._card(inner, "Shelters")
        table = tk.Frame(shelters, bg=PANEL)
        table.pack(fill="x")
        table.columnconfigure(1, weight=1)
        for col, text in ((0, "Site"), (1, "Accepts"), (2, "Load")):
            tk.Label(table, text=text, font=body_font(9), fg=MUTED, bg=PANEL,
                     anchor="w").grid(row=0, column=col, sticky="w",
                                      padx=(0, 10) if col < 2 else (8, 0), pady=(0, 4))
        for row_index, sid in enumerate(self.shelter_order, start=1):
            s = self.shelter_by_id[sid]

            name = tk.Frame(table, bg=PANEL)
            name.grid(row=row_index, column=0, sticky="w", pady=3, padx=(0, 10))
            icon = tk.Canvas(name, width=18, height=18, bg=PANEL, highlightthickness=0)
            icon.pack(side="left")
            draw_house(icon, 9, 10, 7.5, OVERFLOW_FILL if s.is_overflow else SHELTER_FILL)
            tk.Label(name, text=_shelter_name(s), font=body_font(10, "bold"), fg=TEXT,
                     bg=PANEL, anchor="w").pack(side="left", padx=(6, 0))

            tk.Label(table, text=_accept_text(s), font=body_font(9), fg=MUTED, bg=PANEL,
                     anchor="w", justify="left", wraplength=120).grid(
                row=row_index, column=1, sticky="w", padx=(0, 10), pady=3)
            bar = tk.Canvas(table, width=BAR_W, height=8, bg=PANEL, highlightthickness=0)
            bar.grid(row=row_index, column=2, padx=(0, 8), pady=3)
            count = tk.Label(table, text="0", font=body_font(10, "bold"), fg=TEXT,
                             bg=PANEL, width=7, anchor="e")
            count.grid(row=row_index, column=3, sticky="e", pady=3)
            self._shelter_rows[sid] = (bar, count)

    def _apply_start_mode(self):
        root = self.root
        start = self.viz.start
        if start == "window":
            w, h = 1400, 880
            x = max(0, (root.winfo_screenwidth() - w) // 2)
            y = max(0, (root.winfo_screenheight() - h) // 3)
            root.geometry(f"{w}x{h}+{x}+{y}")
        elif start == "fullscreen":
            self.set_fullscreen(True)
        else:
            try:
                root.state("zoomed")
            except tk.TclError:
                root.geometry(f"{root.winfo_screenwidth()}x"
                              f"{root.winfo_screenheight() - 60}+0+0")

    def set_fullscreen(self, on):
        self.fullscreen = on
        self.root.attributes("-fullscreen", on)

    # ----- geometry -----

    def _origin(self, node):
        r, c = node
        return self.ox + c * self.cell, self.oy + r * self.cell

    def _center(self, node):
        x0, y0 = self._origin(node)
        return x0 + self.cell / 2, y0 + self.cell / 2

    def _on_board_configure(self, event):
        """Debounced: the board is redrawn once the window stops changing size."""
        if self._relayout_id is not None:
            try:
                self.root.after_cancel(self._relayout_id)
            except tk.TclError:
                pass
        self._relayout_id = self.root.after(RELAYOUT_MS, self._relayout)

    def _relayout(self):
        self._relayout_id = None
        if not self.closing:
            self._layout_board()

    def _layout_board(self):
        """Works out the cell size that fills the board area, then draws the board."""
        cv = self.board
        width, height = cv.winfo_width(), cv.winfo_height()
        if width < 80 or height < 80:
            return
        avail_w = width - 2 * BOARD_PAD_X
        avail_h = height - BOARD_PAD_TOP - BOARD_PAD_BOTTOM
        cell = max(MIN_CELL_PX, int(min(avail_w // self.cols, avail_h // self.rows)))
        if self.viz.cell_limit is not None:
            cell = min(cell, self.viz.cell_limit)
        self.cell = cell
        self.ox = (width - self.cols * cell) // 2
        self.oy = BOARD_PAD_TOP + (avail_h - self.rows * cell) // 2
        self._lane_gap = max(LANE_MIN_PX, round(cell * LANE_FRACTION))
        self._draw_board_items()
        if self.index is not None:
            self._render(self.index)

    # ----- drawing the board -----

    def _draw_board_items(self):
        cv = self.board
        cv.delete("all")
        cell = self.cell
        grid = self.problem.map_instance.grid
        map_w, map_h = self.cols * cell, self.rows * cell

        round_rect(cv, self.ox - MAP_FRAME_PAD, self.oy - MAP_FRAME_PAD,
                   self.ox + map_w + MAP_FRAME_PAD, self.oy + map_h + MAP_FRAME_PAD,
                   12, fill=MAP_FRAME, outline="")

        # Terrain, one rectangle per cell
        for r in range(self.rows):
            for c in range(self.cols):
                x0, y0 = self._origin((r, c))
                code = grid[r][c]
                edge = CELL_EDGES[code] if cell >= 10 else CELL_FACES[code]
                cv.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                    fill=CELL_FACES[code], outline=edge)

        # Full vehicle routes: a dark casing under a coloured line, so each route
        # stands out where it crosses others. Shown only in phase 2.
        self.route_items = []
        if self.viz.show_paths:
            rw = max(2, round(cell * ROUTE_WIDTH_FRACTION))
            paths = []
            for k, cells in enumerate(self._cells):
                if len(cells) >= 2:
                    paths.append((k, self._route_polyline(k, cells)))
            for k, pts in paths:
                self.route_items.append(cv.create_line(
                    *pts, fill=CASING, width=rw + 3, joinstyle="round",
                    capstyle="round", state="hidden"))
            for k, pts in paths:
                self.route_items.append(cv.create_line(
                    *pts, fill=VEHICLE_COLORS[k % len(VEHICLE_COLORS)], width=rw,
                    joinstyle="round", capstyle="round", state="hidden"))

        # Assignment links: one per animal, plus the placement being tried.
        # Each link is a light outline with a dark line on top. The halos are drawn
        # first, so no link is covered by another link's outline.
        link_w = max(2, round(cell * 0.08))
        self.link_items = {}
        self._link_halos = {}
        for a in self.needing:
            self._link_halos[a.id] = cv.create_line(
                0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=LINK_HALO,
                width=link_w + 3, capstyle="round", state="hidden", tags=(f"link{a.id}",))
        self._try_halo = cv.create_line(
            0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=LINK_HALO,
            width=link_w + 4, capstyle="round", state="hidden", tags=("trying",))
        for a in self.needing:
            self.link_items[a.id] = cv.create_line(
                0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=LINK_COLOR,
                width=link_w, capstyle="round", state="hidden", tags=(f"link{a.id}",))
        self.try_item = cv.create_line(
            0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=TRY_COLOR,
            width=link_w + 1, dash=(6, 4), capstyle="round", state="hidden", tags=("trying",))

        # Shelters: a house icon, with a count badge on its top-right corner.
        # No names are drawn on the map; the Shelters table lists them.
        house_s = HOUSE_FIT * cell
        badge_r = max(6.0, BADGE_FIT * cell)
        show_badges = cell >= 14
        self._badges = {}
        for s in self.problem.shelters:
            cx, cy = self._center(s.node)
            fill = OVERFLOW_FILL if s.is_overflow else SHELTER_FILL
            draw_house(cv, cx, cy, house_s, fill)
            if not show_badges:
                self._badges[s.id] = (None, None)
                continue
            bx, by = cx + house_s, cy - house_s
            oval = cv.create_oval(bx - badge_r, by - badge_r, bx + badge_r, by + badge_r,
                                  fill=CHIP_EMPTY, outline=ICON_OUTLINE, width=1)
            text = cv.create_text(bx, by, text="0", fill=CHIP_EMPTY_TEXT,
                                  font=body_font(max(7, min(11, int(cell * 0.22))), "bold"))
            self._badges[s.id] = (oval, text)

        # Base star
        bcx, bcy = self._center(self.problem.map_instance.base_node)
        draw_star(cv, bcx, bcy, BASE_FIT * cell, BASE_FILL)

        # Animals (hidden once picked up in phase 2). Same paw as the launcher.
        paw_s = PAW_FIT * cell
        self.animal_tags = {}
        for a in self.needing:
            cx, cy = self._center(a.node)
            tag = f"animal{a.id}"
            draw_paw(cv, cx, cy, paw_s, SPECIES_COLORS.get(a.species, MUTED), tag)
            self.animal_tags[a.id] = tag

        # Vans, created at the base and hidden until phase 2
        van_s = VAN_FIT * cell
        self.vans = [
            _Van(cv, f"van{k}", VEHICLE_COLORS[k % len(VEHICLE_COLORS)], bcx, bcy, van_s)
            for k in range(len(self.timelines))
        ]
        self._show_routing_items(False)

    def _route_polyline(self, k, cells):
        """Canvas coordinates of vehicle k's route. Each cell contributes one or
        two points: a corner joins the offset lines of its two roads, a straight
        pass follows one offset line, and a lane change at a straight cell adds a
        short step so the two lanes stay separate."""
        pts = []
        n = len(cells)
        for i, cell in enumerate(cells):
            cx, cy = self._center(cell)
            seg_in = self._segment(k, cells[i - 1], cell) if i > 0 else None
            seg_out = self._segment(k, cell, cells[i + 1]) if i < n - 1 else None

            if seg_in is None and seg_out is None:
                pts += [cx, cy]
            elif seg_in is None or seg_out is None:
                horizontal, d = seg_in or seg_out
                pts += [cx, cy + d] if horizontal else [cx + d, cy]
            else:
                h_in, d_in = seg_in
                h_out, d_out = seg_out
                if h_in and h_out:
                    if d_in == d_out:
                        pts += [cx, cy + d_in]
                    else:
                        pts += [cx, cy + d_in, cx, cy + d_out]
                elif not h_in and not h_out:
                    if d_in == d_out:
                        pts += [cx + d_in, cy]
                    else:
                        pts += [cx + d_in, cy, cx + d_out, cy]
                else:
                    # Corner: the horizontal road sets y, the vertical road sets x
                    d_h = d_in if h_in else d_out
                    d_v = d_out if h_in else d_in
                    pts += [cx + d_v, cy + d_h]
        return pts

    def _segment(self, k, a, b):
        """(horizontal, offset) for vehicle k on the road between cells a and b.
        The offset is 0 when the vehicle is alone on that road. When several
        vehicles share it, they are spread evenly either side of the centre line."""
        horizontal = a[0] == b[0]
        users = sorted(self._edge_users[frozenset((a, b))])
        m = len(users)
        offset = 0.0 if m < 2 else (users.index(k) - (m - 1) / 2) * self._lane_gap
        return horizontal, offset

    def _set_link(self, halo, item, node_a, node_b):
        """Draws an animal-to-shelter link as a gentle curve, on its light outline
        and its line. It starts at the animal's paw and stops at the edge of the
        shelter's house, so no line runs under a shelter."""
        ax, ay = self._center(node_a)
        bx, by = self._center(node_b)
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        trim_a = self.cell * LINK_PAW_TRIM
        trim_b = self.cell * LINK_HOUSE_TRIM
        if length <= trim_a + trim_b:
            # Too short to show: collapse the link onto the animal
            for line in (halo, item):
                self.board.coords(line, ax, ay, ax, ay, ax, ay)
            return
        ux, uy = dx / length, dy / length
        sx, sy = ax + ux * trim_a, ay + uy * trim_a
        ex, ey = bx - ux * trim_b, by - uy * trim_b
        chord = length - trim_a - trim_b
        mx = (sx + ex) / 2 - uy * chord * LINK_CURVE
        my = (sy + ey) / 2 + ux * chord * LINK_CURVE
        for line in (halo, item):
            self.board.coords(line, sx, sy, mx, my, ex, ey)

    def _show_routing_items(self, visible):
        state = "normal" if visible else "hidden"
        for item in self.route_items:
            self.board.itemconfigure(item, state=state)
        for van in self.vans:
            self.board.itemconfigure(van.tag, state=state)

    # ----- per-frame updates -----

    def _set_counts(self, counts):
        """Updates the count badges on the map and the load bars in the panel."""
        cv = self.board
        for sid, (oval, text) in self._badges.items():
            if text is None:
                continue
            n = counts.get(sid, 0)
            cap = self.capacity.get(sid)
            if n and cap is not None and n >= cap:
                fill, ink = FULL, CHIP_FULL_TEXT
            elif n:
                fill, ink = GOOD, CHIP_FULL_TEXT
            else:
                fill, ink = CHIP_EMPTY, CHIP_EMPTY_TEXT
            cv.itemconfigure(oval, fill=fill)
            cv.itemconfigure(text, text=str(n), fill=ink)

        for sid, (bar, count) in self._shelter_rows.items():
            n = counts.get(sid, 0)
            cap = self.capacity.get(sid)
            count.config(text=f"{n}/{cap}" if cap is not None else str(n))
            bar.delete("all")
            bar.create_rectangle(0, 0, BAR_W, 8, fill=TRACK, outline="")
            if cap is not None:
                if cap > 0 and n:
                    color = FULL if n >= cap else GOOD
                    bar.create_rectangle(0, 0, BAR_W * min(1.0, n / cap), 8,
                                         fill=color, outline="")
            elif n:
                bar.create_rectangle(0, 0, BAR_W, 8, fill=OVERFLOW_FILL, outline="")

    def _draw_progress(self):
        bar = self.progress
        width = bar.winfo_width()
        bar.delete("all")
        bar.create_rectangle(0, 0, width, 4, fill=TRACK, outline="")
        if self._progress_frac > 0 and width > 1:
            bar.create_rectangle(0, 0, width * self._progress_frac, 4,
                                 fill=ACCENT, outline="")

    def _set_phase(self, phase):
        if phase == self._phase_shown:
            return
        self._phase_shown = phase
        for pill, active in ((self.pill_assign, phase == 0), (self.pill_route, phase == 1)):
            pill.config(bg=ACCENT if active else PANEL_HI,
                        fg=ACCENT_INK if active else MUTED)
        if phase == 0:
            self.now_route.pack_forget()
            self.now_assign.pack(fill="x", pady=(8, 0), before=self.now_note)
        else:
            self.now_assign.pack_forget()
            self.now_route.pack(fill="x", pady=(8, 0), before=self.now_note)

    def _render_state_labels(self):
        if self.finished:
            text, color = "Finished", GOOD
            button = "Replay"
        elif self.paused:
            text, color = "Paused", MUTED
            button = "Play"
        else:
            text, color = "Playing", TEXT
            button = "Pause"
        self.state_label.config(text=text, fg=color)
        self.play_btn.config(text=button)

    def _render(self, index):
        self.index = index
        self.finished = index >= self.n_frames - 1
        if index < self.n_assign:
            self._render_assignment(min(index, len(self.states) - 1))
            self._set_phase(0)
        else:
            self._render_routing(index - self.n_assign)
            self._set_phase(1)
        self._progress_frac = (index + 1) / self.n_frames
        self._draw_progress()
        self._render_state_labels()

    def _render_assignment(self, index):
        st = self.states[index]
        problem = self.problem
        cv = self.board
        self._show_routing_items(False)
        for tag in self.animal_tags.values():
            cv.itemconfigure(tag, state="normal")

        counts = {}
        for aid in self.link_items:
            sid = st["committed"].get(aid)
            tag = f"link{aid}"
            if sid is None:
                cv.itemconfigure(tag, state="hidden")
                continue
            self._set_link(self._link_halos[aid], self.link_items[aid],
                           problem.animal_map[aid].node, problem.shelter_map[sid].node)
            cv.itemconfigure(tag, state="normal")
            counts[sid] = counts.get(sid, 0) + 1

        if st["tentative"] is None:
            cv.itemconfigure("trying", state="hidden")
        else:
            aid, sid = st["tentative"]
            self._set_link(self._try_halo, self.try_item,
                           problem.animal_map[aid].node, problem.shelter_map[sid].node)
            cv.itemconfigure("trying", state="normal")

        self._set_counts(counts)

        self.now_step.config(text=f"Assignment step {index + 1} of {len(self.states)}")
        self._a["Placed"].config(text=f"{len(st['committed'])} of {len(self.needing)}")
        self._a["Tries"].config(text=str(st["tries"]))
        self._a["Undone"].config(text=str(st["undone"]))
        if st["best"] is not None:
            self._a["Best overflow"].config(text=str(st["best"][0]))
            self._a["Best distance"].config(text=f"{st['best'][1]:.1f}")

        note = st["note"]
        if index == len(self.states) - 1:
            note = (note + "\n" if note else "") + "Assignment complete. Routing starts next."
        self.now_note.config(text=note)

    def _render_routing(self, index):
        cv = self.board
        for aid in self.link_items:
            cv.itemconfigure(f"link{aid}", state="hidden")
        cv.itemconfigure("trying", state="hidden")
        self._show_routing_items(True)

        delivered_all = set()
        picked_up = set()
        for k, timeline in enumerate(self.timelines):
            idx = min(index, len(timeline) - 1)
            cell_node, onboard, delivered, travelled = timeline[idx]
            x, y = self._center(cell_node)
            self.vans[k].place(x, y)
            delivered_all |= delivered
            picked_up |= onboard | delivered
            aboard_lbl, dist_lbl = self._van_rows[k]
            aboard_lbl.config(text=str(len(onboard)))
            dist_lbl.config(text=f"{travelled:.1f}")

        for aid, tag in self.animal_tags.items():
            cv.itemconfigure(tag, state="hidden" if aid in picked_up else "normal")

        counts = {}
        for aid in delivered_all:
            sid = self.solution.assignment[aid]
            counts[sid] = counts.get(sid, 0) + 1
        self._set_counts(counts)

        self.now_step.config(text=f"Routing step {index + 1} of {self.n_route}")
        self._r_delivered.config(text=f"{len(delivered_all)} of {len(self.needing)}")
        if index >= self.n_route - 1:
            note = "All routes complete. Press R to replay, or any other key to close."
        else:
            note = "Vans drive their routes and drop each animal at its shelter."
        self.now_note.config(text=note)

    # ----- playback -----

    def _tick(self):
        self._tick_id = None
        if self.closing:
            return
        if self.try_item is None:
            # The board has not been drawn yet; wait for the first layout
            self._tick_id = self.root.after(TICK_MS, self._tick)
            return
        if not self.paused and not self.finished:
            now = time.perf_counter()
            if self.last_step is None or (now - self.last_step) * 1000.0 >= self.delay_ms:
                self.last_step = now
                nxt = 0 if self.index is None else self.index + 1
                self._render(nxt)
        self._tick_id = self.root.after(TICK_MS, self._tick)

    def _on_delay_var(self, *_):
        try:
            value = int(self.delay_var.get())
        except (tk.TclError, ValueError):
            return
        self.delay_ms = value
        self.viz.interval = value
        if self.delay_label is not None:
            self.delay_label.config(text=f"{value} ms")

    def toggle_pause(self):
        if self.finished:
            self.restart()
            return
        self.paused = not self.paused
        self.last_step = None
        self._render_state_labels()

    def restart(self):
        self.finished = False
        self.paused = False
        self.last_step = None
        if self.n_frames and self.try_item is not None:
            self._render(0)
        else:
            self._render_state_labels()

    def step_forward(self):
        self.paused = True
        if self.n_frames == 0 or self.try_item is None:
            self._render_state_labels()
            return
        nxt = 0 if self.index is None else self.index + 1
        if nxt < self.n_frames:
            self._render(nxt)
        else:
            self._render_state_labels()

    def step_back(self):
        self.paused = True
        if self.index is None or self.index == 0:
            self._render_state_labels()
            return
        self._render(self.index - 1)

    # ----- keys and closing -----

    def _on_key(self, event):
        key = event.keysym
        if key == "F11":
            self.set_fullscreen(not self.fullscreen)
        elif key == "Escape":
            # Escape only leaves fullscreen, or closes once the animation has finished
            if self.fullscreen:
                self.set_fullscreen(False)
            elif self.finished:
                self._close()
        elif key == "space":
            self.toggle_pause()
        elif key in ("r", "R"):
            self.restart()
        elif key == "Left":
            self.step_back()
        elif key == "Right":
            self.step_forward()
        elif self.finished:
            self._close()

    def _close(self):
        self.closing = True
        for attr in ("_tick_id", "_relayout_id"):
            after_id = getattr(self, attr)
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, attr, None)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def mainloop(self):
        self.root.mainloop()


class Visualizer:
    def __init__(self, cell_size=None, show_paths=True, interval=150,
                 assign_max_frames=ASSIGN_MAX_FRAMES, start="maximized"):
        """cell_size: the largest size of a map cell, in inches. None means no
                      limit: the map fills the window.
        show_paths: draw each vehicle's full route line along the stored paths.
        interval: starting milliseconds between frames; the slider changes it.
        assign_max_frames: longest phase 1 in frames; longer traces are sampled.
        start: "maximized" (default), "window" for an ordinary sized window, or
               "fullscreen" for borderless fullscreen. F11 toggles fullscreen."""
        if start not in ("maximized", "window", "fullscreen"):
            raise ValueError(f"unknown start mode {start!r}")
        self.cell_size = cell_size
        self.cell_limit = (None if cell_size is None
                           else max(MIN_CELL_PX, int(round(cell_size * PX_PER_INCH))))
        self.show_paths = show_paths
        self.interval = interval
        self.assign_max_frames = assign_max_frames
        self.start = start
        self.frame_count = 0
        self._path_cache = None

    def _path_matrix(self, problem):
        if self._path_cache is None or self._path_cache[0] is not problem:
            self._path_cache = (problem, build_path_matrix(problem))
        return self._path_cache[1]

    def animate(self, problem, solution, assignment_trace=None,
                assignment_label="Assignment", assignment_stats=None,
                routing_stats=None, dist=None):
        """Builds the window for one run and returns it. Call mainloop() on the
        result to play the animation. The window must stay referenced while it runs.

        Phase 1 replays assignment_trace (from csp.py) when one is given. Phase 2
        plays the vehicle routes. assignment_label names the method in the header.
        assignment_stats holds the assignment's numbers (nodes, backtracks, runtime).
        routing_stats holds the routing search's numbers (evaluations, runtime,
        start_cost, final_cost). dist is the distance matrix; it is computed here
        only when not supplied."""
        if dist is None:
            dist = build_distance_matrix(problem)
        return _Window(self, problem, solution, dist, assignment_trace,
                       assignment_label, assignment_stats, routing_stats)


if __name__ == "__main__":
    from instance import generate_instance
    from csp import CspSolver, greedy_assignment
    from search import optimize_routes_with_stats

    parser = argparse.ArgumentParser(description="Animate the animal rescue plan.")
    parser.add_argument("--map-size", type=int, default=25, choices=(5, 25, 30))
    parser.add_argument("--animals", type=int, default=6)
    parser.add_argument("--vehicles", type=int, default=2)
    parser.add_argument("--assignment", choices=("csp", "greedy"), default="csp",
                        help="shelter assignment method shown in phase 1")
    parser.add_argument("--cell-size", type=float, default=None,
                        help="largest inches per map cell; by default the map fills the window")
    parser.add_argument("--no-paths", action="store_true",
                        help="hide the full vehicle route lines")
    parser.add_argument("--interval", type=int, default=150,
                        help="starting milliseconds between frames (the slider changes it)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--window", action="store_true",
                      help="start as an ordinary window at its natural size")
    mode.add_argument("--fullscreen", action="store_true",
                      help="start in fullscreen (F11 toggles it either way)")
    args = parser.parse_args()

    if args.window:
        start = "window"
    elif args.fullscreen:
        start = "fullscreen"
    else:
        start = "maximized"

    config = Config(map_size=args.map_size, num_animals=args.animals,
                    num_vehicles=args.vehicles, vehicle_capacity=2, seed=42)
    problem = generate_instance(config)
    dist = build_distance_matrix(problem)

    trace = []
    if args.assignment == "csp":
        solver = CspSolver()
        assignment = solver.solve(problem, dist, trace=trace)
        label = "CSP solver assignment"
        assign_stats = dict(solver.stats)
    else:
        started = time.perf_counter()
        assignment = greedy_assignment(problem, dist, trace=trace)
        label = "Greedy assignment"
        assign_stats = {"runtime": time.perf_counter() - started}

    if assignment is None:
        print("No feasible shelter assignment exists for this instance.")
        sys.exit(1)

    routes, routing_stats = optimize_routes_with_stats(problem, assignment, dist)
    solution = Solution(assignment, routes)

    viz = Visualizer(cell_size=args.cell_size, show_paths=not args.no_paths,
                     interval=args.interval, start=start)
    window = viz.animate(problem, solution, assignment_trace=trace,
                         assignment_label=label, assignment_stats=assign_stats,
                         routing_stats=routing_stats, dist=dist)
    window.mainloop()