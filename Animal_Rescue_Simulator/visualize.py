"""
Visualizer: a three-phase animation of one run, drawn on a Tk canvas.

Phase 1 (assignment) replays how the shelter assignment was made. A detailed
replay shows an orange link for a shelter being tried, a solid link for a
placement, and removes the link on backtracking. Long CSP searches open with
a detailed preview, then group search events and show every new best
assignment. Greedy is replayed with its placements only.

Phase 2 (route search) replays the vehicle-route search. Hill climbing and
annealing each evaluate many candidate route sets; the chart in the side panel
plots every evaluation as it happens, with the best cost so far. Greedy routing
has no search, so this phase is skipped for it.

Phase 3 (deliveries) drives the vans along their routes on the stored A* paths,
one cell per frame. Picked-up animals ride in the van, and delivered animals
are counted at their shelter. Each van turns to face the way it is moving.

Zoom (the bar above the map):
  Mouse wheel        zoom in or out, centred on the pointer
  Shift + wheel      pan sideways
  Drag               pan when the map is larger than the board
  Double-click, 0    fit the whole map in the board again
  + and - keys       step the zoom in and out
Fit is the largest size that shows the whole map. --cell-size caps Fit only;
zoom can go past it.

Controls (also shown under the map):
  Space          play or pause (after the end, replays)
  Left / Right   step back or forward one frame (this pauses playback)
  R              restart
  + / -, 0       zoom in, zoom out, fit
  F11            toggle fullscreen; Escape leaves fullscreen
After the animation finishes, any other key closes the window.

This file also holds the run options: the settings of one run, the code that
turns them into a problem, and the command line that the launcher builds.
"""

import argparse
import math
import queue
import random
import re
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox

from interfaces import (ROAD, WALL, BASE, SHELTER, OVERFLOW, ROUGH_ROAD,
                        ROUGH_COST, PICKUP, DROP, RETURN, Config, Solution)
from distance import a_star, build_distance_matrix, build_path_matrix
from experiments import EXACT, EXACT_MAP_SIZE, ExactSearchStopped, solve_exact
from instance import generate_instance
from search import ROUTING_METHODS, optimize_routes_with_stats
from csp import (CspSolver, greedy_assignment, assignment_cost, TRACE_TRY, TRACE_ASSIGN,
                 TRACE_PRUNE, TRACE_WIPEOUT, TRACE_REJECT, TRACE_UNDO,
                 TRACE_SOLUTION)
from icons import (SPECIES_COLORS, ICON_OUTLINE, BASE_FILL, SHELTER_FILL,
                   OVERFLOW_FILL, draw_paw, draw_house, draw_star)
from search_tree import SearchTree, TreeCanvas
from route_trace import (CHART_COLORS, ROUTE_MAX_FRAMES, MoveTable, RouteChart,
                         route_frames, route_legend)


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

CELL_FACES = {ROAD: ROAD_FACE, ROUGH_ROAD: ROUGH_FACE, WALL: WALL_FACE,
              BASE: BASE_TILE, SHELTER: SHELTER_TILE, OVERFLOW: OVERFLOW_TILE}
CELL_EDGES = {ROAD: ROAD_EDGE, ROUGH_ROAD: ROUGH_EDGE, WALL: WALL_EDGE,
              BASE: BASE_TILE_EDGE, SHELTER: SHELTER_TILE_EDGE,
              OVERFLOW: OVERFLOW_TILE_EDGE}

VEHICLE_COLORS = ["#e8473f", "#2f80ed", "#18a57a", "#8e5cf0", "#f2a50c", "#0fb5c4"]
LINK_COLOR = "#1b2735"          # kept assignment link
LINK_HALO = "#f4faf0"           # light outline under links, so they show on roads and walls
TRY_COLOR = ACCENT              # the placement being tested
CHIP_EMPTY = "#2a3442"          # count badge for a shelter holding nothing
CHIP_EMPTY_TEXT = "#90a1b5"
CHIP_FULL_TEXT = "#06241a"      # badge text when the shelter holds animals

# Search-tree colours (see search_tree.py)
TREE_COLORS = {
    "bg": TRACK, "root": "#6cc0ff", "trying": ACCENT, "path": ACCENT,
    "faded": "#55657d", "dead": "#ff6b6b", "good": GOOD, "muted": MUTED,
    "edge": "#3d4f6b", "guide": "#1b2634",
}
TREE_W = 344                    # search tree canvas size, in pixels
TREE_H = 270

# Legend entries for the search tree dots. A hollow dot is drawn with an outline,
# a solid dot with a fill, as TreeCanvas draws them.
TREE_DOT_LEGEND = (
    # key, label, colour, hollow
    ("root", "Start", TREE_COLORS["root"], False),
    ("trying", "Trying now", TREE_COLORS["trying"], True),
    ("path", "Current branch", TREE_COLORS["path"], False),
    ("faded", "Undone branch", TREE_COLORS["faded"], False),
    ("dead", "Dead end", TREE_COLORS["dead"], False),
    ("pruned", "Pruned by bound", TREE_COLORS["muted"], True),
    ("rejected", "Refused", TREE_COLORS["dead"], True),
    ("solution", "Complete assignment", TREE_COLORS["good"], False),
)
# Legend entries for the search-tree links: colour and width as TreeCanvas draws them
TREE_LINE_LEGEND = (
    # key, label, colour, width
    ("edge", "Placement link", TREE_COLORS["edge"], 1),
    ("path", "Current branch", TREE_COLORS["path"], 2),
    ("complete", "Complete path", TREE_COLORS["good"], 2),
    ("faded", "Undone branch", TREE_COLORS["faded"], 1),
)

LEGEND_COLS = 6
LEGEND_ITEMS = (
    ("base", "Base"), ("shelter", "Shelter"), ("overflow", "Overflow"),
    ("vehicle", "Van"), ("assigned", "Assigned link"), ("trying", "Trying link"),
    ("badge_empty", "Nothing held"), ("badge_ok", "Holding"), ("badge_full", "Full"),
    ("dog", "Dog"), ("cat", "Cat"), ("bird", "Bird"),
    ("road", "Road"), ("rough", "Rough road"), ("wall", "Wall"),
)


def link_pens(base):
    """Line and halo widths, and the dash, for each kind of assignment link.
    The map and the legend both call this, so they always draw the same style.
    `base` is the line width of an assigned link, in pixels."""
    return {
        "assigned": {"line": base, "halo": base + 3, "fill": LINK_COLOR, "dash": None},
        "trying": {"line": base + 1, "halo": base + 4, "fill": TRY_COLOR, "dash": (6, 4)},
    }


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
ROUTING_TITLES = {
    "hill": "Hill climbing with random restarts",
    "anneal": "Simulated annealing",
    "greedy": "Greedy routes, no search",
}
SEARCH_NOTES = {
    "hill": ("Hill climbing keeps a candidate only when it lowers the route cost. "
             "Each restart starts from a perturbed copy of the routes."),
    "anneal": ("Simulated annealing also accepts some worse candidates early on, "
               "less often as the temperature falls."),
}

# Zoom. Each step multiplies the cell size by ZOOM_STEP. Zoom never goes above
# the larger of MAX_CELL_PX and ZOOM_FIT_MULT times the Fit size.
ZOOM_STEP = 1.25
MAX_CELL_PX = 56
ZOOM_FIT_MULT = 3.0
ZOOM_IN_KEYS = ("plus", "equal", "KP_Add")
ZOOM_OUT_KEYS = ("minus", "KP_Subtract")
FIT_KEYS = ("0", "KP_0")

# Fixed heights for text that changes while the animation plays. A box with a
# fixed height never changes the layout, so the panel cannot jump.
NOW_NOTE_PX = 84                # note under "Now": room for four lines
TREE_NOTE_PX = 104              # note above the search tree: room for five lines

ASSIGN_MAX_FRAMES = 150         # target limit for ordinary replay frames
ASSIGN_PREVIEW_EVENTS = 32      # individual events at the start of a long CSP replay
ASSIGN_SUMMARY_FRAMES = 12      # sampled progress between complete assignments
ASSIGN_SOLUTION_MS = 1000       # minimum time to read an improved assignment
ASSIGN_FINAL_MS = 1500          # minimum time on final shelters before routing


# ---------------------------------------------------------------------------
# Board geometry. These functions are pure (no Tk), so the window and the
# tests use exactly the same numbers.
# ---------------------------------------------------------------------------

def fit_cell_for(cw, ch, cols, rows, limit=None):
    """The largest whole-pixel cell that shows the whole map inside a cw x ch
    board. `limit`, when given, caps the result (the --cell-size option)."""
    avail_w = cw - 2 * BOARD_PAD_X
    avail_h = ch - BOARD_PAD_TOP - BOARD_PAD_BOTTOM
    cell = max(MIN_CELL_PX, int(min(avail_w // cols, avail_h // rows)))
    if limit is not None:
        cell = min(cell, limit)
    return cell


def board_layout(cw, ch, cols, rows, cell):
    """Where the map sits inside the board, and the size of the scrollable area.
    Returns (ox, oy, width, height). When the map fits, it is centred and the
    area is exactly the board. When it is larger, the area grows and the map sits
    at the padding, so it can be panned."""
    map_w = cols * cell
    map_h = rows * cell
    need_w = map_w + 2 * BOARD_PAD_X
    need_h = map_h + BOARD_PAD_TOP + BOARD_PAD_BOTTOM
    if need_w <= cw:
        ox, width = (cw - map_w) // 2, cw
    else:
        ox, width = BOARD_PAD_X, need_w
    if need_h <= ch:
        oy, height = BOARD_PAD_TOP + (ch - need_h) // 2, ch
    else:
        oy, height = BOARD_PAD_TOP, need_h
    return ox, oy, width, height


def zoom_max_cell(fit):
    """The largest cell size zoom may reach for a given Fit size."""
    return max(MAX_CELL_PX, int(fit * ZOOM_FIT_MULT))


def step_cell(cell, direction, fit, maximum):
    """The cell size one zoom step away: bigger when direction > 0, smaller
    otherwise. Always moves by at least one pixel and stays between fit and
    maximum."""
    if direction > 0:
        new = max(cell + 1, round(cell * ZOOM_STEP))
    else:
        new = min(cell - 1, round(cell / ZOOM_STEP))
    return max(fit, min(maximum, new))


def anchored_scroll(origin, cell, cells_under, anchor, canvas_size, content_size):
    """The scroll offset (in pixels) that keeps the map point `cells_under` cells
    from the origin at screen position `anchor`. The offset is clamped so the
    view never leaves the scrollable area."""
    left = origin + cells_under * cell - anchor
    return min(max(0.0, left), max(0.0, content_size - canvas_size))


# ---------------------------------------------------------------------------
# Fonts: Bahnschrift for display text, Segoe UI for body text. Both fall back
# to Helvetica where they are missing. Headless callers also receive the fallback.
# ---------------------------------------------------------------------------

_FAMILIES = None


def _family(preferred, fallback="Helvetica"):
    global _FAMILIES
    if _FAMILIES is None:
        try:
            _FAMILIES = set(tkfont.families())
        except (tk.TclError, RuntimeError):
            return fallback
    return preferred if preferred in _FAMILIES else fallback


def display_font(size):
    return (_family("Bahnschrift"), size, "bold")


def body_font(size, weight="normal"):
    return (_family("Segoe UI"), size, weight)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _accept_text(shelter):
    """'dog:2 cat:1' for a real shelter (species with zero capacity are left out),
    'all species' for the overflow site, 'none' for a shelter that takes nothing."""
    if shelter.is_overflow:
        return "all species"
    parts = [f"{sp}:{cap}" for sp, cap in sorted(shelter.initial.items()) if cap > 0]
    return " ".join(parts) or "none"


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


def replay_paths(problem, solutions):
    """Build only the directed paths that the saved plans actually travel."""
    paths = {}
    base = problem.map_instance.base_node
    for solution in solutions:
        for route in solution.routes:
            start = base
            for event in route:
                end = _event_node(problem, event, solution.assignment)
                from_start = paths.setdefault(start, {})
                if end not in from_start:
                    _, from_start[end] = a_star(problem.map_instance, start, end)
                start = end
    return paths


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


def _detailed_preview_events(max_frames):
    return min(ASSIGN_PREVIEW_EVENTS, max(1, max_frames - 1))


def _assignment_frame_positions(trace, max_frames):
    """Select 1-based event positions and the end of detailed map playback."""
    total = len(trace)
    max_frames = max(2, max_frames)
    if total <= max_frames:
        return set(range(1, total + 1)), total
    if not any(kind == TRACE_TRY for kind, *_ in trace):
        positions = {1 + round(i * (total - 1) / (max_frames - 1))
                     for i in range(max_frames)}
        return positions, total

    preview_end = _detailed_preview_events(max_frames)
    positions = set(range(1, preview_end + 1))
    positions.update(pos for pos, event in enumerate(trace, 1)
                     if event[0] == TRACE_SOLUTION)
    samples = min(ASSIGN_SUMMARY_FRAMES, max(1, max_frames - len(positions)))
    positions.update(preview_end + round(i * (total - preview_end) / samples)
                     for i in range(1, samples + 1))
    return positions, preview_end


def _assignment_frames(problem, trace, final_assignment, max_frames, final_cost=None):
    """Replay every event for the search state, then save only the display frames.

    Detailed frames show the active branch. Summary frames show the saved best
    assignment so backtracking between snapshots cannot flicker on the map.
    Each frame identifies its position in the original trace.
    """
    keep, detailed_end = _assignment_frame_positions(trace, max_frames)
    committed = {}
    best_assignment = {}
    tentative = None
    tries = 0
    undone = 0
    pruned = 0
    best = None
    solutions = 0
    states = []

    for pos, (kind, aid, sid, cost) in enumerate(trace, 1):
        if kind == TRACE_TRY:
            tentative = (aid, sid)
            tries += 1
        elif kind == TRACE_ASSIGN:
            committed[aid] = sid
            tentative = None
        elif kind in (TRACE_PRUNE, TRACE_REJECT, TRACE_WIPEOUT):
            tentative = None
            pruned += kind == TRACE_PRUNE
        elif kind == TRACE_UNDO:
            committed.pop(aid, None)
            tentative = None
            undone += 1
        elif kind == TRACE_SOLUTION:
            best = cost
            best_assignment = dict(committed)
            solutions += 1

        if pos not in keep:
            continue

        summarized = pos > detailed_end
        previous = states[-1]["pos"] if states else 0
        if kind == TRACE_SOLUTION:
            mode = "solution"
            note = ("All animals have a shelter." if solutions == 1
                    else "This complete assignment improves the best cost.")
        elif summarized:
            mode = "summary"
            note = ("The map shows the best complete assignment so far." if best is not None
                    else "The search is still finding its first complete assignment.")
        else:
            mode = "event"
            note = _assignment_event_note(problem, kind, aid, sid)
        states.append({"committed": dict(best_assignment if summarized else committed),
                       "tentative": None if summarized else tentative,
                       "tries": tries, "undone": undone, "pruned": pruned,
                       "best": best, "solutions": solutions,
                       "mode": mode, "note": note, "pos": pos,
                       "span": pos - previous})

    # After backtracking, replay the solver's returned assignment on its own frame.
    states.append({"committed": dict(final_assignment), "tentative": None,
                   "tries": tries, "undone": undone, "pruned": pruned, "solutions": solutions,
                   "best": best if final_cost is None else final_cost, "mode": "final",
                   "note": "Assignment complete. The map shows the selected shelters.",
                   "pos": len(trace), "span": 0})
    return states


def _assignment_event_note(problem, kind, animal_id, shelter_id):
    if kind not in (TRACE_TRY, TRACE_ASSIGN, TRACE_PRUNE, TRACE_REJECT, TRACE_WIPEOUT, TRACE_UNDO):
        return ""
    placement = _describe(problem, animal_id, shelter_id)
    return {
        TRACE_TRY: f"Trying {placement}",
        TRACE_ASSIGN: f"Placed {placement}",
        TRACE_PRUNE: f"Pruned {placement}. This branch cannot beat the best cost so far.",
        TRACE_REJECT: f"Refused {placement}",
        TRACE_WIPEOUT: f"Dead end after {placement}. Another animal has no shelter left.",
        TRACE_UNDO: f"Backtracked and removed {placement}",
    }[kind]


# ---------------------------------------------------------------------------
# Canvas drawing helpers
# ---------------------------------------------------------------------------

def _rrect_pts(x1, y1, x2, y2, r):
    """Flat coordinate list for a rounded rectangle drawn as a smooth polygon."""
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
            x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


def round_rect(canvas, x1, y1, x2, y2, r, **kw):
    return canvas.create_polygon(_rrect_pts(x1, y1, x2, y2, r), smooth=True, **kw)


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
    """Draws one legend symbol centred on (x, y). Links, terrain and badges are
    drawn the way the map draws them, so the legend and the map always agree."""
    if kind in ("assigned", "trying"):
        # A link is shown on a road tile, as it appears on the map
        canvas.create_rectangle(x - 13, y - 7, x + 13, y + 7,
                                fill=ROAD_FACE, outline=ROAD_EDGE)
        pen = link_pens(2)[kind]
        canvas.create_line(x - 10, y, x + 10, y, fill=LINK_HALO,
                           width=pen["halo"], capstyle="round")
        extra = {} if pen["dash"] is None else {"dash": pen["dash"]}
        canvas.create_line(x - 10, y, x + 10, y, fill=pen["fill"],
                           width=pen["line"], capstyle="round", **extra)
    elif kind in ("road", "rough", "wall"):
        code = {"road": ROAD, "rough": ROUGH_ROAD, "wall": WALL}[kind]
        canvas.create_rectangle(x - 11, y - 6, x + 11, y + 6,
                                fill=CELL_FACES[code], outline=CELL_EDGES[code])
    elif kind in ("badge_empty", "badge_ok", "badge_full"):
        fill, ink, text = {
            "badge_empty": (CHIP_EMPTY, CHIP_EMPTY_TEXT, "0"),
            "badge_ok": (GOOD, CHIP_FULL_TEXT, "2"),
            "badge_full": (FULL, CHIP_FULL_TEXT, "3"),
        }[kind]
        canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill=fill,
                           outline=ICON_OUTLINE, width=1)
        canvas.create_text(x, y, text=text, fill=ink, font=body_font(7, "bold"))
    elif kind == "base":
        draw_star(canvas, x, y, 9, BASE_FILL)
    elif kind == "shelter":
        draw_house(canvas, x, y, 8, SHELTER_FILL)
    elif kind == "overflow":
        draw_house(canvas, x, y, 8, OVERFLOW_FILL)
    elif kind == "vehicle":
        _Van(canvas, "legend_van", VEHICLE_COLORS[0], x, y, 5.5)
    elif kind in SPECIES_COLORS:
        draw_paw(canvas, x, y, 6, SPECIES_COLORS[kind])
    else:
        raise ValueError(f"unknown legend kind {kind!r}")


# ---------------------------------------------------------------------------
# Run options: the settings of one run, and the code that turns them into a
# problem. The launcher and the command line both use these functions, so the
# two always build the same run. instance.py and interfaces.py are not changed:
# options the generator does not take are applied after it (see build_instance).
# ---------------------------------------------------------------------------

SPECIES = ("dog", "cat", "bird")
MAX_VEHICLES = 10               # keeps the map readable; the solvers have no such limit
MAX_SEVERITY = 5
GENERATED_SEVERITY = (1, 3)     # the range instance.py draws severities from
PLAN_METHODS = (*ROUTING_METHODS, EXACT)
EXACT_DEMO_MAX_ANIMALS = 4
EXACT_DEMO_MAX_VANS = 3
EXACT_DEMO_SECONDS = 8
EXACT_DEMO_SCOPE = (f"a {EXACT_MAP_SIZE} x {EXACT_MAP_SIZE} map, "
                    f"up to {EXACT_DEMO_MAX_ANIMALS} animals and {EXACT_DEMO_MAX_VANS} vans")

# Every setting of one run. Names match the launcher panel and the command line.
DEFAULT_RUN = {
    "map_size": 25, "seed": 42, "search_seed": None,
    "animals": 6,
    "species_counts": None,                 # None: random mix from the seed; else [dog, cat, bird]
    "severity_range": GENERATED_SEVERITY,   # (lowest, highest)
    "vehicles": 2,
    "van_capacities": 2,                    # one number for every van, or one number per van
    "shelter_capacities": None,             # None: generated; else {(shelter_id, species): capacity}
    "assignment": "csp", "routing": "hill",
    "w_dist": 1.0, "w_sev": 1.0, "w_over": 1000.0,
    "pickup_time": 1.0, "drop_time": 1.0,
    "restarts": 10, "perturb_moves": 5, "iterations": 1000,
    "start_temp": 100.0, "end_temp": 1.0,
    "neighbour_max_tries": 50, "transfer_max_tries": 30,
}


def run_options(**changes):
    """A copy of DEFAULT_RUN with the given changes. An unknown name is an error."""
    unknown = [key for key in changes if key not in DEFAULT_RUN]
    if unknown:
        raise ValueError("Unknown run option: " + ", ".join(unknown))
    opts = dict(DEFAULT_RUN)
    opts.update(changes)
    return opts


def parse_int_list(text):
    """'3, 2 1' -> [3, 2, 1]. Raises ValueError if a part is not a whole number."""
    parts = [part for part in re.split(r"[\s,]+", text.strip()) if part]
    return [int(part) for part in parts]


def van_capacity_list(value, vehicles):
    """One number gives every van that capacity; a list gives one capacity per van."""
    if isinstance(value, int):
        caps = [value] * vehicles
    else:
        caps = [int(c) for c in value]
        if len(caps) != vehicles:
            raise ValueError(f"{vehicles} vans need {vehicles} capacities, "
                             f"but {len(caps)} were given.")
    if any(c < 1 for c in caps):
        raise ValueError("Every van capacity must be at least 1.")
    return caps


def validate_run_options(opts):
    """Raises ValueError, with a message for the person, when a setting cannot be used."""
    def need(ok, message):
        if not ok:
            raise ValueError(message)

    need(opts["map_size"] in (5, 25, 30), "Map must be 5 x 5, 25 x 25 or 30 x 30.")
    need(opts["assignment"] in ("csp", "greedy"), "Assignment must be CSP solver or greedy.")
    need(opts["routing"] in PLAN_METHODS, "Plan method must be greedy, hill, anneal or exact.")
    if opts["routing"] == EXACT:
        need(all(math.isfinite(opts[key]) for key in
                 ("w_dist", "w_sev", "w_over", "pickup_time", "drop_time")),
             "Exact needs finite cost weights and service times.")
    need(1 <= opts["vehicles"] <= MAX_VEHICLES, f"Vans must be between 1 and {MAX_VEHICLES}.")
    van_capacity_list(opts["van_capacities"], opts["vehicles"])     # raises on bad input
    need(opts["animals"] >= 1, "Animals must be at least 1.")
    counts = opts["species_counts"]
    if counts is not None:
        need(len(counts) == len(SPECIES), "Species counts need three numbers: dog, cat, bird.")
        need(all(n >= 0 for n in counts), "Species counts cannot be negative.")
        need(sum(counts) == opts["animals"],
             f"Species counts add up to {sum(counts)}, but there are {opts['animals']} animals.")
    low, high = opts["severity_range"]
    need(1 <= low <= high <= MAX_SEVERITY,
         f"Severity must run from 1 to {MAX_SEVERITY}, lowest first.")
    for (sid, species), value in (opts["shelter_capacities"] or {}).items():
        need(species in SPECIES, f"Unknown species {species!r} in shelter capacities.")
        need(value >= 0, "Shelter capacities cannot be negative.")
    for key, label in (("w_dist", "Distance weight"), ("w_sev", "Severity weight"),
                       ("w_over", "Overflow fee"), ("pickup_time", "Pickup time"),
                       ("drop_time", "Drop time"), ("restarts", "Restarts"),
                       ("perturb_moves", "Perturbation moves"), ("iterations", "Iterations"),
                       ("neighbour_max_tries", "Neighbour tries"),
                       ("transfer_max_tries", "Transfer tries")):
        need(opts[key] >= 0, f"{label} cannot be negative.")
    need(opts["start_temp"] > 0, "Start temperature must be above zero.")
    need(0 < opts["end_temp"] <= opts["start_temp"],
         "End temperature must be above zero and not above the start temperature.")


def build_instance(opts):
    """The problem for these settings, without the distance matrix.

    instance.py makes the base instance. The options below are applied on top of it,
    each from its own seeded generator. With default settings nothing changes, so the
    result is exactly the generator's instance."""
    validate_run_options(opts)
    vans = van_capacity_list(opts["van_capacities"], opts["vehicles"])
    config = Config(
        map_size=opts["map_size"], num_animals=opts["animals"],
        num_vehicles=opts["vehicles"], vehicle_capacity=max(vans),
        w_dist=opts["w_dist"], w_sev=opts["w_sev"], w_over=opts["w_over"],
        seed=opts["seed"], pickup_time=opts["pickup_time"], drop_time=opts["drop_time"],
        start_temp=opts["start_temp"], end_temp=opts["end_temp"],
        restarts=opts["restarts"], perturb_moves=opts["perturb_moves"],
        neighbour_max_tries=opts["neighbour_max_tries"],
        transfer_max_tries=opts["transfer_max_tries"])
    problem = generate_instance(config)
    animals = [a for a in problem.animals if a.needs_shelter]

    if opts["species_counts"] is not None:
        pool = [sp for sp, n in zip(SPECIES, opts["species_counts"]) for _ in range(n)]
        random.Random(opts["seed"] + 1).shuffle(pool)
        for animal, species in zip(animals, pool):
            animal.species = species

    low, high = opts["severity_range"]
    if (low, high) != GENERATED_SEVERITY:
        rng = random.Random(opts["seed"] + 2)
        for animal in animals:
            animal.severity = rng.randint(low, high)

    for (sid, species), value in (opts["shelter_capacities"] or {}).items():
        shelter = problem.shelter_map.get(sid)
        if shelter is None or shelter.is_overflow:
            raise ValueError(f"Shelter {sid} is not a shelter on this "
                             f"{opts['map_size']} x {opts['map_size']} map.")
        caps = dict(shelter.initial)
        caps[species] = value          # 0 means the shelter refuses this species
        shelter.initial = caps
    for shelter in problem.shelters:
        shelter.reset()

    for vehicle, capacity in zip(problem.vehicles, vans):
        vehicle.capacity = capacity
    return problem


def exact_run_error(opts):
    if opts["routing"] == EXACT and (
        opts["map_size"] != EXACT_MAP_SIZE or opts["animals"] > EXACT_DEMO_MAX_ANIMALS
        or opts["vehicles"] > EXACT_DEMO_MAX_VANS
    ):
        return f"Exact needs {EXACT_DEMO_SCOPE}."
    return None


def build_run(opts):
    """Returns (problem, distance matrix) for a run."""
    error = exact_run_error(opts)
    if error:
        raise ValueError(error)
    problem = build_instance(opts)
    return problem, build_distance_matrix(problem)


def run_assignment(problem, dist, method, trace):
    if method == "csp":
        solver = CspSolver()
        assignment = solver.solve(problem, dist, trace=trace)
        label, stats = "CSP solver assignment", dict(solver.stats)
    else:
        started = time.perf_counter()
        assignment = greedy_assignment(problem, dist, trace=trace)
        label, stats = "Greedy assignment", {"runtime": time.perf_counter() - started}
    if assignment is None:
        raise ValueError("No feasible shelter assignment exists for this instance.")
    return assignment, label, stats


def run_routing(problem, dist, assignment, opts, progress=None):
    """Returns (Solution, stats). stats includes "trace", the routing search record.
    progress(done, total, best) is passed to the search, if given."""
    seed = opts["search_seed"] if opts["search_seed"] is not None else opts["seed"]
    routes, stats = optimize_routes_with_stats(
        problem, assignment, dist, method=opts["routing"], seed=seed,
        iterations=opts["iterations"], progress=progress,
    )
    stats.update(method=opts["routing"], seed=seed)
    return Solution(assignment, routes), stats


def _csv(value):
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


RUN_FLAGS = (
    ("map_size", "--map-size"), ("seed", "--seed"), ("search_seed", "--search-seed"),
    ("animals", "--animals"), ("species_counts", "--species-counts"),
    ("severity_range", "--severity-range"), ("vehicles", "--vehicles"),
    ("van_capacities", "--van-capacities"), ("assignment", "--assignment"),
    ("routing", "--routing"), ("w_dist", "--w-dist"), ("w_sev", "--w-sev"),
    ("w_over", "--w-over"), ("pickup_time", "--pickup-time"), ("drop_time", "--drop-time"),
    ("restarts", "--restarts"), ("perturb_moves", "--perturb-moves"),
    ("iterations", "--iterations"), ("start_temp", "--start-temp"), ("end_temp", "--end-temp"),
    ("neighbour_max_tries", "--neighbour-tries"), ("transfer_max_tries", "--transfer-tries"),
)


def shelter_caps_tokens(overrides):
    """{(shelter_id, species): value} as command-line tokens such as '0:2,-,1'."""
    by_shelter = {}
    for (sid, species), value in (overrides or {}).items():
        by_shelter.setdefault(sid, {})[species] = value
    tokens = []
    for sid in sorted(by_shelter):
        cells = [str(by_shelter[sid][sp]) if sp in by_shelter[sid] else "-" for sp in SPECIES]
        tokens.append(f"{sid}:{','.join(cells)}")
    return tokens


def parse_shelter_caps(tokens):
    """['0:2,-,1', '1:-,3,-'] -> {(0, 'dog'): 2, (0, 'bird'): 1, (1, 'cat'): 3}.
    '-' keeps the generated value."""
    overrides = {}
    for token in tokens:
        sid_text, sep, cells = token.partition(":")
        parts = [p.strip() for p in cells.split(",")]
        if not sep or len(parts) != len(SPECIES):
            raise ValueError(f"Shelter capacity {token!r} must look like 0:2,-,1")
        sid = int(sid_text)
        for species, part in zip(SPECIES, parts):
            if part != "-":
                overrides[(sid, species)] = int(part)
    return overrides or None


def parse_pair(text):
    values = parse_int_list(text)
    if len(values) != 2:
        raise ValueError("Give two numbers, e.g. 1,3.")
    return tuple(values)


def parse_van_capacities(text):
    values = parse_int_list(text)
    return values[0] if len(values) == 1 else values


def opts_to_argv(opts, cell=None, interval=150, show_routes=True):
    """The command-line arguments that give visualize.py these settings."""
    argv = []
    for key, flag in RUN_FLAGS:
        value = opts[key]
        if value is not None:
            argv += [flag, _csv(value)]
    tokens = shelter_caps_tokens(opts["shelter_capacities"])
    if tokens:
        argv += ["--shelter-caps", *tokens]
    if cell is not None:
        argv += ["--cell-size", str(cell)]
    argv += ["--interval", str(interval)]
    if not show_routes:
        argv.append("--no-paths")
    return argv


# ---------------------------------------------------------------------------
# Widgets: a dark scrollbar, a scrollable panel and a dark slider
# ---------------------------------------------------------------------------

class FixedBox(tk.Frame):
    """A frame with a fixed height. Its contents may change, but its size does not,
    so text that wraps differently never moves the rest of the panel."""

    def __init__(self, parent, height, bg):
        super().__init__(parent, bg=bg, height=height)
        self.pack_propagate(False)


class _SlimBar(tk.Canvas):
    """A dark, rounded scrollbar drawn on a canvas. Native scrollbars take the
    operating system's colours, which is why they looked white on Windows.

    The thumb is one item that is moved and hidden, never deleted, so scrolling
    does not flash. Attributes use the _sb_ prefix so they never clash with
    tkinter's own."""

    def __init__(self, parent, command):
        super().__init__(parent, width=8, bg=BG, highlightthickness=0, bd=0)
        self._sb_cmd = command          # called with the new top fraction (0 to 1)
        self._sb_first = 0.0
        self._sb_last = 1.0
        self._sb_color = BORDER
        self._sb_drag = None
        self._sb_thumb = self.create_polygon(0, 0, 0, 0, 0, 0, smooth=True,
                                             fill=BORDER, outline="", state="hidden")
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
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 4 or h < 20:
            return
        if self._sb_first <= 0.0 and self._sb_last >= 1.0:
            self.itemconfigure(self._sb_thumb, state="hidden")     # nothing to scroll
            return
        h, pad, _track, thumb, top = self._sb_geom()
        top = min(top, h - pad - thumb)
        self.coords(self._sb_thumb, *_rrect_pts(1, top, w - 1, top + thumb, 3))
        self.itemconfigure(self._sb_thumb, state="normal", fill=self._sb_color)

    def _sb_hover(self, on):
        self._sb_color = MUTED if on else BORDER
        self._sb_draw()

    def _sb_press(self, event):
        _h, _pad, _track, thumb, top = self._sb_geom()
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
        _h, pad, track, _thumb, _top = self._sb_geom()
        size = self._sb_last - self._sb_first
        first = (y - self._sb_drag - pad) / track
        first = min(max(first, 0.0), max(0.0, 1.0 - size))
        self._sb_cmd(first)


class _ScrollPanel(tk.Frame):
    """A vertical scroll area whose `inner` frame holds the content.

    The scrollbar is always reserved, so the content width never changes. When the
    content height changes, the scroll position is kept in pixels, not as a
    fraction, so the visible content does not jump. The mouse wheel scrolls the
    panel only while the pointer is over it."""

    def __init__(self, parent, bg):
        super().__init__(parent, bg=bg)
        self._total = 1.0               # height of the scrollable content, in pixels
        self.bar = _SlimBar(self, self._scroll_to)
        self.bar.pack(side="right", fill="y", padx=(SCROLL_GAP, 0))
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.configure(yscrollcommand=self.bar._sb_set)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._sp_win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")

        self.canvas.bind("<Configure>", self._sync)
        self.inner.bind("<Configure>", self._sync)

        window = self.winfo_toplevel()
        window.bind("<MouseWheel>", self._on_wheel, add="+")
        window.bind("<Button-4>", self._on_wheel, add="+")
        window.bind("<Button-5>", self._on_wheel, add="+")

    def _scroll_to(self, first):
        self.canvas.yview_moveto(first)

    def _sync(self, _event=None):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        need = self.inner.winfo_reqheight()
        total = max(ch, need)
        # Remember the visible top in pixels before the content height changes
        first, _last = self.canvas.yview()
        top_px = first * self._total
        self.canvas.itemconfigure(self._sp_win, width=cw, height=total)
        self.canvas.configure(scrollregion=(0, 0, cw, total))
        self._total = float(total)
        top_px = min(top_px, max(0.0, total - ch))
        self.canvas.yview_moveto(top_px / total if total else 0.0)

    def _owns(self, widget):
        while widget is not None:
            if widget is self:
                return True
            widget = widget.master
        return False

    def _on_wheel(self, event):
        if self._total <= self.canvas.winfo_height():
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

    The run plays in three phases: assignment, route search and deliveries. The
    board is redrawn whenever its size or its zoom changes. Each frame moves the
    items that changed and updates the side panel. The current frame is kept in
    self.index, so a resize or a zoom step redraws the same frame.

    The board is a scrollable canvas. The map is drawn at absolute positions
    (ox, oy and the cell size), and the canvas scrolls over them. When the map
    fits, the scroll area is exactly the board and nothing scrolls."""

    def __init__(self, viz, problem, solution, dist, trace, label, assign_stats, routing_stats,
                 *, parent=None, paths=None, show_assignment=False):
        self.viz = viz
        self.parent = parent
        self.problem = problem
        self.solution = solution
        self.label = label
        self.assign_stats = assign_stats or {}
        self.routing_stats = routing_stats or {}
        self.exact = self.routing_stats.get("method") == EXACT
        self.route_method = self.routing_stats.get("method")
        self.final_assignment_only = (self.exact or show_assignment) and not trace
        self.assignment_metrics = (("Overflow animals", "Assignment distance") if self.final_assignment_only
                                   else ("Best overflow", "Best distance"))
        grid = problem.map_instance.grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        self.needing = [a for a in problem.animals if a.needs_shelter]

        if paths is None:
            paths = viz._path_matrix(problem)
        self.states = []
        if trace or self.final_assignment_only:
            self.states = _assignment_frames(
                problem, trace or [], solution.assignment, viz.assign_max_frames,
                final_cost=assignment_cost(problem, solution.assignment, dist),
            )
        self.n_assign = len(self.states)
        self.has_trace = bool(trace)
        compact_after = None
        if any(frame["mode"] == "summary" for frame in self.states):
            compact_after = _detailed_preview_events(viz.assign_max_frames)
        self.tree = SearchTree(trace or [], compact_after=compact_after)
        self.tree_view = None

        # Routing search: one record per cost evaluation (search.py)
        self.route_trace = list(self.routing_stats.get("trace") or [])
        self.route_total = len(self.route_trace)
        self.search_frames = route_frames(self.route_total, viz.route_max_frames)
        self.n_search = len(self.search_frames)
        self._search_chart = None
        self._move_table = None
        self._search_kv = {}
        self._s_now = {}

        self.timelines = [_timeline(problem, r, solution.assignment, paths)
                          for r in solution.routes]
        self.n_route = max((len(t) for t in self.timelines), default=0)
        self.n_frames = self.n_assign + self.n_search + self.n_route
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

        # Board geometry. cell is the current cell size; fit_cell is the size that
        # shows the whole map; zoom_cell is the size the user chose (None at Fit).
        self.cell = MIN_CELL_PX
        self.fit_cell = None
        self.zoom_cell = None
        self.ox = 0
        self.oy = 0
        self._scroll_w = 0
        self._scroll_h = 0
        self._laid_out = False
        self.zoom_label = None
        self._lane_gap = LANE_MIN_PX
        self._badges = {}
        self._shelter_rows = {}
        self._progress_frac = 0.0
        self._prog_bg = None
        self._prog_fill = None
        self._tick_id = None
        self._relayout_id = None
        self._phase_shown = None
        self.route_items = []
        self.link_items = {}
        self._link_halos = {}
        self.try_item = None
        self._try_halo = None
        self.animal_tags = {}
        self.vans = []
        self._a = {}
        self._tree_kv = {}
        self._van_rows = []
        self._r_delivered = None
        self.delay_var = None
        self.delay_label = None
        self._build()

    # ----- window structure -----

    def _build(self):
        root = tk.Tk() if self.parent is None else tk.Toplevel(self.parent)
        self.root = root
        root.title(f"Animal Rescue Planner - {self.rows} x {self.cols} map")
        root.configure(bg=BG)
        root.minsize(980, 640)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.bind("<Key>", self._on_key)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.delay_var = tk.IntVar(master=root, value=self.delay_ms)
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

    def _search_pill_text(self):
        if self.route_trace:
            return "2   Route search"
        if self.route_method == "greedy":
            return "2   Greedy routes"
        return "2   Routes"

    def _build_header(self, parent):
        head = tk.Frame(parent, bg=BG)
        head.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 16))
        head.columnconfigure(0, weight=1)

        titles = tk.Frame(head, bg=BG)
        titles.grid(row=0, column=0, sticky="w")
        tk.Label(titles, text="Animal Rescue Planner", font=display_font(20),
                 fg=TEXT, bg=BG).pack(anchor="w")
        subtitle = (f"{self.label}, {self.rows} x {self.cols} map, "
                    f"{len(self.needing)} animals, {len(self.problem.vehicles)} van(s), "
                    f"seed {self.problem.config.seed}")
        tk.Label(titles, text=subtitle, font=body_font(10), fg=MUTED,
                 bg=BG).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(head, bg=BG)
        right.grid(row=0, column=1, sticky="e")
        self.state_label = tk.Label(right, text="", font=body_font(10, "bold"),
                                    fg=MUTED, bg=BG)
        self.state_label.pack(side="left", padx=(0, 18))
        self.pill_assign = tk.Label(right, text="1   Exact plan" if self.exact else "1   Assignment",
                                    font=body_font(10, "bold"), padx=14, pady=6)
        self.pill_assign.pack(side="left")
        self.pill_search = tk.Label(right, text=self._search_pill_text(),
                                    font=body_font(10, "bold"), padx=14, pady=6)
        self.pill_search.pack(side="left", padx=(6, 0))
        self.pill_route = tk.Label(right, text="3   Deliveries",
                                   font=body_font(10, "bold"), padx=14, pady=6)
        self.pill_route.pack(side="left", padx=(6, 0))

    def _build_board(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.grid(row=0, column=0, sticky="nsew", padx=(0, 24))
        col.columnconfigure(0, weight=1)
        col.rowconfigure(1, weight=1)

        self._build_zoom_bar(col)

        self.board = tk.Canvas(col, bg=BOARD_BG, highlightthickness=0)
        self.board.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.board.bind("<Configure>", self._on_board_configure)
        self._bind_board_input()

        legend = tk.Frame(col, bg=BG)
        legend.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        for i, (kind, text) in enumerate(LEGEND_ITEMS):
            item = tk.Frame(legend, bg=BG)
            item.grid(row=i // LEGEND_COLS, column=i % LEGEND_COLS, sticky="w",
                      padx=(0, 16), pady=2)
            icon = tk.Canvas(item, width=28, height=18, bg=BG, highlightthickness=0)
            icon.pack(side="left")
            _legend_icon(icon, kind, 14, 9)
            tk.Label(item, text=text, font=body_font(9), fg=MUTED,
                     bg=BG).pack(side="left", padx=(6, 0))

        bar = tk.Frame(col, bg=BG)
        bar.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        bar.columnconfigure(0, weight=1)

        self.progress = tk.Canvas(bar, height=4, bg=BG, highlightthickness=0)
        self.progress.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self._prog_bg = self.progress.create_rectangle(0, 0, 0, 4, fill=TRACK, outline="")
        self._prog_fill = self.progress.create_rectangle(0, 0, 0, 4, fill=ACCENT, outline="",
                                                         state="hidden")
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

    def _build_zoom_bar(self, col):
        bar = tk.Frame(col, bg=BG)
        bar.grid(row=0, column=0, sticky="ew")
        tk.Label(bar, text="Zoom", font=body_font(10, "bold"), fg=MUTED,
                 bg=BG).pack(side="left", padx=(0, 10))
        self._button(bar, "\u2212", self.zoom_out).pack(side="left")
        self.zoom_label = tk.Label(bar, text="100 %", font=body_font(10, "bold"),
                                   fg=TEXT, bg=BG, width=7)
        self.zoom_label.pack(side="left", padx=8)
        self._button(bar, "+", self.zoom_in).pack(side="left")
        self._button(bar, "Fit", self.zoom_fit).pack(side="left", padx=(8, 0))

    def _bind_board_input(self):
        """Wheel events are read on the whole window and passed on only when the
        pointer is over the board, so they work on Windows, where the wheel goes to
        the focused window, and on Linux."""
        self.root.bind("<MouseWheel>", self._on_wheel_anywhere, add="+")
        self.root.bind("<Button-4>", self._on_wheel_anywhere, add="+")
        self.root.bind("<Button-5>", self._on_wheel_anywhere, add="+")
        cv = self.board
        cv.bind("<ButtonPress-1>", lambda e: cv.scan_mark(e.x, e.y))
        cv.bind("<B1-Motion>", lambda e: cv.scan_dragto(e.x, e.y, gain=1))
        cv.bind("<Double-Button-1>", lambda e: self.zoom_fit())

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
        if not self.exact:
            self._build_tree(inner)
            self._build_search(inner)
        self._build_solver(inner)
        self._build_shelters(inner)

    def _build_totals(self, inner):
        totals = self._card(inner, f"Totals, {len(self.problem.vehicles)} van(s)")
        grid = tk.Frame(totals, bg=PANEL)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        f = self.final
        total_label = "Optimal total cost" if self.exact else "Total cost"
        items = (("Vehicle distance", f"{f.distance:.1f}"),
                 ("Severity delay", f"{f.severity_delay:.1f}"),
                 ("Overflow", f"{f.overflow_count}"),
                 (total_label, f"{f.total:.1f}"))
        for i, (caption, value) in enumerate(items):
            chip = tk.Frame(grid, bg=PANEL_HI)
            chip.grid(row=i // 2, column=i % 2, sticky="nsew",
                      padx=(0 if i % 2 == 0 else 6, 0),
                      pady=(0 if i < 2 else 6, 0))
            tk.Label(chip, text=value, font=display_font(16),
                     fg=ACCENT if caption == total_label else TEXT,
                     bg=PANEL_HI).pack(anchor="w", padx=12, pady=(10, 0))
            tk.Label(chip, text=caption, font=body_font(9), fg=MUTED,
                     bg=PANEL_HI).pack(anchor="w", padx=12, pady=(0, 10))

    def _build_now(self, inner):
        now = self._card(inner, "Now")
        self.now_step = tk.Label(now, text="", font=body_font(11, "bold"), fg=TEXT,
                                 bg=PANEL, anchor="w")
        self.now_step.pack(fill="x")

        # The blocks share one grid cell, so the cell is as tall as the tallest of
        # them and switching phase never changes the card's height.
        stack = tk.Frame(now, bg=PANEL)
        stack.pack(fill="x", pady=(8, 0))
        stack.columnconfigure(0, weight=1)

        self.now_assign = tk.Frame(stack, bg=PANEL)
        self.now_assign.grid(row=0, column=0, sticky="nsew")
        rows = ("Shown on map",) if self.final_assignment_only else (
            "Shown on map", "Trace events", "Tries", "Undone")
        self._a = self._kv_rows(self.now_assign, rows + self.assignment_metrics)

        self.now_search = tk.Frame(stack, bg=PANEL)
        self.now_search.grid(row=0, column=0, sticky="nsew")
        self._s_now = self._kv_rows(self.now_search,
                                    ("Evaluations", "Best cost", "Restarts begun"))

        self.now_route = tk.Frame(stack, bg=PANEL)
        self.now_route.grid(row=0, column=0, sticky="nsew")
        self._build_now_route(self.now_route)

        box = FixedBox(now, NOW_NOTE_PX, PANEL)
        box.pack(fill="x", pady=(10, 0))
        self.now_note = tk.Label(box, text="", font=body_font(10), fg=MUTED, bg=PANEL,
                                 anchor="nw", justify="left", wraplength=SIDE_PX - 100)
        self.now_note.pack(anchor="nw", fill="x")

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

    def _build_tree(self, inner):
        tree = self.tree
        card = self._card(inner, "Search tree")
        if not self.has_trace:
            note = "No assignment trace was supplied, so there is no search to draw."
        elif tree.tries == 0:
            note = ("Greedy makes one placement per animal, so the tree is a single path. "
                    "It turns green once every animal is placed.")
        else:
            note = ("Each dot is one placement the solver tried. Columns are search depth. "
                    "The orange branch is being explored, grey branches were undone, and "
                    "the green path leads to the best complete assignment shown.")
        if tree.sampled:
            note = ("Selected branches show the opening steps, examples of pruning, "
                    "and the paths to improved assignments. Green links trace the latest best.")
        if tree.truncated:
            note += f" The tree reached its display limit at event {tree.cut_pos:,}."

        box = FixedBox(card, TREE_NOTE_PX, PANEL)
        box.pack(fill="x", pady=(0, 10))
        tk.Label(box, text=note, font=body_font(9), fg=MUTED, bg=PANEL, anchor="nw",
                 justify="left", wraplength=SIDE_PX - 90).pack(anchor="nw", fill="x")
        self._tree_totals = None
        if tree.sampled:
            self._tree_totals = tk.Label(box, text="", font=body_font(9, "bold"), fg=TEXT,
                                         bg=PANEL, anchor="nw", justify="left",
                                         wraplength=SIDE_PX - 90)
            self._tree_totals.pack(fill="x", pady=(5, 0))

        # A one-pixel frame around the tree keeps its edge crisp against the panel
        frame = tk.Frame(card, bg=BORDER)
        frame.pack(anchor="w")
        canvas = tk.Canvas(frame, width=TREE_W, height=TREE_H, bg=TRACK,
                           highlightthickness=0, bd=0)
        canvas.pack(padx=1, pady=1)
        self.tree_view = TreeCanvas(canvas, tree, TREE_COLORS, TREE_W, TREE_H,
                                    label_font=body_font(8, "bold"))

        # Dot legend: each sample is drawn the way TreeCanvas draws the dot
        tk.Label(card, text="Dots", font=body_font(9, "bold"), fg=FAINT, bg=PANEL,
                 anchor="w").pack(fill="x", pady=(12, 4))
        dots = tk.Frame(card, bg=PANEL)
        dots.pack(fill="x")
        dots.columnconfigure(0, weight=1)
        dots.columnconfigure(1, weight=1)
        for i, (_key, text, color, hollow) in enumerate(TREE_DOT_LEGEND):
            item = tk.Frame(dots, bg=PANEL)
            item.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 12), pady=2)
            icon = tk.Canvas(item, width=14, height=14, bg=PANEL, highlightthickness=0)
            icon.pack(side="left")
            if hollow:
                icon.create_oval(3, 3, 11, 11, fill=PANEL, outline=color, width=2)
            else:
                icon.create_oval(3, 3, 11, 11, fill=color, outline="")
            tk.Label(item, text=text, font=body_font(9), fg=MUTED,
                     bg=PANEL).pack(side="left", padx=(6, 0))

        # Link legend: each sample has the colour and width TreeCanvas uses
        tk.Label(card, text="Links", font=body_font(9, "bold"), fg=FAINT, bg=PANEL,
                 anchor="w").pack(fill="x", pady=(12, 4))
        lines = tk.Frame(card, bg=PANEL)
        lines.pack(fill="x")
        lines.columnconfigure(0, weight=1)
        lines.columnconfigure(1, weight=1)
        for i, (_key, text, color, width) in enumerate(TREE_LINE_LEGEND):
            item = tk.Frame(lines, bg=PANEL)
            item.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 12), pady=2)
            icon = tk.Canvas(item, width=26, height=12, bg=PANEL, highlightthickness=0)
            icon.pack(side="left")
            icon.create_line(2, 6, 24, 6, fill=color, width=width, capstyle="round")
            tk.Label(item, text=text, font=body_font(9), fg=MUTED,
                     bg=PANEL).pack(side="left", padx=(6, 0))

        self._tree_kv = self._kv_rows(card, ["Tries drawn", "Dead ends", "Pruned by bound",
                                             "Refused", "Complete assignments",
                                             "Deepest level"])
        self._set_tree_counts(self.tree_view.show(0))

    def _set_tree_counts(self, counts):
        values = {"Tries drawn": counts["tries"], "Dead ends": counts["dead"],
                  "Pruned by bound": counts["pruned"], "Refused": counts["rejected"],
                  "Complete assignments": counts["solutions"],
                  "Deepest level": counts["deepest"]}
        for key, value in values.items():
            self._tree_kv[key].config(text=f"{value:,}")

    def _show_tree_at(self, pos, frame=None):
        if self.tree_view is None:
            return
        self._set_tree_counts(self.tree_view.show(pos))
        if self._tree_totals is not None and frame is not None:
            text = (f"All branches\n{frame['tries']:,} tries  \u00b7  {frame['pruned']:,} pruned  \u00b7  "
                    f"{frame['solutions']:,} best solutions")
            if text != self._tree_totals.cget("text"):
                self._tree_totals.config(text=text)

    def _build_search(self, inner):
        """The route-search card: a chart of every evaluation, the move table and totals."""
        card = self._card(inner, "Route search")
        if not self.route_trace:
            if self.route_method == "greedy":
                text = "Greedy routing makes no search, so there is no graph to draw."
            else:
                text = "No routing search was recorded for this run."
            tk.Label(card, text=text, font=body_font(9), fg=MUTED, bg=PANEL, anchor="w",
                     justify="left", wraplength=SIDE_PX - 90).pack(fill="x")
            return

        caption = ("Each point is one cost evaluation, in the order the search made them. "
                   "Blue: starts. Green: lower cost. Amber: worse but accepted. Grey: rejected. "
                   "Dashed lines mark restarts; the orange line is the best cost so far.")
        tk.Label(card, text=caption, font=body_font(9), fg=MUTED, bg=PANEL, anchor="w",
                 justify="left", wraplength=SIDE_PX - 90).pack(fill="x", pady=(0, 8))
        self._search_chart = RouteChart(card, self.route_trace, height=220,
                                        colors=CHART_COLORS, font=body_font(8))
        self._search_chart.pack(fill="x")

        legend = tk.Frame(card, bg=PANEL)
        legend.pack(fill="x", pady=(8, 6))
        for i, (name, color) in enumerate(route_legend()):
            item = tk.Frame(legend, bg=PANEL)
            item.grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 10), pady=1)
            swatch = tk.Frame(item, bg=color, width=9, height=9)
            swatch.pack(side="left")
            swatch.pack_propagate(False)
            tk.Label(item, text=name, font=body_font(8), fg=MUTED, bg=PANEL).pack(
                side="left", padx=(5, 0))

        self._move_table = MoveTable(card, bg=PANEL, fg=TEXT, muted=MUTED,
                                     font_head=body_font(8, "bold"),
                                     font_body=body_font(9))
        self._move_table.pack(fill="x", pady=(8, 6))
        self._search_kv = self._kv_rows(card, ["Evaluations", "Best cost", "Restarts begun",
                                               "Improved", "Worse accepted", "Rejected"])
        self._apply_search(0)

    def _apply_search(self, upto):
        """Shows the search up to `upto` evaluations. Returns the running totals."""
        if self._search_chart is None:
            return None
        summary = self._search_chart.show(upto)
        best = summary["best"]
        values = {
            "Evaluations": f"{summary['evaluations']:,} of {self.route_total:,}",
            "Best cost": "-" if best is None else f"{best:,.1f}",
            "Restarts begun": f"{summary['restarts']:,}",
            "Improved": f"{summary['improved']:,}",
            "Worse accepted": f"{summary['worse']:,}",
            "Rejected": f"{summary['rejected']:,}",
        }
        for key, text in values.items():
            self._search_kv[key].config(text=text)
        self._move_table.show(summary["moves"])
        return summary

    def _build_solver(self, inner):
        solver = self._card(inner, "Solver statistics")
        if self.exact:
            self._stat_block(solver, "Exact benchmark", "Joint shelter assignment and vehicle routes",
                             [("Search completed in", _fmt_time(self.routing_stats.get("runtime")))])
            return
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
        if r.get("seed") is not None and r.get("method") != "greedy":
            route_rows.insert(0, ("Search seed", str(r["seed"])))
        right = tk.Frame(cols, bg=PANEL)
        right.grid(row=0, column=1, sticky="nw")
        self._stat_block(right, "Routing",
                         ROUTING_TITLES.get(r.get("method"), "Routing search"),
                         route_rows)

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

            # The load bar is one background and one fill item, updated in place
            bar = tk.Canvas(table, width=BAR_W, height=8, bg=PANEL, highlightthickness=0)
            bar.grid(row=row_index, column=2, padx=(0, 8), pady=3)
            bar.create_rectangle(0, 0, BAR_W, 8, fill=TRACK, outline="")
            fill_item = bar.create_rectangle(0, 0, 0, 8, fill=GOOD, outline="",
                                             state="hidden")
            count = tk.Label(table, text="0", font=body_font(10, "bold"), fg=TEXT,
                             bg=PANEL, width=7, anchor="e")
            count.grid(row=row_index, column=3, sticky="e", pady=3)
            self._shelter_rows[sid] = (bar, fill_item, count)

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
        """Works out the Fit size for the board, then applies the zoom the user
        has chosen (or Fit) and draws the board."""
        cv = self.board
        cw, ch = cv.winfo_width(), cv.winfo_height()
        if cw < 80 or ch < 80:
            return
        fit = fit_cell_for(cw, ch, self.cols, self.rows, self.viz.cell_limit)
        self.fit_cell = fit
        if self.zoom_cell is None:
            target = fit
        else:
            target = max(fit, min(zoom_max_cell(fit), self.zoom_cell))
        self._apply_cell(target, None, cw, ch)

    # ----- zoom -----

    def zoom_in(self):
        self._zoom_step(1)

    def zoom_out(self):
        self._zoom_step(-1)

    def zoom_fit(self):
        if self.fit_cell is not None:
            self._set_cell(self.fit_cell, None)

    def _zoom_step(self, direction, anchor=None):
        if self.fit_cell is None:
            return
        new = step_cell(self.cell, direction, self.fit_cell, zoom_max_cell(self.fit_cell))
        self._set_cell(new, anchor)

    def _set_cell(self, new, anchor):
        """Changes the cell size, keeping the map point under `anchor` (a position
        on the board) in place. With no anchor, the centre of the board is kept."""
        if self.fit_cell is None or new == self.cell:
            return
        cw, ch = self.board.winfo_width(), self.board.winfo_height()
        if cw < 80 or ch < 80:
            return
        self._apply_cell(new, anchor, cw, ch)

    def _apply_cell(self, new, anchor, cw, ch):
        """Sets the cell size and lays the board out again. The map point under the
        anchor stays under it, as far as the scrolling allows. The board is then
        redrawn and the current frame is shown again."""
        cv = self.board
        keep = None
        if self._laid_out:
            ax, ay = (cw / 2, ch / 2) if anchor is None else anchor
            keep = ((cv.canvasx(ax) - self.ox) / self.cell,
                    (cv.canvasy(ay) - self.oy) / self.cell, ax, ay)

        self.cell = new
        self.zoom_cell = None if new <= self.fit_cell else new
        self._place_board(cw, ch)

        if keep is not None:
            u, v, ax, ay = keep
            left = anchored_scroll(self.ox, self.cell, u, ax, cw, self._scroll_w)
            top = anchored_scroll(self.oy, self.cell, v, ay, ch, self._scroll_h)
            self._move_view(left, top)
        self._laid_out = True

        self._draw_board_items()
        if self.index is not None:
            self._render(self.index)
        self._update_zoom_label()

    def _place_board(self, cw, ch):
        """Sets the map origin and the scrollable area for the current cell size."""
        ox, oy, width, height = board_layout(cw, ch, self.cols, self.rows, self.cell)
        self.ox, self.oy = ox, oy
        self._scroll_w, self._scroll_h = width, height
        cv = self.board
        cv.configure(scrollregion=(0, 0, width, height))
        scrollable = width > cw or height > ch
        cv.configure(cursor="fleur" if scrollable else "arrow")

    def _move_view(self, left, top):
        cv = self.board
        cv.xview_moveto(left / self._scroll_w if self._scroll_w else 0.0)
        cv.yview_moveto(top / self._scroll_h if self._scroll_h else 0.0)

    def _update_zoom_label(self):
        if self.zoom_label is None or self.fit_cell is None:
            return
        pct = round(100 * self.cell / self.fit_cell)
        self.zoom_label.config(text=f"{pct} %")

    def _on_wheel_anywhere(self, event):
        """Mouse wheel over the board zooms around the pointer. Shift + wheel pans
        sideways. Wheel events elsewhere are left to the side panel."""
        cv = self.board
        try:
            widget = self.root.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        if widget is not cv or self.fit_cell is None:
            return
        up = event.num == 4 or getattr(event, "delta", 0) > 0
        if event.state & 0x0001:
            cv.xview_scroll(-1 if up else 1, "units")
            return
        anchor = (event.x_root - cv.winfo_rootx(), event.y_root - cv.winfo_rooty())
        self._zoom_step(1 if up else -1, anchor)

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
        # stands out where it crosses others. Shown only in the delivery phase.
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
        # Widths and dash come from link_pens(), the same source the legend uses.
        # Each link is a light outline with a line on top. The halos are drawn
        # first, so no link is covered by another link's outline.
        link_w = max(2, round(cell * 0.08))
        pens = link_pens(link_w)
        self.link_items = {}
        self._link_halos = {}
        for a in self.needing:
            self._link_halos[a.id] = cv.create_line(
                0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=LINK_HALO,
                width=pens["assigned"]["halo"], capstyle="round", state="hidden",
                tags=(f"link{a.id}",))
        self._try_halo = cv.create_line(
            0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12, fill=LINK_HALO,
            width=pens["trying"]["halo"], capstyle="round", state="hidden", tags=("trying",))
        for a in self.needing:
            self.link_items[a.id] = cv.create_line(
                0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12,
                fill=pens["assigned"]["fill"], width=pens["assigned"]["line"],
                capstyle="round", state="hidden", tags=(f"link{a.id}",))
        self.try_item = cv.create_line(
            0, 0, 0, 0, 0, 0, smooth=True, splinesteps=12,
            fill=pens["trying"]["fill"], width=pens["trying"]["line"],
            dash=pens["trying"]["dash"], capstyle="round", state="hidden", tags=("trying",))

        # Shelters: a house icon, with a count badge on its top-right corner.
        # No names are drawn on the map; the Shelters table lists them.
        house_s = HOUSE_FIT * cell
        badge_r = max(6.0, BADGE_FIT * cell)
        show_badges = cell >= 14
        badge_font = body_font(max(7, min(13, int(cell * 0.22))), "bold")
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
            text = cv.create_text(bx, by, text="0", fill=CHIP_EMPTY_TEXT, font=badge_font)
            self._badges[s.id] = (oval, text)

        # Base star
        bcx, bcy = self._center(self.problem.map_instance.base_node)
        draw_star(cv, bcx, bcy, BASE_FIT * cell, BASE_FILL)

        # Animals (hidden once picked up in the delivery phase). Same paw as the launcher.
        paw_s = PAW_FIT * cell
        self.animal_tags = {}
        for a in self.needing:
            cx, cy = self._center(a.node)
            tag = f"animal{a.id}"
            draw_paw(cv, cx, cy, paw_s, SPECIES_COLORS.get(a.species, MUTED), tag)
            self.animal_tags[a.id] = tag

        # Vans, created at the base and hidden until they are needed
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

        for sid, (bar, fill_item, count) in self._shelter_rows.items():
            n = counts.get(sid, 0)
            cap = self.capacity.get(sid)
            count.config(text=f"{n}/{cap}" if cap is not None else str(n))
            if cap is None:
                shown, color, width = n > 0, OVERFLOW_FILL, BAR_W
            elif cap > 0 and n > 0:
                shown = True
                color = FULL if n >= cap else GOOD
                width = BAR_W * min(1.0, n / cap)
            else:
                shown, color, width = False, GOOD, 0
            if shown:
                bar.coords(fill_item, 0, 0, width, 8)
                bar.itemconfigure(fill_item, fill=color, state="normal")
            else:
                bar.itemconfigure(fill_item, state="hidden")

    def _draw_progress(self):
        bar = self.progress
        width = bar.winfo_width()
        if width < 2:
            return
        bar.coords(self._prog_bg, 0, 0, width, 4)
        if self._progress_frac > 0:
            bar.coords(self._prog_fill, 0, 0, width * self._progress_frac, 4)
            bar.itemconfigure(self._prog_fill, state="normal")
        else:
            bar.itemconfigure(self._prog_fill, state="hidden")

    def _set_phase(self, phase):
        if phase == self._phase_shown:
            return
        self._phase_shown = phase
        pills = ((self.pill_assign, 0), (self.pill_search, 1), (self.pill_route, 2))
        for pill, index in pills:
            active = index == phase
            pill.config(bg=ACCENT if active else PANEL_HI,
                        fg=ACCENT_INK if active else MUTED)
        # Raising a block shows it; all blocks already occupy the same space
        (self.now_assign, self.now_search, self.now_route)[phase].tkraise()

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
        search_end = self.n_assign + self.n_search
        if index < self.n_assign:
            self._render_assignment(index)
            self._set_phase(0)
        elif index < search_end:
            self._render_search(index - self.n_assign)
            self._set_phase(1)
        else:
            self._render_routing(index - search_end)
            self._set_phase(2)
        self._progress_frac = (index + 1) / self.n_frames
        self._draw_progress()
        self._render_state_labels()

    def _render_assignment(self, index):
        st = self.states[index]
        self._show_tree_at(st["pos"], st)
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

        mode = st["mode"]
        note = st["note"]
        if mode == "final":
            title = "Optimal rescue plan" if self.exact else "Final shelter assignment"
            if self.exact:
                note = "The complete search found the lowest weighted rescue cost."
            if self.n_search:
                note += " Route search starts next."
            elif self.n_route:
                note += " Deliveries start next."
        elif mode == "solution":
            title = ("First complete assignment" if st["solutions"] == 1
                     else f"Improved assignment #{st['solutions']:,}")
        elif mode == "summary":
            title = "Search summary"
        else:
            title = "Assignment replay"
        if st["span"] > 1:
            first = st["pos"] - st["span"] + 1
            note = f"Events {first:,} to {st['pos']:,} grouped.\n{note}"

        self.now_step.config(text=title)
        self._a["Shown on map"].config(text=f"{len(st['committed'])} of {len(self.needing)}")
        if not self.final_assignment_only:
            self._a["Trace events"].config(text=f"{st['pos']:,} of {self.tree.total_records:,}")
            self._a["Tries"].config(text=f"{st['tries']:,}")
            self._a["Undone"].config(text=f"{st['undone']:,}")
        best = st["best"]
        overflow_label, distance_label = self.assignment_metrics
        self._a[overflow_label].config(text="-" if best is None else f"{best[0]:,}")
        self._a[distance_label].config(text="-" if best is None else f"{best[1]:,.1f}")
        self.now_note.config(text=note)

    def _render_search(self, index):
        """Route search: the assignment stays on the map, the vans wait at the base,
        and the chart fills in one batch of evaluations per frame."""
        summary = self._apply_search(self.search_frames[index])
        self._show_search_board()
        finished = index >= self.n_search - 1
        self.now_step.config(text="Route search")
        self._s_now["Evaluations"].config(
            text=f"{summary['evaluations']:,} of {self.route_total:,}")
        best = summary["best"]
        self._s_now["Best cost"].config(text="-" if best is None else f"{best:,.1f}")
        self._s_now["Restarts begun"].config(text=f"{summary['restarts']:,}")
        if finished:
            note = "Search finished. The best routes found are used for the deliveries."
        else:
            note = SEARCH_NOTES.get(self.route_method, "")
        self.now_note.config(text=note)

    def _show_search_board(self):
        """Search phase: animals waiting, assignment links shown, vans parked at the base."""
        cv = self.board
        self._show_routing_items(False)
        bcx, bcy = self._center(self.problem.map_instance.base_node)
        for van in self.vans:
            van.place(bcx, bcy)
            cv.itemconfigure(van.tag, state="normal")
        for tag in self.animal_tags.values():
            cv.itemconfigure(tag, state="normal")
        for aid in self.link_items:
            sid = self.solution.assignment[aid]
            self._set_link(self._link_halos[aid], self.link_items[aid],
                           self.problem.animal_map[aid].node, self.problem.shelter_map[sid].node)
            cv.itemconfigure(f"link{aid}", state="normal")
        cv.itemconfigure("trying", state="hidden")
        counts = {}
        for sid in self.solution.assignment.values():
            counts[sid] = counts.get(sid, 0) + 1
        self._set_counts(counts)

    def _render_routing(self, index):
        cv = self.board
        self._show_tree_at(self.tree.total_records, self.states[-1] if self.states else None)
        self._apply_search(self.route_total)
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

        self.now_step.config(text=f"Delivery step {index + 1} of {self.n_route}")
        self._r_delivered.config(text=f"{len(delivered_all)} of {len(self.needing)}")
        if index >= self.n_route - 1:
            note = "All routes complete. Press R to replay, or any other key to close."
        else:
            note = "Vans drive their routes and drop each animal at its shelter."
        self.now_note.config(text=note)

    # ----- playback -----

    def _playback_delay(self):
        if self.index is not None and self.index < self.n_assign:
            mode = self.states[self.index]["mode"]
            if mode == "solution":
                return max(self.delay_ms, ASSIGN_SOLUTION_MS)
            if mode == "final":
                return max(self.delay_ms, ASSIGN_FINAL_MS)
        return self.delay_ms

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
            if self.last_step is None or (now - self.last_step) * 1000.0 >= self._playback_delay():
                nxt = 0 if self.index is None else self.index + 1
                self._render(nxt)
                self.last_step = time.perf_counter()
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
        self.last_step = None if self.index is None else time.perf_counter()
        self._render_state_labels()

    def restart(self):
        self.finished = False
        self.paused = False
        self.last_step = None
        if self.n_frames and self.try_item is not None:
            self._render(0)
            self.last_step = time.perf_counter()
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
        elif key in ZOOM_IN_KEYS:
            self.zoom_in()
        elif key in ZOOM_OUT_KEYS:
            self.zoom_out()
        elif key in FIT_KEYS:
            self.zoom_fit()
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
                 assign_max_frames=ASSIGN_MAX_FRAMES, start="maximized",
                 route_max_frames=ROUTE_MAX_FRAMES):
        """cell_size: the largest size of a map cell at Fit, in inches. None means
                      no limit: the map fills the board. Zoom can go past it.
        show_paths: draw each vehicle's full route line along the stored paths.
        interval: starting milliseconds between frames; the slider changes it.
        assign_max_frames: target limit for ordinary assignment replay frames.
                           Short traces show every event. All improving complete
                           assignments are shown, even past the frame target.
        start: "maximized" (default), "window" for an ordinary sized window, or
               "fullscreen" for borderless fullscreen. F11 toggles fullscreen.
        route_max_frames: target number of frames for the route-search phase."""
        if start not in ("maximized", "window", "fullscreen"):
            raise ValueError(f"unknown start mode {start!r}")
        self.cell_size = cell_size
        self.cell_limit = (None if cell_size is None
                           else max(MIN_CELL_PX, int(round(cell_size * PX_PER_INCH))))
        self.show_paths = show_paths
        self.interval = interval
        self.assign_max_frames = assign_max_frames
        self.route_max_frames = route_max_frames
        self.start = start
        self.frame_count = 0
        self._path_cache = None

    def _path_matrix(self, problem):
        if self._path_cache is None or self._path_cache[0] is not problem:
            self._path_cache = (problem, build_path_matrix(problem))
        return self._path_cache[1]

    def animate(self, problem, solution, assignment_trace=None,
                assignment_label="Assignment", assignment_stats=None,
                routing_stats=None, dist=None, *, parent=None, paths=None,
                show_assignment=False):
        """Builds the window for one run and returns it. Call mainloop() on the
        result to play the animation. The window must stay referenced while it runs.

        Phase 1 replays assignment_trace (from csp.py) when one is given. Phase 2
        replays the routing search from routing_stats["trace"] (from search.py).
        Phase 3 plays the vehicle routes. assignment_label names the method in the
        header. assignment_stats holds the assignment's numbers (nodes, backtracks,
        runtime). routing_stats holds the routing search's numbers (evaluations,
        runtime, start_cost, final_cost, trace). dist is the distance matrix; it is
        computed here only when not supplied. With a parent, the replay shares the
        parent's Tk event loop. Pass saved paths to replay a computed plan directly."""
        if dist is None:
            dist = build_distance_matrix(problem)
        return _Window(self, problem, solution, dist, assignment_trace,
                       assignment_label, assignment_stats, routing_stats,
                       parent=parent, paths=paths, show_assignment=show_assignment)


def _run_exact_with_progress(problem, dist):
    """Run the bounded benchmark while Tk stays responsive to cancellation."""
    cancelled = threading.Event()
    results = queue.SimpleQueue()
    response = []
    progress = tk.Tk()
    progress.title("Exact benchmark")
    progress.configure(bg=PANEL, padx=24, pady=20)
    progress.resizable(False, False)
    tk.Label(progress, text="Searching for the optimal rescue plan", bg=PANEL, fg=TEXT,
             font=display_font(15)).pack(anchor="w")
    elapsed = tk.Label(progress, text="", bg=PANEL, fg=MUTED, font=body_font(10))
    elapsed.pack(anchor="w", pady=(8, 14))

    def cancel(_event=None):
        cancelled.set()
        progress.quit()

    tk.Button(progress, text="Cancel", command=cancel).pack(anchor="e")
    progress.protocol("WM_DELETE_WINDOW", cancel)
    progress.bind("<Escape>", cancel)
    started = time.perf_counter()

    def search():
        try:
            solution = solve_exact(problem, dist, time_limit=EXACT_DEMO_SECONDS,
                                   should_cancel=cancelled.is_set)
        except Exception as error:
            results.put(error)
        else:
            results.put((solution, time.perf_counter() - started))

    def poll():
        nonlocal poll_id
        poll_id = None
        try:
            result = results.get_nowait()
        except queue.Empty:
            elapsed.config(text=f"{time.perf_counter() - started:.1f} s elapsed "
                                f"\u00b7 {EXACT_DEMO_SECONDS:g} s search limit")
            poll_id = progress.after(50, poll)
        else:
            response.append(result)
            progress.quit()

    threading.Thread(target=search, daemon=True).start()
    poll_id = progress.after(0, poll)
    try:
        progress.mainloop()
        if cancelled.is_set():
            return None
        result = response[0]
        if isinstance(result, ExactSearchStopped):
            messagebox.showwarning(
                "Exact benchmark stopped",
                f"{result}\n\nTry fewer animals or vans, or choose Greedy, Hill, or Anneal.",
                parent=progress,
            )
            return None
        if isinstance(result, Exception):
            messagebox.showerror("Exact benchmark failed", str(result), parent=progress)
            raise result
        return result
    finally:
        if poll_id is not None:
            progress.after_cancel(poll_id)
        progress.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate the animal rescue plan.")
    add = parser.add_argument
    add("--map-size", type=int, default=DEFAULT_RUN["map_size"], choices=(5, 25, 30))
    add("--seed", type=int, default=DEFAULT_RUN["seed"],
        help="instance seed: map layout, animals, species, shelters")
    add("--search-seed", type=int, default=None,
        help="routing search seed (default: the instance seed)")
    add("--animals", type=int, default=DEFAULT_RUN["animals"],
        help="ignored when --species-counts is given")
    add("--species-counts", default=None, help="dog,cat,bird counts, e.g. 3,2,1")
    add("--severity-range", default="1,3", help="lowest,highest severity, e.g. 2,5")
    add("--vehicles", type=int, default=DEFAULT_RUN["vehicles"])
    add("--van-capacities", default=str(DEFAULT_RUN["van_capacities"]),
        help="one number for every van, or one per van, e.g. 3 or 3,2,2")
    add("--shelter-caps", nargs="*", default=[], metavar="ID:DOG,CAT,BIRD",
        help="per-shelter capacities, e.g. 0:2,-,1 (- keeps the generated value)")
    add("--assignment", choices=("csp", "greedy"), default=DEFAULT_RUN["assignment"])
    add("--routing", "--plan-method", choices=PLAN_METHODS, default=DEFAULT_RUN["routing"],
        help="planning method. Exact chooses both shelters and vehicle routes")
    add("--w-dist", type=float, default=DEFAULT_RUN["w_dist"])
    add("--w-sev", type=float, default=DEFAULT_RUN["w_sev"])
    add("--w-over", type=float, default=DEFAULT_RUN["w_over"])
    add("--pickup-time", type=float, default=DEFAULT_RUN["pickup_time"])
    add("--drop-time", type=float, default=DEFAULT_RUN["drop_time"])
    add("--restarts", type=int, default=DEFAULT_RUN["restarts"])
    add("--perturb-moves", type=int, default=DEFAULT_RUN["perturb_moves"])
    add("--iterations", type=int, default=DEFAULT_RUN["iterations"])
    add("--start-temp", type=float, default=DEFAULT_RUN["start_temp"])
    add("--end-temp", type=float, default=DEFAULT_RUN["end_temp"])
    add("--neighbour-tries", type=int, default=DEFAULT_RUN["neighbour_max_tries"])
    add("--transfer-tries", type=int, default=DEFAULT_RUN["transfer_max_tries"])
    add("--cell-size", type=float, default=None,
        help="largest inches per map cell at Fit; by default the map fills the board. "
             "Zoom can go past it.")
    add("--no-paths", action="store_true", help="hide the full vehicle route lines")
    add("--interval", type=int, default=150,
        help="starting milliseconds between frames (the slider changes it)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--window", action="store_true",
                      help="start as an ordinary window at its natural size")
    mode.add_argument("--fullscreen", action="store_true",
                      help="start in fullscreen (F11 toggles it either way)")
    args = parser.parse_args()

    try:
        counts = parse_int_list(args.species_counts) if args.species_counts else None
        opts = run_options(
            map_size=args.map_size, seed=args.seed, search_seed=args.search_seed,
            animals=sum(counts) if counts is not None else args.animals,
            species_counts=counts,
            severity_range=parse_pair(args.severity_range),
            vehicles=args.vehicles,
            van_capacities=parse_van_capacities(args.van_capacities),
            shelter_capacities=parse_shelter_caps(args.shelter_caps),
            assignment=args.assignment, routing=args.routing,
            w_dist=args.w_dist, w_sev=args.w_sev, w_over=args.w_over,
            pickup_time=args.pickup_time, drop_time=args.drop_time,
            restarts=args.restarts, perturb_moves=args.perturb_moves,
            iterations=args.iterations, start_temp=args.start_temp, end_temp=args.end_temp,
            neighbour_max_tries=args.neighbour_tries, transfer_max_tries=args.transfer_tries)
        problem, dist = build_run(opts)
    except ValueError as err:
        parser.error(str(err))

    if args.window:
        start = "window"
    elif args.fullscreen:
        start = "fullscreen"
    else:
        start = "maximized"

    trace = []
    if opts["routing"] == EXACT:
        result = _run_exact_with_progress(problem, dist)
        if result is None:
            sys.exit(0)
        solution, runtime = result
        label = "Exact benchmark"
        assign_stats = {}
        routing_stats = {"method": EXACT, "runtime": runtime}
    else:
        try:
            assignment, label, assign_stats = run_assignment(problem, dist, opts["assignment"], trace)
        except ValueError as error:
            print(error)
            sys.exit(1)

        solution, routing_stats = run_routing(problem, dist, assignment, opts)

    viz = Visualizer(cell_size=args.cell_size, show_paths=not args.no_paths,
                     interval=args.interval, start=start)
    window = viz.animate(problem, solution, assignment_trace=trace,
                         assignment_label=label, assignment_stats=assign_stats,
                         routing_stats=routing_stats, dist=dist)
    window.mainloop()