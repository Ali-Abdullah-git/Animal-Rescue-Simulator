# Animal Rescue Planner - launcher with Planner and Compare tabs
"""
Animal Rescue Planner - launcher.

Left: the settings panel. Right: a preview of the map for the current settings,
with counts and the legend. Press Run, or Enter, to open the visualizer in its
own window.

Compare runs
  * Select the Compare runs tab, or press Ctrl+M. Choose what to compare, then
    press Run comparison. Each comparison opens in its own report window, the
    same way Run opens the visualizer.
  * Run python launcher.py --compare to start on the Compare runs tab.

Presets
  * Save the current settings under a name. Every setting is stored, including
    the restart count, perturbation moves, iterations, search seeds and the
    display options.
  * Presets are JSON files in the presets/ folder next to this file, so they
    survive closing the launcher. Click a preset to load it, then press Run.
  * Import and Export move a preset to or from any other file.
  * Recent runs are saved to recent_runs.json, so they survive a restart too.

Settings rules
  * Every setting is held in one dictionary. Controls are created once and are
    updated in place; they never get destroyed and rebuilt during use.
  * Any number can be typed: click the value. Shift + click steps by ten.
  * A stepper at its limit dims the arm that cannot move.
  * Settings that belong together are edited together: the van count with its
    capacities, the species counts with the animal total, the shelter grid with
    its bulk row, the two severity limits with each other.
  * Only the physical limits are enforced: animals cannot exceed the road cells
    of the map, and the species counts must fit inside that total.

Run with:  python launcher.py
"""

import argparse
import copy
import json
import math
import multiprocessing
import os
import random
import re
import subprocess
import sys
import tkinter as tk
import tkinter.font as tkfont
from collections import deque
from datetime import datetime
from functools import lru_cache
from tkinter import filedialog, messagebox

from interfaces import Map, ROAD, ROUGH_ROAD, WALL, BASE, SHELTER, OVERFLOW
from experiments import EXACT
from instance import load_grid, reachable_from
from icons import SPECIES_COLORS, draw_paw, draw_house, draw_star
from visualize import (DEFAULT_RUN, MAX_VEHICLES, PLAN_METHODS, SPECIES, VEHICLE_COLORS,
                       EXACT_DEMO_SCOPE, EXACT_DEMO_SECONDS, build_instance, exact_run_error,
                       opts_to_argv, run_options, van_capacity_list, validate_run_options)
from compare import ComparisonJob, ComparisonSetup, ComparisonWindow

HERE = os.path.dirname(os.path.abspath(__file__))
VISUALIZER = os.path.join(HERE, "visualize.py")

# Presets and recent runs are stored as JSON files next to this launcher
PRESET_DIR = os.path.join(HERE, "presets")
RECENT_FILE = os.path.join(HERE, "recent_runs.json")
PRESET_FORMAT = "animal-rescue-preset"
PRESET_VERSION = 1
PRESET_NAME_MAX = 40
PRESET_FILETYPES = (("Preset files", "*.json"), ("All files", "*.*"))

# Severity is a delay weight on this fixed scale. The generator draws 1 to 3 by
# default. Every severity control in this window uses these limits.
SEVERITY_MIN = 1
SEVERITY_MAX = 5

MIN_WINDOW = (1000, 660)
HISTORY_LIMIT = 5
LEFT_WIDTH = 372                # settings column
BOARD_INSET = 22                # room around the map inside the preview
BOARD_FRAME = 8                 # thickness of the dark frame around the map
MAX_CELL_PX = 96                # keeps small maps from looking oversized
PREVIEW_DEBOUNCE_MS = 30        # resizing the preview redraws once the drag settles
VAN_CAP_MAX = 999               # upper limit for a van's capacity
SHELTER_CAP_MAX = 9999          # upper limit for one species at one shelter
SEED_MAX = 10 ** 9              # upper limit for a seed read from a preset
INTERVAL_MIN, INTERVAL_MAX, INTERVAL_STEP = 20, 3000, 10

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
BLUE = "#8fb8ff"
OK = "#3fd29a"
WARN = "#ffb547"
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

LEGEND_ITEMS = (
    ("road", "Road"), ("rough", "Rough road"), ("wall", "Wall"),
    ("base", "Base"), ("shelter", "Shelter"), ("overflow", "Overflow"),
    ("dog", "Dog"), ("cat", "Cat"), ("bird", "Bird"),
)

# ---- settings panel choices ----
EFFORT = {
    "Quick":    {"restarts": 3,  "perturb_moves": 5, "iterations": 300},
    "Standard": {"restarts": 10, "perturb_moves": 5, "iterations": 1000},
    "Thorough": {"restarts": 20, "perturb_moves": 5, "iterations": 3000},
}
COSTS = {
    "Balanced": {"w_dist": 1.0, "w_sev": 1.0, "w_over": 1000.0},
    "Distance": {"w_dist": 1.0, "w_sev": 0.0, "w_over": 1000.0},
    "Severity": {"w_dist": 1.0, "w_sev": 3.0, "w_over": 1000.0},
}
MAP_CHOICES = (("5 x 5", 5), ("25 x 25", 25), ("30 x 30", 30))
MAP_NOTES = {
    5: "Small map with an optional exact benchmark.",
    25: "Large map. Methods are compared with each other.",
    30: "Largest map. Methods are compared with each other.",
}
ASSIGN_CHOICES = (("CSP solver", "csp"), ("Greedy", "greedy"))
ASSIGN_NOTES = {
    "csp": "Fewest overflow placements first, then the shortest distances.",
    "greedy": "Most severe animals first, each to the nearest shelter with room.",
}
ROUTE_CHOICES = (("Hill", "hill"), ("Anneal", "anneal"), ("Greedy", "greedy"), ("Exact", EXACT))
ROUTE_NOTES = {
    "hill": "Keeps each change that lowers the route cost, with random restarts.",
    "anneal": "Sometimes accepts a worse change early on, to escape local optima.",
    "greedy": "No search. Animals are dealt to vans in turn; each van visits its nearest next stop.",
    EXACT: f"Exact benchmark for {EXACT_DEMO_SCOPE}. Search limit {EXACT_DEMO_SECONDS} seconds.",
}
# key, title, hint, low, high, step, cast, routing methods that use it
ADVANCED = (
    ("restarts", "Restarts", "Hill climbing: random restarts.",
     0, 100000, 1, int, ("hill",)),
    ("perturb_moves", "Perturbation moves", "Hill climbing: random moves that start each restart.",
     0, 100000, 1, int, ("hill",)),
    ("iterations", "Iterations", "Moves per restart (hill) or in total (anneal).",
     1, 10000000, 100, int, ("hill", "anneal")),
    ("start_temp", "Start temperature", "Annealing: how readily worse routes are taken early on.",
     0.01, 1e9, 10, float, ("anneal",)),
    ("end_temp", "End temperature", "Annealing: the temperature at the final move.",
     0.01, 1e9, 0.5, float, ("anneal",)),
    ("neighbour_max_tries", "Neighbour tries", "Attempts to find a valid neighbouring route.",
     1, 1000000, 10, int, ("hill", "anneal")),
    ("transfer_max_tries", "Transfer tries", "Attempts to move an animal to another van.",
     1, 1000000, 10, int, ("hill", "anneal")),
)
# key, title, hint, low, high, step
COST_ROWS = (
    ("w_dist", "Distance weight", "Cost per unit of distance.", 0, 1e6, 0.5),
    ("w_sev", "Severity weight", "Scales the delay. 0 ignores delay.", 0, 1e6, 0.5),
    ("w_over", "Overflow fee", "Flat cost for each animal sent to overflow.", 0, 1e9, 100),
    ("pickup_time", "Pickup time", "Clock time spent loading one animal.", 0, 1e4, 0.5),
    ("drop_time", "Drop time", "Clock time spent unloading one animal.", 0, 1e4, 0.5),
)
ASSIGN_SHORT = {"csp": "CSP", "greedy": "Greedy"}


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


@lru_cache(maxsize=None)
def shelter_count(map_size):
    """Number of real shelters on the map (the overflow site is not counted)."""
    grid = load_grid(map_size)
    return sum(1 for row in grid for cell in row if cell == SHELTER)


MAX_SHELTERS = max(shelter_count(size) for size in (5, 25, 30))


def default_settings():
    settings = copy.deepcopy(DEFAULT_RUN)
    settings["van_capacities"] = van_capacity_list(DEFAULT_RUN["van_capacities"],
                                                   DEFAULT_RUN["vehicles"])
    settings.update(cell=0.5, fit=True, interval=150, show_routes=True)
    return settings


def fit_counts(counts, cap):
    """Trims the largest species count until the total fits the map, and keeps
    at least one animal in total."""
    counts = list(counts)
    while sum(counts) > cap:
        i = max(range(len(counts)), key=lambda k: counts[k])
        counts[i] -= 1
    if sum(counts) == 0:
        counts[0] = 1
    return counts


def build_visualizer_args(opts, cell=None, interval=150, show_routes=True):
    """The command line that starts visualize.py with these settings."""
    return [sys.executable, VISUALIZER] + opts_to_argv(opts, cell, interval, show_routes)


def run_label(opts):
    seeds = f"seed {opts['seed']}"
    if opts["routing"] != EXACT and opts["search_seed"] is not None:
        seeds += f", search seed {opts['search_seed']}"
    return (f"{opts['map_size']} x {opts['map_size']}  \u00B7  {opts['animals']} animals  \u00B7  "
            f"{opts['vehicles']} van(s)  \u00B7  {seeds}  \u00B7  "
            f"{plan_label(opts)}")


def plan_label(settings):
    if settings["routing"] == EXACT:
        return "Exact benchmark"
    return f"{ASSIGN_SHORT[settings['assignment']]} / {settings['routing'].title()}"


def _fmt_float(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def rrect_points(x1, y1, x2, y2, r):
    """Flat coordinate list for a rounded rectangle drawn as a smooth polygon."""
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
            x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


def round_rect(canvas, x1, y1, x2, y2, r, **kw):
    return canvas.create_polygon(rrect_points(x1, y1, x2, y2, r), smooth=True, **kw)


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
# Presets and recent runs, stored as JSON files.
#
# A preset file looks like this:
#   {"format": "animal-rescue-preset", "version": 1, "name": "...",
#    "saved": "...", "summary": "...", "settings": {...}}
# Inside "settings" the shelter capacities are a list of
#   {"shelter": 0, "species": "dog", "capacity": 2}
# because JSON cannot use tuples as keys. Everything read from a file goes
# through sanitize_settings(), so a damaged or hand-edited file cannot put the
# panel into a state the controls cannot show.
# ---------------------------------------------------------------------------

# Numeric settings: key -> (low, high, cast). Taken from the panel's own limits.
NUMERIC_FIELDS = {key: (low, high, cast) for key, _t, _h, low, high, _s, cast, _m in ADVANCED}
NUMERIC_FIELDS.update({key: (low, high, float) for key, _t, _h, low, high, _s in COST_ROWS})
NUMERIC_FIELDS.update({
    "seed": (0, SEED_MAX, int),
    "cell": (0.1, 10.0, float),
    "interval": (INTERVAL_MIN, INTERVAL_MAX, int),
})


def _clamp(value, low, high):
    return min(max(value, low), high)


def _as_number(value, cast, key):
    """Reads a number from a file value. Raises ValueError with a message."""
    if isinstance(value, bool):
        raise ValueError(f"'{key}' must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number.")
    if not math.isfinite(number):
        raise ValueError(f"'{key}' must be a finite number.")
    return int(round(number)) if cast is int else number


def clean_name(text):
    """A single line of text, trimmed and no longer than PRESET_NAME_MAX."""
    return re.sub(r"\s+", " ", str(text or "")).strip()[:PRESET_NAME_MAX]


def slugify(name):
    """A file-name-safe version of a preset name. Letters from any alphabet are kept."""
    slug = re.sub(r"[\W_]+", "-", name.lower()).strip("-")[:60]
    return slug or "preset"


def sanitize_settings(raw):
    """Checks a settings dictionary read from a file and returns it in the form
    the panel uses. Numbers are clamped to the limits the controls allow, unknown
    keys are ignored, and anything missing takes its default. Raises ValueError
    for values that cannot be repaired, such as a map size that does not exist."""
    if not isinstance(raw, dict):
        raise ValueError("The preset has no settings.")
    out = default_settings()

    map_size = raw.get("map_size", out["map_size"])
    if map_size not in (5, 25, 30):
        raise ValueError(f"Map size {map_size!r} is not 5, 25 or 30.")
    out["map_size"] = map_size

    for key, allowed in (("assignment", ("csp", "greedy")), ("routing", PLAN_METHODS)):
        value = raw.get(key, out[key])
        if value not in allowed:
            raise ValueError(f"'{key}' must be one of: {', '.join(allowed)}.")
        out[key] = value

    for key, (low, high, cast) in NUMERIC_FIELDS.items():
        if key in raw:
            out[key] = _clamp(_as_number(raw[key], cast, key), low, high)

    if raw.get("search_seed") is None:
        out["search_seed"] = None
    else:
        out["search_seed"] = _clamp(_as_number(raw["search_seed"], int, "search_seed"),
                                    0, SEED_MAX)

    for key in ("fit", "show_routes"):
        if key in raw:
            if not isinstance(raw[key], bool):
                raise ValueError(f"'{key}' must be true or false.")
            out[key] = raw[key]

    cap = max_animals(out["map_size"])
    counts = raw.get("species_counts")
    if counts is None:
        out["species_counts"] = None
        out["animals"] = _clamp(_as_number(raw.get("animals", out["animals"]), int, "animals"),
                                1, cap)
    else:
        if not isinstance(counts, list) or len(counts) != len(SPECIES):
            raise ValueError("Species counts need three numbers: dog, cat, bird.")
        values = [_as_number(c, int, "species_counts") for c in counts]
        if any(v < 0 for v in values):
            raise ValueError("Species counts cannot be negative.")
        values = fit_counts(values, cap)
        out["species_counts"] = values
        out["animals"] = sum(values)

    pair = raw.get("severity_range", out["severity_range"])
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Severity range needs two numbers, lowest and highest.")
    low = _clamp(_as_number(pair[0], int, "severity_range"), SEVERITY_MIN, SEVERITY_MAX)
    high = _clamp(_as_number(pair[1], int, "severity_range"), SEVERITY_MIN, SEVERITY_MAX)
    out["severity_range"] = (low, max(low, high))

    vehicles = _clamp(_as_number(raw.get("vehicles", out["vehicles"]), int, "vehicles"),
                      1, MAX_VEHICLES)
    caps = raw.get("van_capacities", out["van_capacities"])
    if isinstance(caps, list) and caps:
        values = [_clamp(_as_number(c, int, "van_capacities"), 1, VAN_CAP_MAX) for c in caps]
    elif isinstance(caps, (int, float)) and not isinstance(caps, bool):
        values = [_clamp(_as_number(caps, int, "van_capacities"), 1, VAN_CAP_MAX)]
    else:
        raise ValueError("Van capacities must be one number or a list of numbers.")
    out["vehicles"] = vehicles
    out["van_capacities"] = (values + [values[-1]] * vehicles)[:vehicles]

    overrides = raw.get("shelter_capacities")
    if not overrides:
        out["shelter_capacities"] = None
    else:
        if not isinstance(overrides, list):
            raise ValueError("Shelter capacities must be a list.")
        total = shelter_count(out["map_size"])
        result = {}
        for item in overrides:
            if not isinstance(item, dict):
                raise ValueError("Each shelter capacity must be an object.")
            sid = _as_number(item.get("shelter"), int, "shelter")
            species = item.get("species")
            if species not in SPECIES:
                raise ValueError(f"Unknown species {species!r} in shelter capacities.")
            value = _clamp(_as_number(item.get("capacity"), int, "capacity"), 0, SHELTER_CAP_MAX)
            if 0 <= sid < total:          # shelters that this map does not have are dropped
                result[(sid, species)] = value
        out["shelter_capacities"] = result or None

    if out["end_temp"] > out["start_temp"]:
        out["end_temp"] = out["start_temp"]

    # The same checks the visualizer applies when it starts
    validate_run_options(run_options(**{key: out[key] for key in DEFAULT_RUN}))
    return out


def settings_to_json(settings):
    """The JSON-ready form of a settings dictionary (see the notes above)."""
    data = copy.deepcopy(settings)
    overrides = settings.get("shelter_capacities") or {}
    data["shelter_capacities"] = [
        {"shelter": sid, "species": species, "capacity": value}
        for (sid, species), value in sorted(overrides.items())
    ] or None
    data["severity_range"] = [int(settings["severity_range"][0]),
                              int(settings["severity_range"][1])]
    return data


def preset_summary(settings):
    size = settings["map_size"]
    vans = settings["vehicles"]
    return (f"{size} x {size}  \u00B7  {settings['animals']} animals  \u00B7  "
            f"{vans} van{'' if vans == 1 else 's'}  \u00B7  seed {settings['seed']}  \u00B7  "
            f"{plan_label(settings)}")


def preset_file_for(name):
    return os.path.join(PRESET_DIR, slugify(name) + ".json")


def unique_preset_path(name):
    """A path in the preset folder that is not used yet: name.json, name-2.json, ..."""
    base = slugify(name)
    path = os.path.join(PRESET_DIR, base + ".json")
    n = 2
    while os.path.exists(path):
        path = os.path.join(PRESET_DIR, f"{base}-{n}.json")
        n += 1
    return path


def _write_json(path, data):
    """Writes through a temporary file, so an interrupted save cannot leave half a file."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def write_preset_file(path, name, settings):
    _write_json(path, {
        "format": PRESET_FORMAT,
        "version": PRESET_VERSION,
        "name": name,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "summary": preset_summary(settings),
        "settings": settings_to_json(settings),
    })


def read_preset_file(path):
    """Returns (name, settings) from a preset file. Raises ValueError with a message
    that can be shown to the person."""
    filename = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as err:
        raise ValueError(f"Could not read {filename}: {err.strerror or err}.")
    except ValueError:
        raise ValueError(f"{filename} is not a valid preset file.")

    if not isinstance(data, dict) or data.get("format") != PRESET_FORMAT:
        raise ValueError(f"{filename} is not an Animal Rescue preset.")
    version = data.get("version", 0)
    if not isinstance(version, int) or version > PRESET_VERSION:
        raise ValueError(f"{filename} was saved by a newer version of the launcher.")
    try:
        settings = sanitize_settings(data.get("settings"))
    except (TypeError, KeyError, AttributeError):
        raise ValueError(f"{filename} has damaged settings.")
    except ValueError as err:
        raise ValueError(f"{filename}: {err}")
    name = clean_name(data.get("name")) or os.path.splitext(filename)[0]
    return name, settings


def list_presets():
    """Every readable preset in the preset folder, sorted by name. Unreadable
    files are skipped, so one damaged file cannot hide the others."""
    entries = []
    if not os.path.isdir(PRESET_DIR):
        return entries
    for filename in os.listdir(PRESET_DIR):
        if not filename.lower().endswith(".json"):
            continue
        path = os.path.join(PRESET_DIR, filename)
        try:
            name, settings = read_preset_file(path)
        except ValueError:
            continue
        entries.append({"name": name, "path": path, "settings": settings,
                        "summary": preset_summary(settings)})
    entries.sort(key=lambda e: e["name"].lower())
    return entries


def load_recent_runs():
    """The recent runs saved by the last session, most recent first."""
    try:
        with open(RECENT_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    runs = []
    for item in data[:HISTORY_LIMIT]:
        try:
            settings = sanitize_settings(item.get("settings"))
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        runs.append({"label": str(item.get("label", "Recent run")), "settings": settings})
    return runs


def save_recent_runs(entries):
    _write_json(RECENT_FILE, [
        {"label": entry["label"], "settings": settings_to_json(entry["settings"])}
        for entry in entries
    ])


# ---------------------------------------------------------------------------
# Scrolling: a dark scrollbar drawn on a canvas. Native scrollbars take the
# operating system's colours, which is why they looked white on Windows.
# ---------------------------------------------------------------------------

class SlimScrollbar(tk.Canvas):
    """The thumb is created once and only moved afterwards. Attributes use the
    _sb_ prefix so they never clash with tkinter's own."""

    def __init__(self, parent, command):
        super().__init__(parent, width=8, bg=BG, highlightthickness=0, bd=0)
        self._sb_cmd = command          # called with the new top fraction (0 to 1)
        self._sb_first = 0.0
        self._sb_last = 1.0
        self._sb_color = BORDER
        self._sb_drag = None
        self._sb_thumb = self.create_polygon(*rrect_points(0, 0, 8, 8, 3), smooth=True,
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
        if w < 4 or self.winfo_height() < 20:
            return
        if self._sb_first <= 0.0 and self._sb_last >= 1.0:
            self.itemconfigure(self._sb_thumb, state="hidden")      # nothing to scroll
            return
        h, pad, _track, thumb, top = self._sb_geom()
        top = min(top, h - pad - thumb)
        self.coords(self._sb_thumb, *rrect_points(1, top, w - 1, top + thumb, 3))
        self.itemconfigure(self._sb_thumb, state="normal", fill=self._sb_color)

    def _sb_hover(self, on):
        self._sb_color = MUTED if on else BORDER
        self.itemconfigure(self._sb_thumb, fill=self._sb_color)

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


class ScrollArea(tk.Frame):
    """A vertical scroll area whose `inner` frame holds the content.

    The scrollbar keeps its place all the time, so the content width never
    changes when the bar appears or disappears. The mouse wheel scrolls this
    area only while the pointer is over it."""

    def __init__(self, parent, bg, width, height=400, *, bind_wheel=True):
        super().__init__(parent, bg=bg, width=width, height=height)
        self.pack_propagate(False)      # keep the requested width and height
        self._scrollable = False

        self.bar = SlimScrollbar(self, lambda f: self.canvas.yview_moveto(f))
        self.bar.pack(side="right", fill="y", padx=(6, 0))
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, width=width)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.configure(yscrollcommand=self.bar._sb_set)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")

        self.canvas.bind("<Configure>", self._sync)
        self.inner.bind("<Configure>", self._sync)

        if bind_wheel:
            window = self.winfo_toplevel()
            for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                window.bind(event, self._on_wheel, add="+")

    def _sync(self, _event=None):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        need = self.inner.winfo_reqheight()
        self._scrollable = need > ch
        total = max(ch, need)
        self.canvas.itemconfigure(self._win, width=cw, height=total)
        self.canvas.configure(scrollregion=(0, 0, cw, total))
        if not self._scrollable:
            self.canvas.yview_moveto(0)

    def _owns(self, widget):
        while widget is not None:
            if widget is self:
                return True
            widget = widget.master
        return False

    def _on_wheel(self, event):
        if not self._scrollable:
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


# ---------------------------------------------------------------------------
# Controls. Each one is created once and then updated in place. A control only
# calls its callback when the user changes it; set_value() never calls back.
# ---------------------------------------------------------------------------

class Stepper(tk.Canvas):
    """[ - ] value [ + ], drawn on one canvas. Click the value to type any number.
    Shift + click moves by ten steps. on_change(new_value) runs after a user change.
    on_clamp(requested, applied) runs when a typed number had to be limited.
    An arm that cannot move (the value is at a limit) is drawn dimmed.
    marked=True outlines the value, for example when items differ."""

    def __init__(self, parent, low, high, step, on_change, cast=int, small=False,
                 on_clamp=None):
        btn = 17 if small else 30
        box = 40 if small else 64
        gap = 3 if small else 4
        width = 2 * btn + box + 2 * gap
        super().__init__(parent, width=width, height=btn, bg=SURFACE,
                         highlightthickness=0, cursor="hand2")
        self.btn, self.box, self.gap = btn, box, gap
        self.small = small
        self.low, self.high, self.step = low, high, step
        self.cast = cast
        self.fmt = str if cast is int else _fmt_float
        self.on_change = on_change
        self.on_clamp = on_clamp
        self.marked = False
        self._hover = None
        self._entry = None
        self.value = self._norm(low)

        arm = btn * 0.2
        cy = btn / 2
        self._minus_bg = round_rect(self, 0, 0, btn, btn, 7, fill=SURFACE_3, outline="")
        mcx = btn / 2
        self._minus_h = self.create_line(mcx - arm, cy, mcx + arm, cy, fill=TEXT, width=2,
                                         capstyle="round")
        px = btn + gap + box + gap
        self._plus_bg = round_rect(self, px, 0, px + btn, btn, 7, fill=SURFACE_3, outline="")
        pcx = px + btn / 2
        self._plus_h = self.create_line(pcx - arm, cy, pcx + arm, cy, fill=TEXT, width=2,
                                        capstyle="round")
        self._plus_v = self.create_line(pcx, cy - arm, pcx, cy + arm, fill=TEXT, width=2,
                                        capstyle="round")
        bx = btn + gap
        self._box_bg = round_rect(self, bx, 0, bx + box, btn, 7, fill=TRACK, outline="")
        self._text = self.create_text(bx + box / 2, cy, text="", fill=TEXT,
                                      font=display_font(9 if small else 12))

        self.bind("<Button-1>", self._press)
        self.bind("<Motion>", lambda e: self._hover_to(self._zone(e.x)))
        self.bind("<Leave>", lambda e: self._hover_to(None))
        self._paint()

    def _norm(self, value):
        if self.cast is int:
            return int(round(float(value)))
        return round(float(value), 4)

    def _zone(self, x):
        b, bx, g = self.btn, self.box, self.gap
        if x < b:
            return "minus"
        if x < b + g:
            return None
        if x <= b + g + bx:
            return "value"
        if x >= b + bx + 2 * g:
            return "plus"
        return None

    def _press(self, event):
        zone = self._zone(event.x)
        if zone == "value":
            self._type_value()
            return
        step = self.step * (10 if event.state & 0x0001 else 1)
        if zone == "minus":
            self._apply(self.value - step)
        elif zone == "plus":
            self._apply(self.value + step)

    def _apply(self, new, typed=False):
        """A user change: clamp, repaint, and report it. A typed value that had to
        be limited is also reported through on_clamp."""
        requested = new
        new = self._norm(min(max(new, self.low), self.high))
        if typed and self.on_clamp is not None and not (self.low <= requested <= self.high):
            self.on_clamp(requested, new)
        if new != self.value:
            self.value = new
            self._paint()
            self.on_change(new)

    def set_value(self, value):
        """Shows a value without reporting it."""
        self.value = self._norm(value)
        self._paint()

    def set_bounds(self, low, high):
        self.low = low
        self.high = high
        self._paint()

    def set_marked(self, flag):
        flag = bool(flag)
        if flag != self.marked:
            self.marked = flag
            self._paint()

    def _hover_to(self, zone):
        if zone != self._hover:
            self._hover = zone
            self._paint()

    def _type_value(self):
        if self._entry is not None:
            return
        entry = tk.Entry(self, justify="center",
                         font=body_font(9 if self.small else 11, "bold"),
                         bg=TRACK, fg=TEXT, insertbackground=TEXT, relief="flat",
                         highlightthickness=1, highlightbackground=ACCENT,
                         highlightcolor=ACCENT)
        entry.insert(0, self.fmt(self.value))
        entry.select_range(0, "end")
        entry.place(x=self.btn + self.gap, y=0, width=self.box, height=self.btn)
        entry.focus_set()
        self._entry = entry

        def on_enter(_event):
            self._commit(entry)
            return "break"          # Enter here only commits; it does not also run

        def on_escape(_event):
            self._close(entry)
            return "break"

        entry.bind("<Return>", on_enter)
        entry.bind("<Escape>", on_escape)
        entry.bind("<FocusOut>", lambda e: self._commit(entry))

    def _commit(self, entry):
        if self._entry is not entry:
            return
        text = entry.get().strip()
        self._close(entry)
        try:
            number = float(text)
        except ValueError:
            return
        self._apply(number, typed=True)

    def _close(self, entry):
        self._entry = None
        entry.destroy()

    def _paint(self):
        hot = self._hover
        at_low = self.value <= self.low
        at_high = self.value >= self.high
        minus_live = not at_low
        plus_live = not at_high

        minus_arm = ACCENT if (hot == "minus" and minus_live) else (TEXT if minus_live else FAINT)
        plus_arm = ACCENT if (hot == "plus" and plus_live) else (TEXT if plus_live else FAINT)
        self.itemconfigure(self._minus_bg,
                           fill=BORDER if (hot == "minus" and minus_live) else SURFACE_3)
        self.itemconfigure(self._minus_h, fill=minus_arm)
        self.itemconfigure(self._plus_bg,
                           fill=BORDER if (hot == "plus" and plus_live) else SURFACE_3)
        self.itemconfigure(self._plus_h, fill=plus_arm)
        self.itemconfigure(self._plus_v, fill=plus_arm)
        self.itemconfigure(self._box_bg,
                           outline=ACCENT if (self.marked or hot == "value") else "")
        self.itemconfigure(self._text, text=self.fmt(self.value),
                           fill=ACCENT if self.marked else TEXT)


class Segmented(tk.Frame):
    """One option is selected. on_change(key) runs after a user click."""

    def __init__(self, parent, options, value, on_change):
        super().__init__(parent, bg=TRACK, padx=3, pady=3)
        self.on_change = on_change
        self.value = None
        self.cells = {}
        for col, (label, key) in enumerate(options):
            cell = tk.Label(self, text=label, font=body_font(9, "bold"), padx=6, pady=7,
                            bg=TRACK, fg=MUTED, cursor="hand2")
            cell.grid(row=0, column=col, sticky="nsew", padx=2)
            self.columnconfigure(col, weight=1)
            cell.bind("<Button-1>", lambda e, k=key: self._pick(k))
            self.cells[key] = cell
        self.set_value(value)

    def set_value(self, key):
        self.value = key
        for option, cell in self.cells.items():
            on = option == key
            cell.configure(bg=ACCENT if on else TRACK, fg=ACCENT_INK if on else MUTED)

    def _pick(self, key):
        if key != self.value:
            self.set_value(key)
            self.on_change(key)


class Toggle(tk.Canvas):
    """An on/off switch. The track and knob are created once and moved."""

    def __init__(self, parent, on_change):
        super().__init__(parent, width=44, height=24, bg=SURFACE, highlightthickness=0,
                         cursor="hand2")
        self.on_change = on_change
        self.value = False
        self._track = round_rect(self, 1, 1, 43, 23, 11, fill=TRACK, outline="")
        self._knob = self.create_oval(3, 3, 21, 21, fill=TEXT, outline="")
        self.bind("<Button-1>", self._flip)

    def set_value(self, on):
        self.value = bool(on)
        self.itemconfigure(self._track, fill=ACCENT if self.value else TRACK)
        x = 32 if self.value else 12
        self.coords(self._knob, x - 9, 3, x + 9, 21)

    def _flip(self, _event):
        self.set_value(not self.value)
        self.on_change(self.value)


class Slider(tk.Canvas):
    """A dark slider. The track, fill and knob are created once and moved."""

    def __init__(self, parent, low, high, step, on_change):
        super().__init__(parent, height=22, bg=SURFACE, highlightthickness=0, cursor="hand2")
        self.low, self.high, self.step = low, high, step
        self.on_change = on_change
        self.value = low
        self.pad = 9
        self._back = self.create_line(0, 11, 0, 11, fill=TRACK, width=6, capstyle="round")
        self._fill = self.create_line(0, 11, 0, 11, fill=ACCENT, width=6, capstyle="round")
        self._knob = self.create_oval(0, 0, 0, 0, fill=TEXT, outline=ACCENT, width=2)
        self.bind("<Configure>", lambda e: self._paint())
        self.bind("<Button-1>", self._pick)
        self.bind("<B1-Motion>", self._pick)

    def set_value(self, value):
        self.value = int(value)
        self._paint()

    def _x_for(self, value, width):
        span = max(1, width - 2 * self.pad)
        return self.pad + (value - self.low) / (self.high - self.low) * span

    def _pick(self, event):
        width = self.winfo_width()
        span = max(1, width - 2 * self.pad)
        frac = min(1.0, max(0.0, (event.x - self.pad) / span))
        steps = round(frac * (self.high - self.low) / self.step)
        value = int(min(self.high, self.low + steps * self.step))
        if value != self.value:
            self.value = value
            self._paint()
            self.on_change(value)

    def _paint(self):
        width, height = self.winfo_width(), self.winfo_height()
        if width < 40:
            return
        cy = height / 2
        x = self._x_for(self.value, width)
        self.coords(self._back, self.pad, cy, width - self.pad, cy)
        self.coords(self._fill, self.pad, cy, x, cy)
        self.itemconfigure(self._fill, state="normal" if x - self.pad > 1 else "hidden")
        self.coords(self._knob, x - 7, cy - 7, x + 7, cy + 7)


class PillButton(tk.Canvas):
    """A rounded orange button with a play triangle. Its width follows its label,
    and set_label() changes the label and the command together.

    Attributes use the _pb_ prefix on purpose. tkinter's Canvas already uses
    self._w for the widget's Tcl path, so reusing that name breaks every call."""

    HEIGHT = 44

    def __init__(self, parent, text, command, bg, fill, hover, fg):
        super().__init__(parent, height=self.HEIGHT, width=120, bg=bg,
                         highlightthickness=0, cursor="hand2")
        self._pb_bg = bg
        self._pb_fill = fill
        self._pb_hover = hover
        self._pb_fg = fg
        self._pb_cmd = command
        self._pb_text = text
        self._pb_font = display_font(12)
        self._pb_hot = False
        self._pb_body = None
        self.bind("<Button-1>", lambda e: self._pb_cmd())
        self.bind("<Enter>", lambda e: self._pb_set_hot(True))
        self.bind("<Leave>", lambda e: self._pb_set_hot(False))
        self._pb_draw()

    def set_label(self, text, command):
        self._pb_text = text
        self._pb_cmd = command
        self._pb_draw()

    def _pb_draw(self):
        measure = tkfont.Font(root=self, font=self._pb_font).measure(self._pb_text)
        width = int(44 + measure + 26)
        height = self.HEIGHT
        self.delete("all")
        self.configure(width=width)
        self._pb_body = round_rect(self, 1, 1, width - 1, height - 1, height / 2 - 1,
                                   fill=self._pb_hover if self._pb_hot else self._pb_fill,
                                   outline="")
        cy = height / 2
        self.create_polygon(22, cy - 8, 22, cy + 8, 34, cy, fill=self._pb_fg, outline="")
        self.create_text(44, cy, text=self._pb_text, anchor="w", fill=self._pb_fg,
                         font=self._pb_font)

    def _pb_set_hot(self, flag):
        self._pb_hot = bool(flag)
        if self._pb_body is not None:
            self.itemconfigure(self._pb_body,
                               fill=self._pb_hover if self._pb_hot else self._pb_fill)


class SeedEntry(tk.Frame):
    """A number entry with a Random link under it. Invalid text is reverted.
    on_commit(number) runs only when the user changes the value."""

    def __init__(self, parent, on_commit):
        super().__init__(parent, bg=SURFACE)
        self.on_commit = on_commit
        self.value = 0
        self.var = tk.StringVar(value="0")
        self.entry = tk.Entry(self, textvariable=self.var, width=9, justify="center",
                              font=body_font(10), bg=TRACK, fg=TEXT, insertbackground=TEXT,
                              relief="flat", highlightthickness=1, highlightbackground=BORDER,
                              highlightcolor=ACCENT)
        self.entry.pack(ipady=4)
        self.entry.bind("<Return>", self._on_enter)
        self.entry.bind("<FocusOut>", lambda e: self._commit())
        dice = tk.Label(self, text="Random", font=body_font(9, "bold"), fg=ACCENT, bg=SURFACE,
                        cursor="hand2")
        dice.pack(pady=(4, 0))
        dice.bind("<Button-1>", self._roll)

    def set_value(self, value):
        self.value = int(value)
        self.var.set(str(self.value))

    def _on_enter(self, _event):
        self._commit()
        return "break"              # keeps Enter from also running the launcher's Run

    def _roll(self, _event):
        self.var.set(str(random.randint(0, 99999)))
        self._commit()

    def _commit(self):
        try:
            number = int(self.var.get().strip())
        except ValueError:
            self.var.set(str(self.value))
            return
        if number != self.value:
            self.on_commit(number)
        else:
            self.var.set(str(self.value))


def flat_button(parent, text, command, primary=False):
    """A small rounded-look label button. Primary buttons are orange."""
    base = ACCENT if primary else SURFACE_3
    hover = ACCENT_HOVER if primary else BORDER
    fg = ACCENT_INK if primary else TEXT
    label = tk.Label(parent, text=text, font=body_font(10, "bold"), bg=base, fg=fg,
                     padx=14, pady=6, cursor="hand2")
    label.bind("<Button-1>", lambda e: command())
    label.bind("<Enter>", lambda e: label.configure(bg=hover))
    label.bind("<Leave>", lambda e: label.configure(bg=base))
    return label


def text_link(parent, text, command, bg=SURFACE):
    """An orange text link, the same style as the Random link under the seed."""
    link = tk.Label(parent, text=text, font=body_font(9, "bold"), fg=ACCENT, bg=bg,
                    cursor="hand2")
    link.bind("<Button-1>", lambda e: command())
    link.bind("<Enter>", lambda e: link.configure(fg=ACCENT_HOVER))
    link.bind("<Leave>", lambda e: link.configure(fg=ACCENT))
    return link


# ---------------------------------------------------------------------------
# Layout helpers for the settings panel
# ---------------------------------------------------------------------------

class Stack:
    """Keeps a fixed list of widgets in their order and shows some of them.
    Packing happens only when the set of visible widgets changes, so routine
    value changes never move anything."""

    def __init__(self, gap=12):
        self.gap = gap
        self._widgets = []
        self._visible = []
        self._shown = None

    def add(self, widget, visible=True):
        self._widgets.append(widget)
        self._visible.append(bool(visible))
        return widget

    def show(self, widget, visible):
        self._visible[self._widgets.index(widget)] = bool(visible)

    def apply(self):
        key = tuple(self._visible)
        if key == self._shown:
            return
        self._shown = key
        for widget in self._widgets:
            widget.pack_forget()
        first = True
        for widget, visible in zip(self._widgets, self._visible):
            if visible:
                widget.pack(fill="x", pady=(0 if first else self.gap, 0))
                first = False


class Row:
    """A title and hint on the left, a control on the right. The hint always
    reserves two lines, so text changes never move the row."""

    def __init__(self, body, title, hint=None):
        self.frame = tk.Frame(body, bg=SURFACE)
        self.control = tk.Frame(self.frame, bg=SURFACE)
        self.control.pack(side="right", padx=(12, 0))
        text = tk.Frame(self.frame, bg=SURFACE)
        text.pack(side="left", fill="x", expand=True)
        tk.Label(text, text=title, font=body_font(11, "bold"), fg=TEXT, bg=SURFACE,
                 anchor="w").pack(anchor="w")
        self.hint = None
        if hint is not None:
            self.hint = tk.Label(text, text=hint, font=body_font(9), fg=MUTED, bg=SURFACE,
                                 anchor="w", justify="left", wraplength=190, height=2)
            self.hint.pack(anchor="w", pady=(2, 0))


class Section:
    """A card with a title, and a body whose contents are kept in a Stack."""

    def __init__(self, parent, title, note=None, gap=12):
        self.outer = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        self.outer.pack(fill="x", pady=(0, 12))
        head = tk.Frame(self.outer, bg=SURFACE)
        head.pack(fill="x", padx=16, pady=(14, 12))
        tk.Label(head, text=title, font=display_font(11), fg=TEXT, bg=SURFACE).pack(side="left")
        if note:
            tk.Label(head, text=note, font=body_font(9), fg=FAINT, bg=SURFACE).pack(side="right")
        self.body = tk.Frame(self.outer, bg=SURFACE)
        self.body.pack(fill="x", padx=16, pady=(0, 16))
        self.stack = Stack(gap)

    def add(self, widget, visible=True):
        return self.stack.add(widget, visible)

    def row(self, title, hint=None):
        row = Row(self.body, title, hint)
        self.stack.add(row.frame)
        return row

    def show(self, widget, visible):
        self.stack.show(widget, visible)

    def apply(self):
        self.stack.apply()


def note_label(parent, text, wrap=300):
    """A two-line note. The height is fixed so changing the text never moves anything."""
    return tk.Label(parent, text=text, font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w",
                    justify="left", wraplength=wrap, height=2)


# ---------------------------------------------------------------------------
# The settings panel
# ---------------------------------------------------------------------------

class SettingsPanel(tk.Frame):
    def __init__(self, parent, on_change, on_history, notify):
        super().__init__(parent, bg=BG)
        self.on_change = on_change        # called after a change that affects the instance
        self.on_history = on_history      # called with an entry when a recent run is picked
        self.notify = notify              # called with a message and a kind for the status line
        self.s = default_settings()
        self.problem = None               # the instance for the current settings, or None
        self._adv_open = False
        self._sections = []
        self._shown_shelters = None
        self._history_entries = []
        self._loaded = None               # {"name", "path", "snapshot"} of the loaded preset
        self._preset_entries = []
        self._preset_rows = []

        self.area = ScrollArea(self, bg=BG, width=LEFT_WIDTH)
        self.area.pack(fill="both", expand=True)
        inner = self.area.inner
        tk.Label(inner, text="Click a number to type it. Shift + click steps by ten.",
                 font=body_font(9), fg=FAINT, bg=BG, anchor="w").pack(fill="x", padx=2,
                                                                       pady=(0, 12))

        self._build_presets(inner)
        self._build_map(inner)
        self._build_seeds(inner)
        self._build_animals(inner)
        self._build_vans(inner)
        self._build_shelters(inner)
        self._build_assign(inner)
        self._build_costs(inner)
        self._build_routing(inner)
        self._build_display(inner)
        self._build_history(inner)
        self.reload_presets()
        self._fill_suggested_name()
        self.sync()

    # ----- public API -----

    def run_settings(self):
        """The settings of DEFAULT_RUN, ready for run_options(**...)."""
        return {key: copy.deepcopy(self.s[key]) for key in DEFAULT_RUN}

    def display_settings(self):
        return {"cell": None if self.s["fit"] else float(self.s["cell"]),
                "interval": int(self.s["interval"]),
                "show_routes": bool(self.s["show_routes"])}

    def all_settings(self):
        return copy.deepcopy(self.s)

    def load(self, settings):
        """Shows the given settings. Any loaded preset is forgotten, because the
        settings no longer match it. Preset loading sets it again afterwards."""
        self.s = copy.deepcopy(settings)
        self.s["severity_range"] = self._severity_pair()
        self._loaded = None
        self.sync()

    def show_problem(self, problem):
        """Called by the launcher after each rebuild, with the instance or None."""
        self.problem = problem
        self._sync_shelters()

    def set_history(self, entries):
        self._history_entries = list(entries)
        sec = self.history_sec
        for i, label in enumerate(self.history_labels):
            if i < len(entries):
                label.config(text=entries[i]["label"])
                sec.show(label, True)
            else:
                sec.show(label, False)
        sec.apply()
        if entries:
            if not sec.outer.winfo_manager():
                sec.outer.pack(fill="x", pady=(0, 12))
        elif sec.outer.winfo_manager():
            sec.outer.pack_forget()

    def preset_count(self):
        return len(self._preset_entries)

    def loaded_name(self):
        return self._loaded["name"] if self._loaded else None

    # ----- change handling -----

    def sync(self):
        """Shows the current settings in every control. Never calls back."""
        self._sync_map()
        self._sync_seeds()
        self._sync_animals()
        self._sync_vans()
        self._sync_shelters()
        self._sync_assign()
        self._sync_costs()
        self._sync_routing()
        self._sync_display()
        self._sync_presets()
        for sec in self._sections:
            sec.apply()

    def _changed(self):
        self.sync()
        self.on_change()

    def _set(self, key, value):
        self.s[key] = value
        self._changed()

    def _new_section(self, parent, title, note=None, gap=12):
        sec = Section(parent, title, note, gap)
        self._sections.append(sec)
        return sec

    def _match(self, presets):
        for name, values in presets.items():
            if all(self.s[k] == v for k, v in values.items()):
                return name
        return None

    # ----- presets -----

    def _build_presets(self, parent):
        sec = self._new_section(parent, "Presets", "Saved in presets/", gap=10)
        sec.add(note_label(sec.body,
                           "Stores every setting, including restarts and search options. "
                           "Click a preset to load it, then press Run."))

        bar = tk.Frame(sec.body, bg=SURFACE)
        sec.add(bar)
        self.preset_name = tk.Entry(bar, font=body_font(10, "bold"), bg=TRACK, fg=TEXT,
                                    insertbackground=TEXT, relief="flat", highlightthickness=1,
                                    highlightbackground=BORDER, highlightcolor=ACCENT)
        self.preset_name.pack(side="left", fill="x", expand=True, ipady=5)
        self.preset_name.bind("<Return>", self._on_save_key)
        flat_button(bar, "Save", self.save_preset, primary=True).pack(side="left", padx=(8, 0))

        self.loaded_label = tk.Label(sec.body, text="", font=body_font(9, "bold"), fg=FAINT,
                                     bg=SURFACE, anchor="w", height=1)
        sec.add(self.loaded_label)

        self._preset_list = tk.Frame(sec.body, bg=SURFACE)
        sec.add(self._preset_list)

        foot = tk.Frame(sec.body, bg=SURFACE)
        sec.add(foot)
        text_link(foot, "Import preset\u2026", self.import_preset).pack(side="left")
        text_link(foot, "Export current\u2026", self.export_preset).pack(side="right")

    def reload_presets(self):
        """Reads the preset folder again. Called at start-up and after any change to it."""
        self._preset_entries = list_presets()
        self._render_presets()

    def _render_presets(self):
        for child in self._preset_list.winfo_children():
            child.destroy()
        self._preset_rows = []
        if not self._preset_entries:
            tk.Label(self._preset_list,
                     text="No presets yet. Set up a scenario, give it a name, and press Save.",
                     font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w", justify="left",
                     wraplength=300).pack(fill="x", pady=(2, 4))
        for entry in self._preset_entries:
            self._preset_rows.append(self._make_row(entry))
        self._sync_presets()

    def _make_row(self, entry):
        frame = tk.Frame(self._preset_list, bg=SURFACE_2, cursor="hand2")
        frame.pack(fill="x", pady=(0, 6))
        stripe = tk.Frame(frame, bg=SURFACE_2, width=3)
        stripe.pack(side="left", fill="y")
        body = tk.Frame(frame, bg=SURFACE_2)
        body.pack(side="left", fill="x", expand=True, padx=(10, 0), pady=8)
        name = tk.Label(body, text=entry["name"], font=body_font(10, "bold"), fg=TEXT,
                        bg=SURFACE_2, anchor="w", cursor="hand2")
        name.pack(anchor="w")
        summary = tk.Label(body, text=entry["summary"], font=body_font(8), fg=MUTED,
                           bg=SURFACE_2, anchor="w", justify="left", wraplength=270,
                           cursor="hand2")
        summary.pack(anchor="w", pady=(1, 0))
        delete = tk.Label(frame, text="\u00D7", font=display_font(14), fg=FAINT, bg=SURFACE_2,
                          cursor="hand2", padx=12)
        delete.pack(side="right", fill="y")

        row = {"entry": entry, "frame": frame, "stripe": stripe, "body": body,
               "name": name, "summary": summary, "delete": delete, "hover": False}
        for widget in (frame, stripe, body, name, summary):
            widget.bind("<Button-1>", lambda e, r=row: self._pick_preset(r["entry"]))
            widget.bind("<Enter>", lambda e, r=row: self._set_hover(r, True))
            widget.bind("<Leave>", lambda e, r=row: self.after(20, lambda: self._check_hover(r)))
        delete.bind("<Button-1>", lambda e, r=row: self._delete_preset(r["entry"]))
        delete.bind("<Enter>", lambda e: delete.config(fg=DANGER))
        delete.bind("<Leave>", lambda e: delete.config(fg=FAINT))
        return row

    def _set_hover(self, row, on):
        row["hover"] = on
        self._paint_row(row)

    def _check_hover(self, row):
        """Clears the hover once the pointer has left the whole row, not just one child."""
        try:
            if not row["frame"].winfo_exists() or not row["hover"]:
                return
            widget = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        except (KeyError, tk.TclError):
            widget = None
        inside = False
        while widget is not None:
            if widget is row["frame"]:
                inside = True
                break
            widget = widget.master
        if not inside:
            self._set_hover(row, False)

    def _paint_row(self, row):
        active = self._loaded is not None and self._loaded["path"] == row["entry"]["path"]
        bg = SURFACE_3 if (row["hover"] or active) else SURFACE_2
        for widget in (row["frame"], row["body"], row["name"], row["summary"], row["delete"]):
            widget.config(bg=bg)
        row["stripe"].config(bg=ACCENT if active else bg)
        row["name"].config(fg=ACCENT if active else TEXT)

    def _sync_presets(self):
        loaded = self._loaded
        if loaded is None:
            text, color = "No preset loaded", FAINT
        elif settings_to_json(self.s) != loaded["snapshot"]:
            text, color = f"Loaded \u2018{loaded['name']}\u2019, changed", WARN
        else:
            text, color = f"Loaded \u2018{loaded['name']}\u2019", OK
        self.loaded_label.config(text=text, fg=color)
        for row in self._preset_rows:
            self._paint_row(row)

    def _suggest_name(self):
        taken = {e["name"].lower() for e in self._preset_entries}
        n = len(self._preset_entries) + 1
        while f"preset {n}" in taken:
            n += 1
        return f"Preset {n}"

    def _fill_suggested_name(self):
        self.preset_name.delete(0, "end")
        self.preset_name.insert(0, self._suggest_name())

    def _apply_preset(self, settings, name, path):
        self.load(settings)
        self._loaded = {"name": name, "path": path, "snapshot": settings_to_json(self.s)}
        self.sync()
        self.on_change()

    def _pick_preset(self, entry):
        self._apply_preset(entry["settings"], entry["name"], entry["path"])
        self.notify(f"Loaded preset \u2018{entry['name']}\u2019. Press Run to open it.", "accent")

    def _on_save_key(self, _event):
        self.save_preset()
        return "break"              # Enter in the name box saves; it does not also run

    def save_preset(self):
        name = clean_name(self.preset_name.get()) or self._suggest_name()
        path = preset_file_for(name)
        if os.path.exists(path) and not messagebox.askyesno(
                "Replace preset",
                f"A preset named \u2018{name}\u2019 already exists.\n\n"
                "Replace it with the current settings?",
                parent=self):
            return
        settings = self.all_settings()
        try:
            write_preset_file(path, name, settings)
        except OSError as err:
            self.notify(f"Could not save the preset: {err}", "error")
            return
        self.preset_name.delete(0, "end")
        self.preset_name.insert(0, name)
        self._loaded = {"name": name, "path": path, "snapshot": settings_to_json(settings)}
        self.reload_presets()
        self.notify(f"Saved preset \u2018{name}\u2019.", "ok")

    def _delete_preset(self, entry):
        if not messagebox.askyesno(
                "Delete preset",
                f"Delete the preset \u2018{entry['name']}\u2019? This cannot be undone.",
                parent=self):
            return
        try:
            os.remove(entry["path"])
        except OSError as err:
            self.notify(f"Could not delete the preset: {err}", "error")
            return
        if self._loaded is not None and self._loaded["path"] == entry["path"]:
            self._loaded = None
        self.reload_presets()
        self.notify(f"Deleted preset \u2018{entry['name']}\u2019.", "muted")

    def import_preset(self):
        start = PRESET_DIR if os.path.isdir(PRESET_DIR) else HERE
        path = filedialog.askopenfilename(parent=self, title="Import a preset",
                                          initialdir=start, filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            name, settings = read_preset_file(path)
            in_library = os.path.dirname(os.path.abspath(path)) == os.path.abspath(PRESET_DIR)
            target = path if in_library else unique_preset_path(name)
            if not in_library:
                write_preset_file(target, name, settings)
        except (ValueError, OSError) as err:
            self.notify(str(err), "error")
            return
        self._apply_preset(settings, name, target)
        self.reload_presets()
        self.notify(f"Imported preset \u2018{name}\u2019 into the library.", "ok")

    def export_preset(self):
        name = clean_name(self.preset_name.get()) or self._suggest_name()
        path = filedialog.asksaveasfilename(parent=self, title="Export the current settings",
                                            defaultextension=".json",
                                            initialfile=slugify(name) + ".json",
                                            filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            write_preset_file(path, name, self.all_settings())
        except OSError as err:
            self.notify(f"Could not export the preset: {err}", "error")
            return
        self.notify(f"Exported \u2018{name}\u2019 to {os.path.basename(path)}.", "ok")

    # ----- map -----

    def _build_map(self, parent):
        sec = self._new_section(parent, "Map", "Grid size")
        self.map_seg = sec.add(Segmented(sec.body, MAP_CHOICES, self.s["map_size"], self._on_map))
        self.map_hint = sec.add(note_label(sec.body, ""))

    def _sync_map(self):
        self.map_seg.set_value(self.s["map_size"])
        self.map_hint.config(text=MAP_NOTES[self.s["map_size"]])

    def _on_map(self, size):
        self.s["map_size"] = size
        self.s["shelter_capacities"] = None      # per-shelter edits do not carry to another map
        cap = max_animals(size)
        if self.s["species_counts"] is not None:
            self.s["species_counts"] = fit_counts(self.s["species_counts"], cap)
            self.s["animals"] = sum(self.s["species_counts"])
        else:
            self.s["animals"] = min(self.s["animals"], cap)
        self._changed()

    # ----- seeds -----

    def _build_seeds(self, parent):
        sec = self._new_section(parent, "Seeds", "Same seeds, same run")
        self.seed_sec = sec
        self.seed_row = sec.row("Instance seed", "Map layout, animals, species and shelters.")
        self.seed_entry = SeedEntry(self.seed_row.control, lambda v: self._set("seed", v))
        self.seed_entry.pack()
        self.separate_row = sec.row("Separate search seed",
                                    "Randomness of the routing search only.")
        self.separate_toggle = Toggle(self.separate_row.control, self._on_separate)
        self.separate_toggle.pack()
        self.search_row = sec.row("Search seed")
        self.search_entry = SeedEntry(self.search_row.control,
                                      lambda v: self._set("search_seed", v))
        self.search_entry.pack()

    def _sync_seeds(self):
        s = self.s
        separate = s["search_seed"] is not None
        uses_search_seed = s["routing"] != EXACT
        self.seed_entry.set_value(s["seed"])
        self.separate_toggle.set_value(separate)
        self.seed_sec.show(self.separate_row.frame, uses_search_seed)
        self.seed_sec.show(self.search_row.frame, uses_search_seed and separate)
        self.search_entry.set_value(s["search_seed"] if separate else s["seed"])

    def _on_separate(self, on):
        self.s["search_seed"] = self.s["seed"] if on else None
        self._changed()

    # ----- animals and severity -----

    def _severity_pair(self):
        """The stored severity limits, forced onto the scale: 1 <= low <= high <= 5."""
        low, high = self.s["severity_range"]
        low = min(max(int(low), SEVERITY_MIN), SEVERITY_MAX)
        high = min(max(int(high), low), SEVERITY_MAX)
        return low, high

    def _severity_clamped(self, label, requested, applied):
        self.notify(f"{label}: {requested:g} is outside the allowed range, so {applied} was used. "
                    f"Severity runs from {SEVERITY_MIN} to {SEVERITY_MAX}, and the two limits "
                    f"cannot cross.", "accent")

    def _build_animals(self, parent):
        sec = self._new_section(parent, "Animals and severity")
        self.animals_sec = sec
        self.animal_mode = sec.add(Segmented(sec.body,
                                             (("Random mix", "random"), ("Set counts", "custom")),
                                             "random", self._on_animal_mode))

        self.random_row = sec.row("Animals", "")
        self.animal_stepper = Stepper(self.random_row.control, 1, 1, 1, self._on_animals)
        self.animal_stepper.pack()

        self.count_rows = []
        for i, species in enumerate(SPECIES):
            hint = "Capped so the total fits this map." if i == 0 else None
            row = sec.row(species.title(), hint)
            stepper = Stepper(row.control, 0, 1, 1, lambda v, i=i: self._on_count(i, v),
                              small=True)
            stepper.pack()
            self.count_rows.append((row, stepper))
        self.total_label = sec.add(tk.Label(sec.body, text="", font=body_font(9, "bold"),
                                            fg=MUTED, bg=SURFACE, anchor="w"), visible=False)

        self.low_row = sec.row("Lowest severity",
                               f"Delay weight, {SEVERITY_MIN} to {SEVERITY_MAX}.")
        self.low_sev = Stepper(
            self.low_row.control, SEVERITY_MIN, SEVERITY_MAX, 1,
            lambda v: self._on_severity(0, v), small=True,
            on_clamp=lambda req, app: self._severity_clamped("Lowest severity", req, app))
        self.low_sev.pack()

        self.high_row = sec.row("Highest severity",
                                "Each animal's severity is drawn between the two.")
        self.high_sev = Stepper(
            self.high_row.control, SEVERITY_MIN, SEVERITY_MAX, 1,
            lambda v: self._on_severity(1, v), small=True,
            on_clamp=lambda req, app: self._severity_clamped("Highest severity", req, app))
        self.high_sev.pack()

    def _sync_animals(self):
        s = self.s
        cap = max_animals(s["map_size"])
        counts = s["species_counts"]
        custom = counts is not None
        sec = self.animals_sec

        self.animal_mode.set_value("custom" if custom else "random")
        self.random_row.hint.config(text=f"Species from the seed. Up to {cap} here.")
        self.animal_stepper.set_bounds(1, cap)
        self.animal_stepper.set_value(s["animals"])
        sec.show(self.random_row.frame, not custom)

        total = sum(counts) if custom else 0
        for i, (row, stepper) in enumerate(self.count_rows):
            sec.show(row.frame, custom)
            if custom:
                others = total - counts[i]
                low = 0 if others > 0 else 1
                stepper.set_bounds(low, max(low, cap - others))
                stepper.set_value(counts[i])
        sec.show(self.total_label, custom)
        if custom:
            self.total_label.config(text=f"{total} animals in total")

        # Each severity limit is bounded by the other, so its stepper stops there
        # instead of accepting a value that would be silently changed.
        low, high = self._severity_pair()
        self.low_sev.set_bounds(SEVERITY_MIN, high)
        self.high_sev.set_bounds(low, SEVERITY_MAX)
        self.low_sev.set_value(low)
        self.high_sev.set_value(high)

    def _on_animal_mode(self, mode):
        if mode == "custom":
            cap = max_animals(self.s["map_size"])
            base, extra = divmod(self.s["animals"], len(SPECIES))
            counts = [base + (1 if i < extra else 0) for i in range(len(SPECIES))]
            self.s["species_counts"] = fit_counts(counts, cap)
            self.s["animals"] = sum(self.s["species_counts"])
        else:
            self.s["species_counts"] = None
        self._changed()

    def _on_animals(self, value):
        self._set("animals", value)

    def _on_count(self, index, value):
        counts = list(self.s["species_counts"])
        counts[index] = value
        self.s["species_counts"] = counts
        self.s["animals"] = sum(counts)
        self._changed()

    def _on_severity(self, index, value):
        low, high = self._severity_pair()
        if index == 0:
            low = min(value, high)
        else:
            high = max(value, low)
        self.s["severity_range"] = (low, high)
        self._changed()

    # ----- vans -----

    def _build_vans(self, parent):
        sec = self._new_section(parent, "Vans", gap=8)
        self.vans_sec = sec
        self.vehicles_row = sec.row("Vans", f"Vans that collect and deliver, 1 to {MAX_VEHICLES}.")
        self.vehicles_stepper = Stepper(self.vehicles_row.control, 1, MAX_VEHICLES, 1,
                                        self._on_vehicles)
        self.vehicles_stepper.pack()
        self.all_row = sec.row("All vans", "")
        self.all_stepper = Stepper(self.all_row.control, 1, VAN_CAP_MAX, 1,
                                   self._on_all_vans, small=True)
        self.all_stepper.pack()

        self.van_rows = []
        for k in range(MAX_VEHICLES):
            line = sec.add(tk.Frame(sec.body, bg=SURFACE), visible=False)
            dot = tk.Canvas(line, width=12, height=12, bg=SURFACE, highlightthickness=0)
            dot.pack(side="left")
            dot.create_oval(1, 1, 11, 11, fill=VEHICLE_COLORS[k % len(VEHICLE_COLORS)],
                            outline="")
            tk.Label(line, text=f"Van {k + 1}", font=body_font(10, "bold"), fg=TEXT,
                     bg=SURFACE).pack(side="left", padx=(8, 0))
            stepper = Stepper(line, 1, VAN_CAP_MAX, 1, lambda v, k=k: self._on_van(k, v),
                              small=True)
            stepper.pack(side="right")
            self.van_rows.append((line, stepper))

    def _sync_vans(self):
        s = self.s
        caps = s["van_capacities"]
        n = s["vehicles"]
        uniform = len(set(caps)) == 1
        self.vehicles_stepper.set_value(n)
        self.all_row.hint.config(text="Sets every van at once." if uniform
                                 else "Vans differ. Set all, or edit one below.")
        self.all_stepper.set_value(caps[0])
        self.all_stepper.set_marked(not uniform)
        for k, (line, stepper) in enumerate(self.van_rows):
            show = k < n
            self.vans_sec.show(line, show)
            if show:
                stepper.set_value(caps[k])

    def _on_vehicles(self, count):
        caps = list(self.s["van_capacities"])
        if count > len(caps):
            caps += [caps[-1]] * (count - len(caps))
        else:
            caps = caps[:count]
        self.s["vehicles"] = count
        self.s["van_capacities"] = caps
        self._changed()

    def _on_all_vans(self, value):
        self.s["van_capacities"] = [value] * self.s["vehicles"]
        self._changed()

    def _on_van(self, index, value):
        caps = list(self.s["van_capacities"])
        caps[index] = value
        self.s["van_capacities"] = caps
        self._changed()

    # ----- shelters -----

    def _build_shelters(self, parent):
        sec = self._new_section(parent, "Shelters")
        self.shel_sec = sec
        grid = tk.Frame(sec.body, bg=SURFACE)
        sec.add(grid)

        for j, species in enumerate(SPECIES, start=1):
            tk.Label(grid, text=species.title(), font=body_font(9, "bold"), fg=MUTED,
                     bg=SURFACE).grid(row=0, column=j, padx=3, pady=(0, 6))
        tk.Label(grid, text="All", font=body_font(10, "bold"), fg=ACCENT,
                 bg=SURFACE).grid(row=1, column=0, sticky="w", pady=(0, 8))
        self.bulk = []
        for j, species in enumerate(SPECIES, start=1):
            stepper = Stepper(grid, 0, SHELTER_CAP_MAX, 1,
                              lambda v, sp=species: self._on_bulk(sp, v), small=True)
            stepper.grid(row=1, column=j, padx=3, pady=(0, 8))
            self.bulk.append(stepper)

        # Every row a map could need is built now. Rows beyond the map's shelter
        # count are removed from the grid, not destroyed.
        self.shelter_row_items = []
        self.shelter_cells = []
        for i in range(MAX_SHELTERS):
            items = []
            label = tk.Label(grid, text=f"Shelter {i}", font=body_font(10), fg=TEXT, bg=SURFACE)
            opts = dict(row=2 + i, column=0, sticky="w", pady=2)
            label.grid(**opts)
            items.append((label, opts))
            cells = []
            for j, species in enumerate(SPECIES, start=1):
                stepper = Stepper(grid, 0, SHELTER_CAP_MAX, 1,
                                  lambda v, i=i, sp=species: self._on_cell(i, sp, v), small=True)
                opts = dict(row=2 + i, column=j, padx=3, pady=2)
                stepper.grid(**opts)
                items.append((stepper, opts))
                cells.append(stepper)
            self.shelter_row_items.append(items)
            self.shelter_cells.append(cells)

        foot = 2 + MAX_SHELTERS
        tk.Label(grid, text="Outlined = edited or different. 0 = refused.", font=body_font(9),
                 fg=FAINT, bg=SURFACE, anchor="w", justify="left",
                 wraplength=230).grid(row=foot, column=0, columnspan=3, sticky="w", pady=(10, 0))
        reset = tk.Label(grid, text="Reset", font=body_font(9, "bold"), fg=ACCENT, bg=SURFACE,
                         cursor="hand2")
        reset.grid(row=foot, column=3, sticky="e", pady=(10, 0))
        reset.bind("<Button-1>", lambda e: self._on_reset_shelters())

    def _sync_shelters(self):
        s = self.s
        n = shelter_count(s["map_size"])
        overrides = s["shelter_capacities"] or {}
        problem = self.problem
        if problem is not None and problem.config.map_size != s["map_size"]:
            problem = None

        def value(i, species):
            if problem is not None:
                shelter = problem.shelter_map.get(i)
                return shelter.initial.get(species, 0) if shelter is not None else 0
            return overrides.get((i, species), 0)

        if n != self._shown_shelters:
            self._shown_shelters = n
            for i, items in enumerate(self.shelter_row_items):
                for widget, opts in items:
                    if i < n:
                        widget.grid(**opts)
                    else:
                        widget.grid_remove()

        for i in range(n):
            for j, species in enumerate(SPECIES):
                cell = self.shelter_cells[i][j]
                cell.set_value(value(i, species))
                cell.set_marked((i, species) in overrides)

        for j, species in enumerate(SPECIES):
            column = [value(i, species) for i in range(n)]
            self.bulk[j].set_value(column[0] if column else 0)
            self.bulk[j].set_marked(len(set(column)) > 1)

    def _on_bulk(self, species, value):
        n = shelter_count(self.s["map_size"])
        overrides = dict(self.s["shelter_capacities"] or {})
        for i in range(n):
            overrides[(i, species)] = value
        self.s["shelter_capacities"] = overrides
        self._changed()

    def _on_cell(self, shelter_id, species, value):
        overrides = dict(self.s["shelter_capacities"] or {})
        overrides[(shelter_id, species)] = value
        self.s["shelter_capacities"] = overrides
        self._changed()

    def _on_reset_shelters(self):
        self.s["shelter_capacities"] = None
        self._changed()

    # ----- assignment -----

    def _build_assign(self, parent):
        sec = self._new_section(parent, "Assignment")
        self.assign_sec = sec
        self.assign_seg = sec.add(Segmented(sec.body, ASSIGN_CHOICES, self.s["assignment"],
                                            lambda key: self._set("assignment", key)))
        self.assign_hint = sec.add(note_label(sec.body, ""))

    def _sync_assign(self):
        method = self.s["assignment"]
        exact = self.s["routing"] == EXACT
        self.assign_sec.show(self.assign_seg, not exact)
        self.assign_seg.set_value(method)
        self.assign_hint.config(text=("Exact chooses shelters and vehicle routes together."
                                      if exact else ASSIGN_NOTES[method]))

    # ----- routing -----

    def _build_routing(self, parent):
        sec = self._new_section(parent, "Plan method")
        self.route_sec = sec
        self.route_seg = sec.add(Segmented(sec.body, ROUTE_CHOICES, self.s["routing"],
                                           lambda key: self._set("routing", key)))
        self.route_hint = sec.add(note_label(sec.body, ""))

        self.effort_title = sec.add(tk.Label(sec.body, text="Effort", font=body_font(10, "bold"),
                                             fg=ACCENT, bg=SURFACE, anchor="w"))
        self.effort_box = sec.add(tk.Frame(sec.body, bg=SURFACE))
        self.effort_seg = Segmented(self.effort_box, [(k, k) for k in EFFORT], None,
                                    self._on_effort)
        self.effort_seg.pack(fill="x")
        self.effort_caption = tk.Label(self.effort_box, text="", font=body_font(9), fg=MUTED,
                                       bg=SURFACE, anchor="w")
        self.effort_caption.pack(anchor="w", pady=(8, 0))

        self.adv_head = sec.add(tk.Label(sec.body, text="", font=body_font(10, "bold"),
                                         fg=TEXT, bg=SURFACE, anchor="w", cursor="hand2"))
        self.adv_head.bind("<Button-1>", lambda e: self._toggle_adv())

        self.adv_rows = []
        for key, title, hint, low, high, step, cast, methods in ADVANCED:
            row = sec.row(title, hint)
            stepper = Stepper(row.control, low, high, step,
                              lambda v, k=key: self._set(k, v), cast=cast)
            stepper.pack()
            row.frame.pack_forget()
            self.adv_rows.append((key, methods, row, stepper))

    def _sync_routing(self):
        s = self.s
        method = s["routing"]
        sec = self.route_sec
        self.route_seg.set_value(method)
        error = exact_run_error(s)
        self.route_hint.config(text=error or ROUTE_NOTES[method], fg=DANGER if error else MUTED)

        search = method in ("hill", "anneal")
        sec.show(self.effort_title, search)
        sec.show(self.effort_box, search)
        sec.show(self.adv_head, search)
        self.adv_head.config(text=("\u25BE " if self._adv_open else "\u25B8 ")
                             + "Advanced search settings")
        if search:
            self.effort_seg.set_value(self._match(EFFORT))
            if method == "anneal":
                caption = f"{s['iterations']} moves in total"
            else:
                caption = f"{s['restarts']} restarts, {s['iterations']} moves each"
            self.effort_caption.config(text=caption)

        for key, methods, row, stepper in self.adv_rows:
            show = search and self._adv_open and method in methods
            sec.show(row.frame, show)
            stepper.set_value(s[key])

    def _on_effort(self, name):
        self.s.update(EFFORT[name])
        self._changed()

    def _toggle_adv(self):
        self._adv_open = not self._adv_open
        self._changed()

    # ----- costs -----

    def _build_costs(self, parent):
        sec = self._new_section(parent, "Costs and timing")
        self.cost_seg = sec.add(Segmented(sec.body, [(k, k) for k in COSTS], None, self._on_cost))
        self.cost_steppers = {}
        for key, title, hint, low, high, step in COST_ROWS:
            row = sec.row(title, hint)
            stepper = Stepper(row.control, low, high, step,
                              lambda v, k=key: self._set(k, v), cast=float)
            stepper.pack()
            self.cost_steppers[key] = stepper

    def _sync_costs(self):
        self.cost_seg.set_value(self._match(COSTS))
        for key, stepper in self.cost_steppers.items():
            stepper.set_value(self.s[key])

    def _on_cost(self, name):
        self.s.update(COSTS[name])
        self._changed()

    # ----- display -----

    def _build_display(self, parent):
        sec = self._new_section(parent, "Display")
        self.display_sec = sec
        self.fit_row = sec.row("Fit to window",
                               "On: the map fills the window. Off: use the cell size.")
        self.fit_toggle = Toggle(self.fit_row.control, self._on_fit)
        self.fit_toggle.pack()

        self.cell_row = sec.row("Cell size", "Inches per map cell.")
        self.cell_stepper = Stepper(self.cell_row.control, 0.1, 10, 0.1,
                                    lambda v: self._set("cell", v), cast=float)
        self.cell_stepper.pack()

        self.interval_head = sec.add(tk.Frame(sec.body, bg=SURFACE))
        tk.Label(self.interval_head, text="Frame interval", font=body_font(11, "bold"),
                 fg=TEXT, bg=SURFACE).pack(side="left")
        self.interval_value = tk.Label(self.interval_head, text="", font=display_font(11),
                                       fg=ACCENT, bg=SURFACE, width=8, anchor="e")
        self.interval_value.pack(side="right")
        self.interval_slider = sec.add(Slider(sec.body, INTERVAL_MIN, INTERVAL_MAX,
                                              INTERVAL_STEP, self._on_interval))

        self.routes_row = sec.row("Show full route lines", "Draws each van's whole route.")
        self.routes_toggle = Toggle(self.routes_row.control,
                                    lambda v: self._set("show_routes", v))
        self.routes_toggle.pack()

    def _sync_display(self):
        s = self.s
        self.fit_toggle.set_value(s["fit"])
        self.cell_stepper.set_value(s["cell"])
        self.display_sec.show(self.cell_row.frame, not s["fit"])
        self.interval_value.config(text=f"{s['interval']} ms")
        self.interval_slider.set_value(s["interval"])
        self.routes_toggle.set_value(s["show_routes"])

    def _on_fit(self, value):
        self._set("fit", value)

    def _on_interval(self, value):
        self.s["interval"] = value          # display only: nothing to rebuild
        self.interval_value.config(text=f"{value} ms")

    # ----- recent runs -----

    def _build_history(self, parent):
        sec = self._new_section(parent, "Recent runs", "Click to reuse", gap=6)
        self.history_sec = sec
        self.history_labels = []
        for i in range(HISTORY_LIMIT):
            label = tk.Label(sec.body, text="", font=body_font(9), fg=TEXT, bg=SURFACE_2,
                             anchor="w", justify="left", padx=10, pady=7, wraplength=300,
                             cursor="hand2")
            label.bind("<Button-1>", lambda e, i=i: self._pick_history(i))
            label.bind("<Enter>", lambda e, w=label: w.configure(bg=SURFACE_3))
            label.bind("<Leave>", lambda e, w=label: w.configure(bg=SURFACE_2))
            sec.add(label, visible=False)
            self.history_labels.append(label)
        sec.outer.pack_forget()             # shown once a run exists

    def _pick_history(self, index):
        if index < len(self._history_entries):
            self.on_history(self._history_entries[index])


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------

class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Animal Rescue Planner · Planner + Compare")
        self.configure(bg=BG)
        self.minsize(*MIN_WINDOW)
        self._fullscreen = False
        self._legend_cols = 0
        self._legend_items = []
        self._instance_key = None         # settings the current instance was built from
        self._last = None                 # (size, problem, error) for the preview
        self._board_key = None            # geometry the terrain was last drawn at
        self._preview_job = None
        self._active_tab = "planner"
        self.report_windows = []          # open comparison report windows
        self.history = deque(load_recent_runs(), maxlen=HISTORY_LIMIT)

        # The header and footer are packed before the body, so the body can
        # never push them off screen.
        self._build_header()
        self._build_footer()

        self.workspace = tk.Frame(self, bg=BG)
        self.workspace.pack(fill="both", expand=True)

        self.planner_page = tk.Frame(self.workspace, bg=BG)
        self.planner_page.columnconfigure(1, weight=1)
        self.planner_page.rowconfigure(0, weight=1)
        self.panel = SettingsPanel(
            self.planner_page,
            on_change=self._refresh,
            on_history=self._apply,
            notify=lambda text, kind="accent": self.set_status(text, kind),
        )
        self.panel.grid(row=0, column=0, sticky="ns", padx=(0, 20))
        self.panel.set_history(list(self.history))
        self.right = tk.Frame(self.planner_page, bg=BG)
        self.right.grid(row=0, column=1, sticky="nsew")
        self._build_preview(self.right)

        self.compare_setup = ComparisonSetup(self.workspace, on_run=self._open_comparison)

        self.bind("<Return>", self._run_active_tab)
        self.bind("<Control-m>", lambda e: self.compare())
        self.bind("<F11>", lambda e: self.set_fullscreen(not self._fullscreen))
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))

        self._show_tab("planner")
        self._refresh()
        count = self.panel.preset_count()
        plural = "" if count == 1 else "s"
        self.set_status(f"Ready. {count} saved preset{plural}. Pick one, or set up a scenario, "
                        f"then choose Run or Compare.", "muted")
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
        head.pack(side="top", fill="x", padx=24, pady=(20, 12))

        pills = tk.Frame(head, bg=BG)
        pills.pack(side="right", anchor="n", pady=4)
        self.seed_pill = tk.Label(pills, text="", font=body_font(9, "bold"), fg=MUTED,
                                  bg=SURFACE_2, padx=12, pady=6, width=14)
        self.seed_pill.pack(side="right", padx=(12, 0))
        logo = tk.Canvas(head, width=42, height=42, bg=BG, highlightthickness=0)
        logo.pack(side="left")
        round_rect(logo, 0, 0, 42, 42, 12, fill=ACCENT, outline="")
        draw_star(logo, 21, 22, 13, ACCENT_INK)

        titles = tk.Frame(head, bg=BG)
        titles.pack(side="left", padx=(14, 12))
        tk.Label(titles, text="Animal Rescue Planner", font=display_font(20),
                 fg=TEXT, bg=BG).pack(anchor="w")
        tk.Label(titles, text="Assign animals to shelters, then route the vehicles to collect them.",
                 font=body_font(10), fg=MUTED, bg=BG).pack(anchor="w", pady=(1, 0))

    def _build_footer(self):
        # Packed bottom-first: the bar goes to the very bottom, then the rule
        # sits on top of it.
        bar = tk.Frame(self, bg=SURFACE)
        bar.pack(side="bottom", fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(side="bottom", fill="x")

        inner = tk.Frame(bar, bg=SURFACE)
        inner.pack(fill="x", padx=24, pady=12)

        # Right-hand items are packed first, so they keep their place when the
        # status text is long. Their labels change with the tab (see _sync_footer).
        self.run_btn = PillButton(inner, "Run", self.run, bg=SURFACE, fill=ACCENT,
                                  hover=ACCENT_HOVER, fg=ACCENT_INK)
        self.run_btn.pack(side="right")
        self.compare_btn = tk.Button(
            inner, text="Compare", command=self.compare, bg=BLUE, fg=BG,
            activebackground="#bdd4ff", activeforeground=BG, relief="flat",
            font=body_font(11, "bold"), padx=16, pady=8, cursor="hand2",
        )
        self.compare_btn.pack(side="right", padx=(10, 12))

        status = tk.Frame(inner, bg=SURFACE)
        status.pack(side="left", fill="x", expand=True)
        self.status_dot = tk.Canvas(status, width=10, height=10, bg=SURFACE,
                                    highlightthickness=0)
        self.status_dot.pack(side="left", pady=1)
        self.status_label = tk.Label(status, text="", font=body_font(10), fg=MUTED,
                                     bg=SURFACE, anchor="w", justify="left", wraplength=560)
        self.status_label.pack(side="left", padx=(10, 0))

    def _sync_footer(self):
        """The footer buttons follow the tab: on Compare, the main button runs the
        comparison and the secondary button returns to the Planner."""
        if self._active_tab == "compare":
            self.run_btn.set_label("Run comparison", self.compare_setup.run)
            self.compare_btn.config(text="Planner", command=self.show_planner)
        else:
            self.run_btn.set_label("Run", self.run)
            self.compare_btn.config(text="Compare", command=self.compare)

    def set_status(self, text, kind="muted"):
        color = STATUS_COLORS[kind]
        self.status_label.config(text=text, fg=color)
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 9, 9, fill=color, outline="")

    # ----- tabs -----

    def _show_tab(self, name):
        """Shows one page and hides the other. Both pages share the same workspace."""
        if name == "compare":
            self.planner_page.pack_forget()
            self.compare_setup.pack(fill="both", expand=True, padx=24, pady=(12, 18))
            self.title("Animal Rescue Planner · Compare runs")
        else:
            self.compare_setup.pack_forget()
            self.planner_page.pack(fill="both", expand=True, padx=24, pady=(12, 18))
            self.title("Animal Rescue Planner · Planner + Compare")
        self._active_tab = name
        self._sync_footer()

    def show_planner(self):
        if self._active_tab == "planner":
            return
        self._show_tab("planner")
        self.set_status("Choose a scenario, then select Run or Compare.")

    def compare(self):
        """Opens the Compare tab with the current settings as the scenario."""
        opts, error = self._scenario()
        self.compare_setup.set_scenario(opts, self.panel.loaded_name())
        if self._active_tab != "compare":
            self._show_tab("compare")
        if error:
            self.set_status(error, "error")
        else:
            self.set_status("Choose what to compare, then run it. Each comparison opens in its "
                            "own report window.")

    def _run_active_tab(self, _event):
        if self._active_tab == "compare":
            self.compare_setup.run()
        else:
            self.run()
        return "break"

    # ----- preview (right column) -----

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
        items = (("animals", "Animals"), ("vehicles", "Vans"),
                 ("shelters", "Shelters"), ("roads", "Road cells"))
        for col, (key, caption) in enumerate(items):
            tiles.columnconfigure(col, weight=1, uniform="tiles")
            tile = tk.Frame(tiles, bg=SURFACE_2)
            tile.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
            value = tk.Label(tile, text="0", font=display_font(18), fg=ACCENT, bg=SURFACE_2,
                             width=6, anchor="w")
            value.pack(anchor="w", padx=14, pady=(10, 0))
            tk.Label(tile, text=caption, font=body_font(9), fg=MUTED,
                     bg=SURFACE_2).pack(anchor="w", padx=14, pady=(0, 10))
            self.tile_values[key] = value

        self.preview = tk.Canvas(card, bg=SURFACE, highlightthickness=0)
        self.preview.pack(fill="both", expand=True, padx=20)
        self.preview.bind("<Configure>", self._on_preview_configure)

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

    def _on_preview_configure(self, _event):
        """Resizing redraws once the drag settles, not on every pixel."""
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(PREVIEW_DEBOUNCE_MS, self._run_preview_job)

    def _run_preview_job(self):
        self._preview_job = None
        self._redraw_preview()

    def _board_geometry(self, size):
        cv = self.preview
        w, h = cv.winfo_width(), cv.winfo_height()
        if w < 80 or h < 80:
            return None
        grid = load_grid(size)
        rows, cols = len(grid), len(grid[0])
        fit = min((w - 2 * BOARD_INSET) // cols, (h - 2 * BOARD_INSET) // rows)
        cell = max(3, min(MAX_CELL_PX, fit))
        ox = (w - cols * cell) // 2
        oy = (h - rows * cell) // 2
        return cell, ox, oy, w, h

    def _redraw_preview(self):
        """The terrain is redrawn only when the board's size or position changes.
        Everything else on the board is in the 'overlay' tag and is replaced."""
        if self._last is None:
            return
        size, problem, error = self._last
        geo = self._board_geometry(size)
        if geo is None:
            return
        cell, ox, oy, w, h = geo
        key = (size, cell, ox, oy)
        if key != self._board_key:
            self.preview.delete("all")
            self._draw_terrain(size, cell, ox, oy)
            self._board_key = key
        self._draw_overlay(cell, ox, oy, w, h, problem, error)

    def _draw_terrain(self, size, cell, ox, oy):
        cv = self.preview
        grid = load_grid(size)
        rows, cols = len(grid), len(grid[0])
        round_rect(cv, ox - BOARD_FRAME, oy - BOARD_FRAME,
                   ox + cols * cell + BOARD_FRAME, oy + rows * cell + BOARD_FRAME, 14,
                   fill=BOARD_BG, outline="", tags=("terrain",))
        edge = BOARD_BG if cell >= 7 else ""
        width = 1 if edge else 0
        for r in range(rows):
            for c in range(cols):
                x0 = ox + c * cell
                y0 = oy + r * cell
                cv.create_rectangle(x0, y0, x0 + cell, y0 + cell,
                                    fill=TERRAIN_FACE.get(grid[r][c], PV_ROAD),
                                    outline=edge, width=width, tags=("terrain",))

    def _draw_overlay(self, cell, ox, oy, w, h, problem, error):
        cv = self.preview
        cv.delete("overlay")
        if error:
            cv.create_text(w // 2, h // 2, text=error, fill=DANGER,
                           font=body_font(11, "bold"), width=w - 80, justify="center",
                           tags=("overlay",))
            return
        if problem is None:
            return

        def center(node):
            r, c = node
            return ox + c * cell + cell / 2, oy + r * cell + cell / 2

        bx, by = center(problem.map_instance.base_node)
        draw_star(cv, bx, by, 0.42 * cell, PV_BASE, "overlay")
        for shelter in problem.shelters:
            cx, cy = center(shelter.node)
            color = PV_OVERFLOW if shelter.is_overflow else PV_SHELTER
            draw_house(cv, cx, cy, 0.38 * cell, color, "overlay")

        paw = max(3.0, 0.36 * cell)
        for animal in problem.animals:
            if not animal.needs_shelter:
                continue
            cx, cy = center(animal.node)
            draw_paw(cv, cx, cy, paw, SPECIES_COLORS.get(animal.species, TEXT), "overlay")

    # ----- behaviour -----

    def _set_tiles(self, problem):
        if problem is None:
            for key in ("animals", "vehicles", "shelters"):
                self.tile_values[key].config(text="-")
            return
        animals = [a for a in problem.animals if a.needs_shelter]
        self.tile_values["animals"].config(text=str(len(animals)))
        self.tile_values["vehicles"].config(text=str(len(problem.vehicles)))
        self.tile_values["shelters"].config(text=str(len(problem.shelters) - 1))

    def _title_for(self, problem, settings):
        size = settings["map_size"]
        counts = {}
        for animal in problem.animals:
            if animal.needs_shelter:
                counts[animal.species] = counts.get(animal.species, 0) + 1
        mix = "   ".join(f"{sp.title()} {counts[sp]}" for sp in SPECIES if sp in counts)
        title = f"{size} x {size}  \u00B7  seed {settings['seed']}"
        return f"{mix}   \u00B7   {title}" if mix else title

    def _refresh(self):
        """Runs after every change. The panel is already up to date; this rebuilds
        the instance and the preview only when a setting that affects them changed."""
        settings = self.panel.run_settings()
        size = settings["map_size"]
        self.seed_pill.config(text=f"Seed {settings['seed']}")
        self.tile_values["roads"].config(text=str(max_animals(size)))
        key = repr(sorted(settings.items()))
        if key == self._instance_key:
            return
        self._instance_key = key

        try:
            problem = build_instance(run_options(**settings))
        except ValueError as err:
            self.panel.show_problem(None)
            self._set_tiles(None)
            self.preview_title.config(text=f"{size} x {size}")
            self._last = (size, None, str(err))
            self._redraw_preview()
            return

        self.panel.show_problem(problem)
        self._set_tiles(problem)
        self.preview_title.config(text=self._title_for(problem, settings))
        self._last = (size, problem, None)
        self._redraw_preview()

    def run(self):
        settings = self.panel.run_settings()
        display = self.panel.display_settings()
        try:
            opts = run_options(**settings)
            error = exact_run_error(opts)
            if error:
                raise ValueError(error)
            build_instance(opts)            # confirms the map can hold these settings
        except ValueError as err:
            self.set_status(str(err), "error")
            return

        args = build_visualizer_args(opts, display["cell"], display["interval"],
                                     display["show_routes"])

        # The visualizer runs as its own process. Its output is discarded, so no
        # log file is written. A failure at start-up is reported by exit code.
        try:
            proc = subprocess.Popen(args, cwd=HERE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        except OSError as err:
            self.set_status(f"Could not start the visualizer: {err}", "error")
            return
        self.after(1500, lambda: self._check_started(proc))

        name = self.panel.loaded_name()
        label = (f"{name}  \u00B7  " if name else "") + run_label(opts)
        self.history.appendleft({"label": label, "settings": self.panel.all_settings()})
        self.panel.set_history(list(self.history))
        action = "Started" if opts["routing"] == EXACT else "Opened"
        self.set_status(f"{action} {label}.", "accent")
        self._save_history()

    def _scenario(self):
        """The current settings as a run, or (None, message) when they cannot be used.
        The exact-benchmark limits are not checked here, because the comparison
        only needs them when the benchmark switch is on."""
        try:
            opts = run_options(**self.panel.run_settings())
            build_instance(opts)
        except ValueError as err:
            return None, str(err)
        return opts, None

    def _open_comparison(self, choice):
        """Called by the Compare tab. Opens the comparison in its own report window,
        as Run opens the visualizer."""
        opts, error = self._scenario()
        if error:
            self.set_status(error, "error")
            return
        job = ComparisonJob(
            opts=opts,
            display=self.panel.display_settings(),
            mode=choice["mode"],
            methods=tuple(choice["methods"]),
            shared=choice["shared"],
            benchmark=bool(choice["benchmark"]),
            seeds=int(choice["seeds"]),
            preset_name=self.panel.loaded_name(),
        )
        window = ComparisonWindow(self, job)
        self.report_windows = self._live_reports() + [window]
        self.set_status(f"Opened comparison: {job.title}.", "accent")

    def _live_reports(self):
        """The report windows that are still open. Closed ones are dropped."""
        alive = []
        for window in self.report_windows:
            try:
                if window.winfo_exists():
                    alive.append(window)
            except tk.TclError:
                pass
        self.report_windows = alive
        return alive

    def _save_history(self):
        try:
            save_recent_runs(list(self.history))
        except OSError as err:
            self.set_status(f"Could not save the recent runs: {err}", "error")

    def _check_started(self, proc):
        """Shows an error in the status line if the visualizer exited straight away."""
        code = proc.poll()
        if code is None or code == 0:
            return
        self.set_status(f"The visualizer stopped with exit code {code}.", "error")

    def _apply(self, entry):
        """Restores every setting of a recent run."""
        self.panel.load(entry["settings"])
        self._refresh()
        self.set_status("Settings restored from a recent run.", "muted")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Launch the Animal Rescue Planner.")
    parser.add_argument("--compare", action="store_true", help="start on the Compare runs tab")
    args = parser.parse_args()
    app = Launcher()
    if args.compare:
        print("Opening Compare runs.", flush=True)
        app.after_idle(app.compare)
    app.mainloop()