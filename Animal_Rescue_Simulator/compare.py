"""
Compare two plans on the same scenario, over one or more seeds.

ComparisonSetup (the Compare tab) chooses what to compare. Run comparison opens a
report window (ComparisonWindow). The comparison runs in a separate process, so the
window stays responsive, and each seed appears as soon as it finishes.

Report pages:
  Overview  verdict, totals, and cost breakdown
  Plans     per-plan cards with assignment and routing statistics
  Charts    routing convergence, shelter loads, assignment progress, and
            route-move acceptance
  Search    assignment search trees and route-search graphs for each plan
  Seeds     every seed, with a totals chart

Fairness rules used by every comparison:
  * Both plans use the same instance, distance matrix and search seed.
  * An assignment comparison shares one routing method. A routing comparison shares
    one assignment per seed, solved once.
  * Hill climbing and annealing get the same number of candidate moves:
    restarts x iterations for hill climbing, and that total for annealing.
  * The exact benchmark, when enabled, is the joint optimum of the same instance.
"""

import math
import multiprocessing
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass
from statistics import mean
from typing import Optional

from csp import TRACE_SOLUTION, assignment_cost
from experiments import EXACT, ExactSearchStopped, solve_exact
from interfaces import CostBreakdown, Solution
from search import move_summary
from search_tree import SearchTree, TreeCanvas
from route_trace import (CHART_COLORS, MOVE_ORDER, MOVE_SHORT, MoveTable, RouteChart,
                         route_legend)
from visualize import (EXACT_DEMO_SCOPE, EXACT_DEMO_SECONDS, TREE_COLORS,
                       TREE_DOT_LEGEND, TREE_LINE_LEGEND, Visualizer, build_run,
                       exact_run_error, replay_paths, run_assignment, run_routing)

ASSIGNMENT = "assignment"
ROUTING = "routing"
ASSIGN_NAMES = {"greedy": "Greedy", "csp": "CSP"}
ROUTE_NAMES = {"greedy": "Greedy", "hill": "Hill climbing", "anneal": "Simulated annealing"}
ASSIGN_OPTIONS = (("greedy", "Greedy"), ("csp", "CSP"))
ROUTE_OPTIONS = (("greedy", "Greedy"), ("hill", "Hill climbing"), ("anneal", "Annealing"))
TAB_OPTIONS = (("overview", "Overview"), ("plans", "Plans"), ("charts", "Charts"),
               ("search", "Search"), ("seeds", "Seeds"))
MAX_SEEDS = 10
TRACE_LIMIT = 150_000
POLL_MS = 60
TREE_H = 340
SCROLL_STEP = 40                # pixels per wheel notch

# Palette, shared with the launcher and the visualizer
BG = "#0c121a"
SURFACE = "#141d29"
SURFACE_2 = "#1b2634"
SURFACE_3 = "#233142"
TRACK = "#0a1017"
BORDER = "#24324a"
GRID = "#1e2a3a"
TEXT = "#eef3f8"
MUTED = "#90a1b5"
FAINT = "#5f7086"
ACCENT = "#ff7a2f"
ACCENT_HOVER = "#ff9559"
ACCENT_INK = "#1a0f06"
OK = "#3fd29a"
WARN = "#ffb547"
DANGER = "#ff6b6b"
BLUE = "#8fb8ff"
PLAN_COLORS = {"a": "#6cc0ff", "b": "#c39bff"}
PART_COLORS = {"distance": "#5fd39a", "severity": "#ffb547", "overflow": "#ff6b6b"}
PART_LABELS = (("distance", "Vehicle distance"),
               ("severity", "Severity delay"),
               ("overflow", "Overflow fees"))


# ---------------------------------------------------------------------------
# Fonts and formatting
# ---------------------------------------------------------------------------

_FAMILIES = None


def _family(name, fallback="Helvetica"):
    global _FAMILIES
    if _FAMILIES is None:
        try:
            _FAMILIES = set(tkfont.families())
        except (tk.TclError, RuntimeError):
            _FAMILIES = set()
    return name if name in _FAMILIES else fallback


def display_font(size):
    return (_family("Bahnschrift"), size, "bold")


def body_font(size, weight="normal"):
    return (_family("Segoe UI"), size, weight)


def _equal(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-7)


def _fmt(value):
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _int(value):
    return f"{float(value):,.0f}"


def _secs(seconds):
    if seconds is None:
        return "\u2014"
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def _delta(value, kind):
    if abs(value) < 1e-9:
        return "0"
    sign = "+" if value > 0 else "\u2212"
    size = abs(value)
    if kind == "time":
        return f"{sign}{size * 1000:,.0f} ms" if size < 1 else f"{sign}{size:,.2f} s"
    if kind == "count":
        return f"{sign}{size:,.0f}" if float(size).is_integer() else f"{sign}{size:,.1f}"
    return f"{sign}{_fmt(size)}"


def _format(value, kind):
    if kind == "time":
        return _secs(value)
    if kind == "count":
        return _int(value)
    return _fmt(value)


def _gap(total, optimum):
    extra = max(0.0, total - optimum)
    if _equal(extra, 0):
        return "optimal"
    if optimum <= 0:
        return f"+{_fmt(extra)} cost"
    pct = 100.0 * extra / optimum
    return "+<0.1 %" if pct < 0.1 else f"+{pct:.1f} %"


def _pct(value):
    return f"{value:.0f} %"


def _nice_ticks(lo, hi, count=5):
    """Round tick values that cover [lo, hi], and the step between them."""
    if not hi > lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = 10 * magnitude
    for multiple in (1, 2, 2.5, 5, 10):
        if multiple * magnitude >= raw:
            step = multiple * magnitude
            break
    first = math.floor(lo / step + 1e-9) * step
    last = math.ceil(hi / step - 1e-9) * step
    ticks = []
    value = first
    while value <= last + step * 1e-6:
        ticks.append(round(value, 10))
        value += step
    if len(ticks) < 2:
        ticks = [ticks[0], ticks[0] + step]
    return ticks, step


def _tick_text(value):
    if float(value).is_integer():
        return f"{value:,.0f}"
    decimals = 1
    while decimals < 4 and abs(round(value, decimals) - value) > 1e-9:
        decimals += 1
    return f"{value:,.{decimals}f}"


def _count(value):
    return f"{value:,.0f}"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _weighted(opts, plan, part):
    """One part of a plan's total cost, weighted the way the solver weighted it."""
    if part == "distance":
        return opts["w_dist"] * plan.cost.distance
    if part == "severity":
        return opts["w_sev"] * plan.cost.severity_delay
    return opts["w_over"] * plan.cost.overflow_count


def _moves(plan):
    details = plan.routing_stats.get("details") or {}
    if "moves_tried" in details:
        return details["moves_tried"]
    if "steps" in details:
        return details["steps"]
    return 0


def _loads(plan):
    counts = {}
    for sid in plan.solution.assignment.values():
        counts[sid] = counts.get(sid, 0) + 1
    return counts


def _accepts(shelter):
    if shelter.is_overflow:
        return "every species"
    parts = [f"{sp} {cap}" for sp, cap in sorted(shelter.initial.items()) if cap > 0]
    return ", ".join(parts) or "nothing"


def _convergence_points(plan, xend):
    """(evaluations, best route cost) pairs, ending at the final cost."""
    rs = plan.routing_stats or {}
    history = rs.get("history") or []
    final = float(rs.get("final_cost", rs.get("start_cost", 0.0)))
    if not history:
        start = float(rs.get("start_cost", final))
        return [(0.0, start), (float(max(xend, 1)), start)]
    points = [(float(e), float(c)) for e, c in history]
    end = max(float(rs.get("evaluations", points[-1][0])), points[-1][0])
    points.append((end, final))
    return points


def _assign_points(plan):
    """(trace position, best assignment distance) pairs for the assignment search.
    The solver ranks complete assignments by (overflow, distance), so this line can
    rise when a better overflow count is found."""
    points = []
    for position, event in enumerate(plan.trace, 1):
        if event[0] == TRACE_SOLUTION and event[3] is not None:
            points.append((float(position), float(event[3][1])))
    total = float(max(1, len(plan.trace)))
    if not points:
        return [(total, float(plan.assignment_distance))]
    if points[-1][0] < total:
        points.append((total, points[-1][1]))
    return points


def _assignment_rows(plan):
    stats = plan.assignment_stats or {}
    rows = [("Method", plan.assignment_label)]
    if "nodes" in stats:
        rows += [
            ("Nodes explored", _int(stats["nodes"])),
            ("Backtracks", _int(stats["backtracks"])),
            ("Bound prunes", _int(stats["bound_prunes"])),
            ("Dead ends", _int(stats["wipeouts"])),
            ("Complete assignments", _int(stats["solutions"])),
        ]
    else:
        rows.append(("Search", "None, one pass"))
    rows += [("Assignment runtime", _secs(stats.get("runtime"))),
             ("Assignment distance", _fmt(plan.assignment_distance))]
    return rows


def _routing_rows(plan):
    rs = plan.routing_stats or {}
    method = rs.get("method", "")
    details = rs.get("details") or {}
    start = float(rs.get("start_cost", 0.0))
    final = float(rs.get("final_cost", start))
    improvement = f"{(start - final) / start * 100:.1f} %" if start > 0 else "\u2014"
    rows = [("Method", ROUTE_NAMES.get(method, method or "\u2014"))]
    if method == "greedy":
        rows.append(("Search", "None, one pass"))
    else:
        rows.append(("Candidate moves (budget)", _int(_moves(plan))))
        rows.append(("Cost evaluations", _int(rs.get("evaluations", 0))))
        if method == "anneal" and "acceptance_rate" in details:
            rows.append(("Accepted moves", f"{details['acceptance_rate'] * 100:.1f} %"))
        if method == "hill" and "improving_moves" in details:
            rows.append(("Improving moves", _int(details["improving_moves"])))
    rows += [("Start cost", _fmt(start)),
             ("Final cost", _fmt(final)),
             ("Improvement", improvement),
             ("Routing runtime", _secs(plan.routing_time)),
             ("Search seed", str(rs.get("seed", "\u2014")))]
    return rows


METRICS = (
    ("Total cost", lambda p: p.cost.total, "cost", True),
    ("Vehicle distance", lambda p: p.cost.distance, "cost", True),
    ("Severity delay", lambda p: p.cost.severity_delay, "cost", True),
    ("Overflow animals", lambda p: p.cost.overflow_count, "count", True),
    ("Assignment distance", lambda p: p.assignment_distance, "cost", True),
    ("Assignment runtime", lambda p: p.assignment_stats.get("runtime") or 0.0, "time", True),
    ("Routing runtime", lambda p: p.routing_time or 0.0, "time", True),
    ("Candidate moves (budget)", lambda p: _moves(p), "count", False),
    ("Cost evaluations", lambda p: p.routing_stats.get("evaluations", 0), "count", False),
)


# ---------------------------------------------------------------------------
# Results. These classes cross the process boundary, so they live in this module.
# ---------------------------------------------------------------------------

class ReplayTrace(list):
    """Keeps a search trace for replay. A trace longer than TRACE_LIMIT is dropped,
    and its replay then starts from the final assignment."""

    def __init__(self):
        super().__init__()
        self.omitted = False

    def append(self, event):
        if self.omitted:
            return
        if len(self) >= TRACE_LIMIT:
            self.clear()
            self.omitted = True
        else:
            super().append(event)


@dataclass
class PlanResult:
    title: str
    subtitle: str
    solution: Solution
    cost: CostBreakdown
    assignment_distance: float
    assignment_label: str
    assignment_stats: dict
    routing_stats: dict
    trace: list
    trace_omitted: bool
    routing_time: Optional[float]


@dataclass
class SeedResult:
    seed: int
    problem: object
    dist: dict
    paths: dict
    plans: tuple
    benchmark: Optional[PlanResult] = None
    benchmark_message: str = ""


@dataclass
class ComparisonJob:
    """Everything one report window needs. It stays in the launcher's process."""
    opts: dict
    display: dict
    mode: str
    methods: tuple
    shared: str
    benchmark: bool
    seeds: int
    preset_name: Optional[str] = None

    @property
    def title(self):
        if self.mode == ASSIGNMENT:
            return (f"{ASSIGN_NAMES[self.methods[0]]} vs {ASSIGN_NAMES[self.methods[1]]}"
                    f" \u00b7 {ROUTE_NAMES[self.shared]} routing")
        return (f"{ROUTE_NAMES[self.methods[0]]} vs {ROUTE_NAMES[self.methods[1]]}"
                f" \u00b7 {ASSIGN_NAMES[self.shared]} assignment")


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------

def _solve_assignment(problem, dist, method):
    trace = ReplayTrace()
    assignment, label, stats = run_assignment(problem, dist, method, trace)
    return assignment, (label, stats, trace)


def _record_plan(problem, dist, solution, title, subtitle, assigned, routing_stats,
                 routing_time):
    if not problem.is_feasible(solution):
        raise RuntimeError(f"{title} returned an infeasible plan.")
    label, assignment_stats, trace = assigned
    return PlanResult(
        title=title,
        subtitle=subtitle,
        solution=solution,
        cost=problem.evaluate(solution, dist),
        assignment_distance=assignment_cost(problem, solution.assignment, dist)[1],
        assignment_label=label,
        assignment_stats=assignment_stats,
        routing_stats=routing_stats,
        trace=list(trace),
        trace_omitted=bool(getattr(trace, "omitted", False)),
        routing_time=routing_time,
    )


ROUTE_REPORT_SECONDS = 0.12     # the shortest gap between live route updates

# One plain-language sentence per stage, shown in the live panel
LIVE_NOTES = {
    "build": "Generating the map, the animals, the shelters and the distances between "
             "every pair of points.",
    "assign": "Placing each animal at a shelter that accepts its species, and keeping every "
              "shelter within its capacity.",
    "route": "Building each vehicle's route and searching for shorter ones.",
    "benchmark": "Checking every shelter choice and every vehicle order on this small map. "
                 "It stops after a few seconds if it cannot finish.",
    "replay": "Preparing the routes for replay.",
}


class _Emitter:
    """Sends the progress of one seed to the report window. Route updates are thinned
    to about ROUTE_REPORT_SECONDS, so the pipe carries a steady, light stream."""

    def __init__(self, say, seed_index, seeds, plan_count):
        self.say = say
        self.seed_index = seed_index
        self.seeds = seeds
        self.plan_count = plan_count
        self._last_route = 0.0

    def _send(self, stage, label, seed_frac, plan=None, done=None, total=None, best=None):
        seed_frac = min(1.0, max(0.0, seed_frac))
        self.say({
            "seed_index": self.seed_index,
            "seeds": self.seeds,
            "stage": stage,
            "label": label,
            "fraction": (self.seed_index + seed_frac) / self.seeds,
            "plan": plan,
            "plans": self.plan_count,
            "done": done,
            "total": total,
            "best": best,
        })

    def stage(self, stage, label, seed_frac, plan=None):
        self._send(stage, label, seed_frac, plan=plan)

    def route(self, label, seed_frac, plan, done, total, best):
        now = time.monotonic()
        if done < total and now - self._last_route < ROUTE_REPORT_SECONDS:
            return
        self._last_route = now
        self._send("route", label, seed_frac, plan=plan, done=done, total=total, best=best)


def _search_reporter(emit, label, base, share, plan):
    """A search callback for one plan. Maps evaluations onto that plan's share of the seed."""
    def report(done, total, best):
        emit.route(f"{label} \u00b7 searching routes", base + share * done / total,
                   plan, done, total, best)
    return report


def _run_seed(opts, mode, methods, shared, benchmark, emit):
    """Solves both plans for one seed, plus the exact optimum when asked for.
    `emit` reports each step to the report window while it runs."""
    assigning = mode == ASSIGNMENT
    opts = dict(opts, routing=shared if assigning else methods[0])
    share = 1.0 / len(methods)

    emit.stage("build", "Building the map, the animals and the distances", 0.0)
    problem, dist = build_run(opts)

    shared_pair = None
    if not assigning:
        emit.stage("assign", f"Assigning animals with the {ASSIGN_NAMES[shared]} solver", 0.0)
        shared_pair = _solve_assignment(problem, dist, shared)
    matched = not assigning and set(methods) == {"hill", "anneal"}

    plans = []
    for index, method in enumerate(methods):
        base = index * share
        plan_no = f"Plan {index + 1} of {len(methods)}"
        run_opts = dict(opts)
        if assigning:
            title = ASSIGN_NAMES[method]
            subtitle = f"{ROUTE_NAMES[shared]} routing"
            emit.stage("assign", f"{plan_no} \u00b7 assigning with the {title} solver",
                       base, plan=index)
            assignment, assigned = _solve_assignment(problem, dist, method)
            run_opts["routing"] = shared
        else:
            title = ROUTE_NAMES[method]
            subtitle = f"{ASSIGN_NAMES[shared]} assignment"
            assignment, assigned = shared_pair
            run_opts["routing"] = method
            if matched and method == "anneal":
                # Hill climbing makes restarts x iterations candidate moves in total,
                # so annealing gets that same number of moves.
                run_opts["iterations"] = opts["iterations"] * opts["restarts"]

        label = f"{plan_no} \u00b7 {ROUTE_NAMES[run_opts['routing']]}"
        if run_opts["routing"] == "greedy":
            emit.stage("route", f"{label} \u00b7 dealing animals to vans, nearest stop first",
                       base + share / 2, plan=index)
            search_cb = None
        else:
            emit.stage("route", f"{label} \u00b7 starting the route search", base, plan=index)
            search_cb = _search_reporter(emit, label, base, share, index)

        started = time.perf_counter()
        solution, routing_stats = run_routing(problem, dist, assignment, run_opts,
                                              progress=search_cb)
        plans.append(_record_plan(problem, dist, solution, title, subtitle, assigned,
                                  routing_stats, time.perf_counter() - started))

    optimum, message = None, ""
    if benchmark:
        emit.stage("benchmark",
                   f"Searching for the exact optimum on this small map "
                   f"(stops after {EXACT_DEMO_SECONDS} s)", 1.0)
        started = time.perf_counter()
        try:
            solution = solve_exact(problem, dist, time_limit=EXACT_DEMO_SECONDS)
        except ExactSearchStopped as error:
            message = str(error)
        else:
            elapsed = time.perf_counter() - started
            optimum = _record_plan(problem, dist, solution, "Exact optimum",
                                   "Joint shelter and routing",
                                   ("Exact benchmark", {}, ReplayTrace()),
                                   {"method": EXACT, "runtime": elapsed}, elapsed)

    emit.stage("replay", LIVE_NOTES["replay"], 1.0)
    solutions = [plan.solution for plan in plans]
    if optimum is not None:
        solutions.append(optimum.solution)
    return SeedResult(
        seed=opts["seed"], problem=problem, dist=dist,
        paths=replay_paths(problem, solutions), plans=tuple(plans),
        benchmark=optimum, benchmark_message=message,
    )


def run_comparison(opts, mode, methods, shared, benchmark=False, seeds=1,
                   on_seed=None, report=None):
    """Runs the comparison on `seeds` consecutive seeds and returns one SeedResult per
    seed. on_seed(result) is called as each seed finishes. report(event) receives a
    progress dictionary (see _Emitter._send) while the work runs."""
    if mode not in (ASSIGNMENT, ROUTING):
        raise ValueError("Unknown comparison mode.")
    if len(methods) != 2 or methods[0] == methods[1]:
        raise ValueError("Choose two different methods to compare.")
    if mode == ASSIGNMENT:
        if any(m not in ASSIGN_NAMES for m in methods) or shared not in ROUTE_NAMES:
            raise ValueError("The selected methods do not match this comparison.")
    elif any(m not in ROUTE_NAMES for m in methods) or shared not in ASSIGN_NAMES:
        raise ValueError("The selected methods do not match this comparison.")
    if not 1 <= seeds <= MAX_SEEDS:
        raise ValueError(f"Choose between 1 and {MAX_SEEDS} seeds.")
    if benchmark:
        error = exact_run_error(dict(opts, routing=EXACT))
        if error:
            raise ValueError(error)

    say = report or (lambda _event: None)
    results = []
    for index in range(seeds):
        run_opts = dict(opts, seed=opts["seed"] + index)
        if opts.get("search_seed") is not None:
            run_opts["search_seed"] = opts["search_seed"] + index
        emit = _Emitter(say, index, seeds, len(methods))
        result = _run_seed(run_opts, mode, tuple(methods), shared, benchmark, emit)
        results.append(result)
        if on_seed is not None:
            on_seed(result)
    return results


def _worker(connection, opts, mode, methods, shared, benchmark, seeds):
    """Runs in a separate process. Sends progress events, each finished seed, then
    'done', or 'error' if something went wrong."""
    try:
        run_comparison(opts, mode, methods, shared, benchmark, seeds,
                       on_seed=lambda result: connection.send(("seed", result)),
                       report=lambda event: connection.send(("progress", event)))
        connection.send(("done", None))
    except (BrokenPipeError, EOFError, OSError):
        pass
    except Exception as error:
        try:
            connection.send(("error", str(error)))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()

def _replay_entry(problem, dist, paths, plan, display):
    """Runs in its own process and opens the replay window for one saved plan."""
    viz = Visualizer(cell_size=display.get("cell"),
                     interval=display.get("interval", 150),
                     show_paths=display.get("show_routes", True),
                     start="maximized")
    window = viz.animate(problem, plan.solution, assignment_trace=plan.trace,
                         assignment_label=plan.assignment_label,
                         assignment_stats=plan.assignment_stats,
                         routing_stats=plan.routing_stats, dist=dist,
                         paths=paths, show_assignment=True)
    window.root.title(f"Animal Rescue Planner \u00b7 {plan.title} replay")
    window.mainloop()


# ---------------------------------------------------------------------------
# Drawing and layout helpers
# ---------------------------------------------------------------------------

def _rrect(canvas, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


def _inside(widget, ancestor):
    while widget is not None:
        if widget is ancestor:
            return True
        widget = widget.master
    return False


def _card(parent):
    return tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)


def _card_head(card, title, note=None):
    """Adds a title row and returns the body frame, which the caller fills."""
    head = tk.Frame(card, bg=SURFACE)
    head.pack(fill="x", padx=18, pady=(14, 10))
    tk.Label(head, text=title, font=display_font(12), fg=TEXT, bg=SURFACE,
             anchor="w").pack(side="left")
    if note:
        tk.Label(head, text=note, font=body_font(9), fg=FAINT, bg=SURFACE, anchor="e",
                 justify="right", wraplength=380).pack(side="right", padx=(12, 0))
    body = tk.Frame(card, bg=SURFACE)
    body.pack(fill="both", expand=True, padx=18, pady=(0, 16))
    return body


def _legend(parent, items, bg=SURFACE):
    """A row of coloured swatches with names. It sits above a chart, never on it."""
    row = tk.Frame(parent, bg=bg)
    for name, colour in items:
        item = tk.Frame(row, bg=bg)
        item.pack(side="left", padx=(0, 18))
        swatch = tk.Frame(item, bg=colour, width=10, height=10)
        swatch.pack(side="left")
        swatch.pack_propagate(False)
        tk.Label(item, text=name, font=body_font(9), fg=TEXT, bg=bg).pack(side="left",
                                                                         padx=(6, 0))
    return row

def _kv(parent, label, value, colour=None, bg=SURFACE):
    row = tk.Frame(parent, bg=bg)
    row.pack(fill="x", pady=1)
    tk.Label(row, text=label, font=body_font(9), fg=MUTED, bg=bg, anchor="w").pack(side="left")
    tk.Label(row, text=value, font=body_font(10, "bold"), fg=colour or TEXT, bg=bg,
             anchor="e", justify="right", wraplength=260).pack(side="right", padx=(12, 0))
    return row


def _mini_head(parent, text, bg=SURFACE):
    tk.Label(parent, text=text.upper(), font=body_font(8, "bold"), fg=FAINT, bg=bg,
             anchor="w").pack(fill="x", pady=(14, 4))


def _chip(parent, text, colour):
    return tk.Label(parent, text=text, font=body_font(9, "bold"), fg=colour, bg=SURFACE_3,
                    padx=10, pady=4)


def _tile(parent, col, caption, value, colour):
    cell = tk.Frame(parent, bg=SURFACE_2)
    cell.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 10, 0))
    tk.Frame(cell, bg=colour, height=3).pack(fill="x")
    tk.Label(cell, text=value, font=display_font(20), fg=colour, bg=SURFACE_2,
             anchor="w").pack(fill="x", padx=16, pady=(12, 0))
    tk.Label(cell, text=caption, font=body_font(9), fg=MUTED, bg=SURFACE_2, anchor="w",
             wraplength=230, justify="left").pack(fill="x", padx=16, pady=(2, 14))


def _stat_strip(parent, items):
    strip = tk.Frame(parent, bg=SURFACE)
    strip.pack(fill="x", pady=(12, 0))
    for col, (caption, value) in enumerate(items):
        strip.columnconfigure(col, weight=1, uniform="strip")
        cell = tk.Frame(strip, bg=SURFACE_2)
        cell.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
        tk.Label(cell, text=f"{value:,}", font=display_font(14), fg=TEXT,
                 bg=SURFACE_2).pack(anchor="w", padx=10, pady=(8, 0))
        tk.Label(cell, text=caption, font=body_font(8), fg=MUTED, bg=SURFACE_2, anchor="w",
                 justify="left", wraplength=130).pack(anchor="w", padx=10, pady=(0, 8))


def _tree_legend(parent):
    row = tk.Frame(parent, bg=SURFACE)
    row.pack(fill="x")
    dots = tk.Frame(row, bg=SURFACE)
    dots.pack(side="left", anchor="n", padx=(0, 36))
    lines = tk.Frame(row, bg=SURFACE)
    lines.pack(side="left", anchor="n")
    for i, (_key, text, colour, hollow) in enumerate(TREE_DOT_LEGEND):
        item = tk.Frame(dots, bg=SURFACE)
        item.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 18), pady=3)
        icon = tk.Canvas(item, width=14, height=14, bg=SURFACE, highlightthickness=0)
        icon.pack(side="left")
        if hollow:
            icon.create_oval(3, 3, 11, 11, fill=SURFACE, outline=colour, width=2)
        else:
            icon.create_oval(3, 3, 11, 11, fill=colour, outline="")
        tk.Label(item, text=text, font=body_font(9), fg=MUTED, bg=SURFACE).pack(
            side="left", padx=(6, 0))
    for i, (_key, text, colour, width) in enumerate(TREE_LINE_LEGEND):
        item = tk.Frame(lines, bg=SURFACE)
        item.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 18), pady=3)
        icon = tk.Canvas(item, width=26, height=12, bg=SURFACE, highlightthickness=0)
        icon.pack(side="left")
        icon.create_line(2, 6, 24, 6, fill=colour, width=width, capstyle="round")
        tk.Label(item, text=text, font=body_font(9), fg=MUTED, bg=SURFACE).pack(
            side="left", padx=(6, 0))


class SlimBar(tk.Canvas):
    """A dark rounded scrollbar. Native bars take the OS colours, which looked white."""

    def __init__(self, parent, command):
        super().__init__(parent, width=8, bg=BG, highlightthickness=0, bd=0)
        self._command = command
        self._first = 0.0
        self._last = 1.0
        self._drag = None
        self._colour = BORDER
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Enter>", lambda e: self._hover(MUTED))
        self.bind("<Leave>", lambda e: self._hover(BORDER))

    def set_range(self, first, last):
        """Receives the canvas's visible range, as a yscrollcommand."""
        self._first = float(first)
        self._last = float(last)
        self._draw()

    def _geometry(self):
        h = max(1, self.winfo_height())
        span = max(0.0, self._last - self._first)
        thumb = max(36.0, span * h)
        top = max(0.0, min(self._first * h, h - thumb))
        return h, thumb, top

    def _draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 20 or (self._first <= 0.0 and self._last >= 1.0):
            return
        _, thumb, top = self._geometry()
        _rrect(self, 1, top, w - 1, top + thumb, 3, fill=self._colour, outline="")

    def _hover(self, colour):
        self._colour = colour
        self._draw()

    def _press(self, event):
        _h, thumb, top = self._geometry()
        if top <= event.y <= top + thumb:
            self._drag = event.y - top
        else:
            self._drag = thumb / 2
            self._move(event)

    def _move(self, event):
        if self._drag is None:
            return
        h, _thumb, _top = self._geometry()
        span = self._last - self._first
        position = (event.y - self._drag) / h
        position = min(max(position, 0.0), max(0.0, 1.0 - span))
        self._command(position)

    def _release(self, _event):
        self._drag = None


class ScrollArea(tk.Frame):
    """A vertically scrolling area. Put content in `inner`.

    The scroll region is recalculated after the content has been laid out, so
    nothing is clipped. The scroll position is kept in pixels across redraws.
    The mouse wheel scrolls this area only while the pointer is over it."""

    def __init__(self, parent, bg, bind_wheel=True):
        super().__init__(parent, bg=bg)
        self._busy = False
        self._total = 1.0
        self.bar = SlimBar(self, lambda fraction: self.canvas.yview_moveto(fraction))
        self.bar.pack(side="right", fill="y", padx=(10, 0))
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0,
                                yscrollincrement=SCROLL_STEP)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.configure(yscrollcommand=self.bar.set_range)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.refresh())
        self.inner.bind("<Configure>", lambda e: self.refresh())
        if bind_wheel:
            top = self.winfo_toplevel()
            top.bind("<MouseWheel>", self._wheel, add="+")
            top.bind("<Button-4>", self._wheel, add="+")
            top.bind("<Button-5>", self._wheel, add="+")

    def top_pixels(self):
        return self.canvas.yview()[0] * self._total

    def refresh(self, top_px=None):
        """Recalculates the scroll region from the content's requested height."""
        if self._busy:
            return
        self._busy = True
        try:
            self.inner.update_idletasks()
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw < 2 or ch < 2:
                return
            if top_px is None:
                top_px = self.top_pixels()
            need = self.inner.winfo_reqheight()
            total = max(ch, need)
            self.canvas.itemconfigure(self._win, width=cw, height=total)
            self.canvas.configure(scrollregion=(0, 0, cw, total))
            self._total = float(total)
            top = min(max(0.0, top_px), max(0.0, total - ch))
            self.canvas.yview_moveto(top / total)
            self.bar.set_range(*self.canvas.yview())
        finally:
            self._busy = False

    def _wheel(self, event):
        first, last = self.canvas.yview()
        if first <= 0.0 and last >= 1.0:
            return
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        if not _inside(widget, self):
            return
        if event.num == 4:
            step = -1
        elif event.num == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step, "units")


class LineChart(tk.Canvas):
    """A line chart on a canvas. The legend is a separate row (see _legend), so it
    never sits on the plot. step=True draws each change as a step. Hovering a point
    shows its value."""

    LEFT, RIGHT, TOP, BOTTOM = 74, 26, 34, 60

    def __init__(self, parent, height=300, empty="Nothing to plot yet."):
        super().__init__(parent, height=height, bg=SURFACE_2, highlightthickness=0, bd=0)
        self._spec = None
        self._hits = []
        self._empty = empty
        self.bind("<Configure>", lambda e: self._paint())
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda e: self.delete("tip"))

    def plot(self, series, x_title="", y_title="", step=False, xticks=None,
             x_fmt=_tick_text):
        self._spec = {"series": [s for s in series if s["points"]], "x_title": x_title,
                      "y_title": y_title, "step": step, "xticks": xticks, "x_fmt": x_fmt}
        self._paint()

    def _paint(self):
        self.delete("all")
        self._hits = []
        w, h = self.winfo_width(), self.winfo_height()
        spec = self._spec
        if spec is None or w < 200 or h < 150:
            return
        series = spec["series"]
        if not series:
            self.create_text(w / 2, h / 2, text=self._empty, fill=MUTED, font=body_font(10))
            return

        xs = [x for s in series for x, _ in s["points"]]
        ys = [y for s in series for _, y in s["points"]]
        if spec["xticks"]:
            xt = sorted({float(v) for v in spec["xticks"]})
            if len(xt) == 1:
                xt = [xt[0] - 1, xt[0] + 1]
        else:
            xt, _ = _nice_ticks(min(xs), max(xs), 6)
        yt, _ = _nice_ticks(min(ys), max(ys), 5)
        xmin, xmax = xt[0], xt[-1]
        ymin, ymax = yt[0], yt[-1]

        left, right = self.LEFT, w - self.RIGHT
        top, bottom = self.TOP, h - self.BOTTOM
        if right - left < 80 or bottom - top < 80:
            return

        def X(x):
            return left + (x - xmin) / (xmax - xmin) * (right - left)

        def Y(y):
            return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)

        for v in yt:
            y = Y(v)
            self.create_line(left, y, right, y, fill=GRID)
            self.create_text(left - 8, y, text=_tick_text(v), anchor="e", fill=MUTED,
                             font=body_font(9))
        for v in xt:
            x = X(v)
            self.create_line(x, top, x, bottom, fill=GRID)
            self.create_text(x, bottom + 6, text=spec["x_fmt"](v), anchor="n", fill=MUTED,
                             font=body_font(9))
        self.create_line(left, top, left, bottom, fill=FAINT)
        self.create_line(left, bottom, right, bottom, fill=FAINT)

        if spec["x_title"]:
            self.create_text((left + right) / 2, h - 8, text=spec["x_title"], fill=MUTED,
                             font=body_font(9), anchor="s")
        if spec["y_title"]:
            self.create_text(left, top - 10, text=spec["y_title"], fill=MUTED,
                             font=body_font(9), anchor="sw")

        for s in series:
            pts = sorted(s["points"], key=lambda p: p[0])
            coords = []
            previous = None
            for x, y in pts:
                if spec["step"] and previous is not None:
                    coords += [X(x), Y(previous)]
                coords += [X(x), Y(y)]
                previous = y
            extra = {"dash": s["dash"]} if s.get("dash") else {}
            if len(coords) >= 4:
                self.create_line(*coords, fill=s["color"], width=s.get("width", 2.4),
                                 joinstyle="round", capstyle="round", **extra)
            points = pts if s.get("markers") or len(pts) == 1 else pts[-1:]
            for x, y in points:
                self.create_oval(X(x) - 4.5, Y(y) - 4.5, X(x) + 4.5, Y(y) + 4.5,
                                 fill=s["color"], outline=SURFACE_2, width=2)
            for x, y in pts:
                self._hits.append((X(x), Y(y), s["name"], x, y, s["color"]))

    def _hover(self, event):
        self.delete("tip")
        if not self._hits or self._spec is None:
            return
        best, best_d = None, 18.0 * 18.0
        for hit in self._hits:
            d = (hit[0] - event.x) ** 2 + (hit[1] - event.y) ** 2
            if d < best_d:
                best, best_d = hit, d
        if best is None:
            return
        cx, cy, name, x, y, colour = best
        x_name = (self._spec["x_title"] or "x").lower()
        label = f"{name}:  {_fmt(y)}   \u00b7   {x_name} {self._spec['x_fmt'](x)}"
        self.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline=TEXT, width=2, tags=("tip",))
        text = self.create_text(cx + 14, cy - 14, text=label, anchor="w", fill=TEXT,
                                font=body_font(9, "bold"), tags=("tip",))
        x1, y1, x2, _y2 = self.bbox(text)
        dx = min(0, self.winfo_width() - 8 - (x2 + 10))
        dy = max(0, 10 - y1)
        self.move(text, dx, dy)
        x1, y1, x2, y2 = self.bbox(text)
        box = self.create_rectangle(x1 - 10, y1 - 6, x2 + 10, y2 + 6, fill=TRACK,
                                    outline=colour, tags=("tip",))
        self.tag_lower(box, text)


class BarChart(tk.Canvas):
    """Grouped or stacked columns with value labels. Legend lives outside the canvas."""

    LEFT, RIGHT, TOP, BOTTOM = 74, 22, 34, 60

    def __init__(self, parent, height=300, empty="Nothing to plot yet."):
        super().__init__(parent, height=height, bg=SURFACE_2, highlightthickness=0, bd=0)
        self._spec = None
        self._empty = empty
        self.bind("<Configure>", lambda e: self._paint())

    def plot(self, categories, series, stacked=False, value_fmt=_fmt):
        self._spec = {"categories": list(categories), "series": list(series),
                      "stacked": stacked, "value_fmt": value_fmt}
        self._paint()

    def _paint(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        spec = self._spec
        if spec is None or w < 200 or h < 150:
            return
        cats, series = spec["categories"], spec["series"]
        if not cats or not series:
            self.create_text(w / 2, h / 2, text=self._empty, fill=MUTED, font=body_font(10))
            return

        stacked, fmt = spec["stacked"], spec["value_fmt"]
        if stacked:
            totals = [sum(s["values"][i] for s in series) for i in range(len(cats))]
        else:
            totals = [max(s["values"][i] for s in series) for i in range(len(cats))]
        top_value = max(totals + [0.0])
        if top_value <= 0:
            top_value = 1.0
        ticks, _ = _nice_ticks(0.0, top_value, 4)
        ymax = ticks[-1]

        left, right = self.LEFT, w - self.RIGHT
        top, bottom = self.TOP, h - self.BOTTOM
        if right - left < 120 or bottom - top < 80:
            return

        def Y(v):
            return bottom - (v / ymax) * (bottom - top)

        for v in ticks:
            y = Y(v)
            self.create_line(left, y, right, y, fill=GRID)
            self.create_text(left - 8, y, text=_tick_text(v), anchor="e", fill=MUTED,
                             font=body_font(9))
        self.create_line(left, top, left, bottom, fill=FAINT)
        self.create_line(left, bottom, right, bottom, fill=FAINT)

        slot = (right - left) / len(cats)
        for i, cat in enumerate(cats):
            cx = left + slot * (i + 0.5)
            if stacked:
                bw = min(120.0, slot * 0.55)
                base = 0.0
                for s in series:
                    v = s["values"][i]
                    if v <= 0:
                        continue
                    y_top, y_low = Y(base + v), Y(base)
                    self.create_rectangle(cx - bw / 2, y_top, cx + bw / 2, y_low,
                                          fill=s["color"], outline=SURFACE_2, width=1)
                    if y_low - y_top >= 16:
                        self.create_text(cx, (y_top + y_low) / 2, text=fmt(v),
                                         fill=ACCENT_INK, font=body_font(9, "bold"))
                    base += v
                self.create_text(cx, Y(totals[i]) - 6, text=fmt(totals[i]), fill=TEXT,
                                 font=display_font(11), anchor="s")
            else:
                n = len(series)
                bw = min(70.0, slot * 0.8 / n)
                x0 = cx - bw * n / 2
                for j, s in enumerate(series):
                    v = s["values"][i]
                    xl = x0 + j * bw
                    y = Y(v)
                    self.create_rectangle(xl + 3, y, xl + bw - 3, bottom,
                                          fill=s["color"], outline="")
                    self.create_text(xl + bw / 2, y - 6, text=fmt(v), fill=TEXT,
                                     font=body_font(9, "bold"), anchor="s")
            self.create_text(cx, bottom + 8, text=cat, fill=MUTED, font=body_font(9),
                             anchor="n", justify="center")


class _StackBar(tk.Canvas):
    """A horizontal bar split into coloured segments, on a shared scale."""

    def __init__(self, parent, segments, scale, height=12):
        super().__init__(parent, height=height, bg=TRACK, highlightthickness=0, bd=0)
        self._segments = segments
        self._scale = scale or 1.0
        self.bind("<Configure>", lambda e: self._draw(e.width))

    def _draw(self, width):
        self.delete("all")
        if width < 4:
            return
        x = 0.0
        for value, colour in self._segments:
            if value <= 0:
                continue
            w = width * value / self._scale
            self.create_rectangle(x, 0, x + w, 12, fill=colour, outline="")
            x += w


class _Button(tk.Label):
    """A flat button. Primary buttons are orange. A disabled button is dimmed."""

    def __init__(self, parent, text, command, primary=False):
        super().__init__(parent, text=text, font=body_font(10, "bold"), padx=16, pady=7,
                         cursor="hand2")
        self._bt_command = command
        self._bt_primary = primary
        self._bt_live = True
        self._bt_hover = False
        self.bind("<Button-1>", self._bt_press)
        self.bind("<Enter>", self._bt_enter)
        self.bind("<Leave>", self._bt_leave)
        self._bt_paint()

    def set_enabled(self, flag):
        self._bt_live = bool(flag)
        self.configure(cursor="hand2" if flag else "arrow")
        self._bt_paint()

    def _bt_enter(self, _event):
        self._bt_hover = True
        self._bt_paint()

    def _bt_leave(self, _event):
        self._bt_hover = False
        self._bt_paint()

    def _bt_paint(self):
        if not self._bt_live:
            bg, fg = SURFACE_3, FAINT
        elif self._bt_primary:
            bg, fg = (ACCENT_HOVER if self._bt_hover else ACCENT), ACCENT_INK
        else:
            bg, fg = (BORDER if self._bt_hover else SURFACE_3), TEXT
        self.configure(bg=bg, fg=fg)

    def _bt_press(self, _event):
        if self._bt_live:
            self._bt_command()


class _Pills(tk.Frame):
    """A row of options with one selected. guard() decides whether a click may change it."""

    def __init__(self, parent, options, value, command, accent=ACCENT, big=False, guard=None):
        super().__init__(parent, bg=TRACK, padx=3, pady=3)
        self._pl_command = command
        self._pl_guard = guard
        self._pl_accent = accent
        self._pl_value = value
        self._pl_cells = {}
        font = body_font(11 if big else 10, "bold")
        padx, pady = (18, 9) if big else (14, 7)
        for col, (key, label) in enumerate(options):
            cell = tk.Label(self, text=label, font=font, padx=padx, pady=pady, cursor="hand2")
            cell.grid(row=0, column=col, sticky="nsew", padx=2)
            cell.bind("<Button-1>", lambda e, k=key: self._pl_pick(k))
            self._pl_cells[key] = cell
        self._pl_paint()

    def set_value(self, key):
        self._pl_value = key
        self._pl_paint()

    def _pl_pick(self, key):
        if key == self._pl_value:
            return
        if self._pl_guard is not None and not self._pl_guard():
            return
        self._pl_value = key
        self._pl_paint()
        self._pl_command(key)

    def _pl_paint(self):
        for key, cell in self._pl_cells.items():
            on = key == self._pl_value
            cell.configure(bg=self._pl_accent if on else TRACK, fg=ACCENT_INK if on else MUTED)


class _Counter(tk.Frame):
    """[ - ] value [ + ] for a whole number within limits."""

    def __init__(self, parent, low, high, value, command):
        super().__init__(parent, bg=SURFACE)
        self._ct_low = low
        self._ct_high = high
        self._ct_value = value
        self._ct_command = command
        self._ct_minus = tk.Label(self, text="\u2212", font=body_font(12, "bold"), width=2,
                                  cursor="hand2")
        self._ct_text = tk.Label(self, text=str(value), font=display_font(11), fg=TEXT,
                                 bg=SURFACE_2, width=3, pady=3)
        self._ct_plus = tk.Label(self, text="+", font=body_font(12, "bold"), width=2,
                                 cursor="hand2")
        self._ct_minus.pack(side="left")
        self._ct_text.pack(side="left", padx=4)
        self._ct_plus.pack(side="left")
        self._ct_minus.bind("<Button-1>", lambda e: self._ct_step(-1))
        self._ct_plus.bind("<Button-1>", lambda e: self._ct_step(1))
        self._ct_paint()

    def _ct_step(self, delta):
        new = min(max(self._ct_value + delta, self._ct_low), self._ct_high)
        if new != self._ct_value:
            self._ct_value = new
            self._ct_text.config(text=str(new))
            self._ct_command(new)
            self._ct_paint()

    def _ct_paint(self):
        self._ct_minus.config(bg=SURFACE_3, fg=FAINT if self._ct_value <= self._ct_low else TEXT)
        self._ct_plus.config(bg=SURFACE_3, fg=FAINT if self._ct_value >= self._ct_high else TEXT)


class _Switch(tk.Canvas):
    """An on/off switch. guard() decides whether a click may change it."""

    def __init__(self, parent, command, guard=None):
        super().__init__(parent, width=42, height=22, bg=SURFACE, highlightthickness=0,
                         cursor="hand2")
        self._sw_command = command
        self._sw_guard = guard
        self._sw_on = False
        self._sw_track = _rrect(self, 1, 1, 41, 21, 10, fill=TRACK, outline="")
        self._sw_knob = self.create_oval(3, 3, 19, 19, fill=TEXT, outline="")
        self.bind("<Button-1>", self._sw_flip)
        self._sw_paint()

    def set_value(self, flag):
        self._sw_on = bool(flag)
        self._sw_paint()

    def _sw_flip(self, _event):
        if self._sw_guard is not None and not self._sw_guard():
            return
        self._sw_on = not self._sw_on
        self._sw_paint()
        self._sw_command(self._sw_on)

    def _sw_paint(self):
        self.itemconfigure(self._sw_track, fill=ACCENT if self._sw_on else TRACK)
        cx = 31 if self._sw_on else 11
        self.coords(self._sw_knob, cx - 8, 3, cx + 8, 19)


def _feature_tile(parent, col, title, text):
    parent.columnconfigure(col, weight=1, uniform="feat")
    tile = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
    tile.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 10, 0))
    tk.Frame(tile, bg=ACCENT, height=3).pack(fill="x")
    tk.Label(tile, text=title, font=display_font(11), fg=TEXT, bg=SURFACE,
             anchor="w").pack(fill="x", padx=16, pady=(12, 4))
    tk.Label(tile, text=text, font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w",
             justify="left", wraplength=240).pack(fill="x", padx=16, pady=(0, 14))


# ---------------------------------------------------------------------------
# The Compare tab: choose what to compare
# ---------------------------------------------------------------------------

class ComparisonSetup(tk.Frame):
    """The Compare tab. Choose what to compare; the footer's Run comparison button
    starts it, and each run opens its own report window."""

    def __init__(self, parent, on_run):
        super().__init__(parent, bg=BG)
        self.on_run = on_run
        self.mode = ASSIGNMENT
        self.shared_route = "hill"
        self.shared_assign = "csp"
        self.route_a = "hill"
        self.route_b = "anneal"
        self.seeds = 1
        self.include_benchmark = False
        self.benchmark_ok = False
        self.opts = None
        self.preset_name = None

        self.page = ScrollArea(self, bg=BG)
        self.page.pack(fill="both", expand=True)
        body = tk.Frame(self.page.inner, bg=BG)
        body.pack(fill="x", padx=(0, 16), pady=(0, 24))
        self._build(body)
        self._build_rows()
        self._refresh()

    # ----- public -----

    def set_scenario(self, opts, preset_name):
        """Called by the launcher when the tab is shown. opts is None if the settings
        cannot be used."""
        self.opts = dict(opts) if opts is not None else None
        self.preset_name = preset_name
        self.benchmark_ok = (opts is not None
                             and exact_run_error(dict(opts, routing=EXACT)) is None)
        self._refresh()

    def run(self):
        if not self._valid() or self.opts is None:
            return
        methods, shared = self._selection()
        self.on_run({
            "mode": self.mode,
            "methods": tuple(methods),
            "shared": shared,
            "benchmark": bool(self.include_benchmark and self.benchmark_ok),
            "seeds": int(self.seeds),
        })

    # ----- layout -----

    def _build(self, body):
        head = tk.Frame(body, bg=BG)
        head.pack(fill="x", pady=(4, 16))
        tk.Label(head, text="Compare plans", font=display_font(18), fg=TEXT, bg=BG,
                 anchor="w").pack(anchor="w")
        self.scenario = tk.Label(head, text="", font=body_font(10), fg=MUTED, bg=BG,
                                 anchor="w", justify="left", wraplength=980)
        self.scenario.pack(anchor="w", pady=(4, 0))

        card = _card(body)
        card.pack(fill="x")
        cbody = _card_head(card, "Choose what to compare", "Each run opens its own report")
        self.mode_pills = _Pills(cbody, (("assignment", "Shelter assignment"),
                                         ("routing", "Vehicle routing")),
                                 self.mode, self._set_mode, big=True)
        self.mode_pills.pack(anchor="w")

        self.rows = tk.Frame(cbody, bg=SURFACE)
        self.rows.pack(fill="x", pady=(16, 0))
        self.rows.columnconfigure(0, minsize=230)

        foot = tk.Frame(cbody, bg=SURFACE)
        foot.pack(fill="x", pady=(18, 0))
        foot.columnconfigure(0, weight=1)
        self.note = tk.Label(foot, text="", font=body_font(9), fg=MUTED, bg=SURFACE,
                             anchor="w", justify="left", wraplength=620)
        self.note.grid(row=0, column=0, sticky="nw")

        right = tk.Frame(foot, bg=SURFACE)
        right.grid(row=0, column=1, sticky="ne", padx=(24, 0))
        seeds_row = tk.Frame(right, bg=SURFACE)
        seeds_row.pack(anchor="e")
        tk.Label(seeds_row, text="Seeds", font=body_font(10, "bold"), fg=TEXT,
                 bg=SURFACE).pack(side="left", padx=(0, 10))
        self.seed_counter = _Counter(seeds_row, 1, MAX_SEEDS, self.seeds, self._set_seeds)
        self.seed_counter.pack(side="left")
        exact_row = tk.Frame(right, bg=SURFACE)
        exact_row.pack(anchor="e", pady=(12, 0))
        self.bench_switch = _Switch(exact_row, self._set_benchmark,
                                    guard=lambda: self.benchmark_ok)
        self.bench_switch.pack(side="left")
        tk.Label(exact_row, text="Exact benchmark", font=body_font(10, "bold"), fg=TEXT,
                 bg=SURFACE).pack(side="left", padx=(10, 0))
        self.bench_note = tk.Label(right, text="", font=body_font(9), fg=FAINT, bg=SURFACE,
                                   wraplength=300, justify="right")
        self.bench_note.pack(anchor="e", pady=(6, 0))

        features = (
            ("Statistics", "The same totals, solver and routing figures as the Run window, "
                           "for both plans."),
            ("Charts", "Routing convergence, route-move acceptance, shelter loads and "
                       "assignment progress, drawn for the seed you select."),
            ("Search views", "Assignment search trees and routing search charts for each "
                             "plan, with dead ends, pruned branches and move counts."),
            ("Replay", "Open either plan in the visualizer and watch the assignment, the "
                       "route search and the vans' deliveries."),
        )
        grid = tk.Frame(body, bg=BG)
        grid.pack(fill="x", pady=(16, 0))
        for col, (title, text) in enumerate(features):
            _feature_tile(grid, col, title, text)
        tk.Label(body, text="Run comparison (bottom right) starts the run. Closing a report "
                            "stops its run; Run again repeats it.",
                 font=body_font(9), fg=FAINT, bg=BG, anchor="w").pack(fill="x", pady=(14, 0))

    def _build_rows(self):
        for child in self.rows.winfo_children():
            child.destroy()
        if self.mode == ASSIGNMENT:
            pair = tk.Frame(self.rows, bg=SURFACE)
            tk.Label(pair, text="Greedy", font=body_font(11, "bold"), fg=PLAN_COLORS["a"],
                     bg=SURFACE).pack(side="left")
            tk.Label(pair, text="   vs   ", font=body_font(10), fg=MUTED,
                     bg=SURFACE).pack(side="left")
            tk.Label(pair, text="CSP", font=body_font(11, "bold"), fg=PLAN_COLORS["b"],
                     bg=SURFACE).pack(side="left")
            self._row(0, "Plans compared", pair)
            self._row(1, "Routing, both plans",
                      _Pills(self.rows, ROUTE_OPTIONS, self.shared_route, self._set_shared_route))
        else:
            self._row(0, "Assignment, both plans",
                      _Pills(self.rows, ASSIGN_OPTIONS, self.shared_assign,
                             self._set_shared_assign))
            self._row(1, "Plan A routing",
                      _Pills(self.rows, ROUTE_OPTIONS, self.route_a, self._set_route_a,
                             accent=PLAN_COLORS["a"]), colour=PLAN_COLORS["a"])
            self._row(2, "Plan B routing",
                      _Pills(self.rows, ROUTE_OPTIONS, self.route_b, self._set_route_b,
                             accent=PLAN_COLORS["b"]), colour=PLAN_COLORS["b"])

    def _row(self, index, title, widget, colour=MUTED):
        tk.Label(self.rows, text=title, font=body_font(10, "bold"), fg=colour, bg=SURFACE,
                 anchor="w").grid(row=index, column=0, sticky="w", pady=6)
        widget.grid(row=index, column=1, sticky="w", pady=6)

    # ----- state -----

    def _selection(self):
        if self.mode == ASSIGNMENT:
            return ("greedy", "csp"), self.shared_route
        return (self.route_a, self.route_b), self.shared_assign

    def _valid(self):
        return self.mode == ASSIGNMENT or self.route_a != self.route_b

    def _note_text(self):
        o = self.opts
        if self.mode == ASSIGNMENT:
            text = (f"Greedy and CSP assignment, both with "
                    f"{ROUTE_NAMES[self.shared_route].lower()} routing.")
        else:
            text = f"Both plans start from the same {ASSIGN_NAMES[self.shared_assign]} assignment."
            if {self.route_a, self.route_b} == {"hill", "anneal"}:
                moves = o["iterations"] * o["restarts"]
                text += f" Equal budget: each search makes {moves:,} candidate moves."
        seed = o["seed"]
        if self.seeds == 1:
            return text + f"  Seed {seed}."
        return text + f"  Seeds {seed} to {seed + self.seeds - 1}."

    def _refresh(self):
        if not self.benchmark_ok:
            self.include_benchmark = False
        self.bench_switch.set_value(self.include_benchmark)
        self.bench_note.config(text="" if self.benchmark_ok else f"Needs {EXACT_DEMO_SCOPE}.")
        if self.opts is None:
            self.scenario.config(text="The current settings cannot be used. Fix them in the "
                                      "Planner tab.", fg=WARN)
            self.note.config(text="")
            return
        o = self.opts
        text = (f"{o['map_size']} \u00d7 {o['map_size']} map   \u00b7   {o['animals']} animals   "
                f"\u00b7   {o['vehicles']} vans   \u00b7   seed {o['seed']}")
        if self.preset_name:
            text = f"{self.preset_name}   |   {text}"
        self.scenario.config(text=text, fg=MUTED)
        if self._valid():
            self.note.config(text=self._note_text(), fg=MUTED)
        else:
            self.note.config(text="Choose two different routing methods to compare.", fg=WARN)

    # ----- changes -----

    def _set_mode(self, mode):
        self.mode = mode
        self._build_rows()
        self._refresh()

    def _set_shared_route(self, key):
        self.shared_route = key
        self._refresh()

    def _set_shared_assign(self, key):
        self.shared_assign = key
        self._refresh()

    def _set_route_a(self, key):
        self.route_a = key
        self._refresh()

    def _set_route_b(self, key):
        self.route_b = key
        self._refresh()

    def _set_seeds(self, count):
        self.seeds = count
        self._refresh()

    def _set_benchmark(self, flag):
        self.include_benchmark = bool(flag)
        self._refresh()

def _heading(parent, text):
    """A small capital heading that separates groups of cards on a page."""
    tk.Label(parent, text=text.upper(), font=body_font(8, "bold"), fg=FAINT, bg=BG,
             anchor="w").pack(fill="x", pady=(4, 8))


# ---------------------------------------------------------------------------
# The report window
# ---------------------------------------------------------------------------

class ComparisonWindow(tk.Toplevel):
    """One comparison, run and reported in its own window. Pages: Overview, Plans,
    Charts, Search and Seeds. Results appear as each seed finishes."""

    def __init__(self, parent, job):
        super().__init__(parent)
        self.job = job
        self.expected = job.seeds
        self.results = []
        self.inspect = 0
        self.tab = "overview"
        self.trees = {}
        self.replays = []
        self.state_name = "ready"
        self.duration = 0.0
        self.worker = None
        self.receiver = None
        self.poll_job = None
        self.started = 0.0
        self.progress_text = "Starting"
        self.progress_frac = 0.0
        self.pill = None
        
        self.live = {}          # latest progress event from the worker
        self.live_refs = {}     # widgets of the live panel, updated in place
        self.phase = 0.0        # moves the light band across an indeterminate bar

        self.title(f"Animal Rescue Planner \u00b7 Comparison \u00b7 {job.title}")
        self.configure(bg=BG)
        self.minsize(1120, 700)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Destroy>", self._on_destroy)
        self.bind("<F11>", self._on_f11)
        self.bind("<Escape>", self._on_escape)
        self._build()
        self._place()
        self._show_tab("overview")
        self.start()
        self.after_idle(self._take_focus)

    # ----- window structure -----

    def _place(self):
        try:
            self.state("zoomed")
        except tk.TclError:
            self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight() - 60}+0+0")
            
        # ----- full screen -----

    def _take_focus(self):
        """Gives the report keyboard focus when it opens, so F11 works at once."""
        try:
            self.lift()
            self.focus_force()
        except tk.TclError:
            pass

    def _is_fullscreen(self):
        # Read the real state from Tk, so a change made by the window manager is seen
        try:
            return bool(int(self.attributes("-fullscreen")))
        except (tk.TclError, ValueError):
            return False

    def set_fullscreen(self, on):
        try:
            self.attributes("-fullscreen", bool(on))
        except tk.TclError:
            pass

    def _on_f11(self, _event):
        self.set_fullscreen(not self._is_fullscreen())
        return "break"

    def _on_escape(self, _event):
        # Escape leaves fullscreen first, as in the visualizer; otherwise it closes the report
        if self._is_fullscreen():
            self.set_fullscreen(False)
        else:
            self.destroy()
        return "break"

    def _build(self):
        # Packing order matters: header and tabs at the top, footer at the bottom,
        # and the scrolling page takes whatever space remains.
        head = tk.Frame(self, bg=BG)
        head.pack(side="top", fill="x", padx=28, pady=(18, 12))
        head.columnconfigure(0, weight=1)
        titles = tk.Frame(head, bg=BG)
        titles.grid(row=0, column=0, sticky="ew")
        tk.Label(titles, text="Comparison report", font=display_font(18), fg=TEXT, bg=BG,
                 anchor="w").pack(anchor="w")
        self.subtitle = tk.Label(titles, text=self._subtitle(), font=body_font(10), fg=MUTED,
                                 bg=BG, anchor="w", justify="left", wraplength=900)
        self.subtitle.pack(anchor="w", pady=(3, 0))
        titles.bind("<Configure>",
                    lambda e: self.subtitle.configure(wraplength=max(320, e.width - 8)))
        self.pill = tk.Label(head, text="", font=body_font(10, "bold"), fg=MUTED,
                             bg=SURFACE_3, padx=14, pady=7)
        self.pill.grid(row=0, column=1, sticky="ne", padx=(16, 0))

        tabs_row = tk.Frame(self, bg=BG)
        tabs_row.pack(side="top", fill="x", padx=28)
        self.tabs = _Pills(tabs_row, TAB_OPTIONS, self.tab, self._show_tab)
        self.tabs.pack(side="left")

        footer = tk.Frame(self, bg=SURFACE)
        footer.pack(side="bottom", fill="x")
        self.progress = tk.Canvas(footer, height=4, bg=TRACK, highlightthickness=0, bd=0)
        self.progress.pack(side="top", fill="x")
        self.progress.bind("<Configure>", lambda e: self._draw_progress())
        inner = tk.Frame(footer, bg=SURFACE)
        inner.pack(side="top", fill="x", padx=28, pady=12)
        self.close_btn = _Button(inner, "Close", self.destroy)
        self.close_btn.pack(side="right")
        self.again_btn = _Button(inner, "Run again", self.start, primary=True)
        self.again_btn.pack(side="right", padx=(0, 8))
        self.cancel_btn = _Button(inner, "Cancel", self.cancel)
        self.cancel_btn.pack(side="right", padx=(0, 8))
        self.footer_label = tk.Label(inner, text="", font=body_font(10), fg=MUTED, bg=SURFACE,
                                     anchor="w", justify="left", wraplength=640)
        self.footer_label.pack(side="left", fill="x", expand=True, padx=(0, 16))
        inner.bind("<Configure>",
                   lambda e: self.footer_label.configure(wraplength=max(260, e.width - 420)))

        tk.Frame(self, bg=BORDER, height=1).pack(side="bottom", fill="x")

        self.page = ScrollArea(self, bg=BG)
        self.page.pack(side="top", fill="both", expand=True, padx=(28, 14), pady=(14, 0))

    def _subtitle(self):
        o = self.job.opts
        if self.job.seeds == 1:
            seeds = f"seed {o['seed']}"
        else:
            seeds = f"seeds {o['seed']} to {o['seed'] + self.job.seeds - 1}"
        text = (f"{self.job.title}   \u00b7   {o['map_size']} \u00d7 {o['map_size']} map   \u00b7   "
                f"{o['animals']} animals   \u00b7   {o['vehicles']} vans   \u00b7   {seeds}")
        if self.job.preset_name:
            text = f"{self.job.preset_name}   |   {text}"
        return text

    # ----- tabs and rendering -----

    def _show_tab(self, key):
        self.tab = key
        self.tabs.set_value(key)
        self._render(keep=False)

    def _render(self, keep=True):
        top = self.page.top_pixels() if keep else 0.0
        for child in self.page.inner.winfo_children():
            child.destroy()
        content = tk.Frame(self.page.inner, bg=BG)
        content.pack(fill="x", padx=(0, 4), pady=(0, 24))
        self.live_refs = {}
        if self.state_name == "running":
            self._build_live(content)
            self._update_live()
        builder = {
            "overview": self._page_overview,
            "plans": self._page_plans,
            "charts": self._page_charts,
            "search": self._page_search,
            "seeds": self._page_seeds,
        }[self.tab]
        builder(content)
        self.page.refresh(top)
        self._refresh_header()

    def _waiting(self, parent):
        """Shown on a page before any seed has finished."""
        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        messages = {
            "running": "Results appear here as soon as the first seed finishes. "
                       "The panel above shows what is being calculated now.",
            "error": "The run stopped before any seed finished. The reason is shown "
                     "at the bottom of the window.",
            "cancelled": "The run was cancelled before any seed finished. "
                         "Press Run again to start over.",
        }
        text = messages.get(self.state_name,
                            "No seed has finished, so there is nothing to show yet.")
        tk.Label(card, text=text, font=body_font(11), fg=MUTED, bg=SURFACE,
                 wraplength=760, justify="center").pack(fill="x", padx=30, pady=56)

    def _row(self, parent):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(0, 14))
        row.columnconfigure(0, weight=1, uniform="pair")
        row.columnconfigure(1, weight=1, uniform="pair")
        return row

    def _current(self):
        return self.results[self._seed_index()]

    def _seed_index(self):
        return min(self.inspect, len(self.results) - 1)

    def _seed_strip(self, parent):
        strip = tk.Frame(parent, bg=BG)
        strip.pack(fill="x", pady=(0, 14))
        tk.Label(strip, text="Seed", font=body_font(10, "bold"), fg=MUTED,
                 bg=BG).pack(side="left", padx=(0, 10))
        if len(self.results) > 1:
            options = [(str(i), str(r.seed)) for i, r in enumerate(self.results)]
            _Pills(strip, options, str(self._seed_index()), self._select_seed).pack(side="left")
        else:
            tk.Label(strip, text=str(self.results[0].seed), font=body_font(10, "bold"),
                     fg=TEXT, bg=BG).pack(side="left")

    def _select_seed(self, key):
        self.inspect = int(key)
        self._render(keep=True)

    def _open_seed(self, index):
        self.inspect = index
        self._show_tab("plans")

    def _tree_for(self, seed_index, plan_index):
        key = (seed_index, plan_index)
        if key not in self.trees:
            self.trees[key] = SearchTree(self.results[seed_index].plans[plan_index].trace)
        return self.trees[key]

    def _tree_width(self):
        return max(560, min(1000, self.page.canvas.winfo_width() - 150))

    # ----- page: overview -----

    def _page_overview(self, parent):
        if not self.results:
            return self._waiting(parent)
        self._verdict(parent)
        self._tiles(parent)

        row = self._row(parent)
        left = _card(row)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        body = _card_head(left, "Statistics", self._average_note())
        self._metrics_table(body)

        right = _card(row)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        body = _card_head(right, "Where the cost comes from", "Weighted, averaged over seeds")
        names = (self.results[0].plans[0].title, self.results[0].plans[1].title)
        series = []
        for part, label in PART_LABELS:
            values = [mean(_weighted(self.job.opts, r.plans[i], part) for r in self.results)
                      for i in (0, 1)]
            series.append({"name": label, "color": PART_COLORS[part], "values": values})
        _legend(body, [(s["name"], s["color"]) for s in series]).pack(anchor="w", pady=(0, 8))
        chart = BarChart(body, height=320, empty="No costs yet.")
        chart.pack(fill="x")
        chart.plot(names, series, stacked=True)

        result = self._current()
        if result.benchmark is not None or result.benchmark_message:
            self._benchmark_card(parent, result)

    def _average_note(self):
        n = len(self.results)
        if n == 1:
            return f"Seed {self.results[0].seed}"
        return f"Mean over {n} seeds"

    def _verdict(self, parent):
        res = self.results
        n = len(res)
        names = (res[0].plans[0].title, res[0].plans[1].title)
        a_totals = [r.plans[0].cost.total for r in res]
        b_totals = [r.plans[1].cost.total for r in res]
        avg = (mean(a_totals), mean(b_totals))
        wins = [0, 0]
        for a, b in zip(a_totals, b_totals):
            if not _equal(a, b):
                wins[0 if a < b else 1] += 1
        ties = n - wins[0] - wins[1]
        overflow = (mean(r.plans[0].cost.overflow_count for r in res),
                    mean(r.plans[1].cost.overflow_count for r in res))
        progress = "" if self.state_name == "done" else f" ({n} of {self.expected} seeds so far)"

        notes = []
        if _equal(*avg):
            head, colour = "The two plans cost the same", TEXT
            detail = f"Mean total cost {_fmt(avg[0])} for both.{progress}"
        else:
            lead = 0 if avg[0] < avg[1] else 1
            other = 1 - lead
            lo, hi = avg[lead], avg[other]
            pct = (hi - lo) / hi * 100 if hi > 0 else 0.0
            colour = PLAN_COLORS["ab"[lead]]
            head = f"{names[lead]} has the lower total cost"
            if n == 1:
                detail = f"{_fmt(lo)} against {_fmt(hi)} for {names[other]}, {pct:.1f} % lower."
            else:
                detail = (f"Mean {_fmt(lo)} against {_fmt(hi)} for {names[other]}, "
                          f"{pct:.1f} % lower. It is cheaper on {wins[lead]} of {n} seeds.")
            detail += progress
            if n > 1 and wins[lead] < n - ties:
                notes.append("The cheaper plan changes between seeds, so the mean is the "
                             "better guide than any single seed.")
        if n == 1:
            notes.append("This is one seed only. One instance can favour either method by "
                         "chance, so run more seeds before drawing a conclusion.")

        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", pady=(0, 14))
        tk.Frame(card, bg=colour, width=5).pack(side="left", fill="y")
        inner = tk.Frame(card, bg=SURFACE)
        inner.pack(side="left", fill="both", expand=True, padx=22, pady=18)
        tk.Label(inner, text=head, font=display_font(18), fg=colour, bg=SURFACE,
                 anchor="w").pack(anchor="w")
        tk.Label(inner, text=detail, font=body_font(11), fg=MUTED, bg=SURFACE, anchor="w",
                 justify="left", wraplength=860).pack(anchor="w", pady=(6, 12))
        chips = tk.Frame(inner, bg=SURFACE)
        chips.pack(anchor="w")
        plural = "" if n == 1 else "s"
        for index, key in enumerate("ab"):
            _chip(chips, f"{names[index]} wins {wins[index]} of {n} seed{plural}",
                  PLAN_COLORS[key]).pack(side="left", padx=(0, 8))
        if ties:
            _chip(chips, f"{ties} tied", MUTED).pack(side="left")
        tk.Label(inner, text=(f"Animals sent to overflow, on average: {names[0]} "
                              f"{overflow[0]:.1f}, {names[1]} {overflow[1]:.1f}."),
                 font=body_font(9), fg=FAINT, bg=SURFACE, anchor="w").pack(anchor="w",
                                                                           pady=(12, 0))
        for note in notes:
            tk.Label(inner, text=note, font=body_font(9, "bold"), fg=WARN, bg=SURFACE,
                     anchor="w", justify="left", wraplength=860).pack(anchor="w", pady=(6, 0))

    def _tiles(self, parent):
        res = self.results
        names = (res[0].plans[0].title, res[0].plans[1].title)
        a_avg = mean(r.plans[0].cost.total for r in res)
        b_avg = mean(r.plans[1].cost.total for r in res)
        diff = b_avg - a_avg
        colour = MUTED if abs(diff) < 1e-9 else (OK if diff < 0 else WARN)
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(0, 14))
        for col in range(4):
            row.columnconfigure(col, weight=1, uniform="tiles")
        _tile(row, 0, f"Mean total \u00b7 {names[0]}", _fmt(a_avg), PLAN_COLORS["a"])
        _tile(row, 1, f"Mean total \u00b7 {names[1]}", _fmt(b_avg), PLAN_COLORS["b"])
        _tile(row, 2, "Difference, B minus A", _delta(diff, "cost"), colour)
        _tile(row, 3, "Seeds finished", f"{len(res)} of {self.expected}", TEXT)

    def _metrics_table(self, body):
        res = self.results
        plans = res[0].plans
        grid = tk.Frame(body, bg=SURFACE)
        grid.pack(fill="x")
        for col, weight in enumerate((3, 2, 2, 2)):
            grid.columnconfigure(col, weight=weight)
        heads = ("Metric", plans[0].title, plans[1].title, "B minus A")
        for col, text in enumerate(heads):
            tk.Label(grid, text=text, font=body_font(9, "bold"), fg=MUTED, bg=SURFACE,
                     anchor="w" if col == 0 else "e", padx=12, pady=6).grid(
                row=0, column=col, sticky="ew")
        for row, (label, getter, kind, lower_better) in enumerate(METRICS, start=1):
            values = [mean(getter(r.plans[i]) for r in res) for i in (0, 1)]
            shade = SURFACE_2 if row % 2 else SURFACE
            best = None
            if lower_better and not _equal(*values):
                best = 0 if values[0] < values[1] else 1
            tk.Label(grid, text=label, font=body_font(10), fg=TEXT, bg=shade, anchor="w",
                     padx=12, pady=6).grid(row=row, column=0, sticky="ew")
            for col in (0, 1):
                tk.Label(grid, text=_format(values[col], kind),
                         font=body_font(10, "bold" if best == col else "normal"),
                         fg=OK if best == col else TEXT, bg=shade, anchor="e",
                         padx=12, pady=6).grid(row=row, column=col + 1, sticky="ew")
            tk.Label(grid, text=_delta(values[1] - values[0], kind), font=body_font(10),
                     fg=MUTED, bg=shade, anchor="e", padx=12, pady=6).grid(
                row=row, column=3, sticky="ew")
        tk.Label(body, text="Candidate moves are the search budget. Cost evaluations can "
                            "differ slightly, because hill climbing scores each restart's "
                            "starting point.",
                 font=body_font(9), fg=FAINT, bg=SURFACE, anchor="w", justify="left",
                 wraplength=700).pack(fill="x", pady=(12, 0))

    def _benchmark_card(self, parent, result):
        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        body = _card_head(card, "Exact benchmark",
                          f"Seed {result.seed} \u00b7 gap is how far a plan sits above the optimum")
        optimum = result.benchmark
        if optimum is None:
            tk.Label(body, text=result.benchmark_message or "The exact search did not finish.",
                     font=body_font(10), fg=WARN, bg=SURFACE, anchor="w", justify="left",
                     wraplength=900).pack(fill="x")
            return
        top = tk.Frame(body, bg=SURFACE)
        top.pack(fill="x")
        tk.Label(top, text=_fmt(optimum.cost.total), font=display_font(20), fg=OK,
                 bg=SURFACE).pack(side="left")
        tk.Label(top, text=f"optimal total  \u00b7  search took "
                           f"{_secs(optimum.routing_stats.get('runtime'))}",
                 font=body_font(9), fg=MUTED, bg=SURFACE).pack(side="left", padx=(12, 0),
                                                               pady=(8, 0))
        _Button(top, "Replay exact", lambda: self._replay(optimum, result)).pack(side="right")
        for index, plan in enumerate(result.plans):
            _kv(body, plan.title, _gap(plan.cost.total, optimum.cost.total),
                colour=PLAN_COLORS["ab"[index]])

    # ----- page: plans -----

    def _page_plans(self, parent):
        if not self.results:
            return self._waiting(parent)
        self._seed_strip(parent)
        res = self._current()
        totals = [p.cost.total for p in res.plans]
        scale = max(totals + [0.0]) or 1.0
        lowest = min(totals)
        tied = _equal(*totals)

        row = self._row(parent)
        for column, (key, plan) in enumerate(zip("ab", res.plans)):
            if tied:
                badge = "TIED"
            elif _equal(plan.cost.total, lowest):
                badge = "LOWER TOTAL"
            else:
                badge = ""
            self._plan_card(row, res, plan, key, column, badge, scale)

        if res.benchmark is not None or res.benchmark_message:
            self._benchmark_card(parent, res)

    def _plan_card(self, parent, result, plan, key, column, badge, scale):
        colour = PLAN_COLORS[key]
        opts = self.job.opts
        card = tk.Frame(parent, bg=SURFACE_2)
        card.grid(row=0, column=column, sticky="nsew",
                  padx=(0, 10) if column == 0 else (10, 0))
        tk.Frame(card, bg=colour, height=4).pack(fill="x")
        inner = tk.Frame(card, bg=SURFACE_2)
        inner.pack(fill="both", expand=True, padx=20, pady=16)

        head = tk.Frame(inner, bg=SURFACE_2)
        head.pack(fill="x")
        tk.Label(head, text=plan.title, font=display_font(15), fg=TEXT,
                 bg=SURFACE_2).pack(side="left")
        if badge:
            tk.Label(head, text=badge, font=body_font(8, "bold"),
                     fg=colour if badge.startswith("LOWER") else MUTED, bg=SURFACE_3,
                     padx=8, pady=3).pack(side="right")
        tk.Label(inner, text=plan.subtitle, font=body_font(9), fg=MUTED, bg=SURFACE_2,
                 anchor="w").pack(fill="x")

        hero = tk.Frame(inner, bg=SURFACE_2)
        hero.pack(fill="x", pady=(12, 10))
        tk.Label(hero, text=_fmt(plan.cost.total), font=display_font(26), fg=TEXT,
                 bg=SURFACE_2).pack(side="left")
        tk.Label(hero, text="total cost", font=body_font(9), fg=MUTED,
                 bg=SURFACE_2).pack(side="left", padx=(10, 0), pady=(12, 0))
        _Button(hero, "Replay", lambda: self._replay(plan, result)).pack(side="right")

        segments = [(_weighted(opts, plan, part), PART_COLORS[part]) for part, _ in PART_LABELS]
        _StackBar(inner, segments, scale).pack(fill="x", pady=(0, 2))

        _mini_head(inner, "Totals", SURFACE_2)
        _kv(inner, "Vehicle distance", _fmt(plan.cost.distance), bg=SURFACE_2)
        _kv(inner, "Severity delay", _fmt(plan.cost.severity_delay), bg=SURFACE_2)
        _kv(inner, "Overflow animals", _int(plan.cost.overflow_count), bg=SURFACE_2)
        _kv(inner, "Total cost", _fmt(plan.cost.total), colour=colour, bg=SURFACE_2)

        _mini_head(inner, "Assignment", SURFACE_2)
        for label, value in _assignment_rows(plan):
            _kv(inner, label, value, bg=SURFACE_2)

        _mini_head(inner, "Routing", SURFACE_2)
        for label, value in _routing_rows(plan):
            _kv(inner, label, value, bg=SURFACE_2)

        _mini_head(inner, "Shelters", SURFACE_2)
        self._shelter_table(inner, result.problem, plan)

    def _shelter_table(self, parent, problem, plan):
        loads = _loads(plan)
        table = tk.Frame(parent, bg=SURFACE_2)
        table.pack(fill="x")
        table.columnconfigure(1, weight=1)
        ordered = sorted(problem.shelters, key=lambda s: (s.is_overflow, s.id))
        for row, shelter in enumerate(ordered):
            n = loads.get(shelter.id, 0)
            name = "Overflow" if shelter.is_overflow else f"Shelter {shelter.id}"
            tk.Label(table, text=name, font=body_font(9, "bold"), fg=TEXT, bg=SURFACE_2,
                     anchor="w").grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
            tk.Label(table, text=_accepts(shelter), font=body_font(8), fg=FAINT, bg=SURFACE_2,
                     anchor="w", justify="left", wraplength=200).grid(
                row=row, column=1, sticky="w", pady=3)
            if shelter.is_overflow:
                tk.Label(table, text=f"{n} sent here", font=body_font(9), fg=MUTED,
                         bg=SURFACE_2, anchor="e").grid(row=row, column=2, columnspan=2,
                                                        sticky="e", pady=3)
                continue
            cap = sum(shelter.initial.values())
            bar = tk.Canvas(table, width=110, height=8, bg=TRACK, highlightthickness=0, bd=0)
            bar.grid(row=row, column=2, padx=(10, 8), pady=3)
            if cap > 0 and n > 0:
                bar.create_rectangle(0, 0, 110 * min(1.0, n / cap), 8,
                                     fill=WARN if n >= cap else OK, outline="")
            tk.Label(table, text=f"{n} / {cap}", font=body_font(9, "bold"), fg=TEXT,
                     bg=SURFACE_2, width=7, anchor="e").grid(row=row, column=3, sticky="e",
                                                             pady=3)
                     
    # ----- page: charts -----

    def _page_charts(self, parent):
        if not self.results:
            return self._waiting(parent)
        self._seed_strip(parent)
        res = self._current()
        problem = res.problem
        xend = max(1, max(int(p.routing_stats.get("evaluations", 0)) for p in res.plans))

        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        body = _card_head(card, "Routing convergence",
                          "Best route cost after each candidate evaluation")
        series = []
        for index, (key, plan) in enumerate(zip("ab", res.plans)):
            is_greedy = plan.routing_stats.get("method") == "greedy"
            series.append({"name": plan.title, "color": PLAN_COLORS[key],
                           "points": _convergence_points(plan, xend),
                           "dash": (4, 4) if is_greedy else None,
                           "width": 4.0 if index == 0 else 2.0,
                           "markers": True})
        _legend(body, [(s["name"], s["color"]) for s in series]).pack(anchor="w", pady=(0, 8))
        line = LineChart(body, height=320, empty="No routing search in this comparison.")
        line.pack(fill="x")
        line.plot(series, x_title="Candidate evaluations", y_title="Route cost", step=True)

        row = self._row(parent)
        left = _card(row)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        body = _card_head(left, "Shelter loads", "Animals per shelter")
        loads = [_loads(p) for p in res.plans]
        categories, values = [], ([], [])
        for shelter in sorted(problem.shelters, key=lambda s: (s.is_overflow, s.id)):
            cap = sum(shelter.initial.values())
            categories.append("Overflow" if shelter.is_overflow else f"#{shelter.id}\ncap {cap}")
            for i in (0, 1):
                values[i].append(loads[i].get(shelter.id, 0))
        series = [{"name": res.plans[i].title, "color": PLAN_COLORS["ab"[i]], "values": values[i]}
                  for i in (0, 1)]
        _legend(body, [(s["name"], s["color"]) for s in series]).pack(anchor="w", pady=(0, 8))
        bars = BarChart(body, height=300, empty="No shelters on this map.")
        bars.pack(fill="x")
        bars.plot(categories, series, stacked=False, value_fmt=_count)

        right = _card(row)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        body = _card_head(right, "Assignment search", "Best distance found so far")
        if self.job.mode == ASSIGNMENT:
            progress = [{"name": p.title, "color": PLAN_COLORS["ab"[i]],
                         "points": _assign_points(p), "width": 2.6, "markers": True}
                        for i, p in enumerate(res.plans)]
        else:
            progress = [{"name": "Shared assignment", "color": ACCENT,
                         "points": _assign_points(res.plans[0]), "width": 2.6, "markers": True}]
        _legend(body, [(s["name"], s["color"]) for s in progress]).pack(anchor="w", pady=(0, 8))
        tk.Label(body, text="The solver ranks assignments by overflow first, then distance, "
                            "so this line can rise when the overflow count falls.",
                 font=body_font(9), fg=FAINT, bg=SURFACE, anchor="w", justify="left",
                 wraplength=460).pack(fill="x", pady=(0, 8))
        chart = LineChart(body, height=300, empty="No assignment search recorded.")
        chart.pack(fill="x")
        chart.plot(progress, x_title="Trace records", y_title="Distance", step=True)

        # Route-move acceptance: the share of each move type that was accepted
        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        body = _card_head(card, "Route move acceptance",
                          "Accepted = lower cost, or worse but accepted by annealing")
        summaries = [move_summary(plan.routing_stats.get("trace") or []) for plan in res.plans]
        moves = [m for m in MOVE_ORDER
                 if m != "none" and any(s.get(m, {}).get("tried", 0) for s in summaries)]
        series = []
        if moves:
            for index, (plan, summary) in enumerate(zip(res.plans, summaries)):
                values = []
                for move in moves:
                    row_data = summary.get(move, {"tried": 0, "accepted": 0})
                    values.append(100.0 * row_data["accepted"] / row_data["tried"]
                                  if row_data["tried"] else 0.0)
                series.append({"name": plan.title, "color": PLAN_COLORS["ab"[index]],
                               "values": values})
            _legend(body, [(s["name"], s["color"]) for s in series]).pack(anchor="w", pady=(0, 8))
        chart = BarChart(body, height=280, empty="No routing search to compare.")
        chart.pack(fill="x")
        chart.plot([MOVE_SHORT[m] for m in moves], series, stacked=False, value_fmt=_pct)

    # ----- page: search -----

    def _page_search(self, parent):
        if not self.results:
            return self._waiting(parent)
        self._seed_strip(parent)
        res = self._current()
        shared = self.job.mode == ROUTING
        picks = [0] if shared else [0, 1]
        width = self._tree_width()
        seed_index = self._seed_index()

        _heading(parent, "Assignment search")
        for index in picks:
            plan = res.plans[index]
            if shared:
                title, note = "Shared assignment search", "Both plans use this assignment"
            else:
                title, note = f"{plan.title} assignment search", plan.subtitle
            card = _card(parent)
            card.pack(fill="x", pady=(0, 14))
            body = _card_head(card, title, note)
            self._tree_block(body, seed_index, index, plan, width)

        _heading(parent, "Route search")
        for plan in res.plans:
            self._route_block(parent, plan)

        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        body = _card_head(card, "How to read the trees",
                          "Columns are search depth; the search runs top to bottom")
        _tree_legend(body)

    def _tree_block(self, body, seed_index, plan_index, plan, width):
        if not plan.trace:
            text = ("This search was too long to keep for display, so its tree is not shown."
                    if plan.trace_omitted else "No assignment search was recorded for this plan.")
            tk.Label(body, text=text, font=body_font(10), fg=WARN, bg=SURFACE, wraplength=760,
                     justify="left", anchor="w").pack(fill="x", pady=20)
            return
        tree = self._tree_for(seed_index, plan_index)
        frame = tk.Frame(body, bg=BORDER)
        frame.pack(anchor="w")
        canvas = tk.Canvas(frame, width=width, height=TREE_H, bg=TRACK,
                           highlightthickness=0, bd=0)
        canvas.pack(padx=1, pady=1)
        view = TreeCanvas(canvas, tree, TREE_COLORS, width, TREE_H,
                          label_font=body_font(8, "bold"))
        counts = view.show(tree.cut_pos)
        _stat_strip(body, (("Placements tried", counts["tries"]),
                           ("Dead ends", counts["dead"]),
                           ("Pruned by bound", counts["pruned"]),
                           ("Refused", counts["rejected"]),
                           ("Complete assignments", counts["solutions"]),
                           ("Deepest level", counts["deepest"])))
        note = f"{tree.total_records:,} trace records, {len(tree.nodes):,} placements shown."
        if tree.truncated:
            note += f" The display limit was reached at record {tree.cut_pos:,}."
        tk.Label(body, text=note, font=body_font(9), fg=FAINT, bg=SURFACE, anchor="w",
                 justify="left", wraplength=760).pack(fill="x", pady=(10, 0))

    def _route_block(self, parent, plan):
        """The route-search graph for one plan: the cost of every evaluation, the
        move table, and the start and final costs."""
        rs = plan.routing_stats or {}
        method = rs.get("method", "")
        trace = rs.get("trace") or []
        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        note = f"{ROUTE_NAMES.get(method, method or '-')} \u00b7 {plan.subtitle}"
        body = _card_head(card, f"{plan.title}: route search", note)

        if method == "greedy":
            tk.Label(body, text="Greedy routing makes no search, so there is no route graph "
                                "to draw. Its routes are built in one pass.",
                     font=body_font(10), fg=MUTED, bg=SURFACE, anchor="w", justify="left",
                     wraplength=860).pack(fill="x", pady=12)
            return
        if not trace:
            tk.Label(body, text="No routing search was recorded for this plan.",
                     font=body_font(10), fg=WARN, bg=SURFACE, anchor="w", justify="left",
                     wraplength=860).pack(fill="x", pady=12)
            return

        caption = ("Each point is one cost evaluation, in the order the search made them. "
                   "Blue: starts. Green: lower cost. Amber: worse but accepted. Grey: rejected. "
                   "Dashed lines mark restarts. The orange line is the best route cost so far.")
        tk.Label(body, text=caption, font=body_font(9), fg=MUTED, bg=SURFACE, anchor="w",
                 justify="left", wraplength=860).pack(fill="x", pady=(0, 8))
        _legend(body, route_legend()).pack(anchor="w", pady=(0, 8))

        chart = RouteChart(body, trace, height=260, colors=CHART_COLORS, font=body_font(8),
                           empty_text="No routing search.")
        chart.pack(fill="x")
        summary = chart.show(len(trace))

        _stat_strip(body, (("Evaluations", summary["evaluations"]),
                           ("Improved", summary["improved"]),
                           ("Worse accepted", summary["worse"]),
                           ("Rejected", summary["rejected"]),
                           ("Restarts begun", summary["restarts"])))

        table = MoveTable(body, bg=SURFACE, fg=TEXT, muted=MUTED,
                          font_head=body_font(8, "bold"), font_body=body_font(9))
        table.pack(fill="x", pady=(12, 0))
        table.show(summary["moves"])

        start = float(rs.get("start_cost", 0.0))
        final = float(rs.get("final_cost", start))
        improvement = f"{(start - final) / start * 100:.1f} %" if start > 0 else "\u2014"
        _kv(body, "Start cost", _fmt(start))
        _kv(body, "Final cost", _fmt(final))
        _kv(body, "Improvement", improvement)

    # ----- page: seeds -----

    def _page_seeds(self, parent):
        if not self.results:
            return self._waiting(parent)
        plans = self.results[0].plans
        card = _card(parent)
        card.pack(fill="x", pady=(0, 14))
        body = _card_head(card, "Every seed", "Click a row to open that seed in Plans")
        grid = tk.Frame(body, bg=SURFACE)
        grid.pack(fill="x")
        for col, weight in enumerate((1, 2, 2, 2, 2, 1, 1)):
            grid.columnconfigure(col, weight=weight)
        heads = ("Seed", plans[0].title, plans[1].title, "Lower total", "B minus A",
                 "Overflow A", "Overflow B")
        for col, text in enumerate(heads):
            tk.Label(grid, text=text, font=body_font(9, "bold"), fg=MUTED, bg=SURFACE,
                     anchor="w" if col in (0, 3) else "e", padx=12, pady=6).grid(
                row=0, column=col, sticky="ew")
        for row, result in enumerate(self.results, start=1):
            a, b = result.plans[0].cost.total, result.plans[1].cost.total
            if _equal(a, b):
                winner, colour = "Tie", MUTED
            elif a < b:
                winner, colour = result.plans[0].title, PLAN_COLORS["a"]
            else:
                winner, colour = result.plans[1].title, PLAN_COLORS["b"]
            shade = SURFACE_2 if row % 2 == 0 else SURFACE
            cells = (
                (str(result.seed), TEXT),
                (_fmt(a), TEXT),
                (_fmt(b), TEXT),
                (winner, colour),
                (_delta(b - a, "cost"), MUTED),
                (_int(result.plans[0].cost.overflow_count), TEXT),
                (_int(result.plans[1].cost.overflow_count), TEXT),
            )
            for col, (text, fg) in enumerate(cells):
                cell = tk.Label(grid, text=text,
                                font=body_font(10, "bold" if col == 0 else "normal"),
                                fg=fg, bg=shade, anchor="w" if col in (0, 3) else "e",
                                padx=12, pady=7, cursor="hand2")
                cell.grid(row=row, column=col, sticky="ew")
                cell.bind("<Button-1>", lambda e, i=row - 1: self._open_seed(i))

        if len(self.results) > 1:
            card = _card(parent)
            card.pack(fill="x", pady=(0, 14))
            body = _card_head(card, "Total cost per seed",
                              "Each seed is its own map, so the bars are not connected")
            _legend(body, [(plans[0].title, PLAN_COLORS["a"]),
                           (plans[1].title, PLAN_COLORS["b"])]).pack(anchor="w", pady=(0, 8))
            chart = BarChart(body, height=320, empty="No seed has finished yet.")
            chart.pack(fill="x")
            chart.plot(
                [f"Seed {r.seed}" for r in self.results],
                [{"name": plans[0].title, "color": PLAN_COLORS["a"],
                  "values": [r.plans[0].cost.total for r in self.results]},
                 {"name": plans[1].title, "color": PLAN_COLORS["b"],
                  "values": [r.plans[1].cost.total for r in self.results]}],
                stacked=False, value_fmt=_count)

    # ----- replay -----

    def _replay(self, plan, result):
        """Opens one plan in the visualizer's replay window, in its own process."""
        self.replays = [p for p in self.replays if p.is_alive()]
        ctx = multiprocessing.get_context("spawn")
        process = ctx.Process(target=_replay_entry,
                              args=(result.problem, result.dist, result.paths, plan,
                                    self.job.display),
                              daemon=True)
        try:
            process.start()
        except (OSError, RuntimeError) as error:
            self._footer(f"Could not open the replay. {error}", DANGER)
            return
        self.replays.append(process)

        # ----- live progress -----

    def _take_progress(self, event):
        """A progress event from the worker: store it, show it, and move the bars."""
        self.live = event
        self.progress_frac = max(self.progress_frac, float(event.get("fraction", 0.0)))
        self._footer(event.get("label", ""), MUTED)
        self._update_live()

    def _build_live(self, parent):
        """The panel shown while a comparison runs. It is built once per page and then
        only updated in place, so the numbers can change on every tick without flicker."""
        seeds = max(1, self.expected)
        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", pady=(0, 14))
        tk.Frame(card, bg=ACCENT, width=5).pack(side="left", fill="y")
        inner = tk.Frame(card, bg=SURFACE)
        inner.pack(side="left", fill="both", expand=True, padx=22, pady=16)

        top = tk.Frame(inner, bg=SURFACE)
        top.pack(fill="x")
        title = tk.Label(top, text="", font=display_font(15), fg=TEXT, bg=SURFACE, anchor="w")
        title.pack(side="left")
        percent = tk.Label(top, text="", font=display_font(15), fg=ACCENT, bg=SURFACE)
        percent.pack(side="right")

        stage = tk.Label(inner, text="", font=body_font(11, "bold"), fg=TEXT, bg=SURFACE,
                         anchor="w", justify="left")
        stage.pack(fill="x", pady=(12, 0))
        detail = tk.Label(inner, text="", font=body_font(10), fg=MUTED, bg=SURFACE,
                          anchor="w", justify="left")
        detail.pack(fill="x", pady=(4, 12))

        def wrap(event):
            width = max(300, event.width - 6)
            stage.configure(wraplength=width)
            detail.configure(wraplength=width)
        inner.bind("<Configure>", wrap)

        bar = tk.Canvas(inner, height=10, bg=TRACK, highlightthickness=0, bd=0)
        bar.pack(fill="x")
        fill = bar.create_rectangle(0, 0, 0, 10, fill=ACCENT, outline="")
        shine = bar.create_rectangle(0, 0, 0, 10, fill=ACCENT_HOVER, outline="",
                                     state="hidden")

        row = tk.Frame(inner, bg=SURFACE)
        row.pack(fill="x", pady=(14, 0))
        step = 20
        strip = tk.Canvas(row, width=step * seeds, height=16, bg=SURFACE,
                          highlightthickness=0, bd=0)
        strip.pack(side="left")
        squares = [strip.create_rectangle(i * step, 1, i * step + 14, 15,
                                          fill=SURFACE_3, outline="")
                   for i in range(seeds)]
        count = tk.Label(row, text="", font=body_font(9), fg=MUTED, bg=SURFACE)
        count.pack(side="left", padx=(12, 0))

        self.live_refs = {"title": title, "percent": percent, "stage": stage,
                          "detail": detail, "bar": bar, "fill": fill, "shine": shine,
                          "strip": strip, "squares": squares, "count": count}

    def _live_detail(self, live):
        """The second line of the live panel: the real count while the route search runs,
        otherwise a plain description of the current step."""
        if live.get("stage") == "route" and live.get("done") is not None and live.get("total"):
            best = live.get("best")
            best_text = "\u2014" if best is None else f"{best:,.1f}"
            return (f"{live['done']:,} of {live['total']:,} candidate route sets checked"
                    f"  \u00b7  best route cost so far {best_text}")
        return LIVE_NOTES.get(live.get("stage"), "")

    def _update_live(self):
        refs = self.live_refs
        if not refs or self.state_name != "running":
            return
        live = self.live or {}
        seeds = max(1, self.expected)
        index = min(seeds - 1, max(0, int(live.get("seed_index", 0))))
        frac = min(1.0, max(0.0, float(live.get("fraction", 0.0))))
        refs["title"].config(text=f"Running seed {index + 1} of {seeds}")
        refs["percent"].config(text=f"{frac * 100:.0f} %")
        refs["stage"].config(text=live.get("label", "Starting"))
        refs["detail"].config(text=self._live_detail(live))
        width = refs["bar"].winfo_width()
        if width > 1:
            refs["bar"].coords(refs["fill"], 0, 0, width * frac, 10)
        for i, square in enumerate(refs["squares"]):
            colour = OK if i < len(self.results) else (ACCENT if i == index else SURFACE_3)
            refs["strip"].itemconfigure(square, fill=colour)
        refs["count"].config(text=f"{len(self.results)} of {seeds} seeds finished")

    def _animate_live(self):
        """Moves a light band across the bar during steps with no countable progress,
        so the panel visibly keeps working during assignments and the exact search."""
        refs = self.live_refs
        if not refs or self.state_name != "running":
            return
        live = self.live or {}
        bar = refs["bar"]
        width = bar.winfo_width()
        if live.get("done") is not None or width < 2:
            bar.itemconfigure(refs["shine"], state="hidden")
            return
        frac = min(1.0, max(0.0, float(live.get("fraction", 0.0))))
        span = width * frac if frac > 0 else float(width)
        band = max(40.0, width * 0.14)
        self.phase = (self.phase + 0.035) % 1.0
        x = -band + (span + band) * self.phase
        x1, x2 = max(0.0, x), min(span, x + band)
        if x2 <= x1:
            bar.itemconfigure(refs["shine"], state="hidden")
            return
        bar.coords(refs["shine"], x1, 0, x2, 10)
        bar.itemconfigure(refs["shine"], state="normal")

    # ----- running -----

    def start(self):
        if self.worker is not None:
            return
        self.results = []
        self.inspect = 0
        self.trees = {}
        self.live = {"label": "Starting the background calculation", "fraction": 0.0,
                     "seed_index": 0, "seeds": self.expected, "stage": "build",
                     "done": None}
        self.progress_frac = 0.0
        self.progress_text = "Starting"
        job = self.job
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_worker,
                              args=(writer, job.opts, job.mode, tuple(job.methods), job.shared,
                                    job.benchmark, job.seeds),
                              daemon=True)
        try:
            process.start()
        except (OSError, RuntimeError) as error:
            reader.close()
            writer.close()
            self.state_name = "error"
            self._footer(f"Could not start the comparison. {error}", DANGER)
            self._render(keep=False)
            return
        writer.close()
        self.worker, self.receiver = process, reader
        self.started = time.monotonic()
        self.state_name = "running"
        self._footer("Starting the background calculation", MUTED)
        self._render(keep=False)
        self._poll()

    def _poll(self):
        self.poll_job = None
        if self.worker is None:
            return
        try:
            while self.receiver.poll():
                kind, value = self.receiver.recv()
                if kind == "progress":
                    self._take_progress(value)
                elif kind == "seed":
                    self.results.append(value)
                    self.progress_frac = max(self.progress_frac,
                                             len(self.results) / max(1, self.expected))
                    self._render(keep=True)
                elif kind == "done":
                    self._finish()
                    return
                elif kind == "error":
                    self._fail(f"The comparison failed. {value}")
                    return
        except (EOFError, OSError):
            self._fail("The comparison process stopped unexpectedly.")
            return
        self._update_live()
        self._animate_live()
        self._refresh_header()
        self.poll_job = self.after(POLL_MS, self._poll)

    def _finish(self):
        self._stop_worker(completed=True)
        self.duration = time.monotonic() - self.started
        self.state_name = "done"
        self.progress_frac = 1.0
        self._render(keep=True)
        count = len(self.results)
        plural = "" if count == 1 else "s"
        self._footer(f"Finished {count} seed{plural} in {self.duration:.1f} s. Use the tabs "
                     f"above to explore the results.", OK)

    def _fail(self, message):
        self._stop_worker()
        self.state_name = "error"
        self._footer(message, DANGER)
        self._render(keep=True)

    def cancel(self):
        if self.worker is None:
            return
        self._stop_worker()
        self.duration = time.monotonic() - self.started
        self.state_name = "cancelled"
        count = len(self.results)
        plural = "" if count == 1 else "s"
        self._footer(f"Cancelled. {count} seed{plural} finished before the cancel are kept.",
                     WARN)
        self._render(keep=True)

    def _stop_worker(self, completed=False):
        if self.poll_job is not None:
            try:
                self.after_cancel(self.poll_job)
            except tk.TclError:
                pass
            self.poll_job = None
        if self.receiver is not None:
            try:
                self.receiver.close()
            except OSError:
                pass
            self.receiver = None
        process, self.worker = self.worker, None
        if process is None:
            return
        if completed:
            process.join(timeout=0.2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=0.5)
        if process.is_alive():
            process.kill()
            process.join(timeout=0.5)
        if not process.is_alive():
            process.close()

    def _on_destroy(self, event):
        if event.widget is self:
            self._stop_worker()

    # ----- header and footer -----

    def _refresh_header(self):
        n = len(self.results)
        total = self.expected
        if self.state_name == "running":
            elapsed = time.monotonic() - self.started
            text = (f"\u25cf  Running   {n} of {total} seed{'s' if total != 1 else ''}   \u00b7   "
                    f"{elapsed:.1f} s")
            colour = ACCENT
        elif self.state_name == "done":
            text = f"\u25cf  Finished   {n} seed{'s' if n != 1 else ''}   \u00b7   {self.duration:.1f} s"
            colour = OK
        elif self.state_name == "cancelled":
            text = f"\u25cf  Cancelled   {n} of {total} seeds kept"
            colour = WARN
        elif self.state_name == "error":
            text = "\u25cf  Stopped with an error"
            colour = DANGER
        else:
            text = "\u25cf  Ready"
            colour = MUTED
        self.pill.config(text=text, fg=colour)
        self.cancel_btn.set_enabled(self.worker is not None)
        self.again_btn.set_enabled(self.worker is None)
        self._draw_progress()

    def _footer(self, text, colour):
        self.footer_label.config(text=text, fg=colour)

    def _draw_progress(self):
        bar = self.progress
        bar.delete("all")
        width = bar.winfo_width()
        if width < 2 or self.progress_frac <= 0:
            return
        bar.create_rectangle(0, 0, width * min(1.0, self.progress_frac), 4,
                             fill=ACCENT, outline="")


# ---------------------------------------------------------------------------
# Public names used by the launcher and the test suite
# ---------------------------------------------------------------------------

__all__ = [
    "ASSIGNMENT", "ROUTING", "ComparisonJob", "ComparisonSetup", "ComparisonWindow",
    "PlanResult", "ReplayTrace", "SeedResult", "_gap", "run_comparison",
]