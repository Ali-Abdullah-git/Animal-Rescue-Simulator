"""
Routing search graph: the progress of the vehicle-route search (hill climbing
and simulated annealing) shown as a chart and a table.

The search records one entry per cost evaluation (see search.py). This module
turns that trace into:

  route_frames(n, max_frames)  record counts at which an animation advances
  best_steps(trace)            points where the best cost changed
  cost_range(trace)            a fixed vertical scale for the whole trace
  nice_ticks(lo, hi, count)    round tick values
  RouteProgress                running totals for any prefix of the trace
  RouteChart                   Tk chart of cost against evaluations
  MoveTable                    Tk table of moves tried, accepted and improved
  route_legend()               legend entries for RouteChart

Everything except the two widget classes is plain Python, so the logic can be
tested without a display.
"""

import math
import tkinter as tk

from search import (STATUS_START, STATUS_IMPROVED, STATUS_ACCEPTED, STATUS_REJECTED,
                    TRACE_RESTART, TRACE_COST, TRACE_CURRENT, TRACE_STATUS,
                    TRACE_BEST, TRACE_MOVE)

ROUTE_MAX_FRAMES = 120

MOVE_ORDER = ("swap", "reverse", "relocate", "swap_animals", "transfer", "none")
MOVE_LABELS = {
    "swap": "Swap two events",
    "reverse": "Reverse a segment",
    "relocate": "Move one event",
    "swap_animals": "Swap two animals",
    "transfer": "Move an animal to another van",
    "none": "No valid change found",
}
MOVE_SHORT = {
    "swap": "Swap",
    "reverse": "Reverse",
    "relocate": "Move event",
    "swap_animals": "Swap animals",
    "transfer": "Transfer",
    "none": "No change",
}

CHART_COLORS = {
    "bg": "#0a1017",
    "grid": "#1e2a3a",
    "axis": "#5f7086",
    "text": "#eef3f8",
    "muted": "#90a1b5",
    "start": "#6cc0ff",
    "improved": "#3fd29a",
    "accepted": "#ffb547",
    "rejected": "#46566d",
    "best": "#ff7a2f",
    "marker": "#55657d",
    "now": "#eef3f8",
}


def route_legend():
    """Legend entries for RouteChart: (label, colour)."""
    c = CHART_COLORS
    return [
        ("Start", c["start"]),
        ("Lower cost", c["improved"]),
        ("Worse, accepted", c["accepted"]),
        ("Rejected", c["rejected"]),
        ("Best so far", c["best"]),
    ]


def route_frames(n_records, max_frames=ROUTE_MAX_FRAMES):
    """1-based record counts at which an animation of the search advances.
    Every record is a frame when there are few; otherwise the frames are spread
    evenly, and the last record is always included."""
    if n_records <= 0:
        return []
    if n_records <= max_frames:
        return list(range(1, n_records + 1))
    steps = max(2, max_frames)
    span = n_records - 1
    marks = {1 + round(i * span / (steps - 1)) for i in range(steps)}
    marks.add(n_records)
    return sorted(marks)


def best_steps(trace):
    """(record index, best cost) for each record where the best cost changed."""
    steps = []
    previous = None
    for index, record in enumerate(trace):
        best = record[TRACE_BEST]
        if previous is None or best != previous:
            steps.append((index, best))
            previous = best
    return steps


def cost_range(trace):
    """A vertical scale (low, high) that covers every evaluated cost."""
    if not trace:
        return 0.0, 1.0
    costs = [record[TRACE_COST] for record in trace]
    lo, hi = min(costs), max(costs)
    pad = (hi - lo) * 0.06
    if pad <= 0:
        pad = max(1.0, abs(hi) * 0.05)
    return max(0.0, lo - pad), hi + pad


def nice_ticks(lo, hi, count=5):
    """Round tick values that cover [lo, hi], and the step between them."""
    if not hi > lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for multiple in (1, 2, 2.5, 5, 10):
        if multiple * magnitude >= raw:
            step = multiple * magnitude
            break
    value = math.floor(lo / step + 1e-9) * step
    ticks = []
    while value <= hi + step * 1e-6:
        ticks.append(round(value, 10))
        value += step
    if len(ticks) < 2:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks, step


def _tick_text(value):
    if float(value).is_integer() or abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


class RouteProgress:
    """Running totals over a routing trace, advanced one record at a time. The
    same numbers are obtained whether the trace is read in one go or in steps."""

    def __init__(self, trace):
        self.trace = trace
        self.reset()

    def reset(self):
        self.pos = 0
        self.improved = 0
        self.worse = 0
        self.rejected = 0
        self.restarts = 0
        self.moves = {}
        self.best = None
        self.current = None

    def advance_to(self, upto):
        upto = max(0, min(int(upto), len(self.trace)))
        if upto < self.pos:
            self.reset()
        for record in self.trace[self.pos:upto]:
            self._take(record)
        self.pos = upto
        return self

    def _take(self, record):
        status = record[TRACE_STATUS]
        self.best = record[TRACE_BEST]
        self.current = record[TRACE_CURRENT]
        if status == STATUS_START:
            if record[TRACE_RESTART] >= 2:
                self.restarts += 1
            return
        row = self.moves.setdefault(record[TRACE_MOVE],
                                    {"tried": 0, "accepted": 0, "improved": 0})
        row["tried"] += 1
        if status == STATUS_IMPROVED:
            self.improved += 1
            row["improved"] += 1
            row["accepted"] += 1
        elif status == STATUS_ACCEPTED:
            self.worse += 1
            row["accepted"] += 1
        elif status == STATUS_REJECTED:
            self.rejected += 1

    def summary(self):
        return {
            "evaluations": self.pos,
            "best": self.best,
            "current": self.current,
            "improved": self.improved,
            "worse": self.worse,
            "rejected": self.rejected,
            "restarts": self.restarts,
            "moves": {name: dict(row) for name, row in self.moves.items()},
        }


class MoveTable(tk.Frame):
    """Moves tried, accepted and improved. Rows are fixed; show() only changes text."""

    def __init__(self, parent, bg, fg, muted, font_head, font_body):
        super().__init__(parent, bg=bg)
        for col, text in enumerate(("Move", "Tried", "Accepted", "Improved")):
            tk.Label(self, text=text, font=font_head, fg=muted, bg=bg,
                     anchor="w" if col == 0 else "e").grid(
                row=0, column=col, sticky="ew", padx=(0, 8), pady=(0, 4))
        self._cells = {}
        for row, name in enumerate(MOVE_ORDER, start=1):
            tk.Label(self, text=MOVE_LABELS[name], font=font_body, fg=fg, bg=bg,
                     anchor="w").grid(row=row, column=0, sticky="w", padx=(0, 8), pady=1)
            labels = []
            for col in (1, 2, 3):
                label = tk.Label(self, text="0", font=font_body, fg=fg, bg=bg, anchor="e")
                label.grid(row=row, column=col, sticky="e", padx=(0, 8))
                labels.append(label)
            self._cells[name] = labels
        self.columnconfigure(0, weight=1)

    def show(self, moves):
        empty = {"tried": 0, "accepted": 0, "improved": 0}
        for name, labels in self._cells.items():
            row = moves.get(name, empty)
            for label, key in zip(labels, ("tried", "accepted", "improved")):
                text = f"{row[key]:,}"
                if label.cget("text") != text:
                    label.config(text=text)


class RouteChart(tk.Canvas):
    """Cost of each evaluated route set against the evaluation number.

    Start records are blue; accepted improvements green; worse accepted
    (annealing) amber; rejected grey. A dashed line marks each restart. The
    orange stepped line is the best cost so far, and a ring marks the latest
    evaluation. The vertical scale is fixed by the whole trace, so the chart
    does not jump while it animates. Dense candidate dots are thinned to about
    MAX_DOTS points; improvements and starts are always drawn."""

    LEFT, RIGHT, TOP, BOTTOM = 62, 14, 16, 34
    MAX_DOTS = 1200

    def __init__(self, parent, trace, height=230, colors=None, font=None,
                 empty_text="No routing search for this plan."):
        palette = dict(CHART_COLORS)
        palette.update(colors or {})
        super().__init__(parent, height=height, bg=palette["bg"],
                         highlightthickness=0, bd=0)
        self.c = palette
        self.trace = list(trace)
        self.n = len(self.trace)
        self.font = font or ("Helvetica", 8)
        self.empty_text = empty_text
        self.stride = max(1, -(-self.n // self.MAX_DOTS)) if self.n else 1
        self.progress = RouteProgress(self.trace)
        self._steps = best_steps(self.trace)
        self.ymin, self.ymax = cost_range(self.trace)
        self._want = 0
        self._drawn = 0
        self._overlay_at = -1
        self.bind("<Configure>", lambda e: self._rebuild())

    # ----- public -----

    def show(self, upto):
        """Shows the first `upto` evaluations. Returns the running totals."""
        want = max(0, min(int(upto), self.n))
        self._want = want
        self.progress.advance_to(want)
        if self._box_ready() and self.n:
            if want < self._drawn:
                self._rebuild()
            else:
                self._add_until(want)
                if self._overlay_at != want:
                    self._draw_overlay()
        return self.progress.summary()

    # ----- geometry -----

    def _box_ready(self):
        return (self.winfo_width() > self.LEFT + self.RIGHT + 40
                and self.winfo_height() > self.TOP + self.BOTTOM + 40)

    def _box(self):
        return (self.LEFT, self.TOP,
                self.winfo_width() - self.RIGHT, self.winfo_height() - self.BOTTOM)

    def _x(self, k):
        left, _top, right, _bottom = self._box()
        return left + (k / self.n) * (right - left)

    def _y(self, cost):
        _left, top, _right, bottom = self._box()
        return top + (1 - (cost - self.ymin) / (self.ymax - self.ymin)) * (bottom - top)

    # ----- drawing -----

    def _rebuild(self):
        self.delete("all")
        self._drawn = 0
        self._overlay_at = -1
        if not self._box_ready():
            return
        if self.n == 0:
            self.create_text(self.winfo_width() / 2, self.winfo_height() / 2,
                             text=self.empty_text, fill=self.c["muted"], font=self.font)
            self._overlay_at = self._want
            return
        self._draw_axes()
        self._add_until(self._want)
        self._draw_overlay()

    def _draw_axes(self):
        left, top, right, bottom = self._box()
        ticks, _ = nice_ticks(self.ymin, self.ymax, 4)
        for value in ticks:
            if value < self.ymin or value > self.ymax:
                continue
            y = self._y(value)
            self.create_line(left, y, right, y, fill=self.c["grid"])
            self.create_text(left - 6, y, text=_tick_text(value), anchor="e",
                             fill=self.c["muted"], font=self.font)
        xticks, _ = nice_ticks(0, self.n, 5)
        for value in xticks:
            if value < 0 or value > self.n:
                continue
            x = self._x(value)
            self.create_line(x, top, x, bottom, fill=self.c["grid"])
            self.create_text(x, bottom + 4, text=f"{value:,.0f}", anchor="n",
                             fill=self.c["muted"], font=self.font)
        self.create_line(left, top, left, bottom, fill=self.c["axis"])
        self.create_line(left, bottom, right, bottom, fill=self.c["axis"])
        self.create_text(left, 2, text="route cost", anchor="nw",
                         fill=self.c["muted"], font=self.font)
        self.create_text((left + right) / 2, self.winfo_height() - 2,
                         text="candidate evaluations", anchor="s",
                         fill=self.c["muted"], font=self.font)

    def _add_until(self, upto):
        for index in range(self._drawn, upto):
            self._add_point(index)
        self._drawn = max(self._drawn, upto)

    def _add_point(self, index):
        record = self.trace[index]
        status = record[TRACE_STATUS]
        if status == STATUS_START:
            if record[TRACE_RESTART] >= 2:
                self._marker(index)
            color, radius = self.c["start"], 3.0
        elif status == STATUS_IMPROVED:
            color, radius = self.c["improved"], 2.6
        elif index % self.stride:
            return
        elif status == STATUS_ACCEPTED:
            color, radius = self.c["accepted"], 2.2
        else:
            color, radius = self.c["rejected"], 1.6
        x = self._x(index + 1)
        y = self._y(record[TRACE_COST])
        self.create_oval(x - radius, y - radius, x + radius, y + radius,
                         fill=color, outline="", tags=("dot",))

    def _marker(self, index):
        _left, top, _right, bottom = self._box()
        x = self._x(index + 1)
        self.create_line(x, top, x, bottom, fill=self.c["marker"], dash=(3, 3),
                         tags=("marker",))
        self.create_text(x + 3, top + 1, text=f"R{self.trace[index][TRACE_RESTART] - 1}",
                         anchor="nw", fill=self.c["muted"], font=self.font,
                         tags=("marker",))

    def _draw_overlay(self):
        self.delete("overlay")
        self._overlay_at = self._want
        if self._want <= 0 or self.n == 0:
            return
        points = []
        previous = None
        for index, best in self._steps:
            if index >= self._want:
                break
            x = self._x(index + 1)
            if previous is None:
                points += [x, self._y(best)]
            else:
                points += [x, self._y(previous), x, self._y(best)]
            previous = best
        if previous is not None:
            points += [self._x(self._want), self._y(previous)]
        if len(points) >= 4:
            self.create_line(*points, fill=self.c["best"], width=2, tags=("overlay",))
        record = self.trace[self._want - 1]
        x = self._x(self._want)
        y = self._y(record[TRACE_COST])
        self.create_oval(x - 4.5, y - 4.5, x + 4.5, y + 4.5, outline=self.c["now"],
                         width=2, tags=("overlay",))


__all__ = [
    "CHART_COLORS", "MOVE_LABELS", "MOVE_ORDER", "MOVE_SHORT", "ROUTE_MAX_FRAMES",
    "MoveTable", "RouteChart", "RouteProgress", "best_steps", "cost_range",
    "nice_ticks", "route_frames", "route_legend",
]