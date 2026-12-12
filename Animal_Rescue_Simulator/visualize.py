"""
Visualizer: draws the map, the vehicle routes along the stored A* paths, and a
cell-by-cell animation of the vehicles.

The board uses a fixed size per map (see DEFAULT_CELL_INCHES) unless
--cell-size is given. The animation plays once, then shows a "finished"
message; any key closes the window.

Cells:
  road        light green
  rough road  light brown
  wall        black
  base        blue star
  shelter     green house, labelled with its name and delivered count
  overflow    purple house, labelled the same way

The side panel lists every shelter with the species it accepts, its capacities,
and the number of animals delivered to it.

Icons are matplotlib paths, so they render without emoji fonts:
  vehicle     van, one colour per vehicle
  animal      paw, one colour per species

Requires matplotlib and numpy.
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from interfaces import (ROAD, WALL, BASE, SHELTER, OVERFLOW, ROUGH_ROAD,
                        ROUGH_COST, PICKUP, DROP, RETURN, Config, Solution)
from distance import build_distance_matrix, build_path_matrix


# Icons (unit boxes, drawn centred on the cell)
HOUSE = Path([(0, 1), (-1, 0.1), (-0.7, 0.1), (-0.7, -1),
              (0.7, -1), (0.7, 0.1), (1, 0.1), (0, 1)])
VAN = Path([(-1, -0.5), (0.3, -0.5), (0.3, 0.3), (0.8, 0.3),
            (1, 0), (1, -0.5), (-1, -0.5)])
PAW = Path.make_compound_path(
    Path.circle((0, -0.2), 0.45),
    Path.circle((-0.6, 0.35), 0.2),
    Path.circle((-0.2, 0.65), 0.2),
    Path.circle((0.2, 0.65), 0.2),
    Path.circle((0.6, 0.35), 0.2),
)
STAR = Path.unit_regular_star(5, 0.4)

# Plain cell colours
ROAD_FACE = "#b9e6b0"       # light green
ROAD_EDGE = "#7fb27a"
ROUGH_FACE = "#d9b98a"      # light brown
ROUGH_EDGE = "#9c7a4b"
WALL_FACE = "#000000"       # black
WALL_EDGE = "#000000"
BASE_FACE = "#bfe3ff"
BASE_EDGE = "#1f4e79"
SHELTER_FACE = "#c8eac8"
SHELTER_EDGE = "#2e7d32"
OVERFLOW_FACE = "#e1d0f2"
OVERFLOW_EDGE = "#6a1b9a"

CELL_FACES = {ROAD: ROAD_FACE, ROUGH_ROAD: ROUGH_FACE, WALL: WALL_FACE,
              BASE: BASE_FACE, SHELTER: SHELTER_FACE, OVERFLOW: OVERFLOW_FACE}
CELL_EDGES = {ROAD: ROAD_EDGE, ROUGH_ROAD: ROUGH_EDGE, WALL: WALL_EDGE,
              BASE: BASE_EDGE, SHELTER: SHELTER_EDGE, OVERFLOW: OVERFLOW_EDGE}

BASE_COLOR = BASE_EDGE
SHELTER_COLOR = SHELTER_EDGE
OVERFLOW_COLOR = OVERFLOW_EDGE
SPECIES_COLORS = {"dog": "#8b5a2b", "cat": "#e07b00", "bird": "#2a7ab0"}
VEHICLE_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

# Layout, in inches
PANEL_WIDTH = 3.4
MARGIN_LEFT = 0.15
MARGIN_RIGHT = 0.15
MARGIN_TOP = 0.45          # room for the title
MARGIN_BOTTOM = 0.5        # room for the two-line overflow label below the bottom row
GAP = 0.2                  # between the board and the side panel
DEFAULT_MAX_SIDE = 9.0     # inches the map may take along its longer side, for other sizes

# Default inches per cell, by map size. --cell-size overrides these.
DEFAULT_CELL_INCHES = {5: 1.2, 25: 0.5, 30: 0.42}

HOUSE_FIT = 0.8            # fraction of a cell the shelter icon fills
BASE_FIT = 0.8             # fraction of a cell the base star fills
TEXTURE_PX = 16            # pixels per cell in the terrain image


def _accept_text(shelter):
    """'dog:2 cat:1' for a real shelter, 'all species' for the overflow site."""
    if shelter.is_overflow:
        return "all species"
    return " ".join(f"{sp}:{cap}" for sp, cap in sorted(shelter.initial.items()))


def _shelter_name(shelter):
    return "overflow" if shelter.is_overflow else f"S{shelter.id}"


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


def _terrain_image(grid):
    """One RGB array for the whole map: a plain colour per cell with a one-pixel
    border, so cell boundaries stay visible."""
    rows, cols = len(grid), len(grid[0])
    t = TEXTURE_PX
    img = np.zeros((rows * t, cols * t, 3))
    border = np.zeros((t, t), dtype=bool)
    border[0, :] = True
    border[:, 0] = True
    for r in range(rows):
        for c in range(cols):
            code = grid[r][c]
            cell = np.empty((t, t, 3))
            cell[:] = to_rgb(CELL_FACES[code])
            cell[border] = to_rgb(CELL_EDGES[code])
            img[r * t:(r + 1) * t, c * t:(c + 1) * t] = cell
    return img


def _draw_house(ax, r, c, color):
    """Draws the house icon as a patch in data coordinates, so it fills HOUSE_FIT
    of its cell whatever the window size. The roof points up on screen."""
    half = HOUSE_FIT / 2
    verts = [(c + x * half, r - y * half) for x, y in HOUSE.vertices]
    patch = PathPatch(Path(verts, HOUSE.codes), facecolor=color,
                      edgecolor="black", linewidth=1.0, zorder=4)
    ax.add_patch(patch)


def _draw_star(ax, r, c):
    """Draws the base star in data coordinates, filling BASE_FIT of its cell."""
    half = BASE_FIT / 2
    verts = [(c + x * half, r - y * half) for x, y in STAR.vertices]
    patch = PathPatch(Path(verts, STAR.codes), facecolor=BASE_COLOR,
                      edgecolor="black", linewidth=1.0, zorder=5)
    ax.add_patch(patch)


class Visualizer:
    def __init__(self, figsize=None, cell_size=None, show_paths=True, interval=150,
                 blit=False):
        """figsize: window size in inches. None sizes the window from the map.
        cell_size: inches per map cell. None uses the default for the map size.
        show_paths: draw each vehicle's full route line along the stored paths.
        interval: milliseconds between animation frames.
        blit: use blitting when the figure's canvas supports it."""
        self.figsize = figsize
        self.cell_size = cell_size
        self.show_paths = show_paths
        self.interval = interval
        self.blit = blit
        self.frame_count = 0
        self._path_cache = None
        self._animal_artists = {}
        self._shelter_labels = {}

    # ----- sizing -----

    def _cell_inches(self, problem):
        if self.cell_size is not None:
            return self.cell_size
        grid = problem.map_instance.grid
        longest = max(len(grid), len(grid[0]))
        if longest in DEFAULT_CELL_INCHES:
            return DEFAULT_CELL_INCHES[longest]
        return min(1.0, DEFAULT_MAX_SIDE / longest)

    def _figure_size(self, problem, with_panel):
        if self.figsize is not None:
            return self.figsize
        grid = problem.map_instance.grid
        rows, cols = len(grid), len(grid[0])
        cs = self._cell_inches(problem)
        width = (cols * cs + MARGIN_LEFT + MARGIN_RIGHT
                 + (GAP + PANEL_WIDTH if with_panel else 0))
        height = rows * cs + MARGIN_TOP + MARGIN_BOTTOM
        return (width, height)

    @staticmethod
    def _rect(x, y, w, h, fig_w, fig_h):
        """Converts inch measurements (from the bottom-left) to figure fractions."""
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    def _new_figure(self, problem, with_panel):
        grid = problem.map_instance.grid
        rows, cols = len(grid), len(grid[0])
        cs = self._cell_inches(problem)
        fig_w, fig_h = self._figure_size(problem, with_panel)
        fig = plt.figure(figsize=(fig_w, fig_h))

        map_w, map_h = cols * cs, rows * cs
        ax = fig.add_axes(self._rect(MARGIN_LEFT, MARGIN_BOTTOM, map_w, map_h, fig_w, fig_h))
        if not with_panel:
            return fig, ax, None

        panel = fig.add_axes(self._rect(MARGIN_LEFT + map_w + GAP, MARGIN_BOTTOM,
                                        PANEL_WIDTH, map_h, fig_w, fig_h))
        panel.axis("off")
        return fig, ax, panel

    def _path_matrix(self, problem):
        if self._path_cache is None or self._path_cache[0] is not problem:
            self._path_cache = (problem, build_path_matrix(problem))
        return self._path_cache[1]

    # ----- drawing -----

    def _draw_terrain(self, ax, grid):
        rows, cols = len(grid), len(grid[0])
        ax.imshow(_terrain_image(grid), extent=(-0.5, cols - 0.5, rows - 0.5, -0.5),
                  interpolation="nearest", zorder=0)

    def draw_map(self, problem, ax=None):
        """Draws the terrain and the static icons (base, shelters, overflow, animals).
        Returns the axes. Animal icons and shelter labels are kept so animate()
        can update them."""
        if ax is None:
            _, ax, _ = self._new_figure(problem, with_panel=False)

        grid = problem.map_instance.grid
        rows, cols = len(grid), len(grid[0])
        cs = self._cell_inches(problem)
        icon = cs * 72 * 0.75     # marker size in points, scales with the cell
        label_size = max(6, cs * 16)

        self._draw_terrain(ax, grid)
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        br, bc = problem.map_instance.base_node
        _draw_star(ax, br, bc)

        self._shelter_labels = {}
        for s in problem.shelters:
            r, c = s.node
            color = OVERFLOW_COLOR if s.is_overflow else SHELTER_COLOR
            _draw_house(ax, r, c, color)
            label = ax.text(c, r + HOUSE_FIT / 2 + 0.02, f"{_shelter_name(s)}: 0",
                            ha="center", va="top", fontsize=label_size, zorder=7,
                            bbox=dict(boxstyle="round,pad=0.1", fc="white",
                                      alpha=0.7, lw=0))
            self._shelter_labels[s.id] = (label, _shelter_name(s))

        self._animal_artists = {}
        for a in problem.animals:
            if not a.needs_shelter:
                continue
            r, c = a.node
            line, = ax.plot(c, r, marker=PAW, markersize=icon * 0.7,
                            color=SPECIES_COLORS.get(a.species, "black"),
                            markeredgecolor="black", markeredgewidth=0.4,
                            linestyle="none", zorder=4)
            self._animal_artists[a.id] = line
        return ax

    def draw_solution(self, axes, problem, solution):
        """Draws each vehicle's full route as a line through the stored A* paths.
        Does nothing when show_paths is False."""
        if not self.show_paths:
            return axes
        paths = self._path_matrix(problem)
        for k, route in enumerate(solution.routes):
            frames = _timeline(problem, route, solution.assignment, paths)
            xs = [cell[1] for cell, _, _, _ in frames]
            ys = [cell[0] for cell, _, _, _ in frames]
            color = VEHICLE_COLORS[k % len(VEHICLE_COLORS)]
            axes.plot(xs, ys, color=color, linewidth=2.2, alpha=0.7, zorder=3)
        return axes

    def animate(self, problem, solution):
        """Returns a matplotlib animation that plays once. Each frame moves every
        vehicle one cell (or holds during a service). Picked-up animals ride in the
        vehicle, and delivered ones are counted at their shelter. The side panel shows
        the final statistics, a table of shelters with the species they accept and
        their delivered counts, and a live status line. When the animation ends, any
        key closes the window."""
        dist = build_distance_matrix(problem)
        paths = self._path_matrix(problem)
        needing = [a for a in problem.animals if a.needs_shelter]
        grid = problem.map_instance.grid
        cs = self._cell_inches(problem)
        icon = cs * 72 * 0.75

        fig, ax, panel = self._new_figure(problem, with_panel=True)
        self.draw_map(problem, ax)
        self.draw_solution(ax, problem, solution)
        ax.set_title(f"map {len(grid)}x{len(grid[0])}, "
                     f"{len(problem.vehicles)} vehicle(s), {len(needing)} animals")

        timelines = [_timeline(problem, r, solution.assignment, paths) for r in solution.routes]
        n = max(len(t) for t in timelines)
        self.frame_count = n

        vehicle_artists = []
        for k in range(len(timelines)):
            line, = ax.plot([], [], marker=VAN, markersize=icon,
                            color=VEHICLE_COLORS[k % len(VEHICLE_COLORS)],
                            markeredgecolor="black", linestyle="none", zorder=6)
            vehicle_artists.append(line)

        legend_handles = [
            Line2D([], [], marker="*", ls="none", color=BASE_COLOR, mec="black", ms=10),
            Line2D([], [], marker=HOUSE, ls="none", color=SHELTER_COLOR, mec="black", ms=10),
            Line2D([], [], marker=HOUSE, ls="none", color=OVERFLOW_COLOR, mec="black", ms=10),
            Line2D([], [], marker=VAN, ls="none", color=VEHICLE_COLORS[0], mec="black", ms=10),
            Line2D([], [], marker=PAW, ls="none", color=SPECIES_COLORS["dog"], mec="black", ms=10),
            Line2D([], [], marker=PAW, ls="none", color=SPECIES_COLORS["cat"], mec="black", ms=10),
            Line2D([], [], marker=PAW, ls="none", color=SPECIES_COLORS["bird"], mec="black", ms=10),
            Line2D([], [], color=ROAD_FACE, lw=8),
            Line2D([], [], color=ROUGH_FACE, lw=8),
            Line2D([], [], color=WALL_FACE, lw=8),
        ]
        legend_labels = ["base", "shelter", "overflow", "vehicle", "dog", "cat", "bird",
                         "road", "rough road", "wall"]
        panel.legend(legend_handles, legend_labels, loc="upper left", frameon=False,
                     fontsize=9)

        final = problem.evaluate(solution, dist)
        panel.text(0.0, 0.52, "\n".join([
            "Final stats",
            f"Vehicles:        {len(problem.vehicles)}",
            f"Distance:        {final.distance:.1f}",
            f"Severity delay:  {final.severity_delay:.1f}",
            f"Overflow count:  {final.overflow_count}",
            f"Total cost:      {final.total:.1f}",
        ]), transform=panel.transAxes, va="top", family="monospace", fontsize=10)

        # Shelter table: name, accepted species with capacities, delivered count
        shelter_by_id = {s.id: s for s in problem.shelters}
        shelter_order = [s.id for s in sorted(problem.shelters,
                                              key=lambda s: (s.is_overflow, s.id))]
        shelter_block = panel.text(0.0, 0.34, "", transform=panel.transAxes, va="top",
                                   family="monospace", fontsize=9)

        live = panel.text(0.0, 0.08, "", transform=panel.transAxes, va="top",
                          family="monospace", fontsize=9)

        def shelter_table(counts):
            rows = [f"{'Shelter':<9}{'accepts':<20}{'delivered'}"]
            for sid in shelter_order:
                s = shelter_by_id[sid]
                rows.append(f"{_shelter_name(s):<9}{_accept_text(s):<20}{counts.get(sid, 0)}")
            return "\n".join(rows)

        animal_artists = list(self._animal_artists.values())
        shelter_labels = [entry[0] for entry in self._shelter_labels.values()]
        changing = vehicle_artists + animal_artists + shelter_labels + [live, shelter_block]

        finished_text = "Finished. Press any key to return to the launcher."
        state = {"done": False}

        def update(frame):
            delivered_all = set()
            picked_up = set()
            lines = [f"Step {frame + 1} / {n}"]
            for k, (timeline, artist) in enumerate(zip(timelines, vehicle_artists)):
                idx = min(frame, len(timeline) - 1)
                cell, onboard, delivered, travelled = timeline[idx]
                artist.set_data([cell[1]], [cell[0]])
                delivered_all |= delivered
                picked_up |= onboard | delivered
                lines.append(f"V{k + 1}: {len(onboard)} aboard, distance {travelled:.1f}")

            for aid, artist in self._animal_artists.items():
                artist.set_visible(aid not in picked_up)

            counts = {}
            for aid in delivered_all:
                sid = solution.assignment[aid]
                counts[sid] = counts.get(sid, 0) + 1
            for sid, (label, name) in self._shelter_labels.items():
                label.set_text(f"{name}: {counts.get(sid, 0)}")
            shelter_block.set_text(shelter_table(counts))

            lines.insert(1, f"Delivered {len(delivered_all)} / {len(needing)}")
            if frame >= n - 1:
                state["done"] = True
                lines += ["", finished_text]
            live.set_text("\n".join(lines))
            return changing

        def on_key(event):
            # Keys do nothing while the animation runs; after it, any key closes the window.
            if state["done"]:
                plt.close(fig)

        fig.canvas.mpl_connect("key_press_event", on_key)

        use_blit = self.blit and hasattr(fig.canvas, "restore_region")
        return FuncAnimation(fig, update, frames=n, interval=self.interval,
                             repeat=False, blit=use_blit)


if __name__ == "__main__":
    from instance import generate_instance
    from csp import solve_assignment
    from search import optimize_routes

    parser = argparse.ArgumentParser(description="Animate the animal rescue plan.")
    parser.add_argument("--map-size", type=int, default=25, choices=(5, 25, 30))
    parser.add_argument("--animals", type=int, default=6)
    parser.add_argument("--vehicles", type=int, default=2)
    parser.add_argument("--cell-size", type=float, default=None,
                        help="inches per map cell; overrides the default for the map size")
    parser.add_argument("--no-paths", action="store_true",
                        help="hide the full vehicle route lines")
    parser.add_argument("--interval", type=int, default=150,
                        help="milliseconds between frames")
    args = parser.parse_args()

    config = Config(map_size=args.map_size, num_animals=args.animals,
                    num_vehicles=args.vehicles, vehicle_capacity=2, seed=42)
    problem = generate_instance(config)
    dist = build_distance_matrix(problem)
    assignment = solve_assignment(problem, dist)
    routes = optimize_routes(problem, assignment, dist)
    solution = Solution(assignment, routes)

    viz = Visualizer(cell_size=args.cell_size, show_paths=not args.no_paths,
                     interval=args.interval)
    anim = viz.animate(problem, solution)  # keep a reference so the animation is not collected
    plt.show()