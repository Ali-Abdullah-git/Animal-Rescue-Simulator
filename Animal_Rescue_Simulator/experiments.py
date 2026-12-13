"""
Section 4 (Member 4): exact solver for tiny instances, and the experiment runner.

solve_exact(problem, dist)
    Exhaustively checks every assignment, every split of animals across vehicles,
    and every valid event order, and returns the lowest-cost Solution.

ExperimentRunner
    Runs (config, method, seed) combinations and records the Section 4 metrics.
    A method is "assignment+routing", e.g. "greedy+hill", "csp+anneal", or
    "exact". Assignment is "greedy" or "csp"; routing is "greedy", "hill" or
    "anneal". The exact optimum is computed only on the small EXACT_MAP_SIZE map.

All costs come from Problem.route_cost (through solution_cost) and Problem.evaluate.
"""

import copy
import csv
import itertools
import math
import os
import time

from interfaces import Config, Event, PICKUP, DROP, RETURN, Solution
from instance import generate_instance
from distance import build_distance_matrix
from csp import CspSolver, greedy_assignment
from search import ROUTING_METHODS, optimize_routes_with_stats


EXACT = "exact"
ASSIGNMENT_METHODS = ("greedy", "csp")

# solve_exact is exponential in the number of animals. Larger instances are refused.
EXACT_HARD_LIMIT = 6

# The exact optimum is only computed on this map (the instructor's small-map exception).
EXACT_MAP_SIZE = 5


# ---------------------------------------------------------------------------
# Exact solver (tiny instances only)
# ---------------------------------------------------------------------------

class ExactSearchStopped(RuntimeError):
    """An exact search ended before establishing an optimum."""


def _assignment_fits(problem, assignment):
    """True if every animal can be placed in turn, using only Shelter methods.
    Works on clones, so the problem's shelters are not changed."""
    shelters = {}
    for shelter in problem.shelters:
        copy_of = shelter.clone()
        copy_of.reset()
        shelters[shelter.id] = copy_of

    for animal_id, shelter_id in assignment.items():
        animal = problem.animal_map[animal_id]
        shelter = shelters[shelter_id]
        if not shelter.can_accept(animal):
            return False
        shelter.place(animal)
    return True


def _valid_routes(animal_ids, capacity):
    """Yields every event sequence (without RETURN) that picks up each animal
    once, drops it after its pickup, and never has more than `capacity` aboard.

    This is the permutation-and-filter search of the spec, pruned as it goes:
    a prefix that breaks a load rule is never extended. Both produce the same
    set of routes."""
    total_events = 2 * len(animal_ids)

    def extend(route, picked, onboard):
        if len(route) == total_events:
            yield list(route)
            return
        for aid in animal_ids:
            if aid not in picked and len(onboard) < capacity:
                route.append(Event(PICKUP, aid))
                picked.add(aid)
                onboard.add(aid)
                yield from extend(route, picked, onboard)
                route.pop()
                picked.remove(aid)
                onboard.remove(aid)
        for aid in sorted(onboard):
            route.append(Event(DROP, aid))
            onboard.remove(aid)
            yield from extend(route, picked, onboard)
            route.pop()
            onboard.add(aid)

    yield from extend([], set(), set())


def _best_group_route(problem, dist, assignment, vehicle_index, group_ids, cache, check_budget):
    """Cheapest route (ending with RETURN) for one vehicle's animals. Cached by
    vehicle and by the shelter chosen for each of its animals."""
    vehicle = problem.vehicles[vehicle_index]
    key = (vehicle_index, tuple(sorted((aid, assignment[aid]) for aid in group_ids)))
    if key in cache:
        return cache[key]

    if not group_ids:
        result = ([Event(RETURN)], 0.0)
    else:
        best = None
        for body in _valid_routes(sorted(group_ids), vehicle.capacity):
            if check_budget is not None:
                check_budget()
            route = body + [Event(RETURN)]
            cost = problem.route_cost(route, assignment, dist)
            if best is None or cost < best[1]:
                best = (route, cost)
        result = best

    cache[key] = result
    return result


def solve_exact(problem, dist, *, time_limit=None, should_cancel=None):
    """Return a lowest-cost Solution after exhausting the search.

    The optional time limit is in seconds; should_cancel is a zero-argument
    predicate. Both raise ExactSearchStopped when the search must stop. The
    experiment runner can omit both arguments to use its existing size limits.
    """
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("The exact search time limit must be positive and finite.")
    deadline = None if time_limit is None else time.perf_counter() + time_limit

    def check_budget():
        if should_cancel is not None and should_cancel():
            raise ExactSearchStopped("Exact search cancelled.")
        if deadline is not None and time.perf_counter() >= deadline:
            raise ExactSearchStopped(
                f"Exact search reached its {time_limit:g}-second limit before proving an optimum."
            )

    budget = check_budget if deadline is not None or should_cancel is not None else None
    animals = [a for a in problem.animals if a.needs_shelter]
    if len(animals) > EXACT_HARD_LIMIT:
        raise ValueError(
            f"solve_exact is for tiny instances: {len(animals)} animals > {EXACT_HARD_LIMIT}")
    if not problem.vehicles:
        raise ValueError("No vehicles are available.")

    w_over = problem.config.w_over
    vehicle_count = len(problem.vehicles)

    # Domain: every shelter that accepts the species, overflow included
    domains = [
        [s.id for s in problem.shelters if s.accepts_species(a.species)]
        for a in animals
    ]

    cache = {}
    best_total = None
    best_solution = None

    for choice in itertools.product(*domains):
        if budget is not None:
            budget()
        assignment = {a.id: sid for a, sid in zip(animals, choice)}
        if not _assignment_fits(problem, assignment):
            continue

        overflow = sum(1 for sid in choice if problem.shelter_map[sid].is_overflow)

        for split in itertools.product(range(vehicle_count), repeat=len(animals)):
            if budget is not None:
                budget()
            groups = [[] for _ in range(vehicle_count)]
            for animal, k in zip(animals, split):
                groups[k].append(animal.id)

            routes = []
            total = w_over * overflow
            for k in range(vehicle_count):
                route, cost = _best_group_route(
                    problem, dist, assignment, k, groups[k], cache, budget)
                routes.append(route)
                total += cost

            if best_total is None or total < best_total:
                best_total = total
                best_solution = Solution(assignment, routes)

    if best_solution is None:
        raise ValueError("No feasible solution exists for this instance.")
    if not problem.is_feasible(best_solution):
        raise RuntimeError("solve_exact returned an infeasible solution.")

    check = problem.evaluate(best_solution, dist).total
    if abs(check - best_total) > 1e-6:
        raise RuntimeError(f"solve_exact cost mismatch: {check} != {best_total}")

    if budget is not None:
        budget()
    return best_solution


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def _config(**kwargs):
    """Config for experiments. Service times use the Config defaults."""
    return Config(**kwargs)


def _parse_method(method):
    """Returns (assignment_name, routing_name). For "exact" returns ("exact", None)."""
    if method == EXACT:
        return EXACT, None
    if "+" not in method:
        raise ValueError(f"Method must be 'assignment+routing' or 'exact', got {method!r}")
    assign_name, route_name = method.split("+", 1)
    if assign_name not in ASSIGNMENT_METHODS:
        raise ValueError(f"Unknown assignment method {assign_name!r}")
    if route_name not in ROUTING_METHODS:
        raise ValueError(f"Unknown routing method {route_name!r}")
    return assign_name, route_name


def _gap_percent(total, optimum):
    """Optimality gap in percent. Zero when the optimum is zero."""
    if optimum <= 0:
        return 0.0
    return (total - optimum) / optimum * 100.0


class ExperimentRunner:
    def __init__(self, iterations=1000, exact_max_animals=4):
        """iterations goes to the local search. exact_max_animals is the largest
        instance on which the exact optimum is computed (only on EXACT_MAP_SIZE).
        It can never exceed EXACT_HARD_LIMIT."""
        self.iterations = iterations
        self.exact_max_animals = min(exact_max_animals, EXACT_HARD_LIMIT)
        self.results = []

    def run(self, configs, methods, seeds):
        """Runs every config x seed x method. Returns a list of result dicts and
        also appends them to self.results."""
        for method in methods:
            _parse_method(method)

        # Refuse invalid exact runs before any computation starts
        if EXACT in methods:
            for config in configs:
                if config.map_size != EXACT_MAP_SIZE:
                    raise ValueError(
                        f"'exact' only runs on the {EXACT_MAP_SIZE}x{EXACT_MAP_SIZE} map, "
                        f"config uses {config.map_size}")
                if config.num_animals > self.exact_max_animals:
                    raise ValueError(
                        f"'exact' needs at most {self.exact_max_animals} animals, "
                        f"config asks for {config.num_animals}")

        rows = []
        for config in configs:
            for seed in seeds:
                cfg = copy.copy(config)
                cfg.seed = seed

                problem = generate_instance(cfg)
                dist = build_distance_matrix(problem)
                animal_count = sum(1 for a in problem.animals if a.needs_shelter)

                exact = None  # (solution, total, runtime)
                if cfg.map_size == EXACT_MAP_SIZE and animal_count <= self.exact_max_animals:
                    start = time.perf_counter()
                    solution = solve_exact(problem, dist)
                    runtime = time.perf_counter() - start
                    total = problem.evaluate(solution, dist).total
                    exact = (solution, total, runtime)

                for method in methods:
                    rows.append(self._run_one(problem, cfg, dist, seed, method, exact))

        self.results.extend(rows)
        return rows

    def _run_one(self, problem, cfg, dist, seed, method, exact):
        assign_name, route_name = _parse_method(method)
        extra = {"search_evaluations": None, "csp_nodes": None, "csp_backtracks": None}

        if method == EXACT:
            if exact is None:
                raise ValueError(
                    f"'exact' needs the {EXACT_MAP_SIZE}x{EXACT_MAP_SIZE} map and at most "
                    f"{self.exact_max_animals} animals in the instance")
            solution, _, runtime = exact
        else:
            start = time.perf_counter()
            if assign_name == "greedy":
                assignment = greedy_assignment(problem, dist)
            else:
                solver = CspSolver()
                assignment = solver.solve(problem, dist)
                extra["csp_nodes"] = solver.stats["nodes"]
                extra["csp_backtracks"] = solver.stats["backtracks"]

            if assignment is None:
                raise ValueError(f"{method}: no feasible shelter assignment")

            routes, search_stats = optimize_routes_with_stats(
                problem, assignment, dist, method=route_name, seed=seed,
                iterations=self.iterations)
            runtime = time.perf_counter() - start

            extra["search_evaluations"] = search_stats["evaluations"]
            solution = Solution(assignment, routes)

        if not problem.is_feasible(solution):
            raise RuntimeError(f"{method} returned an infeasible solution (seed {seed}).")

        cost = problem.evaluate(solution, dist)
        gap = None if exact is None else _gap_percent(cost.total, exact[1])
        animal_count = sum(1 for a in problem.animals if a.needs_shelter)

        return {
            "map_size": cfg.map_size,
            "num_vehicles": len(problem.vehicles),
            "num_animals": animal_count,
            "vehicle_capacity": cfg.vehicle_capacity,
            "shelter_count": len(problem.shelters) - 1,
            "w_dist": cfg.w_dist,
            "w_sev": cfg.w_sev,
            "w_over": cfg.w_over,
            "seed": seed,
            "method": method,
            "distance": cost.distance,
            "severity_delay": cost.severity_delay,
            "overflow_count": cost.overflow_count,
            "total_cost": cost.total,
            "runtime": runtime,
            "search_evaluations": extra["search_evaluations"],
            "csp_nodes": extra["csp_nodes"],
            "csp_backtracks": extra["csp_backtracks"],
            "optimality_gap": gap,
        }

    def save_csv(self, results, path):
        """Writes the result dicts to a CSV file. Columns follow the order in
        which keys first appear across all rows."""
        if not results:
            raise ValueError("No results to save.")

        fieldnames = []
        for row in results:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)

        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)


# ---------------------------------------------------------------------------
# The comparisons from Section 4, item 4
# ---------------------------------------------------------------------------

def build_suites():
    """Returns {name: (configs, methods, seeds)} for each comparison.
    The 5x5 map is the small exact-comparison map; all other suites use 25x25."""
    small = [_config(map_size=5, num_animals=4, vehicle_capacity=2),
             _config(map_size=25, num_animals=4, vehicle_capacity=2)]
    tiny = [_config(map_size=5, num_animals=3, vehicle_capacity=2),
            _config(map_size=5, num_animals=4, vehicle_capacity=2)]

    return {
        "assignment_greedy_vs_csp": (
            small, ["greedy+hill", "csp+hill"], range(5)),
        "routing_hill_vs_anneal": (
            small, ["csp+hill", "csp+anneal"], range(5)),
        "severity_weight_on_off": (
            [_config(map_size=25, num_animals=6, vehicle_capacity=2, w_sev=1.0),
             _config(map_size=25, num_animals=6, vehicle_capacity=2, w_sev=0.0)],
            ["csp+hill"], range(5)),
        "weight_sensitivity_severity": (
            [_config(map_size=25, num_animals=6, vehicle_capacity=2, w_sev=w)
             for w in (0.5, 1.0, 2.0, 4.0)],
            ["csp+hill"], range(3)),
        "vehicle_capacity_sweep": (
            [_config(map_size=25, num_animals=6, vehicle_capacity=c)
             for c in (1, 2, 3, 5)],
            ["csp+hill"], range(3)),
        "P2_one_vs_several_vehicles": (
            [_config(map_size=25, num_animals=6, vehicle_capacity=2, num_vehicles=v)
             for v in (1, 2, 3)],
            ["csp+hill"], range(3)),
        "exact_optimality_gap": (
            tiny, ["greedy+hill", "greedy+anneal", "csp+hill", "csp+anneal", EXACT],
            range(10)),
    }


def run_suites(names=None, out_dir="results", runner=None):
    """Runs the named suites (default: all), writes one CSV per suite, and
    returns {name: rows}."""
    runner = runner or ExperimentRunner()
    suites = build_suites()
    names = list(suites) if names is None else names

    all_rows = {}
    for name in names:
        if name not in suites:
            raise ValueError(f"Unknown suite {name!r}")
        configs, methods, seeds = suites[name]
        rows = [{"suite": name, **row} for row in runner.run(configs, methods, seeds)]
        runner.save_csv(rows, os.path.join(out_dir, f"{name}.csv"))
        all_rows[name] = rows
    return all_rows


if __name__ == "__main__":
    results = run_suites()
    for name, rows in results.items():
        print(f"{name}: {len(rows)} rows")
