import math
import random
import time
from interfaces import Event, PICKUP, DROP, RETURN


def peak_load(route):
    """Largest number of animals on board at any moment (ignores validity)."""
    load = 0
    peak = 0
    for event in route:
        if event.kind == PICKUP:
            load += 1
            peak = max(peak, load)
        elif event.kind == DROP:
            load -= 1
    return peak


def is_valid_route(route, capacity):
    if not route or route[-1].kind != RETURN:
        return False
    onboard = set()
    picked = set()
    for event in route[:-1]:
        if event.kind == PICKUP:
            if event.animal_id in picked or len(onboard) >= capacity:
                return False
            picked.add(event.animal_id)
            onboard.add(event.animal_id)
        elif event.kind == DROP:
            if event.animal_id not in onboard:
                return False
            onboard.remove(event.animal_id)
        else:
            return False
    return not onboard


def _capacity_of(vehicles, idx, route):
    if vehicles and idx < len(vehicles):
        return vehicles[idx].capacity
    return peak_load(route)


def _limit(route, capacity):
    return capacity if capacity is not None else peak_load(route)


def neighbour_route(route, rng, max_tries, capacity=None):
    route = list(route)
    body = route[:-1]
    n = len(body)
    if n < 2:
        return route
    limit = _limit(route, capacity)
    for _ in range(max_tries):
        cand = list(body)
        move = rng.choice(("swap", "reverse", "relocate", "swap_animals"))
        if move == "swap_animals":
            ids = sorted({e.animal_id for e in cand if e.kind == PICKUP})
            if len(ids) < 2:
                continue
            a, b = rng.sample(ids, 2)
            cand = [
                Event(e.kind, b if e.animal_id == a else a)
                if e.animal_id in (a, b) else e
                for e in cand
            ]
        else:
            i, j = sorted(rng.sample(range(n), 2))
            if move == "swap":
                cand[i], cand[j] = cand[j], cand[i]
            elif move == "reverse":
                cand[i:j + 1] = list(reversed(cand[i:j + 1]))
            else:  # relocate: take event i out and insert it at position j
                cand.insert(j, cand.pop(i))
        new_route = cand + [route[-1]]
        same = all(
            x.kind == y.kind and x.animal_id == y.animal_id
            for x, y in zip(new_route, route)
        )
        if not same and is_valid_route(new_route, limit):
            return new_route
    return route


def transfer_animal(route_from, route_to, animal_id, cap_from, cap_to, rng, max_tries):
    cap_from = _limit(route_from, cap_from)
    cap_to = _limit(route_to, cap_to)
    new_from = [
        e for e in route_from
        if not (e.animal_id == animal_id and e.kind in (PICKUP, DROP))
    ]
    if len(new_from) == len(route_from) or not is_valid_route(new_from, cap_from):
        return route_from, route_to
    body_to = list(route_to[:-1])
    for _ in range(max_tries):
        pos_p = rng.randint(0, len(body_to))
        pos_d = rng.randint(pos_p, len(body_to))
        cand_to = list(body_to)
        cand_to.insert(pos_p, Event(PICKUP, animal_id))
        cand_to.insert(pos_d + 1, Event(DROP, animal_id))
        cand_to.append(route_to[-1])
        if is_valid_route(cand_to, cap_to):
            return new_from, cand_to
    return route_from, route_to


def neighbour_routes(routes, problem, rng):
    """One random move across the vehicle routes. Limits come from problem.config."""
    vehicles = problem.vehicles
    cfg = problem.config
    routes = [list(r) for r in routes]
    if not routes:
        return routes
    if len(routes) >= 2 and rng.random() < 0.5:
        idx_from, idx_to = rng.sample(range(len(routes)), 2)
        route_from = routes[idx_from]
        route_to = routes[idx_to]
        animals_in_route = [e.animal_id for e in route_from if e.kind == PICKUP]
        if animals_in_route:
            target_animal = rng.choice(animals_in_route)
            new_from, new_to = transfer_animal(
                route_from,
                route_to,
                target_animal,
                _capacity_of(vehicles, idx_from, route_from),
                _capacity_of(vehicles, idx_to, route_to),
                rng,
                cfg.transfer_max_tries,
            )
            if new_to is not route_to:
                routes[idx_from] = new_from
                routes[idx_to] = new_to
                return routes
    idx = rng.randrange(len(routes))
    routes[idx] = neighbour_route(
        routes[idx], rng, cfg.neighbour_max_tries,
        capacity=_capacity_of(vehicles, idx, routes[idx]),
    )
    return routes


def _build_vehicle_route(problem, assignment, dist, vehicle, animals):
    """Nearest-animal-first route for one vehicle: pick up the nearest unpicked
    animal while there is room, drop everything on board (nearest shelter
    first) when full or when nothing is left to pick up, then RETURN."""
    if not animals:
        return [Event(RETURN)]
    capacity = vehicle.capacity
    if capacity <= 0:
        raise ValueError("Vehicle capacity must be positive.")

    for a in animals:
        if a.id not in assignment:
            raise ValueError(f"Animal {a.id} has no shelter assignment.")

    current = vehicle.base_node
    unpicked = {a.id for a in animals}

    onboard = set()
    route = []

    while unpicked:
        while unpicked and len(onboard) < capacity:
            animal_id = min(
                unpicked,
                key=lambda aid: (dist[current][problem.animal_map[aid].node], aid),
            )
            route.append(Event(PICKUP, animal_id))
            current = problem.animal_map[animal_id].node
            onboard.add(animal_id)
            unpicked.remove(animal_id)

        while onboard:
            animal_id = min(
                onboard,
                key=lambda aid: (
                    dist[current][problem.shelter_map[assignment[aid]].node],
                    aid,
                ),
            )
            route.append(Event(DROP, animal_id))
            current = problem.shelter_map[assignment[animal_id]].node
            onboard.remove(animal_id)

    route.append(Event(RETURN))
    return route


def greedy_route(problem, assignment, dist):
    if not problem.vehicles:
        raise ValueError("No vehicles are available.")
    if assignment is None:
        raise ValueError("No shelter assignment was given.")

    animals = [a for a in problem.animals if a.needs_shelter]
    return _build_vehicle_route(problem, assignment, dist, problem.vehicles[0], animals)


def check_routes(problem, routes):
    """Raises ValueError unless there is exactly one valid route per vehicle."""
    if len(routes) != len(problem.vehicles):
        raise ValueError(f"Expected {len(problem.vehicles)} routes, got {len(routes)}.")
    for vehicle, route in zip(problem.vehicles, routes):
        if not is_valid_route(route, vehicle.capacity):
            raise ValueError(f"Route for vehicle {vehicle.id} violates the load rules.")


def solution_cost(problem, routes, assignment, dist):
    return sum(problem.route_cost(route, assignment, dist) for route in routes)


class HillClimber:
    """After run(): stats holds evaluations and runtime, history holds
    (evaluations, best cost so far) at every improvement, and details holds the
    move counts and the run that produced the best routes."""

    def __init__(self, seed=42, iterations=1000):
        if iterations < 0:
            raise ValueError("iterations must be zero or more.")
        self.seed = seed
        self.iterations = iterations
        self.stats = {"evaluations": 0, "runtime": 0.0}
        self.history = []
        self.details = {}

    def _score(self, problem, routes, assignment, dist):
        self.stats["evaluations"] += 1
        return solution_cost(problem, routes, assignment, dist)

    def run(self, problem, initial_routes, assignment, dist):
        """Returns the best list of routes (one per vehicle) found.
        Restart count and perturbation size come from problem.config."""
        cfg = problem.config
        if cfg.restarts < 0:
            raise ValueError("restarts must be zero or more.")
        if cfg.perturb_moves < 0:
            raise ValueError("perturb_moves must be zero or more.")

        start = time.perf_counter()
        rng = random.Random(self.seed)
        self.stats = {"evaluations": 0, "runtime": 0.0}
        self.history = []
        check_routes(problem, initial_routes)

        best_routes = list(initial_routes)
        best_cost = self._score(problem, best_routes, assignment, dist)
        self.history.append((self.stats["evaluations"], best_cost))

        runs = cfg.restarts
        improving_moves = 0
        best_run = 0  # 0 = no run beat the starting routes

        for run in range(runs):
            current_routes = list(initial_routes)
            if run > 0:
                for _ in range(cfg.perturb_moves):
                    current_routes = neighbour_routes(current_routes, problem, rng)
            current_cost = self._score(problem, current_routes, assignment, dist)

            for _ in range(self.iterations):
                cand_routes = neighbour_routes(current_routes, problem, rng)
                cand_cost = self._score(problem, cand_routes, assignment, dist)
                if cand_cost < current_cost:
                    current_routes, current_cost = cand_routes, cand_cost
                    improving_moves += 1
                    if current_cost < best_cost:
                        best_routes, best_cost = current_routes, current_cost
                        best_run = run + 1
                        self.history.append((self.stats["evaluations"], best_cost))

        self.details = {
            "restarts": runs,
            "iterations": self.iterations,
            "perturb_moves": cfg.perturb_moves,
            "moves_tried": runs * self.iterations,
            "improving_moves": improving_moves,
            "best_run": best_run,
        }
        self.stats["runtime"] = time.perf_counter() - start
        return best_routes


class Annealer:
    """After run(): stats holds evaluations and runtime, history holds
    (evaluations, best cost so far) at every new best, and details holds the
    acceptance counts and the temperature schedule."""

    def __init__(self, seed=42, iterations=1000):
        if iterations < 0:
            raise ValueError("iterations must be zero or more.")
        self.seed = seed
        self.iterations = iterations
        self.stats = {"evaluations": 0, "runtime": 0.0}
        self.history = []
        self.details = {}

    def _score(self, problem, routes, assignment, dist):
        self.stats["evaluations"] += 1
        return solution_cost(problem, routes, assignment, dist)

    def run(self, problem, initial_routes, assignment, dist):
        """Returns the best list of routes (one per vehicle) found.
        Temperature goes from config.start_temp to config.end_temp over the iterations."""
        cfg = problem.config
        if cfg.start_temp <= 0:
            raise ValueError("start_temp must be positive.")
        if not 0 < cfg.end_temp <= cfg.start_temp:
            raise ValueError("end_temp must be positive and not above start_temp.")

        start = time.perf_counter()
        rng = random.Random(self.seed)
        self.stats = {"evaluations": 0, "runtime": 0.0}
        self.history = []
        check_routes(problem, initial_routes)

        # After (iterations - 1) cooling steps the temperature equals end_temp
        steps = max(self.iterations - 1, 1)
        cooling = (cfg.end_temp / cfg.start_temp) ** (1.0 / steps)

        current_routes = list(initial_routes)
        current_cost = self._score(problem, current_routes, assignment, dist)
        best_routes, best_cost = current_routes, current_cost
        self.history.append((self.stats["evaluations"], best_cost))

        temp = cfg.start_temp
        accepted = improving = equal_or_worse = 0
        best_step = 0  # 0 = the starting routes stayed best
        for step in range(self.iterations):
            cand_routes = neighbour_routes(current_routes, problem, rng)
            cand_cost = self._score(problem, cand_routes, assignment, dist)
            delta = cand_cost - current_cost

            if delta < 0 or rng.random() < math.exp(-delta / temp):
                accepted += 1
                if delta < 0:
                    improving += 1
                else:
                    equal_or_worse += 1
                current_routes, current_cost = cand_routes, cand_cost
                if current_cost < best_cost:
                    best_routes, best_cost = current_routes, current_cost
                    best_step = step + 1
                    self.history.append((self.stats["evaluations"], best_cost))

            temp *= cooling

        iters = self.iterations
        self.details = {
            "steps": iters,
            "accepted": accepted,
            "improving": improving,
            "equal_or_worse": equal_or_worse,
            "acceptance_rate": accepted / iters if iters else 0.0,
            "start_temp": cfg.start_temp,
            "end_temp": cfg.end_temp,
            "final_temp": temp,
            "best_step": best_step,
        }
        self.stats["runtime"] = time.perf_counter() - start
        return best_routes


ROUTING_METHODS = ("greedy", "hill", "anneal")


def greedy_solution_routes(problem, assignment, dist):
    """Greedy routes for all vehicles. Animals are sorted by distance from the
    base and dealt out to vehicles in turn."""
    vehicles = problem.vehicles
    if not vehicles:
        raise ValueError("No vehicles are available.")
    if assignment is None:
        raise ValueError("No shelter assignment was given.")

    animals = [a for a in problem.animals if a.needs_shelter]
    groups = [[] for _ in vehicles]
    base = vehicles[0].base_node
    ordered = sorted(animals, key=lambda a: (dist[base][a.node], a.id))
    for k, animal in enumerate(ordered):
        groups[k % len(vehicles)].append(animal)

    return [_build_vehicle_route(problem, assignment, dist, v, g)
            for v, g in zip(vehicles, groups)]


def optimize_routes_with_stats(problem, assignment, dist, method="hill", seed=42,
                               iterations=1000):
    """Returns (routes, stats). method is "greedy", "hill" or "anneal".
    Restarts and annealing schedule come from problem.config.
    stats has: method, evaluations, runtime (search only), start_cost, final_cost
    (route cost: distance times w_dist plus severity delay times w_sev, no overflow fee),
    iterations, history (evaluations, best cost) pairs, and details (search-specific
    counts; empty for greedy)."""
    if method not in ROUTING_METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {ROUTING_METHODS}.")

    routes = greedy_solution_routes(problem, assignment, dist)
    start_cost = solution_cost(problem, routes, assignment, dist)

    if method == "greedy":
        return routes, {"method": method, "evaluations": 0, "runtime": 0.0,
                        "start_cost": start_cost, "final_cost": start_cost,
                        "iterations": 0, "history": [], "details": {}}

    if method == "hill":
        searcher = HillClimber(seed, iterations)
    else:
        searcher = Annealer(seed, iterations)
    routes = searcher.run(problem, routes, assignment, dist)

    stats = dict(searcher.stats)
    stats.update({
        "method": method,
        "iterations": iterations,
        "start_cost": start_cost,
        "final_cost": solution_cost(problem, routes, assignment, dist),
        "history": list(searcher.history),
        "details": dict(searcher.details),
    })
    return routes, stats


def optimize_routes(problem, assignment, dist, method="hill", seed=42, iterations=1000):
    """Returns one route per vehicle. See optimize_routes_with_stats."""
    routes, _ = optimize_routes_with_stats(
        problem, assignment, dist, method=method, seed=seed, iterations=iterations)
    return routes