import random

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
    """Load rules: no PICKUP at full capacity, no DROP for an animal that is not on board, no 
    animal picked up twice, nothing left on board, and exactly one RETURN as the last event."""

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

        else:  # a RETURN in the middle, or an unknown event
            return False

    return not onboard


# ---------------------------------------------------------------------------
# Neighbourhood for local search
# ---------------------------------------------------------------------------

def neighbour_route(route, rng, capacity=None, max_tries=50):
    """Returns a slightly different route that still passes the load rules.

    Moves: swap two events, reverse a segment, move one event, or swap two
    whole animals (their PICKUP and DROP positions together).
    `capacity` is optional; if it is not given, the route's own peak load is
    used as the limit, so a valid input route always gives a valid output.
    If no valid neighbour is found, a copy of the input route is returned.
    The RETURN event always stays last.
    """
    route = list(route)
    body = route[:-1]  # everything except the final RETURN
    n = len(body)

    if n < 2:
        return route

    limit = capacity if capacity is not None else peak_load(route)

    for _ in range(max_tries):
        cand = list(body)
        move = rng.choice(("swap", "reverse", "relocate", "swap_animals"))

        if move == "swap_animals":
            ids = sorted({e.animal_id for e in cand if e.kind == PICKUP})

            if len(ids) < 2:
                continue

            a, b = rng.sample(ids, 2)

            for pos, e in enumerate(cand):
                if e.animal_id == a and e.kind in (PICKUP, DROP):
                    cand[pos] = Event(e.kind, b)

                elif e.animal_id == b and e.kind in (PICKUP, DROP):
                    cand[pos] = Event(e.kind, a)
        else:
            i, j = sorted(rng.sample(range(n), 2))

            if move == "swap":
                cand[i], cand[j] = cand[j], cand[i]

            elif move == "reverse":
                cand[i:j + 1] = reversed(cand[i:j + 1])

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


# ---------------------------------------------------------------------------
# Greedy routing
# ---------------------------------------------------------------------------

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
                key=lambda aid: (dist[current][problem.animal_map[aid].node], aid),)
            
            route.append(Event(PICKUP, animal_id))
            current = problem.animal_map[animal_id].node

            onboard.add(animal_id)
            unpicked.remove(animal_id)

        while onboard:
            animal_id = min(
                onboard,
                key=lambda aid: (
                    dist[current][problem.shelter_map[assignment[aid]].node],
                    aid,),
            )
            route.append(Event(DROP, animal_id))

            current = problem.shelter_map[assignment[animal_id]].node
            onboard.remove(animal_id)

    route.append(Event(RETURN))
    return route


def greedy_route(problem, assignment, dist):
    """One greedy route for the first vehicle (Phase 1). Capacity limits how
    many animals are on board at once, not how many are served in total."""

    if not problem.vehicles:
        raise ValueError("No vehicles are available.")
    
    if assignment is None:
        raise ValueError("No shelter assignment was given.")

    animals = [a for a in problem.animals if a.needs_shelter]

    return _build_vehicle_route(
        problem, assignment, dist, problem.vehicles[0], animals)


def optimize_routes(problem, assignment, dist):
    """Returns one route per vehicle (for now: greedy routes only).
    One vehicle gets every animal. With several vehicles, animals are sorted
    by distance from the base and dealt out in turn."""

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

    return [
        _build_vehicle_route(problem, assignment, dist, vehicle, group)
        for vehicle, group in zip(vehicles, groups)]