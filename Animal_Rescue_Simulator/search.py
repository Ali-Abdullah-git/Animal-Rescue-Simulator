from interfaces import Event, PICKUP, DROP, RETURN


# ---------------------------------------------------------------------------
# Route validation (load rules from the team plan)
# ---------------------------------------------------------------------------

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
    """Load rules: no PICKUP at full capacity, no DROP for an animal that is not
    on board, no animal picked up twice, nothing left on board, and exactly one
    RETURN as the last event."""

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


def _capacity_of(vehicles, idx, route):
    """Capacity of vehicle idx. If the vehicle is unknown, fall back to the
    route's own peak load (a valid route never exceeds the real capacity)."""

    if vehicles and idx < len(vehicles):
        return vehicles[idx].capacity
    return peak_load(route)


# ---------------------------------------------------------------------------
# Neighbourhood for local search: moves inside one route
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
# [P2] Cross-route moves: several vehicles
# ---------------------------------------------------------------------------

def transfer_animal(route_from, route_to, animal_id, cap_from, cap_to, rng, max_tries=30):
    """Moves animal_id's PICKUP and DROP from route_from into route_to.

    Returns (new_from, new_to). If the move is not possible, both input routes
    are returned unchanged (the same list objects), so a caller can detect a
    failed transfer with `new_to is route_to`.
    """
    if cap_from is None:
        cap_from = peak_load(route_from)

    if cap_to is None:
        cap_to = peak_load(route_to)

    # 1. Remove the animal from the source route (RETURN has no animal_id)
    new_from = [
        e for e in route_from
        if not (e.animal_id == animal_id and e.kind in (PICKUP, DROP))
    ]

    # The source route must stay valid (an empty one is just [RETURN])
    if len(new_from) == len(route_from) or not is_valid_route(new_from, cap_from):
        return route_from, route_to

    # 2. Insert the animal into the target route
    body_to = list(route_to[:-1])

    for _ in range(max_tries):
        pos_p = rng.randint(0, len(body_to))
        pos_d = rng.randint(pos_p, len(body_to))

        cand_to = list(body_to)
        cand_to.insert(pos_p, Event(PICKUP, animal_id))

        cand_to.insert(pos_d + 1, Event(DROP, animal_id))  # always after the pickup
        cand_to.append(route_to[-1])

        if is_valid_route(cand_to, cap_to):
            return new_from, cand_to

    return route_from, route_to


def neighbour_routes(routes, vehicles, rng):
    """Neighbour of a whole solution (one route per vehicle) [P2].

    With several vehicles, half of the time it tries to move one animal from
    one vehicle to another. Otherwise (or if that move fails) it changes one
    route with neighbour_route. Every returned route passes the load rules
    of its own vehicle. The input routes are not modified.
    """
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
            )

            if new_to is not route_to:  # the transfer worked
                routes[idx_from] = new_from
                routes[idx_to] = new_to
                return routes

    # Fall back to a change inside one route
    idx = rng.randrange(len(routes))
    routes[idx] = neighbour_route(
        routes[idx], rng, capacity=_capacity_of(vehicles, idx, routes[idx])
    )
    return routes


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
        for vehicle, group in zip(vehicles, groups)
    ]