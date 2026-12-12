"""
Section 2: shelter assignment as a CSP.

Variables:   each animal that needs a shelter
Domains:     shelters that accept the animal's species (overflow is always included)
Constraints: shelter capacity, checked with Shelter.can_accept
Objective:   fewest overflow placements first, then least total animal-to-shelter distance

Tracing (used by the visualizer): solve() and greedy_assignment() accept an optional
list `trace`. When given, each decision is appended as a tuple
    (kind, animal_id, shelter_id, cost)
where kind is one of:
    TRACE_TRY       the solver is about to test shelter_id for animal_id
    TRACE_ASSIGN    the placement is made
    TRACE_REJECT    the tested shelter was refused (full, bound, or forward check failed)
    TRACE_UNDO      the placement is removed again (backtrack)
    TRACE_SOLUTION  a complete assignment became the best so far; cost = (overflow, distance)
Tracing never changes the result.
"""

import time

TRACE_TRY = "try"
TRACE_ASSIGN = "assign"
TRACE_REJECT = "reject"
TRACE_UNDO = "undo"
TRACE_SOLUTION = "solution"


def _emit(trace, kind, animal_id=None, shelter_id=None, cost=None):
    """Appends one decision to the trace, if a trace was requested."""
    if trace is not None:
        trace.append((kind, animal_id, shelter_id, cost))


def reset_shelters(problem):
    """Puts every shelter back to its full capacity."""
    for shelter in problem.shelters:
        shelter.reset()


def find_overflow(problem):
    """Returns the overflow shelter, or None if the map has none."""
    for shelter in problem.shelters:
        if shelter.is_overflow:
            return shelter
    return None


def assignment_cost(problem, assignment, dist):
    """Returns (overflow count, total distance). Tuples compare item by item,
    so the overflow count decides first and distance only breaks ties."""
    overflow = 0
    distance = 0
    for animal_id, shelter_id in assignment.items():
        animal = problem.animal_map[animal_id]
        shelter = problem.shelter_map[shelter_id]
        distance += dist[animal.node][shelter.node]
        if shelter.is_overflow:
            overflow += 1
    return (overflow, distance)


def greedy_assignment(problem, dist, trace=None):
    """Baseline: the most severe animals go first, each to the nearest real shelter
    with room. Overflow is used only when no real shelter can take the animal.
    Returns None if an animal cannot be placed at all.
    If `trace` is a list, each placement is appended as a TRACE_ASSIGN record."""
    reset_shelters(problem)
    overflow = find_overflow(problem)
    assignment = {}

    animals = [a for a in problem.animals if a.needs_shelter]
    animals.sort(key=lambda a: -a.severity)  # most severe first

    for animal in animals:
        real = [
            s for s in problem.shelters if not s.is_overflow and s.can_accept(animal)
        ]
        if real:
            shelter = min(real, key=lambda s: dist[animal.node][s.node])
        else:
            shelter = overflow

        if shelter is None:
            reset_shelters(problem)
            return None

        shelter.place(animal)
        assignment[animal.id] = shelter.id
        _emit(trace, TRACE_ASSIGN, animal.id, shelter.id)

    reset_shelters(problem)
    return assignment


class CspSolver:
    def __init__(self):
        self.stats = {"nodes": 0, "backtracks": 0, "runtime": 0.0}
        self.best_assignment = None
        self.best_cost = None
        self.trace = None

    def select_variable(self, open_ids):
        """MRV (Minimum Remaining Values): the animal with the fewest legal shelters."""
        return min(open_ids, key=lambda aid: len(self.domains[aid]))

    def order_values(self, animal):
        """Real shelters from nearest to farthest, then the overflow site last."""
        values = self.domains[animal.id]
        real = [sid for sid in values if not self.shelters[sid].is_overflow]
        overflow = [sid for sid in values if self.shelters[sid].is_overflow]
        real.sort(key=lambda sid: self.dist[animal.node][self.shelters[sid].node])
        return real + overflow

    def forward_check(self, shelter):
        """After a place in `shelter` fills up, remove it from the domains of unassigned
        animals it can no longer take. Returns (ok, removed): ok is False if some
        domain became empty; removed is the list of changes needed to undo."""
        if shelter.is_overflow:
            return True, []  # the overflow site never fills up, so nothing changes

        removed = []
        ok = True
        for animal_id, animal in self.animals.items():
            if animal_id in self.assigned:
                continue
            domain = self.domains[animal_id]
            if shelter.id in domain and not shelter.can_accept(animal):
                domain.remove(shelter.id)
                removed.append((animal_id, shelter.id))
                if not domain:
                    ok = False
        return ok, removed

    def undo(self, animal, shelter, removed):
        """Reverses one assignment: restores removed domain values, frees the place,
        and unassigns the animal."""
        for animal_id, shelter_id in removed:
            self.domains[animal_id].append(shelter_id)
        shelter.release(animal)
        del self.assigned[animal.id]

    def solve(self, problem, dist, trace=None):
        """Returns {animal_id: shelter_id} with the lowest cost, or None if none exists.
        If `trace` is a list, every decision is appended to it (see module docstring)."""
        start = time.perf_counter()
        self.stats = {"nodes": 0, "backtracks": 0, "runtime": 0.0}
        self.best_assignment = None
        self.best_cost = None
        self.trace = trace

        self.dist = dist
        self.shelters = {s.id: s for s in problem.shelters}
        self.animals = {a.id: a for a in problem.animals if a.needs_shelter}
        self.assigned = {}

        reset_shelters(problem)

        # Each animal starts with every shelter that can take it right now
        self.domains = {}
        for animal_id, animal in self.animals.items():
            self.domains[animal_id] = [
                shelter_id
                for shelter_id, s in self.shelters.items()
                if s.can_accept(animal)
            ]

        self._search(0, 0)

        reset_shelters(problem)
        self.stats["runtime"] = time.perf_counter() - start
        return self.best_assignment

    def _search(self, overflow, distance):
        """Assigns one animal per level and tries each shelter in its domain.
        A backtrack is counted each time a value is abandoned without descending."""
        self.stats["nodes"] += 1

        open_ids = [aid for aid in self.animals if aid not in self.assigned]

        # Every animal has a shelter: keep this result if it is the best so far
        if not open_ids:
            cost = (overflow, distance)
            if self.best_cost is None or cost < self.best_cost:
                self.best_cost = cost
                self.best_assignment = dict(self.assigned)
                _emit(self.trace, TRACE_SOLUTION, cost=cost)
            return

        animal_id = self.select_variable(open_ids)
        animal = self.animals[animal_id]

        for shelter_id in self.order_values(animal):
            shelter = self.shelters[shelter_id]
            _emit(self.trace, TRACE_TRY, animal_id, shelter_id)

            # Safety check: forward checking should already guarantee this
            if not shelter.can_accept(animal):
                self.stats["backtracks"] += 1
                _emit(self.trace, TRACE_REJECT, animal_id, shelter_id)
                continue

            new_overflow = overflow + (1 if shelter.is_overflow else 0)
            new_distance = distance + self.dist[animal.node][shelter.node]

            # Prune: costs only grow as animals are added, so a branch that is
            # not better than the best complete result can never win
            if (
                self.best_cost is not None
                and (new_overflow, new_distance) >= self.best_cost
            ):
                self.stats["backtracks"] += 1
                _emit(self.trace, TRACE_REJECT, animal_id, shelter_id)
                continue

            shelter.place(animal)
            self.assigned[animal_id] = shelter_id
            _emit(self.trace, TRACE_ASSIGN, animal_id, shelter_id)

            ok, removed = self.forward_check(shelter)
            if ok:
                self._search(new_overflow, new_distance)
            else:
                self.stats["backtracks"] += 1
                _emit(self.trace, TRACE_REJECT, animal_id, shelter_id)

            self.undo(animal, shelter, removed)
            _emit(self.trace, TRACE_UNDO, animal_id, shelter_id)


def solve_assignment(problem, dist):
    """Returns {animal_id: shelter_id}, or None if no assignment exists."""
    return CspSolver().solve(problem, dist)