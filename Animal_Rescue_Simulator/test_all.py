"""
Test suite for the Animal Rescue Planner.

Run with:  python test_all.py
The last line reads "FAILURES: 0" when every check passes. Otherwise each
failing check is listed after that line.

Sections
  1   distance layer (A* against Dijkstra, symmetry)
  2   exact solver against brute force (tiny map)
  3   heuristics against the exact optimum, load rules, never worse than start
  4   stub signatures, config-driven parameters, input checks
  5   edge cases
  6   service-time walk trace
  7   generate_instance reproducibility and errors
  8   CSP optimality against exhaustive search, and against greedy
  9   CSP hand-made cases
  10  rough road costs
  11  map templates and the experiment runner
  12  visualizer timelines and search-tree totals
  12b search tree: totals and the green path against the solver
  12c legend, link and tree styles (headless, no display needed)
  12d windows (skipped when there is no display)
  12f assignment replay and selected search branches
  13  exact interactive limits, presets, cancellation and timeout
  14  paired comparisons, stored routes and exact benchmark
  15  routing search trace, route graphs and Compare routing statistics
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import heapq, itertools, math, os, random, tempfile

from interfaces import (Event, PICKUP, DROP, RETURN, Solution, Map, Problem,
                        Shelter, Vehicle, Animal, ROUGH_COST)
from maps import MAP_TEMPLATES
from instance import generate_instance
from distance import build_distance_matrix, a_star
from csp import CspSolver, greedy_assignment, assignment_cost
from search import (is_valid_route, HillClimber, Annealer, neighbour_routes,
                    solution_cost, optimize_routes, optimize_routes_with_stats,
                    greedy_solution_routes)
from experiments import (solve_exact, ExperimentRunner, _config, EXACT_HARD_LIMIT,
                         EXACT_MAP_SIZE)

fails = []
def check(cond, msg):
    if not cond:
        fails.append(msg)


def make(size, n, veh=1, cap=2, seed=0, **kw):
    kw.setdefault("restarts", 2)
    p = generate_instance(_config(map_size=size, num_animals=n, num_vehicles=veh,
                                  vehicle_capacity=cap, seed=seed, **kw))
    return p, build_distance_matrix(p)


def valid_solution(p, sol):
    return (p.is_feasible(sol) and
            all(is_valid_route(r, v.capacity) for v, r in zip(p.vehicles, sol.routes)))


def as_keys(routes):
    return [[(e.kind, e.animal_id) for e in r] for r in routes]


def fits(p, asg):
    """True if the assignment respects per-species shelter capacity."""
    used = {}
    for aid, sid in asg.items():
        sh = p.shelter_map[sid]
        if sh.is_overflow:
            continue
        key = (sid, p.animal_map[aid].species)
        used[key] = used.get(key, 0) + 1
        if used[key] > sh.initial[p.animal_map[aid].species]:
            return False
    return True


def best_group(p, d, asg, group, cap):
    """Cheapest valid route (with RETURN) for one vehicle's animals, by brute force."""
    events = [Event(PICKUP, aid) for aid in group] + [Event(DROP, aid) for aid in group]
    best = math.inf
    for perm in itertools.permutations(events):
        route = list(perm) + [Event(RETURN)]
        if is_valid_route(route, cap):
            best = min(best, p.route_cost(route, asg, d))
    return best


def brute_force(p, d):
    """Exhaustive optimum over assignments, vehicle splits and event orders."""
    animals = [a for a in p.animals if a.needs_shelter]
    vehicles = len(p.vehicles)
    domains = [[s.id for s in p.shelters if s.accepts_species(a.species)] for a in animals]
    best = math.inf
    for choice in itertools.product(*domains):
        asg = {a.id: sid for a, sid in zip(animals, choice)}
        if not fits(p, asg):
            continue
        over = sum(1 for sid in choice if p.shelter_map[sid].is_overflow)
        for split in itertools.product(range(vehicles), repeat=len(animals)):
            total = p.config.w_over * over
            for k in range(vehicles):
                group = [a.id for a, s in zip(animals, split) if s == k]
                total += best_group(p, d, asg, group, p.vehicles[k].capacity)
            best = min(best, total)
    return best


def brute_assignment(p, d):
    """Best (overflow, distance) over all feasible assignments, by exhaustion."""
    animals = [a for a in p.animals if a.needs_shelter]
    domains = [[s.id for s in p.shelters if s.accepts_species(a.species)] for a in animals]
    best = None
    for choice in itertools.product(*domains):
        asg = {a.id: sid for a, sid in zip(animals, choice)}
        if not fits(p, asg):
            continue
        c = assignment_cost(p, asg, d)
        if best is None or c < best:
            best = c
    return best


# ---------- 1. Distance layer (plan Section 3 checks) ----------
ok_sym = True
for size in (5, 25, 30):
    p, d = make(size, 4, seed=2)
    for a in d:
        ok_sym &= d[a][a] == 0
        for b in d[a]:
            ok_sym &= d[a][b] == d[b][a]
    nodes = list(p.map_instance.nodes)
    def dijkstra(s, t):
        best = {s: 0}; pq = [(0, s)]
        while pq:
            c, n = heapq.heappop(pq)
            if n == t: return c
            if c > best[n]: continue
            for nx, w in p.map_instance.neighbors(n):
                if c + w < best.get(nx, math.inf):
                    best[nx] = c + w; heapq.heappush(pq, (c + w, nx))
        return math.inf
    for s in nodes[::max(1, len(nodes) // 40)]:
        for t in nodes[::max(1, len(nodes) // 30)]:
            check(abs(a_star(p.map_instance, s, t)[0] - dijkstra(s, t)) < 1e-9, "A* != Dijkstra")
check(ok_sym, "distance matrix not symmetric / zero diagonal")


# ---------- 2. Exact solver vs independent brute force (small map only) ----------
n_brute = 0
for size in (EXACT_MAP_SIZE,):
    for seed in range(6):
        for n in (1, 2, 3):
            for cap in (1, 2, 3):
                p, d = make(size, n, 1, cap, seed)
                sol = solve_exact(p, d)
                check(valid_solution(p, sol), "exact returned invalid solution")
                check(abs(p.evaluate(sol, d).total - brute_force(p, d)) < 1e-6,
                      f"exact != brute size={size} seed={seed} n={n} cap={cap}")
                n_brute += 1
for size in (EXACT_MAP_SIZE,):
    for seed in range(3):
        for cap in (1, 2):
            p, d = make(size, 2, 2, cap, seed)
            sol = solve_exact(p, d)
            check(valid_solution(p, sol), "exact (2 vehicles) returned invalid solution")
            check(abs(p.evaluate(sol, d).total - brute_force(p, d)) < 1e-6,
                  f"exact != brute (2 vehicles) size={size} seed={seed} cap={cap}")
            n_brute += 1
print(f"exact vs brute force: {n_brute} instances")


# ---------- 3. Heuristics vs exact, two vehicles, load rules, never worse than start ----------
cases = 0
for size in (EXACT_MAP_SIZE,):
    for veh in (1, 2):
        for n in (3, 4):
            for seed in range(3):
                p, d = make(size, n, veh, cap=2, seed=seed)
                exact_total = p.evaluate(solve_exact(p, d), d).total
                asg = CspSolver().solve(p, d)
                start = greedy_solution_routes(p, asg, d)
                start_cost = solution_cost(p, start, asg, d)
                for name, routes in [
                    ("hill", HillClimber(seed, 300).run(p, start, asg, d)),
                    ("anneal", Annealer(seed, 300).run(p, start, asg, d)),
                ]:
                    sol = Solution(asg, routes)
                    check(valid_solution(p, sol), f"{name} invalid size={size} veh={veh} n={n}")
                    total = p.evaluate(sol, d).total
                    check(total >= exact_total - 1e-9, f"{name} beat exact")
                    check(solution_cost(p, routes, asg, d) <= start_cost + 1e-9,
                          f"{name} worse than start")
                cases += 1
print(f"heuristics checked on {cases} instances")

# Large maps have no exact optimum: check validity and that search never gets worse than start
for size in (25, 30):
    p, d = make(size, 6, veh=2, cap=2, seed=0)
    asg = CspSolver().solve(p, d)
    start = greedy_solution_routes(p, asg, d)
    start_cost = solution_cost(p, start, asg, d)
    for name, routes in [
        ("hill", HillClimber(0, 200).run(p, start, asg, d)),
        ("anneal", Annealer(0, 200).run(p, start, asg, d)),
    ]:
        sol = Solution(asg, routes)
        check(valid_solution(p, sol), f"large-map {name} invalid size={size}")
        check(solution_cost(p, routes, asg, d) <= start_cost + 1e-9,
              f"large-map {name} worse than start size={size}")


# ---------- 4. Stub signatures, config-driven parameters and input checks ----------
p, d = make(25, 5, veh=2, cap=2, seed=1, restarts=3)
asg = CspSolver().solve(p, d)
start = greedy_solution_routes(p, asg, d)

hc = HillClimber(seed=3, iterations=200)
out = hc.run(p, start, asg, d)
check(isinstance(out, list) and len(out) == 2, "HillClimber must return one route per vehicle")
check(set(hc.stats) == {"evaluations", "runtime"}, f"stats keys {set(hc.stats)}")
check(hc.stats["evaluations"] > 0, "no evaluations counted")

p.config.restarts = 0
check(as_keys(HillClimber(3, 200).run(p, start, asg, d)) == as_keys(start),
      "restarts=0 should return the start")
p.config.restarts = 3

an = Annealer(seed=3, iterations=200)
out_a = an.run(p, start, asg, d)
check(len(out_a) == 2 and set(an.stats) == {"evaluations", "runtime"}, "Annealer output/stats")

check(as_keys(Annealer(3, 200).run(p, start, asg, d)) ==
      as_keys(Annealer(3, 200).run(p, start, asg, d)), "Annealer not reproducible")
check(as_keys(HillClimber(3, 200).run(p, start, asg, d)) ==
      as_keys(HillClimber(3, 200).run(p, start, asg, d)), "HillClimber not reproducible")

bad = [[Event(DROP, 0), Event(RETURN)], start[1]]
for S in (HillClimber(1, 10), Annealer(1, 10)):
    try:
        S.run(p, bad, asg, d); check(False, "invalid initial routes accepted")
    except ValueError:
        pass

p.config.start_temp = -1.0
try:
    Annealer(1, 10).run(p, start, asg, d); check(False, "non-positive start_temp accepted")
except ValueError:
    pass
p.config.start_temp = 100.0

p.config.end_temp = 500.0
try:
    Annealer(1, 10).run(p, start, asg, d); check(False, "end_temp above start_temp accepted")
except ValueError:
    pass
p.config.end_temp = 1.0

# neighbour_routes never breaks the load rules
rng = random.Random(0)
cur = start
for _ in range(2000):
    cur = neighbour_routes(cur, p, rng)
    if not all(is_valid_route(r, v.capacity) for v, r in zip(p.vehicles, cur)):
        check(False, "neighbour_routes broke load rules"); break

# Solution cost equals evaluate minus the overflow fee
sol = Solution(asg, start)
check(abs(solution_cost(p, start, asg, d)
          - (p.evaluate(sol, d).total - p.config.w_over * p.evaluate(sol, d).overflow_count)) < 1e-6,
      "solution_cost inconsistent with evaluate")

# optimize_routes entry points
for m in ("greedy", "hill", "anneal"):
    r = optimize_routes(p, asg, d, method=m, iterations=100)
    check(valid_solution(p, Solution(asg, r)), f"optimize_routes({m}) invalid")
_, st = optimize_routes_with_stats(p, asg, d, method="hill", iterations=100)
check(st["final_cost"] <= st["start_cost"] + 1e-9, "final_cost above start_cost")
try:
    optimize_routes(p, asg, d, method="tabu"); check(False, "unknown method accepted")
except ValueError:
    pass


# ---------- 5. Edge cases that must work ----------
for label, kw in [
    ("1 animal", dict(size=5, n=1)),
    ("4 vehicles, 2 animals", dict(size=5, n=2, veh=4)),
    ("capacity 1", dict(size=5, n=3, cap=1)),
]:
    p, d = make(kw["size"], kw["n"], kw.get("veh", 1), kw.get("cap", 2), seed=0)
    asg = CspSolver().solve(p, d)
    r = optimize_routes(p, asg, d, method="hill", iterations=100)
    check(valid_solution(p, Solution(asg, r)), f"edge case failed: {label}")

p, d = make(5, 3, seed=0, w_dist=0, w_sev=0, w_over=0)
asg = CspSolver().solve(p, d)
check(valid_solution(p, Solution(asg, optimize_routes(p, asg, d, iterations=50))),
      "zero weights failed")


# ---------- 6. Service times: walk trace ----------
p, d = make(5, 2, seed=3)
asg = CspSolver().solve(p, d)
an_ = [a for a in p.animals if a.needs_shelter][0]
base = p.map_instance.base_node
sh_node = p.shelter_map[asg[an_.id]].node
route = [Event(PICKUP, an_.id), Event(DROP, an_.id), Event(RETURN)]
pt, dt = p.config.pickup_time, p.config.drop_time
dist_w, delay_w = p.walk(route, asg, d)
expect_dist = d[base][an_.node] + d[an_.node][sh_node] + d[sh_node][base]
expect_delay = an_.severity * (d[base][an_.node] + pt + d[an_.node][sh_node] + dt)
check(abs(dist_w - expect_dist) < 1e-9, "walk distance wrong")
check(abs(delay_w - expect_delay) < 1e-9, "walk delay wrong")

p.config.pickup_time = pt + 10.0
dist_w2, delay_w2 = p.walk(route, asg, d)
check(abs(dist_w2 - dist_w) < 1e-9, "service time changed distance")
check(abs(delay_w2 - delay_w - an_.severity * 10.0) < 1e-9, "service time not in delay")
p.config.pickup_time = pt


# ---------- 7. generate_instance: reproducibility and errors ----------
i1 = generate_instance(_config(map_size=25, num_animals=4, seed=9))
i2 = generate_instance(_config(map_size=25, num_animals=4, seed=9))
check([(a.node, a.species, a.severity) for a in i1.animals] ==
      [(a.node, a.species, a.severity) for a in i2.animals], "instance animals not reproducible")
check([(s.node, s.initial) for s in i1.shelters] ==
      [(s.node, s.initial) for s in i2.shelters], "instance shelters not reproducible")
try:
    generate_instance(_config(map_size=5, num_animals=999))
    check(False, "too many animals accepted")
except ValueError:
    pass


# ---------- 8. CSP: optimal against exhaustive search, not worse than greedy ----------
for size in (EXACT_MAP_SIZE, 25):
    for seed in range(4):
        p, d = make(size, 4, seed=seed)
        asg = CspSolver().solve(p, d)
        needing = {a.id for a in p.animals if a.needs_shelter}
        check(asg is not None and set(asg) == needing and fits(p, asg),
              "CSP assignment infeasible")
        c = assignment_cost(p, asg, d)
        b = brute_assignment(p, d)
        check(abs(c[0] - b[0]) < 1e-9 and abs(c[1] - b[1]) < 1e-9,
              f"CSP not optimal size={size} seed={seed}")
        g = greedy_assignment(p, d)
        check(assignment_cost(p, g, d) >= c, "greedy beat CSP")


# ---------- 9. CSP hand-made cases ----------
def hand_case(dogs, shelter_caps):
    m = Map(MAP_TEMPLATES[EXACT_MAP_SIZE])
    cfg = _config(map_size=EXACT_MAP_SIZE, num_animals=len(dogs), seed=0)
    animals = [Animal(i, "dog", 1, node) for i, node in enumerate(dogs)]
    shelter_nodes = [(0, 4), (4, 0)]
    shelters = [Shelter(i, shelter_nodes[i], {"dog": cap}) for i, cap in enumerate(shelter_caps)]
    shelters.append(Shelter(len(shelters), m.overflow_node, {}, is_overflow=True))
    p = Problem(m, animals, shelters, [Vehicle(0, 2, m.base_node)], cfg)
    return p, build_distance_matrix(p)


for label, dogs, caps, expect_over in [
    ("plenty of space", [(0, 1), (0, 2)], [5, 5], 0),
    ("exact fit", [(0, 1), (0, 2)], [1, 1], 0),
    ("forced overflow", [(0, 1), (0, 2), (2, 2)], [1, 1], 1),
]:
    p, d = hand_case(dogs, caps)
    asg = CspSolver().solve(p, d)
    check(asg is not None and fits(p, asg), f"hand case infeasible: {label}")
    overflow_used = sum(1 for sid in asg.values() if p.shelter_map[sid].is_overflow)
    check(overflow_used == expect_over, f"hand case overflow wrong: {label}")


# ---------- 10. Rough road (small map) ----------
grid = [row[:] for row in MAP_TEMPLATES[EXACT_MAP_SIZE]]
grid[0][1] = 6
grid[2][2] = 6
grid[1][0] = 6
m = Map(grid)

def cell_cost(node):
    return ROUGH_COST if grid[node[0]][node[1]] == 6 else 1.0

check(abs(a_star(m, m.base_node, (0, 1))[0] - ROUGH_COST) < 1e-9,
      "entering a rough cell should cost ROUGH_COST")
check(abs(a_star(m, (0, 2), m.base_node)[0] - (ROUGH_COST + 1.0)) < 1e-9,
      "path through rough cell cost wrong")

# Directed costs differ only by the endpoint offset: dist(a,b) - dist(b,a) = c(b) - c(a)
for a in m.nodes[::3]:
    for b in m.nodes[::4]:
        fab = a_star(m, a, b)[0]
        fba = a_star(m, b, a)[0]
        if math.isinf(fab) or math.isinf(fba):
            continue
        check(abs((fab - fba) - (cell_cost(b) - cell_cost(a))) < 1e-9,
              f"endpoint offset identity fails for {a}->{b}")


# ---------- 11. Templates and runner ----------
check(set(MAP_TEMPLATES) == {5, 25, 30}, f"unexpected templates {set(MAP_TEMPLATES)}")
for size, grid_t in MAP_TEMPLATES.items():
    if size == EXACT_MAP_SIZE:
        continue
    node_count = sum(1 for row in grid_t for x in row if x != 1)
    check(node_count >= 500, f"map {size} has only {node_count} traversable nodes")

runner = ExperimentRunner(iterations=200)
check(ExperimentRunner(exact_max_animals=99).exact_max_animals == EXACT_HARD_LIMIT,
      "exact_max_animals not capped by EXACT_HARD_LIMIT")
rows = runner.run([_config(map_size=5, num_animals=3, restarts=2),
                   _config(map_size=25, num_animals=3, restarts=2)],
                  ["greedy+greedy", "csp+hill", "csp+anneal"], range(3))
check(len(runner.results) == len(rows) == 18, "runner did not store rows")
check(all(r["optimality_gap"] is None for r in rows if r["map_size"] == 25),
      "gap computed on a large map")
check(all(r["optimality_gap"] >= -1e-9 for r in rows if r["optimality_gap"] is not None),
      "negative gap")
shelters = {r["map_size"]: r["shelter_count"] for r in rows}
check(shelters == {5: 2, 25: 6}, f"shelter_count {shelters}")

exact_rows = runner.run([_config(map_size=5, num_animals=3, restarts=2)], ["exact"], range(3))
check(all(r["optimality_gap"] == 0.0 for r in exact_rows), "exact gap not zero")

for bad_cfg in (_config(map_size=5, num_animals=5), _config(map_size=25, num_animals=3)):
    try:
        ExperimentRunner().run([bad_cfg], ["exact"], range(1))
        check(False, "exact should be refused for this config")
    except ValueError:
        pass

out_dir = tempfile.mkdtemp()
csv_path = os.path.join(out_dir, "all.csv")
runner.save_csv(rows, csv_path)
check(os.path.getsize(csv_path) > 500, "CSV too small")


# ---------- 12. Visualizer: timeline checks ----------
from distance import build_path_matrix
from visualize import Visualizer, _timeline, _cell_cost

p, d = make(25, 4, veh=2, cap=2, seed=5)
asg = CspSolver().solve(p, d)
routes_v = optimize_routes(p, asg, d, method="hill", iterations=100)
sol_v = Solution(asg, routes_v)
paths = build_path_matrix(p)

# Stored paths cost exactly what the distance matrix says
for a in paths:
    for b in paths[a]:
        cost = sum(_cell_cost(p.map_instance.grid, c) for c in paths[a][b][1:])
        check(abs(cost - d[a][b]) < 1e-9, "path cost differs from distance matrix")

# Animation moves at most one cell per frame
timelines = [_timeline(p, r, sol_v.assignment, paths) for r in routes_v]
for frames in timelines:
    for f1, f2 in zip(frames, frames[1:]):
        (r1, c1), (r2, c2) = f1[0], f2[0]
        check(abs(r1 - r2) + abs(c1 - c2) <= 1, "animation jumps more than one cell")

# Animated distance matches the reported distance
animated_total = sum(t[-1][3] for t in timelines)
check(abs(animated_total - p.evaluate(sol_v, d).distance) < 1e-9,
      "animated distance differs from evaluate")


# ---------- 12b. Search tree: totals and the green path must match the solver ----------
from search_tree import SearchTree

trace_t = []
solver_t = CspSolver()
solver_t.solve(p, d, trace=trace_t)
tree_t = SearchTree(trace_t)
styles_end, cnt_end = tree_t.snapshot(len(trace_t))
st_t = solver_t.stats
n_animals_t = sum(1 for a in p.animals if a.needs_shelter)
check(not tree_t.truncated, "search tree truncated on a small instance")
check(cnt_end["tries"] == st_t["tries"], "search tree tries differ from solver stats")
check(cnt_end["dead"] == st_t["wipeouts"], "search tree dead ends differ from wipeouts")
check(cnt_end["pruned"] == st_t["bound_prunes"], "search tree pruned differ from bound_prunes")
check(cnt_end["rejected"] == st_t["backtracks"] - st_t["bound_prunes"] - st_t["wipeouts"],
      "search tree refusals differ from safety rejects")
check(cnt_end["solutions"] == st_t["solutions"], "search tree solutions differ")
check(cnt_end["deepest"] <= n_animals_t, "search tree deeper than the number of animals")
check(all(s not in ("path", "trying") for s in styles_end),
      "search tree still shows a branch after the search ended")

_, links_t, _ = tree_t.full_snapshot(len(trace_t))
best_t = tree_t.solution_nodes[-1] if tree_t.solution_nodes else None
check(best_t is not None and best_t.depth == n_animals_t,
      "best complete assignment does not place every animal")
check(sum(1 for s in links_t.values() if s == "complete") == (best_t.depth if best_t else -1),
      "green path length differs from the best solution's depth")

g_trace = []
greedy_assignment(p, d, trace=g_trace)
tree_g = SearchTree(g_trace)
styles_g, _ = tree_g.snapshot(len(g_trace))
_, links_g, _ = tree_g.full_snapshot(len(g_trace))
check(tree_g.tries == 0 and all(len(n.children) <= 1 for n in tree_g.nodes),
      "greedy search tree is not a single path")
check(sum(1 for s in links_g.values() if s == "complete") == n_animals_t,
      "greedy final path is not fully green")
check(sum(1 for s in styles_g if s == "path") == 0,
      "greedy search tree still shows an orange branch after it finished")


# ---------- 12c. Legend, link and tree styles (headless, no display needed) ----------
from visualize import (LEGEND_ITEMS, TREE_COLORS, TREE_DOT_LEGEND, TREE_LINE_LEGEND,
                       TREE_W, TREE_H, TRY_COLOR, LINK_HALO, link_pens, _legend_icon)
from search_tree import TreeCanvas as _ProbeTreeCanvas


class _StubCanvas:
    """Accepts every canvas call and records nothing. Enough to build legend icons
    and to lay out a tree without a window."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: 1


stub = _StubCanvas()
map_kinds = {"base", "shelter", "overflow", "vehicle", "assigned", "trying",
             "badge_empty", "badge_ok", "badge_full",
             "dog", "cat", "bird", "road", "rough", "wall"}
legend_kinds = {kind for kind, _text in LEGEND_ITEMS}
check(legend_kinds == map_kinds,
      f"legend kinds differ from the kinds the map draws: {legend_kinds ^ map_kinds}")
for kind in legend_kinds:
    try:
        _legend_icon(stub, kind, 14, 9)
    except Exception as err:
        check(False, f"legend icon failed for {kind}: {err}")

pens = link_pens(2)
check(pens["assigned"]["dash"] is None, "assigned links must be solid")
check(pens["trying"]["dash"] is not None, "trying links must be dashed")
check(pens["trying"]["fill"] == TRY_COLOR, "trying link colour is not TRY_COLOR")
check(pens["assigned"]["fill"] != TRY_COLOR, "assigned and trying links share a colour")
check(all(p_["halo"] > p_["line"] for p_ in pens.values()),
      "every link halo must be wider than its line")
check(LINK_HALO != pens["assigned"]["fill"], "link halo is the same colour as the link")

probe_tree = SearchTree([])
probe = _ProbeTreeCanvas(stub, probe_tree, TREE_COLORS, TREE_W, TREE_H, label_font=None)
for key, _text, color, _hollow in TREE_DOT_LEGEND:
    check(color in TREE_COLORS.values(), f"tree dot legend colour for {key} is not in TREE_COLORS")
    try:
        probe._look(key)
    except KeyError:
        check(False, f"tree dot legend key {key!r} is not a style TreeCanvas can draw")
for key, _text, color, width in TREE_LINE_LEGEND:
    check(color in TREE_COLORS.values(), f"tree line legend colour for {key} is not in TREE_COLORS")
    check(width in (1, 2), f"tree line legend width for {key} is not one TreeCanvas uses")

probe_links = {"edge", "path", "complete", "faded"}
check(probe_links == {key for key, *_ in TREE_LINE_LEGEND},
      "tree line legend does not list every link style")

# ---------- 12d. Window checks (need a display; skipped when there is none) ----------
try:
    viz = Visualizer()
    win = viz.animate(p, sol_v, dist=d)
    check(viz.frame_count == max(len(t) for t in timelines), "animation frame count wrong")
    win._close()
    for size in (5, 30):
        p2, d2 = make(size, 3, seed=1)
        asg2 = CspSolver().solve(p2, d2)
        sol2 = Solution(asg2, optimize_routes(p2, asg2, d2, method="greedy"))
        win2 = Visualizer().animate(p2, sol2, dist=d2)
        win2._close()
except Exception as err:
    print("visualizer window checks skipped:", err)

# ---------- 12e. Zoom: board geometry and anchoring (pure functions, headless) ----------
from visualize import (fit_cell_for, board_layout, step_cell, zoom_max_cell,
                       anchored_scroll, BOARD_PAD_X, BOARD_PAD_TOP, BOARD_PAD_BOTTOM,
                       MIN_CELL_PX)

for cols, rows, cw, ch in [(5, 5, 900, 700), (25, 25, 900, 700),
                           (30, 30, 640, 480), (30, 30, 1400, 900)]:
    fit = fit_cell_for(cw, ch, cols, rows)
    avail_w = cw - 2 * BOARD_PAD_X
    avail_h = ch - BOARD_PAD_TOP - BOARD_PAD_BOTTOM
    check(fit >= MIN_CELL_PX, f"fit cell below minimum for {cols}x{rows}")
    check(fit * cols <= avail_w and fit * rows <= avail_h,
          f"fit cell does not fit the board for {cols}x{rows} in {cw}x{ch}")
    if fit > MIN_CELL_PX:
        check((fit + 1) * cols > avail_w or (fit + 1) * rows > avail_h,
              f"fit cell is not the largest that fits for {cols}x{rows}")

    for cell in (fit, fit + 7):
        ox, oy, width, height = board_layout(cw, ch, cols, rows, cell)
        map_w, map_h = cols * cell, rows * cell
        check(ox >= 0 and oy >= 0 and ox + map_w <= width and oy + map_h <= height,
              f"map not inside its scroll area ({cols}x{rows}, cell {cell})")
        if map_w + 2 * BOARD_PAD_X <= cw:
            check(width == cw and abs(ox - (cw - ox - map_w)) <= 1,
                  f"map not centred horizontally ({cols}x{rows}, cell {cell})")
        else:
            check(width == map_w + 2 * BOARD_PAD_X and ox == BOARD_PAD_X,
                  f"zoomed map not padded horizontally ({cols}x{rows}, cell {cell})")
        if map_h + BOARD_PAD_TOP + BOARD_PAD_BOTTOM <= ch:
            check(height == ch and abs((oy - BOARD_PAD_TOP)
                                       - (ch - BOARD_PAD_BOTTOM - (oy + map_h))) <= 1,
                  f"map not centred vertically ({cols}x{rows}, cell {cell})")
        else:
            check(height == map_h + BOARD_PAD_TOP + BOARD_PAD_BOTTOM and oy == BOARD_PAD_TOP,
                  f"zoomed map not padded vertically ({cols}x{rows}, cell {cell})")

check(fit_cell_for(900, 700, 5, 5, limit=20) == 20, "--cell-size limit ignored")

for fit in (12, 26, 40):
    maximum = zoom_max_cell(fit)
    check(maximum >= fit, f"zoom maximum below fit for fit {fit}")
    c = fit
    for _ in range(40):
        nxt = step_cell(c, 1, fit, maximum)
        check(c <= nxt <= maximum, f"zoom in out of range from {c} (fit {fit})")
        c = nxt
    check(c == maximum, f"zoom in does not reach the maximum (fit {fit})")
    for _ in range(60):
        nxt = step_cell(c, -1, fit, maximum)
        check(fit <= nxt <= c, f"zoom out out of range from {c} (fit {fit})")
        c = nxt
    check(c == fit, f"zoom out does not return to fit (fit {fit})")
    check(step_cell(fit, -1, fit, maximum) == fit, f"zoom out below fit (fit {fit})")

ox, cell, u, anchor, cw, content = 26, 40, 3.5, 100, 400, 1000
left = anchored_scroll(ox, cell, u, anchor, cw, content)
check(abs((left + anchor - ox) / cell - u) < 1e-9,
      "zoom anchor does not stay on the same map point")
check(anchored_scroll(ox, cell, u, anchor, 400, 400) == 0.0,
      "content that fits is scrolled")
check(anchored_scroll(26, 40, 0.0, 380, 400, 1000) == 0.0,
      "scroll is not clamped at the left edge")
check(anchored_scroll(26, 40, 24.5, 100, 400, 1000) == 600.0,
      "scroll is not clamped at the right edge")

# ---------- 12f. CSP replay keeps improvements and groups intervening events ----------
from csp import TRACE_SOLUTION
from visualize import ASSIGN_MAX_FRAMES, ASSIGN_PREVIEW_EVENTS, _assignment_frames

small_problem, small_dist = make(5, 4, seed=0)
small_trace = []
small_assignment = CspSolver().solve(small_problem, small_dist, trace=small_trace)
small_frames = _assignment_frames(small_problem, small_trace, small_assignment,
                                  ASSIGN_MAX_FRAMES)
check([frame["pos"] for frame in small_frames[:-1]] == list(range(1, len(small_trace) + 1)),
      "short assignment replay skipped an event")
check(small_frames[-1]["mode"] == "final" and
      small_frames[-1]["committed"] == small_assignment,
      "short assignment replay lost its final result")

large_problem, large_dist = make(25, 15, seed=8)
large_trace = []
large_solver = CspSolver()
large_assignment = large_solver.solve(large_problem, large_dist, trace=large_trace)
large_frames = _assignment_frames(large_problem, large_trace, large_assignment,
                                  ASSIGN_MAX_FRAMES)
improvements = [(pos, event[3]) for pos, event in enumerate(large_trace, 1)
                if event[0] == TRACE_SOLUTION]
check(len(large_trace) > ASSIGN_MAX_FRAMES and len(improvements) > 1,
      "large replay test needs a grouped search with multiple improvements")
check([(frame["pos"], frame["best"]) for frame in large_frames if frame["mode"] == "solution"]
      == improvements, "grouped replay dropped an improvement")
check([frame["pos"] for frame in large_frames[:ASSIGN_PREVIEW_EVENTS]]
      == list(range(1, ASSIGN_PREVIEW_EVENTS + 1)), "opening skipped a detailed event")
check(sum(frame["span"] for frame in large_frames) == len(large_trace),
      "grouped replay does not account for all search events")

last_complete = {}
summaries = 0
for frame in large_frames:
    if frame["mode"] == "solution":
        last_complete = frame["committed"]
        check(assignment_cost(large_problem, last_complete, large_dist) == frame["best"],
              "improvement frame displays the wrong assignment")
    elif frame["mode"] == "summary":
        summaries += 1
        check(frame["committed"] == last_complete and frame["tentative"] is None,
              "summary frame displays a transient search branch")
check(summaries > 0, "long search has no grouped frames")
check(large_frames[-1]["mode"] == "final" and
      large_frames[-1]["committed"] == large_assignment and
      large_frames[-1]["best"] == large_solver.best_cost,
      "grouped replay lost its final result")
check((large_frames[-1]["tries"], large_frames[-1]["undone"], large_frames[-1]["pruned"]) ==
      (large_solver.stats["tries"], large_solver.stats["placements"],
       large_solver.stats["bound_prunes"]),
      "grouped replay lost solver counts")

selected_tree = SearchTree(large_trace, compact_after=ASSIGN_PREVIEW_EVENTS)
check(selected_tree.sampled and not selected_tree.truncated and
      selected_tree.cut_pos == len(large_trace), "sampled tree stops during the search")
check([node.solution_at + 1 for node in selected_tree.solution_nodes]
      == [pos for pos, _ in improvements], "sampled tree lost an improvement after the opening")
_, _, final_counts = selected_tree.full_snapshot(len(large_trace))
check(0 < final_counts["pruned"] < large_solver.stats["bound_prunes"] and
      any(len(node.children) > 1 for node in selected_tree.nodes),
      "sampled tree has no branching or pruning examples")

full_tree = SearchTree(large_trace, limit=len(large_trace) + 1)
original_nodes = {node.created: node for node in full_tree.nodes}
check(all(node.parent.created == original_nodes[node.created].parent.created and
          node.undone_at == original_nodes[node.created].undone_at and
          node.resolved_at == original_nodes[node.created].resolved_at
          for node in selected_tree.nodes[1:]), "sampling changed what happened on a branch")
for frame in large_frames:
    if frame["mode"] == "solution":
        best_ids = selected_tree.best_path_ids(frame["pos"])
        _, links, _ = selected_tree.full_snapshot(frame["pos"])
        check({selected_tree.nodes[node_id].animal_id: selected_tree.nodes[node_id].shelter_id
               for node_id in best_ids} == frame["committed"] and
              all(links[node_id] == "complete" for node_id in best_ids),
              "highlighted path differs from the complete assignment at the same frame")
check(selected_tree.best_path_ids(improvements[-1][0]) ==
      selected_tree.best_path_ids(len(large_trace)), "final tree lost its winning path")


# ---------- 13. Exact interactive benchmark ----------
from unittest.mock import patch
from experiments import ExactSearchStopped
from launcher import build_visualizer_args, default_settings, sanitize_settings
from visualize import EXACT_DEMO_SECONDS, build_instance, build_run, run_options

exact_opts = run_options(routing="exact", map_size=5, animals=4, vehicles=2, seed=0)
exact_problem, exact_dist = build_run(exact_opts)
benchmark_solution = solve_exact(exact_problem, exact_dist, time_limit=EXACT_DEMO_SECONDS)
check(exact_problem.is_feasible(benchmark_solution) and
      exact_problem.evaluate(benchmark_solution, exact_dist).total ==
      exact_problem.evaluate(solve_exact(exact_problem, exact_dist), exact_dist).total,
      "bounded exact run returned a different optimum")
for invalid in ({"map_size": 25}, {"animals": 5}, {"vehicles": 4}, {"w_dist": float("inf")}):
    try:
        build_run({**exact_opts, **invalid})
        check(False, "invalid interactive exact run was accepted")
    except ValueError:
        pass
check(build_instance({**exact_opts, "map_size": 25}).map_instance.rows == 25,
      "exact limits also disabled the launcher map preview")

settings = default_settings()
settings.update(exact_opts, van_capacities=[2, 2])
roundtrip = sanitize_settings(settings)
exact_args = build_visualizer_args(exact_opts)
check(roundtrip["routing"] == "exact" and exact_args[exact_args.index("--routing") + 1] == "exact",
      "exact mode did not survive launcher settings and command line")

cancel_after_checks = iter([False] * 12 + [True])
try:
    solve_exact(exact_problem, exact_dist, should_cancel=lambda: next(cancel_after_checks, True))
    check(False, "cancelled exact search returned an optimum")
except ExactSearchStopped as error:
    check("cancelled" in str(error).lower(), "exact cancellation reported the wrong reason")
with patch("experiments.time.perf_counter", side_effect=[0, 0, 0, 1]):
    try:
        solve_exact(exact_problem, exact_dist, time_limit=0.5)
        check(False, "timed out exact search returned an optimum")
    except ExactSearchStopped as error:
        check("before proving an optimum" in str(error), "exact timeout reported the wrong reason")

# ---------- 14. Paired comparisons ----------
import pickle
from visualize import run_assignment as _visualize_run_assignment
from compare import (ASSIGNMENT as COMPARE_ASSIGNMENT, ROUTING as COMPARE_ROUTING,
                     PlanResult, ReplayTrace, SeedResult, _gap, run_comparison)

pair_opts = run_options(map_size=25, animals=15, vehicles=2, seed=8,
                        van_capacities=2, restarts=3, iterations=300)

first = run_comparison(pair_opts, COMPARE_ASSIGNMENT, ("greedy", "csp"), "hill")[0]
check([(p.cost.overflow_count, p.assignment_distance, p.cost.total) for p in first.plans]
      == [(3, 258, 5687), (3, 188, 5704)],
      "paired assignment run differs from the verified preset")
for plan in first.plans:
    check(plan.trace and first.problem.is_feasible(plan.solution),
          "paired comparison lost a feasible plan or its trace")
    for route in plan.solution.routes:
        timeline = _timeline(first.problem, route, plan.solution.assignment, first.paths)
        distance, _ = first.problem.walk(route, plan.solution.assignment, first.dist)
        check(timeline[-1][3] == distance, "comparison replay travels a different route")

check(SeedResult.__module__ == "compare" and PlanResult.__module__ == "compare",
      "result classes must live in an importable module")
restored = pickle.loads(pickle.dumps(first))
check(restored.plans[0].cost.total == first.plans[0].cost.total,
      "SeedResult does not survive pickling")

two = run_comparison(pair_opts, COMPARE_ASSIGNMENT, ("greedy", "csp"), "hill", seeds=2)
check([r.seed for r in two] == [pair_opts["seed"], pair_opts["seed"] + 1],
      "consecutive seeds do not advance")

with patch("compare.run_assignment", wraps=_visualize_run_assignment) as run_once:
    routing_run = run_comparison(pair_opts, COMPARE_ROUTING, ("hill", "anneal"), "csp")[0]
    check(run_once.call_count == 1, "routing comparison solved its shared assignment twice")
hill, anneal = routing_run.plans
check(hill.solution.assignment == anneal.solution.assignment and
      hill.routing_stats["start_cost"] == anneal.routing_stats["start_cost"] and
      hill.routing_stats["details"]["moves_tried"] == anneal.routing_stats["details"]["steps"],
      "routing comparison did not match inputs and candidate-move budgets")
check(hill.routing_stats["seed"] == anneal.routing_stats["seed"] == pair_opts["seed"],
      "routing comparison used different search seeds")

with patch("compare.TRACE_LIMIT", 2):
    trace = ReplayTrace()
    for event in range(4):
        trace.append(event)
    check(trace.omitted and not trace, "large replay trace was not safely discarded")

exact_opts = run_options(routing="exact", map_size=5, animals=4, vehicles=2, seed=0)
exact_run = run_comparison(exact_opts, COMPARE_ASSIGNMENT, ("greedy", "csp"), "hill",
                           benchmark=True)[0]
check(exact_run.benchmark is not None and exact_run.benchmark.cost.total == 177 and
      all(plan.cost.total >= exact_run.benchmark.cost.total for plan in exact_run.plans),
      "comparison exact benchmark does not match the known optimum")
check(_gap(10, 0) == "+10 cost" and _gap(0, 0) == "optimal" and _gap(100, 100) == "optimal",
      "gap text is incorrect")

with patch("compare.solve_exact", side_effect=ExactSearchStopped("Exact budget expired.")):
    timed = run_comparison(exact_opts, COMPARE_ASSIGNMENT, ("greedy", "csp"), "hill",
                           benchmark=True)[0]
check(len(timed.plans) == 2 and timed.benchmark is None and timed.benchmark_message,
      "exact timeout discarded the paired heuristic results")

# ---------- 15. Routing search trace, route graphs and Compare routing statistics ----------
import tkinter as tk

from search import (move_summary, STATUS_START, STATUS_IMPROVED, STATUS_ACCEPTED,
                    STATUS_REJECTED, TRACE_RESTART, TRACE_COST, TRACE_CURRENT,
                    TRACE_STATUS, TRACE_BEST, TRACE_MOVE, TRACE_TEMP)
from route_trace import (CHART_COLORS, MOVE_ORDER, MoveTable, RouteChart, RouteProgress,
                         best_steps, cost_range, nice_ticks, route_frames, route_legend)
from compare import ROUTING as RT_ROUTING, ASSIGNMENT as RT_ASSIGNMENT
from compare import run_comparison as rt_run_comparison
from visualize import run_options as rt_run_options

# 15a. Trace records against the search statistics (hill climbing)
rt_p, rt_d = make(25, 6, veh=2, cap=2, seed=3, restarts=4)
rt_asg = CspSolver().solve(rt_p, rt_d)
rt_cfg = rt_p.config
check(rt_cfg.restarts == 4, "config restarts not applied for routing trace test")

_, rt_hs = optimize_routes_with_stats(rt_p, rt_asg, rt_d, method="hill", seed=5, iterations=200)
rt_h = rt_hs["trace"]
rt_hd = rt_hs["details"]
check(len(rt_h) == rt_hs["evaluations"], "hill trace length differs from evaluations")
check(len(rt_h) == 1 + rt_hd["restarts"] * (1 + rt_hd["iterations"]),
      "hill trace length differs from the run structure")
check(rt_hd["restarts"] == rt_cfg.restarts, "hill details restarts wrong")

rt_bests = [r[TRACE_BEST] for r in rt_h]
check(all(b2 <= b1 for b1, b2 in zip(rt_bests, rt_bests[1:])), "hill best cost rose")
check(math.isclose(rt_h[-1][TRACE_BEST], rt_hs["final_cost"], rel_tol=1e-9, abs_tol=1e-9),
      "hill final best differs from final_cost")
check(sum(1 for r in rt_h if r[TRACE_STATUS] == STATUS_IMPROVED) == rt_hd["improving_moves"],
      "hill improved count differs from improving_moves")
check(not any(r[TRACE_STATUS] == STATUS_ACCEPTED for r in rt_h),
      "hill accepted a worse move")
check(sum(row["tried"] for row in move_summary(rt_h).values()) == rt_hd["moves_tried"],
      "hill move summary differs from moves_tried")
check(sum(1 for r in rt_h if r[TRACE_STATUS] == STATUS_START) == 1 + rt_hd["restarts"],
      "hill start records wrong count")
check(rt_h[0][TRACE_STATUS] == STATUS_START and rt_h[0][TRACE_RESTART] == 0,
      "first hill record is not the initial start")
for r in rt_h:
    if r[TRACE_STATUS] == STATUS_IMPROVED:
        check(r[TRACE_CURRENT] == r[TRACE_COST], "hill improvement not reflected in current")
    if r[TRACE_STATUS] == STATUS_REJECTED:
        check(r[TRACE_COST] >= r[TRACE_CURRENT] - 1e-9, "hill rejected a better candidate")

# 15b. Trace records against the search statistics (annealing)
_, rt_as = optimize_routes_with_stats(rt_p, rt_asg, rt_d, method="anneal", seed=5, iterations=200)
rt_a = rt_as["trace"]
rt_ad = rt_as["details"]
check(len(rt_a) == rt_as["evaluations"] == 1 + rt_ad["steps"],
      "anneal trace length differs from evaluations")
check(sum(1 for r in rt_a if r[TRACE_STATUS] == STATUS_IMPROVED) == rt_ad["improving"],
      "anneal improved count differs from details")
check(sum(1 for r in rt_a if r[TRACE_STATUS] in (STATUS_IMPROVED, STATUS_ACCEPTED))
      == rt_ad["accepted"], "anneal accepted count differs from details")
check(sum(1 for r in rt_a if r[TRACE_STATUS] == STATUS_ACCEPTED) == rt_ad["equal_or_worse"],
      "anneal worse-accepted count differs from details")
rt_abests = [r[TRACE_BEST] for r in rt_a]
check(all(b2 <= b1 for b1, b2 in zip(rt_abests, rt_abests[1:])), "anneal best cost rose")
check(math.isclose(rt_a[-1][TRACE_BEST], rt_as["final_cost"], rel_tol=1e-9, abs_tol=1e-9),
      "anneal final best differs from final_cost")

rt_temps = [r[TRACE_TEMP] for r in rt_a[1:]]
check(math.isclose(rt_temps[0], rt_cfg.start_temp, rel_tol=1e-12),
      "anneal first temperature wrong")
check(math.isclose(rt_temps[-1], rt_cfg.end_temp, rel_tol=1e-9),
      "anneal last temperature wrong")
check(all(t2 <= t1 for t1, t2 in zip(rt_temps, rt_temps[1:])), "anneal temperature rose")

rt_prev = rt_a[0][TRACE_CURRENT]
for r in rt_a[1:]:
    status = r[TRACE_STATUS]
    if status in (STATUS_IMPROVED, STATUS_ACCEPTED):
        check(r[TRACE_CURRENT] == r[TRACE_COST],
              "anneal accepted move not reflected in current")
    elif status == STATUS_REJECTED:
        check(r[TRACE_CURRENT] == rt_prev, "anneal rejected move changed the current cost")
        check(r[TRACE_COST] > r[TRACE_CURRENT], "anneal rejected a non-worsening move")
    rt_prev = r[TRACE_CURRENT]

_, rt_gs = optimize_routes_with_stats(rt_p, rt_asg, rt_d, method="greedy")
check(rt_gs["trace"] == [] and rt_gs["evaluations"] == 0,
      "greedy routing should have no search trace")

# 15c. Determinism and move kinds
_, rt_hs2 = optimize_routes_with_stats(rt_p, rt_asg, rt_d, method="hill", seed=5, iterations=200)
check(rt_hs2["trace"] == rt_h, "hill routing trace is not reproducible")
_, rt_as2 = optimize_routes_with_stats(rt_p, rt_asg, rt_d, method="anneal", seed=5, iterations=200)
check(rt_as2["trace"] == rt_a, "anneal routing trace is not reproducible")
for name, trace_ in (("hill", rt_h), ("anneal", rt_a)):
    for r in trace_:
        if r[TRACE_STATUS] == STATUS_START:
            check(r[TRACE_MOVE] == "-", f"{name} start record has a move")
        else:
            check(r[TRACE_MOVE] in MOVE_ORDER,
                  f"{name} unknown move kind {r[TRACE_MOVE]!r}")

# 15d. Chart helpers
for n in (0, 1, 2, 50, 120, 121, 5000):
    frames = route_frames(n, 120)
    if n == 0:
        check(frames == [], "route_frames(0) should be empty")
        continue
    check(frames[0] == 1 and frames[-1] == n, f"route_frames({n}) does not span the trace")
    check(frames == sorted(set(frames)), f"route_frames({n}) is not increasing")
    check(len(frames) <= 121, f"route_frames({n}) has too many frames")
    check(all(1 <= f <= n for f in frames), f"route_frames({n}) out of range")
check(route_frames(50, 120) == list(range(1, 51)), "short traces should show every record")

rt_steps = best_steps(rt_h)
check(rt_steps[0][0] == 0, "best_steps does not start at the first record")
check(all(b2 < b1 for (_, b1), (_, b2) in zip(rt_steps, rt_steps[1:])),
      "best_steps is not strictly decreasing")
check(rt_steps[-1][1] == rt_h[-1][TRACE_BEST], "best_steps does not end at the final best")

rt_lo, rt_hi = cost_range(rt_h)
rt_costs = [r[TRACE_COST] for r in rt_h]
check(rt_lo <= min(rt_costs) and rt_hi >= max(rt_costs) and rt_lo >= 0.0,
      "cost_range does not cover the trace")
check(cost_range([]) == (0.0, 1.0), "cost_range of an empty trace")

rt_ticks, rt_step = nice_ticks(0.0, 1000.0, 5)
check(rt_ticks[0] <= 0.0 and rt_ticks[-1] >= 1000.0, "nice_ticks does not cover the range")
check(all(math.isclose(b - a, rt_step, rel_tol=1e-9) for a, b in zip(rt_ticks, rt_ticks[1:])),
      "nice_ticks steps are uneven")
rt_ticks2, _ = nice_ticks(5.0, 5.0)
check(len(rt_ticks2) >= 2 and rt_ticks2[0] <= 5.0 <= rt_ticks2[-1],
      "nice_ticks of a flat range")

rt_legend = route_legend()
check(len(rt_legend) == 5, "route legend should have five entries")
check(all(colour in CHART_COLORS.values() for _label, colour in rt_legend),
      "route legend uses colours outside the chart palette")

# 15e. RouteProgress: stepwise and bulk totals agree
rt_bulk = RouteProgress(rt_h).advance_to(len(rt_h)).summary()
rt_step_by_step = RouteProgress(rt_h)
for k in range(0, len(rt_h) + 1, 37):
    rt_step_by_step.advance_to(k)
rt_step_by_step.advance_to(len(rt_h))
check(rt_step_by_step.summary() == rt_bulk, "stepwise progress differs from bulk progress")
check(rt_bulk["evaluations"] == len(rt_h), "progress evaluations differ from trace length")
check(rt_bulk["improved"] == rt_hd["improving_moves"],
      "progress improved differs from details")
check(rt_bulk["restarts"] == rt_hd["restarts"] - 1,
      "progress restarts should count restarts after the first run")
check(math.isclose(rt_bulk["best"], rt_hs["final_cost"], rel_tol=1e-9, abs_tol=1e-9),
      "progress best differs from final cost")

rt_back = RouteProgress(rt_h).advance_to(100)
rt_back.advance_to(10)
check(rt_back.summary() == RouteProgress(rt_h).advance_to(10).summary(),
      "moving backwards did not reset the progress")
check(rt_back.summary()["evaluations"] == 10, "backward progress wrong count")

# 15f. Compare: routing traces, matched budgets, move summaries
rt_cmp_opts = rt_run_options(map_size=25, animals=6, vehicles=2, seed=3, van_capacities=2,
                             restarts=3, iterations=100)
rt_res = rt_run_comparison(rt_cmp_opts, RT_ROUTING, ("hill", "anneal"), "csp")[0]
rt_hp, rt_ap = rt_res.plans
check(len(rt_hp.routing_stats["trace"]) == rt_hp.routing_stats["evaluations"],
      "comparison hill trace length differs from evaluations")
check(len(rt_ap.routing_stats["trace"]) == rt_ap.routing_stats["evaluations"],
      "comparison anneal trace length differs from evaluations")
check(rt_hp.routing_stats["details"]["moves_tried"]
      == rt_ap.routing_stats["details"]["steps"] == 300,
      "comparison did not give both searches the same candidate budget")
check(rt_hp.solution.assignment == rt_ap.solution.assignment,
      "routing comparison plans do not share the assignment")
for plan in (rt_hp, rt_ap):
    budget = (plan.routing_stats["details"].get("moves_tried")
              or plan.routing_stats["details"].get("steps"))
    tried = sum(row["tried"] for row in move_summary(plan.routing_stats["trace"]).values())
    check(tried == budget, f"{plan.title} move summary differs from its budget")

rt_assign_opts = rt_run_options(map_size=25, animals=6, vehicles=2, seed=3, van_capacities=2,
                                restarts=3, iterations=100)
rt_ares = rt_run_comparison(rt_assign_opts, RT_ASSIGNMENT, ("greedy", "csp"), "hill")[0]
for plan in rt_ares.plans:
    check(len(plan.routing_stats["trace"]) == plan.routing_stats["evaluations"],
          f"{plan.title} assignment-comparison trace length wrong")

# 15g. Tk widgets (skipped when there is no display)
try:
    rt_root = tk.Tk()
except tk.TclError:
    rt_root = None
    print("Tk widget checks skipped: no display")

if rt_root is not None:
    try:
        rt_root.geometry("900x600")
        rt_chart = RouteChart(rt_root, rt_h, height=240, colors=CHART_COLORS)
        rt_chart.pack(fill="both", expand=True)
        rt_root.update()

        s0 = rt_chart.show(0)
        check(s0["evaluations"] == 0 and s0["best"] is None, "empty chart summary wrong")
        mid = len(rt_h) // 2
        s1 = rt_chart.show(mid)
        check(s1 == RouteProgress(rt_h).advance_to(mid).summary(),
              "chart summary differs from RouteProgress")
        s2 = rt_chart.show(len(rt_h))
        check(s2 == rt_bulk, "full chart summary differs from RouteProgress")
        rt_chart.show(10)
        check(rt_chart.show(10)["evaluations"] == 10, "chart did not move backwards")
        rt_root.update()

        rt_empty = RouteChart(rt_root, [], height=200)
        rt_empty.pack(fill="x")
        rt_root.update()
        check(rt_empty.show(0)["evaluations"] == 0, "empty trace chart failed")

        rt_table = MoveTable(rt_root, bg=CHART_COLORS["bg"], fg="#eef3f8", muted="#90a1b5",
                             font_head=("Helvetica", 8, "bold"), font_body=("Helvetica", 9))
        rt_table.pack(fill="x")
        rt_table.show(s2["moves"])
        rt_root.update()
    except tk.TclError as err:
        print("Tk widget checks skipped:", err)
    finally:
        rt_root.destroy()

# ---------- Summary ----------
print(f"FAILURES: {len(fails)}")
for message in fails:
    print(" -", message)
