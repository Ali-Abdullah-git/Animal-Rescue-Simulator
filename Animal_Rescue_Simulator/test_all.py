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

# ---------- Summary ----------
print(f"FAILURES: {len(fails)}")
for message in fails:
    print(" -", message)