import heapq, itertools, math, os, random
from interfaces import Config, Event, PICKUP, DROP, RETURN, Solution
from instance import generate_instance
from distance import build_distance_matrix, a_star
from csp import CspSolver, greedy_assignment
from search import (is_valid_route, HillClimber, Annealer, neighbour_routes,
                    solution_cost, optimize_routes, optimize_routes_with_stats,
                    greedy_solution_routes)
from experiments import solve_exact, ExperimentRunner, _config, build_suites

fails = []
def check(cond, msg):
    if not cond:
        fails.append(msg)

def make(size, n, veh=1, cap=2, seed=0, **kw):
    p = generate_instance(_config(map_size=size, num_animals=n, num_vehicles=veh,
                                  vehicle_capacity=cap, seed=seed, **kw))
    return p, build_distance_matrix(p)

def valid_solution(p, sol):
    return (p.is_feasible(sol) and
            all(is_valid_route(r, v.capacity) for v, r in zip(p.vehicles, sol.routes)))

# ---------- 1. Distance layer (plan Section 3 checks) ----------
ok_sym = True
for size in (5, 7, 9):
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
    for s in nodes[::4]:
        for t in nodes[::5]:
            check(abs(a_star(p.map_instance, s, t)[0] - dijkstra(s, t)) < 1e-9, "A* != Dijkstra")
check(ok_sym, "distance matrix not symmetric / zero diagonal")

# ---------- 2. Exact solver vs independent brute force (1 vehicle) ----------
def brute(p, d):
    animals = [a for a in p.animals if a.needs_shelter]
    cap = p.vehicles[0].capacity
    domains = [[s.id for s in p.shelters if s.accepts_species(a.species)] for a in animals]
    events = [Event(PICKUP, a.id) for a in animals] + [Event(DROP, a.id) for a in animals]
    best = math.inf
    for choice in itertools.product(*domains):
        asg = {a.id: sid for a, sid in zip(animals, choice)}
        used, fits = {}, True
        for aid, sid in asg.items():
            sh = p.shelter_map[sid]
            if sh.is_overflow: continue
            key = (sid, p.animal_map[aid].species)
            used[key] = used.get(key, 0) + 1
            if used[key] > sh.initial[p.animal_map[aid].species]: fits = False
        if not fits: continue
        over = sum(1 for sid in choice if p.shelter_map[sid].is_overflow)
        for perm in itertools.permutations(events):
            route = list(perm) + [Event(RETURN)]
            if is_valid_route(route, cap):
                best = min(best, p.route_cost(route, asg, d) + p.config.w_over * over)
    return best

n_brute = 0
for size in (5, 7):
    for seed in range(6):
        for n in (1, 2, 3):
            for cap in (1, 2, 3):
                p, d = make(size, n, 1, cap, seed)
                sol = solve_exact(p, d)
                check(valid_solution(p, sol), "exact returned invalid solution")
                check(abs(p.evaluate(sol, d).total - brute(p, d)) < 1e-6,
                      f"exact != brute size={size} seed={seed} n={n} cap={cap}")
                n_brute += 1
print(f"exact vs brute force: {n_brute} instances")

# ---------- 3. Heuristics vs exact, two vehicles, load rules, never worse than start ----------
cases = 0
for size in (5, 7):
    for veh in (1, 2):
        for n in (3, 4):
            for seed in range(3):
                p, d = make(size, n, veh, cap=2, seed=seed)
                exact_total = p.evaluate(solve_exact(p, d), d).total
                asg = CspSolver().solve(p, d)
                start = greedy_solution_routes(p, asg, d)
                start_cost = solution_cost(p, start, asg, d)
                for name, routes in [
                    ("hill", HillClimber(seed, 300).run(p, start, asg, d, restarts=2)),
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

# ---------- 4. Stub signatures and input checks ----------
p, d = make(7, 5, veh=2, cap=2, seed=1)
asg = CspSolver().solve(p, d)
start = greedy_solution_routes(p, asg, d)

hc = HillClimber(seed=3, iterations=200)
out = hc.run(p, start, asg, d, restarts=3)
check(isinstance(out, list) and len(out) == 2, "HillClimber must return one route per vehicle")
check(set(hc.stats) == {"evaluations", "runtime"}, f"stats keys {set(hc.stats)}")
check(hc.stats["evaluations"] > 0, "no evaluations counted")
check(hc.run(p, start, asg, d, restarts=0) == start, "restarts=0 should return the start")

an = Annealer(seed=3, iterations=200)
out_a = an.run(p, start, asg, d, start_temp=100.0, cooling=0.95)
check(len(out_a) == 2 and set(an.stats) == {"evaluations", "runtime"}, "Annealer output/stats")
def as_keys(routes):
    return [[(e.kind, e.animal_id) for e in r] for r in routes]
check(as_keys(Annealer(3, 200).run(p, start, asg, d)) == as_keys(Annealer(3, 200).run(p, start, asg, d)),
      "Annealer not reproducible")
check(as_keys(HillClimber(3, 200).run(p, start, asg, d, restarts=2)) ==
      as_keys(HillClimber(3, 200).run(p, start, asg, d, restarts=2)), "HillClimber not reproducible")

bad = [[Event(DROP, 0), Event(RETURN)], start[1]]
for S in (HillClimber(1, 10), Annealer(1, 10)):
    try:
        S.run(p, bad, asg, d); check(False, "invalid initial routes accepted")
    except ValueError:
        pass
try:
    Annealer(1, 10).run(p, start, asg, d, cooling=1.5); check(False, "bad cooling accepted")
except ValueError:
    pass

# neighbour_routes never breaks the load rules
rng = random.Random(0)
cur = start
for _ in range(2000):
    cur = neighbour_routes(cur, p.vehicles, rng)
    if not all(is_valid_route(r, v.capacity) for v, r in zip(p.vehicles, cur)):
        check(False, "neighbour_routes broke load rules"); break

# Solution cost equals evaluate minus the overflow fee
sol = Solution(asg, start)
check(abs(solution_cost(p, start, asg, d)
          - (p.evaluate(sol, d).total - p.config.w_over * p.evaluate(sol, d).overflow_count)) < 1e-6,
      "solution_cost inconsistent with evaluate")

# optimize_routes entry points
for m in ("greedy", "hill", "anneal"):
    r = optimize_routes(p, asg, d, method=m, iterations=100, restarts=1)
    check(valid_solution(p, Solution(asg, r)), f"optimize_routes({m}) invalid")
_, st = optimize_routes_with_stats(p, asg, d, method="hill", iterations=100, restarts=1)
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
    r = optimize_routes(p, asg, d, method="hill", iterations=100, restarts=1)
    check(valid_solution(p, Solution(asg, r)), f"edge case failed: {label}")

p, d = make(5, 3, seed=0, w_dist=0, w_sev=0, w_over=0)
asg = CspSolver().solve(p, d)
check(valid_solution(p, Solution(asg, optimize_routes(p, asg, d, iterations=50, restarts=1))),
      "zero weights failed")

# ---------- 6. Runner ----------
runner = ExperimentRunner(iterations=200, restarts=2)
rows = runner.run([_config(map_size=5, num_animals=3), _config(map_size=7, num_animals=3)],
                  ["greedy+greedy", "csp+hill", "csp+anneal", "exact"], range(3))
check(len(runner.results) == len(rows) == 24, "runner did not store rows")
needed = {"map_size", "num_vehicles", "num_animals", "vehicle_capacity", "shelter_count",
          "w_dist", "w_sev", "w_over", "seed", "method", "distance", "severity_delay",
          "overflow_count", "total_cost", "runtime"}
check(needed <= set(rows[0]), f"missing row keys: {needed - set(rows[0])}")
for r in rows:
    if r["method"] == "exact":
        check(r["optimality_gap"] == 0.0, "exact gap not zero")
    else:
        check(r["optimality_gap"] >= -1e-9, "negative gap")
shelters = {r["map_size"]: r["shelter_count"] for r in rows}
check(shelters == {5: 2, 7: 2}, f"shelter_count {shelters}")
runner.save_csv(rows, "/home/claude/work/test_out/all.csv")
check(os.path.getsize("/home/claude/work/test_out/all.csv") > 500, "CSV too small")
try:
    ExperimentRunner().run([_config(map_size=5, num_animals=5)], ["exact"], range(1))
    check(False, "exact on 5 animals should be refused by the runner")
except ValueError:
    pass

print("\nFAILURES:", len(fails))
for f_ in fails[:20]:
    print(" -", f_)