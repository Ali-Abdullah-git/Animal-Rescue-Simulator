# Animal Rescue Planner

A planner that decides which shelter each animal goes to and how vehicles collect and deliver them. The assignment and the routing are optimised separately. The code includes a distance layer, a CSP for shelter assignment, hill climbing and annealing for routing, an exact solver for a small map, experiment runners, and a visualizer.

## Requirements

- Python 3.10 or newer
- numpy
- matplotlib

Install the two packages once:

```bash
pip install numpy matplotlib
```

tkinter is used only to read the screen height for automatic window sizing. It ships with standard Python on Windows and macOS. If it is missing, the visualizer falls back to a fixed screen height.

## Project layout

| File | Purpose |
|---|---|
| `interfaces.py` | Core data types (`Config`, `Map`, `Shelter`, `Animal`, `Vehicle`, `Event`, `Problem`, `Solution`) and the cost functions. Frozen interface. |
| `maps.py` | Map templates: 5x5 (exact comparison), 25x25 and 30x30 (experiments and visualization). |
| `instance.py` | `generate_instance(config)` builds a random problem from a seed. |
| `distance.py` | A* search, the distance matrix, and the path matrix used by the visualizer. |
| `csp.py` | Shelter assignment as a constraint problem, plus the greedy baseline. |
| `search.py` | Route optimisation: hill climbing, annealing, and the starting routes. |
| `experiments.py` | Exact solver for the 5x5 map, experiment runner, and the seven experiment suites. |
| `visualize.py` | Map drawing and cell-by-cell animation of the vehicles. |
| `main.py` | Runs the full pipeline once and prints the results. |
| `test_all.py` | Test suite. |
| `results/` | CSV output written by `experiments.py`. |

## Quick start

From the project folder:

```bash
python main.py
python test_all.py
python visualize.py
```

## Running each part

### 1. Pipeline (`main.py`)

Runs one instance (5x5 map, 4 animals, 2 vehicles, seed 42) through assignment, routing and evaluation, and prints:

```
vehicles:       2
distance:       38.0
severity delay: 119.0
overflow count: 0
total cost:     157.0
```

The settings are in the `Config(...)` call inside `main()`. Edit them there to try other instances.

### 2. Tests (`test_all.py`)

```bash
python test_all.py
```

The run takes a few minutes, because it includes brute-force checks and annealing runs. The last line reads `FAILURES: 0` when everything passes. Otherwise the failing checks are listed.

A harmless warning about an animation being deleted without rendering may appear. The test creates the animation to check it, but does not render it.

### 3. Experiments (`experiments.py`)

```bash
python experiments.py
```

This runs all seven suites and writes one CSV per suite into `results/`. The run takes several minutes.

| Suite | Map | Compares |
|---|---|---|
| `assignment_greedy_vs_csp` | 5x5 and 25x25 | greedy and CSP assignment |
| `routing_hill_vs_anneal` | 5x5 and 25x25 | hill climbing and annealing |
| `severity_weight_on_off` | 25x25 | severity weight on and off |
| `weight_sensitivity_severity` | 25x25 | several severity weights |
| `vehicle_capacity_sweep` | 25x25 | vehicle capacity 1, 2, 3, 5 |
| `P2_one_vs_several_vehicles` | 25x25 | 1, 2 and 3 vehicles |
| `exact_optimality_gap` | 5x5 | heuristics against the exact optimum |

To run only some suites, call `run_suites` from Python:

```python
from experiments import run_suites
run_suites(["assignment_greedy_vs_csp"])
```

### 4. Visualizer (`visualize.py`)

```bash
python visualize.py
```

Opens a window with the map, the vehicle routes, and an animation that moves each vehicle one cell at a time. The right-hand panel shows the final statistics and a live status line.

Options:

| Option | Default | Meaning |
|---|---|---|
| `--map-size` | 25 | Map to use: 5, 25 or 30 |
| `--animals` | 6 | Number of animals |
| `--vehicles` | 2 | Number of vehicles |
| `--cell-size` | per map (see below) | Inches per map cell. Larger values give a bigger board. |
| `--no-paths` | off | Hide the full route lines |
| `--interval` | 150 | Milliseconds between animation frames |

Examples:

```bash
python visualize.py --map-size 5 --animals 4
python visualize.py --map-size 30 --cell-size 0.42
python visualize.py --no-paths --interval 250
```

Default cell sizes:

| Map | Default `--cell-size` (inches) |
|---|---|
| 5x5 | 1.2 |
| 25x25 | 0.5 |
| 30x30 | 0.42 |

If a board is taller than your screen, lower `--cell-size`. For other map sizes, the size is chosen automatically to fit the screen.

Icons: a blue star is the base, green houses are shelters, a purple house is the overflow site, coloured vans are vehicles, and paws are animals (dog, cat, bird). Light green cells are road, light brown cells are rough road, and black cells are walls.

## Configuration

`Config` in `interfaces.py` holds the settings for a run.

| Setting | Default | Meaning |
|---|---|---|
| `map_size` | 5 | 5, 25 or 30 |
| `num_animals` | 4 | Animals that need a shelter |
| `num_vehicles` | 1 | Vehicles |
| `vehicle_capacity` | 5 | Animals a vehicle can carry at once |
| `w_dist` | 1.0 | Weight on total distance |
| `w_sev` | 1.0 | Weight on severity delay |
| `w_over` | 1000.0 | Fee for each animal sent to the overflow site |
| `pickup_time`, `drop_time` | 1.0 | Service time per pickup and drop |
| `start_temp`, `end_temp` | 100.0, 1.0 | Annealing temperature range |
| `restarts` | 10 | Hill-climbing restarts |
| `perturb_moves` | 5 | Random moves used to start each restart |
| `seed` | 42 | Random seed. The same seed gives the same instance. |

Rough road costs 3.0 to enter. This value is fixed in `interfaces.py` as `ROUGH_COST`.

## Limits to be aware of

- The exact solver runs only on the 5x5 map, and only for up to 6 animals. Larger instances are refused. The experiment runner enforces this.
- The heuristics are compared against the exact optimum only on the 5x5 map. On the larger maps, they are checked for validity and for never being worse than the starting solution.
- The shelter assignment minimises overflow and then map distance from each animal to its shelter. It does not consider routing or severity, so a good assignment under this objective is not always the best for total cost. This is intentional and is measured in the experiments.

## Output files

- `results/*.csv` is written by `experiments.py`. Each row is one method on one instance, with distance, severity delay, overflow count, total cost, runtime, and optimality gap where available.
- The visualizer writes no files. It only shows a window.
