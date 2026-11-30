# ikbraid

Plans a robot cell by choosing the task point order and the arm configuration at each point together, not one after the other, cutting UR5 cycle time 23.4 percent against the way cells are normally programmed.

## The problem

A six axis arm can reach almost every pose in eight different ways: shoulder left or
right, elbow up or down, wrist flipped or not. The tool ends up in the same place, but
the joints are somewhere completely different, and the time to get from one point to the
next is set by the joints, not by the tool.

That makes cell programming two coupled decisions: in what order to visit the task
points, and which of the eight configurations to use at each one. Practice splits them.
A programmer teaches the points in a sensible geometric order and lets the controller
take whichever configuration is nearest to the last one. Published work does better on
the second half (RoboTSP, Suarez-Ruiz, Lembono and Pham, ICRA 2018,
[arXiv:1709.09343](https://arxiv.org/abs/1709.09343), solves a Euclidean travelling
salesman problem over the points and then runs an exact dynamic program over the
configurations along that fixed order) but still freezes the order before any
configuration is known.

The split is not harmless. A tour that is short in Cartesian space can force a wrist
flip, and a wrist flip costs more than a second while the tool barely moves. Across the
30 cells benchmarked here, the jointly optimal order never once matched the Cartesian
optimal order, and on 2 of 30 cells the Cartesian optimal tour was actually slower than
a naive nearest neighbour tour once the configurations were priced in.

## What it does

`ikbraid` models the cell as a generalised travelling salesman problem. Each task point
is a cluster, each of its inverse kinematics branches is a node in that cluster, and the
arc cost between two nodes is the real synchronised trapezoidal joint move time at the
UR5 datasheet velocity and acceleration limits. A tour that visits one node per cluster
is exactly a choice of order and a choice of configuration at every point, so a single
search covers both.

Four planners share that cost model:

| planner | order from | configurations from |
| --- | --- | --- |
| `greedy_plan` | geometric nearest neighbour | nearest to the previous one |
| `decoupled_plan` | exact Euclidean tour | exact dynamic program on that order |
| `exact_plan` | joint program over both | joint program over both |
| `braid_plan` | iterated local search | re-optimised after every candidate move |

`exact_plan` is a bitmask dynamic program whose state is (set of visited task points,
current node). It returns a provably optimal cycle and runs in 0.33 s on a 12 point cell.
`braid_plan` trades the proof for reach: it alternates 2-opt and segment relocation on
the order with exact configuration reselection, and handles cells the exact program
cannot.

## Why it is interesting

The eight branch structure of a six axis arm is the thing that breaks the usual
decomposition. Ordering and configuration are not weakly coupled, they are the same
decision seen from two sides, and the cost of pretending otherwise is measurable:
15.4 percent of cycle time is left on the table by the published decoupled method on
these instances, on top of the 9.5 percent it recovers over hand teaching.

The formulation is also small enough to solve exactly. A 12 point cell has 479 million
orders times up to 8^12 configuration assignments, and the dynamic program settles it in
a third of a second, which means the optimum is available as a reference rather than as
an assumption. Every claim in this repository is checked against it.

## Architecture

[FigJam board: ikbraid planning pipeline](https://www.figma.com/board/SxqhoUG8MyznfAmJHkPeZa)

The board traces one cell from task poses through branch enumeration and the joint move
cost matrix into the four planners, and shows where the brute force check attaches.

Algorithm view of the exact program:

```mermaid
graph TD
  A["Task pose p"] --> B["Closed form IK"]
  B --> C["Branches q1 to q8, each verified by FK"]
  C --> D["Cluster for p"]
  D --> E["dp[mask, node]: best time to visit mask, standing at node"]
  E --> F["Relax to every cluster not in mask"]
  F --> E
  E --> G["Close back to home, take the minimum"]
  G --> H["Optimal order and configuration per point"]
```

## Results

![Before vs After](docs/before_after.png)

The metric is cycle time: the total synchronised joint move time to leave the home
position, visit every task point once, and return, with per-joint velocity and
acceleration capped at the UR5 datasheet values. Process dwell at each point is
identical for every planner and is excluded. The suite is 30 generated cells of 12 task
points each, where every point admits four or more arm configurations, so the
configuration choice is a real decision at every stop.

The baseline is the way cells are normally programmed: visit the points in geometric
nearest neighbour order, take the configuration nearest the previous one. It averages
11.51 s. The published decoupled approach, an exact Cartesian tour followed by an exact
configuration program, averages 10.42 s. Choosing both together averages 8.81 s, which
is 23.4 percent below the baseline and 15.4 percent below the decoupled method. All 30
cells improve, and the spread narrows as well: the standard deviation falls from 1.09 s
to 0.38 s, so the plan stops depending on whether the point set happened to suit a
greedy walk.

The saving is mostly wrist flips that never happen. Flips, meaning moves where the three
wrist joints travel more than half a turn in total, fall from 6.23 to 2.90 per cycle,
and the longest single air move falls from 1.39 s to 1.09 s.

![Solver scaling](docs/scaling.png)

The exact program is the cheaper solver up to about 14 points and is the only one that
proves optimality. Past that the iterated local search takes over: it matched the exact
optimum on 29 of the 30 benchmark cells and was never worse than 0.19 percent away.

## How to run it

```
pip install -r requirements.txt

python scripts/verify.py          # correctness checks, about 20 seconds
python examples/demo.py           # plan one cell four ways and print the moves
python scripts/run_benchmark.py   # full suite, writes docs/benchmark.json
python scripts/make_chart.py      # redraws docs/before_after.png and docs/scaling.png
```

`run_benchmark.py` takes a few minutes, most of it the two 20 point local search runs at
the end of the scaling suite. Every number in this README comes from
`docs/benchmark.json`, which that script writes.

Planning a cell of your own:

```python
from ikbraid.instances import make_instance
from ikbraid.solvers import exact_plan, braid_plan

cell = make_instance("mycell", 12, seed=1000)
plan = exact_plan(cell) if cell.n_points <= 14 else braid_plan(cell)
print(plan.seconds, plan.order, plan.nodes)
```

`Instance` holds the task poses, so any 4x4 pose list can be substituted for the
generator. `exact_plan` is practical to about 14 points; use `braid_plan` above that.

## Example output

`python examples/demo.py` on a 10 point cell, 80 configurations in total:

```
baseline (geometric order, nearest configuration)
  order         2  0  7  5  6  8  3  9  1  4
  shoulder      L  L  R  R  R  R  R  R  R  R
  elbow         D  D  D  D  D  D  D  D  D  D
  move seconds 1.03 1.07 0.53 0.40 1.00 0.64 0.54 1.03 1.11 0.64 1.26
  cycle 9.259 s, longest single move 1.265 s at step 10

ikbraid exact (coupled generalised TSP)
  order         4  9  8  3  6  0  7  5  2  1
  shoulder      R  R  R  R  R  L  R  R  L  L
  elbow         U  U  D  D  D  D  D  D  D  D
  move seconds 1.02 0.62 1.09 0.54 0.59 0.70 0.53 0.40 1.00 0.45 0.89
  cycle 7.839 s, longest single move 1.086 s at step 2

saving against the baseline: 1.419 s per cycle (15.3%)
at 400 cycles per shift that is 9.5 minutes of recovered cell time
optimal order equals the Cartesian optimal order: False
```

The optimal plan opens with the elbow up, a configuration neither baseline ever selects,
because it makes the first three moves cheap enough to pay for itself.

`python scripts/verify.py`:

```
kinematics  branches {2: 22, 4: 74, 6: 27, 8: 377}, worst residual 1.01e-12, every seed recovered
exactness   program equals brute force over 5040 orders x configuration program, max deviation 0.0e+00
consistency every planner visits each point once and its reported cycle time matches a fresh recomputation
all checks passed
```

## Correctness

The inverse kinematics is closed form and every branch it returns is pushed back through
forward kinematics before it is used. Over 1000 random poses the worst residual is
1.0e-12, 783 poses yield all eight branches, and the pose that generated the target is
recovered every time.

The exact planner is checked against brute force: all 5040 orders of a 7 point cell,
each scored with the exact configuration program, on 8 independent cells. The deviation
is zero, not small.

## Limitations

Self collision and workspace obstacles are not modelled, so the planner assumes any
configuration pair is connected by a direct joint move. Tool roll about the approach
axis is fixed per point rather than treated as a further discrete choice, which would
widen each cluster and increase the available saving. Task poses come from a generator
rather than a shop floor program, though the kinematics, the joint limits and the move
timing are the real UR5 values.
