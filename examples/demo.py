"""Plan one UR5 cell four ways and print where the time goes.

    python examples/demo.py

Prints the task point order, the arm configuration chosen at each point, the
per-move times, and the single move where each baseline loses the most time.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ikbraid.instances import make_instance  # noqa: E402
from ikbraid.motion import move_time_matrix  # noqa: E402
from ikbraid.solvers import (  # noqa: E402
    braid_plan,
    build_nodes,
    decoupled_plan,
    exact_plan,
    greedy_plan,
)

POINTS = 10
SEED = 1000


def describe(plan, configs, dist) -> None:
    walk = [0, *plan.nodes, 0]
    times = [dist[a, b] for a, b in zip(walk, walk[1:])]
    print("  order        %s" % " ".join("%2d" % c for c in plan.order))
    print("  shoulder     %s" % " ".join(
        "%2s" % ("L" if configs[n][0] > 0 else "R") for n in plan.nodes))
    print("  elbow        %s" % " ".join(
        "%2s" % ("U" if configs[n][2] > 0 else "D") for n in plan.nodes))
    print("  wrist5       %s" % " ".join(
        "%2s" % ("+" if configs[n][4] > 0 else "-") for n in plan.nodes))
    print("  move seconds %s" % " ".join("%4.2f" % t for t in times))
    worst = int(np.argmax(times))
    print("  cycle %.3f s, longest single move %.3f s at step %d"
          % (plan.seconds, times[worst], worst))


def main() -> None:
    instance = make_instance("demo", POINTS, seed=SEED)
    configs, cluster_nodes, _ = build_nodes(instance)
    dist = move_time_matrix(configs)
    total_nodes = sum(instance.branch_counts)
    print("cell: %d task points, %d arm configurations in total (%s per point)"
          % (POINTS, total_nodes, "/".join(str(c) for c in instance.branch_counts)))
    print("search space: %d orders x up to 8^%d configuration choices"
          % (math.factorial(POINTS), POINTS))
    print()

    plans = {}
    for name, fn in (
        ("baseline (geometric order, nearest configuration)", greedy_plan),
        ("decoupled (optimal Cartesian tour, then configurations)", decoupled_plan),
        ("ikbraid search (iterated local search)", braid_plan),
        ("ikbraid exact (coupled generalised TSP)", exact_plan),
    ):
        plan = fn(instance)
        plans[plan.method] = plan
        print(name)
        describe(plan, configs, dist)
        print()

    base = plans["greedy"].seconds
    best = plans["exact"].seconds
    print("saving against the baseline: %.3f s per cycle (%.1f%%)"
          % (base - best, 100.0 * (base - best) / base))
    print("at 400 cycles per shift that is %.1f minutes of recovered cell time"
          % (400.0 * (base - best) / 60.0))
    same = plans["exact"].order in (
        plans["decoupled"].order,
        plans["decoupled"].order[::-1],
    )
    print("optimal order equals the Cartesian optimal order: %s" % same)


if __name__ == "__main__":
    main()
