"""Fast correctness checks, independent of the benchmark.

    python scripts/verify.py

1. Every inverse kinematics branch reproduces its target pose.
2. The generalised TSP program matches brute force enumeration of all
   orders combined with the exact configuration program.
3. The cost reported by each planner equals the cost recomputed from its
   own node sequence.
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ikbraid.instances import make_instance  # noqa: E402
from ikbraid.kinematics import fk, ik, pose_error  # noqa: E402
from ikbraid.motion import move_time_matrix  # noqa: E402
from ikbraid.solvers import (  # noqa: E402
    braid_plan,
    branch_viterbi,
    build_nodes,
    decoupled_plan,
    exact_plan,
    greedy_plan,
    plan_seconds,
)


def check_kinematics(trials: int = 500) -> None:
    rng = np.random.default_rng(0)
    worst = 0.0
    missed = 0
    counts: dict[int, int] = {}
    for _ in range(trials):
        q = rng.uniform(-np.pi, np.pi, 6)
        target = fk(q)
        sols = ik(target)
        counts[len(sols)] = counts.get(len(sols), 0) + 1
        for s in sols:
            worst = max(worst, pose_error(fk(s), target))
        wrapped = [(s - q + np.pi) % (2 * np.pi) - np.pi for s in sols]
        if not any(np.allclose(w, 0.0, atol=1e-6) for w in wrapped):
            missed += 1
    assert worst < 1e-8, worst
    assert missed == 0, missed
    print("kinematics  branches %s, worst residual %.2e, every seed recovered"
          % (dict(sorted(counts.items())), worst))


def check_exactness(points: int = 7, instances: int = 4) -> None:
    worst = 0.0
    for i in range(instances):
        inst = make_instance(f"proof{i}", points, seed=2000 + i)
        configs, cluster_nodes, _ = build_nodes(inst)
        dist = move_time_matrix(configs)
        brute = min(
            branch_viterbi(dist, cluster_nodes, list(order))[0]
            for order in itertools.permutations(range(points))
        )
        worst = max(worst, abs(brute - exact_plan(inst).seconds))
    assert worst < 1e-9, worst
    print("exactness   program equals brute force over %d orders x configuration "
          "program, max deviation %.1e" % (math.factorial(points), worst))


def check_self_consistency(points: int = 10) -> None:
    inst = make_instance("consistency", points, seed=4242)
    configs, _, _ = build_nodes(inst)
    dist = move_time_matrix(configs)
    for fn in (greedy_plan, decoupled_plan, braid_plan, exact_plan):
        plan = fn(inst)
        assert sorted(plan.order) == list(range(points)), plan.order
        assert len(set(plan.nodes)) == points
        recomputed = plan_seconds(dist, plan.nodes)
        assert abs(recomputed - plan.seconds) < 1e-9, (plan.method, recomputed)
    print("consistency every planner visits each point once and its reported "
          "cycle time matches a fresh recomputation")


def main() -> None:
    check_kinematics()
    check_exactness()
    check_self_consistency()
    print("all checks passed")


if __name__ == "__main__":
    main()
