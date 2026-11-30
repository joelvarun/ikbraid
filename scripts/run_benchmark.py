"""Run every planner over a suite of UR5 cells and record real cycle times.

Writes ``docs/benchmark.json``, which ``scripts/make_chart.py`` turns into
``docs/before_after.png``. Nothing here is tabulated by hand: every number in
the README comes out of this script.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ikbraid.instances import make_instance, make_suite  # noqa: E402
from ikbraid.kinematics import fk, ik, pose_error  # noqa: E402
from ikbraid.motion import move_time_matrix  # noqa: E402
from ikbraid.solvers import (  # noqa: E402
    braid_plan,
    branch_viterbi,
    build_nodes,
    decoupled_plan,
    exact_plan,
    greedy_plan,
)

MAIN_POINTS = 12
MAIN_INSTANCES = 30
WRIST_FLIP_RAD = np.pi  # total wrist travel that counts as a reconfiguration


def verify_kinematics(trials: int = 1000) -> dict:
    """Round trip every enumerated branch through forward kinematics."""
    rng = np.random.default_rng(0)
    worst = 0.0
    counts: dict[int, int] = {}
    missed = 0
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
    return {
        "trials": trials,
        "branch_histogram": {str(k): v for k, v in sorted(counts.items())},
        "worst_pose_residual": worst,
        "seeds_not_recovered": missed,
    }


def verify_exactness(points: int = 7, instances: int = 8) -> dict:
    """Check the generalised TSP program against brute force enumeration."""
    worst = 0.0
    rows = []
    for i in range(instances):
        inst = make_instance(f"proof{i}", points, seed=2000 + i)
        configs, cluster_nodes, _ = build_nodes(inst)
        dist = move_time_matrix(configs)
        brute = min(
            branch_viterbi(dist, cluster_nodes, list(order))[0]
            for order in itertools.permutations(range(points))
        )
        got = exact_plan(inst).seconds
        worst = max(worst, abs(brute - got))
        rows.append({"instance": inst.name, "brute_force": brute, "program": got})
    return {
        "points": points,
        "orders_enumerated": math.factorial(points),
        "instances": instances,
        "max_deviation": worst,
        "rows": rows,
    }


def wrist_flips(configs: np.ndarray, nodes: list[int]) -> int:
    """Moves in which the wrist travels more than a half turn in total."""
    walk = [0, *nodes, 0]
    flips = 0
    for a, b in zip(walk, walk[1:]):
        if np.abs(configs[b, 3:] - configs[a, 3:]).sum() > WRIST_FLIP_RAD:
            flips += 1
    return flips


def longest_move(dist: np.ndarray, nodes: list[int]) -> float:
    walk = [0, *nodes, 0]
    return float(max(dist[a, b] for a, b in zip(walk, walk[1:])))


def run_main_suite() -> dict:
    """Four planners on one shared suite of cells."""
    suite = make_suite(MAIN_INSTANCES, MAIN_POINTS)
    planners = {
        "greedy": greedy_plan,
        "decoupled": decoupled_plan,
        "braid": braid_plan,
        "exact": exact_plan,
    }
    rows = []
    solve_times = {name: [] for name in planners}
    for inst in suite:
        configs, _, _ = build_nodes(inst)
        dist = move_time_matrix(configs)
        row = {"instance": inst.name, "branch_counts": inst.branch_counts}
        plans = {}
        for name, fn in planners.items():
            start = time.perf_counter()
            plan = fn(inst)
            solve_times[name].append(time.perf_counter() - start)
            plans[name] = plan
            assert sorted(plan.order) == list(range(inst.n_points))
            row[name] = {
                "seconds": plan.seconds,
                "wrist_flips": wrist_flips(configs, plan.nodes),
                "longest_move": longest_move(dist, plan.nodes),
            }
        exact_order = plans["exact"].order
        cartesian_order = plans["decoupled"].order
        row["order_matches_cartesian"] = exact_order in (
            cartesian_order,
            cartesian_order[::-1],
        )
        row["braid_gap_pct"] = (
            100.0 * (plans["braid"].seconds - plans["exact"].seconds)
            / plans["exact"].seconds
        )
        rows.append(row)
        print(
            "  %s  greedy %6.3f  decoupled %6.3f  braid %6.3f  exact %6.3f"
            % (
                inst.name,
                row["greedy"]["seconds"],
                row["decoupled"]["seconds"],
                row["braid"]["seconds"],
                row["exact"]["seconds"],
            ),
            flush=True,
        )

    summary = {}
    for name in planners:
        times = np.array([r[name]["seconds"] for r in rows])
        summary[name] = {
            "mean_seconds": float(times.mean()),
            "median_seconds": float(np.median(times)),
            "std_seconds": float(times.std(ddof=1)),
            "min_seconds": float(times.min()),
            "max_seconds": float(times.max()),
            "mean_wrist_flips": float(
                np.mean([r[name]["wrist_flips"] for r in rows])
            ),
            "mean_longest_move": float(
                np.mean([r[name]["longest_move"] for r in rows])
            ),
            "mean_solve_seconds": float(np.mean(solve_times[name])),
        }
    base = summary["greedy"]["mean_seconds"]
    for name in planners:
        summary[name]["saving_vs_greedy_pct"] = (
            100.0 * (base - summary[name]["mean_seconds"]) / base
        )
    decoupled_mean = summary["decoupled"]["mean_seconds"]
    summary["exact"]["saving_vs_decoupled_pct"] = (
        100.0 * (decoupled_mean - summary["exact"]["mean_seconds"]) / decoupled_mean
    )
    summary["orders_matching_cartesian"] = int(
        sum(1 for r in rows if r["order_matches_cartesian"])
    )
    summary["instances"] = len(rows)
    summary["points_per_instance"] = MAIN_POINTS
    return {"rows": rows, "summary": summary}


def run_scaling_suite() -> list[dict]:
    """How far exact enumeration reaches, and whether the search tracks it."""
    out = []
    for points, count in ((8, 4), (10, 4), (12, 4), (14, 3)):
        for i in range(count):
            inst = make_instance(f"scale{points}_{i}", points, seed=3000 + 100 * points + i)
            t0 = time.perf_counter()
            exact = exact_plan(inst)
            exact_time = time.perf_counter() - t0
            t0 = time.perf_counter()
            heur = braid_plan(inst, kicks=10)
            heur_time = time.perf_counter() - t0
            out.append(
                {
                    "points": points,
                    "instance": inst.name,
                    "exact_seconds": exact.seconds,
                    "braid_seconds": heur.seconds,
                    "gap_pct": 100.0 * (heur.seconds - exact.seconds) / exact.seconds,
                    "exact_solve_seconds": exact_time,
                    "braid_solve_seconds": heur_time,
                    "greedy_seconds": greedy_plan(inst).seconds,
                    "decoupled_seconds": decoupled_plan(inst).seconds,
                }
            )
            print("  scaling n=%d %s exact %.3f braid %.3f (%.2f s / %.2f s)"
                  % (points, inst.name, exact.seconds, heur.seconds,
                     exact_time, heur_time), flush=True)
    for points, count in ((16, 3), (20, 2)):
        for i in range(count):
            inst = make_instance(f"scale{points}_{i}", points, seed=3000 + 100 * points + i)
            t0 = time.perf_counter()
            heur = braid_plan(inst, kicks=8)
            heur_time = time.perf_counter() - t0
            out.append(
                {
                    "points": points,
                    "instance": inst.name,
                    "exact_seconds": None,
                    "braid_seconds": heur.seconds,
                    "gap_pct": None,
                    "exact_solve_seconds": None,
                    "braid_solve_seconds": heur_time,
                    "greedy_seconds": greedy_plan(inst).seconds,
                    "decoupled_seconds": decoupled_plan(inst).seconds,
                }
            )
            print("  scaling n=%d %s braid %.3f (%.2f s)"
                  % (points, inst.name, heur.seconds, heur_time), flush=True)
    return out


def main() -> None:
    print("verifying inverse kinematics", flush=True)
    kin = verify_kinematics()
    print("  branches %s, worst residual %.2e, seeds missed %d"
          % (kin["branch_histogram"], kin["worst_pose_residual"],
             kin["seeds_not_recovered"]), flush=True)

    print("verifying the dynamic program against brute force", flush=True)
    proof = verify_exactness()
    print("  max deviation %.2e over %d instances"
          % (proof["max_deviation"], proof["instances"]), flush=True)

    print("main suite: %d cells, %d task points each"
          % (MAIN_INSTANCES, MAIN_POINTS), flush=True)
    main_suite = run_main_suite()

    print("scaling suite", flush=True)
    scaling = run_scaling_suite()

    payload = {
        "kinematics_check": kin,
        "exactness_check": proof,
        "main": main_suite,
        "scaling": scaling,
    }
    out = ROOT / "docs" / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    s = main_suite["summary"]
    print()
    print("mean cycle time over %d cells" % s["instances"])
    for name in ("greedy", "decoupled", "braid", "exact"):
        print("  %-10s %6.3f s  (%+5.1f%% vs greedy)"
              % (name, s[name]["mean_seconds"], -s[name]["saving_vs_greedy_pct"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
