"""Tour planners for the coupled task ordering and configuration problem.

Four planners share one cost model, the synchronised joint move time:

``greedy_plan``     geometric nearest neighbour order, nearest configuration.
``decoupled_plan``  optimal Cartesian tour, then optimal configurations on it.
``exact_plan``      optimal over orders and configurations jointly (GTSP).
``braid_plan``      alternating local search, for point counts beyond exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instances import Instance
from .motion import cartesian_distance_matrix, move_time_matrix

HOME = 0


@dataclass
class Plan:
    """A planned cycle: task point order, chosen configurations, seconds."""

    method: str
    order: list[int]
    nodes: list[int]
    seconds: float


def build_nodes(instance: Instance):
    """Flatten an instance into a node table with the home node at index 0.

    Returns ``(configs, cluster_nodes, cluster_of)`` where ``configs`` is
    (1 + total branches, 6), ``cluster_nodes[c]`` lists the node indices of
    task point ``c``, and ``cluster_of`` maps a node index to its task point.
    """
    configs = [instance.home_q]
    cluster_nodes = []
    cluster_of = [-1]
    for c, branch in enumerate(instance.branches):
        idx = []
        for q in branch:
            idx.append(len(configs))
            configs.append(q)
            cluster_of.append(c)
        cluster_nodes.append(np.array(idx, dtype=np.int64))
    return np.stack(configs), cluster_nodes, np.array(cluster_of, dtype=np.int64)


def plan_seconds(dist: np.ndarray, nodes: list[int]) -> float:
    """Cycle time for a node sequence that leaves and returns to home."""
    walk = [HOME, *nodes, HOME]
    return float(sum(dist[a, b] for a, b in zip(walk, walk[1:])))


def held_karp(dist: np.ndarray, start: int = 0) -> list[int]:
    """Exact shortest closed tour over every index of ``dist``."""
    n = dist.shape[0]
    others = np.array([i for i in range(n) if i != start])
    m = others.size
    if m == 0:
        return []
    size = 1 << m
    dp = np.full((size, m), np.inf)
    par = np.full((size, m), -1, dtype=np.int32)
    for j in range(m):
        dp[1 << j, j] = dist[start, others[j]]
    for mask in range(size):
        row = dp[mask]
        live = np.flatnonzero(np.isfinite(row))
        if live.size == 0:
            continue
        for j in range(m):
            if mask & (1 << j):
                continue
            costs = row[live] + dist[others[live], others[j]]
            k = int(np.argmin(costs))
            target = mask | (1 << j)
            if costs[k] < dp[target, j]:
                dp[target, j] = costs[k]
                par[target, j] = live[k]
    full = size - 1
    j = int(np.argmin(dp[full] + dist[others, start]))
    order = []
    mask = full
    while j >= 0:
        order.append(int(others[j]))
        prev = int(par[mask, j])
        mask ^= 1 << j
        j = prev
    order.reverse()
    return order


def branch_viterbi(dist: np.ndarray, cluster_nodes, order: list[int]):
    """Optimal configurations for a fixed task point order.

    A forward dynamic program over the branches of each task point. Exact for
    the order it is given, which is precisely why solving the order first and
    the configurations second is not enough.
    """
    first = cluster_nodes[order[0]]
    cost = dist[HOME, first].copy()
    paths = [[int(n)] for n in first]
    for c in order[1:]:
        nodes = cluster_nodes[c]
        prev_nodes = np.array([p[-1] for p in paths], dtype=np.int64)
        step = cost[:, None] + dist[np.ix_(prev_nodes, nodes)]
        src = np.argmin(step, axis=0)
        cost = step[src, np.arange(nodes.size)]
        paths = [paths[int(s)] + [int(n)] for s, n in zip(src, nodes)]
    final = np.array([p[-1] for p in paths], dtype=np.int64)
    total = cost + dist[final, HOME]
    best = int(np.argmin(total))
    return float(total[best]), paths[best]


def viterbi_cost(dist: np.ndarray, cluster_nodes, order: list[int]) -> float:
    """Cost only version of ``branch_viterbi``, for use inside a search loop.

    Skips the path bookkeeping, which dominates when thousands of candidate
    orders are scored per second.
    """
    nodes = cluster_nodes[order[0]]
    cost = dist[HOME, nodes]
    for c in order[1:]:
        nxt = cluster_nodes[c]
        cost = (cost[:, None] + dist[np.ix_(nodes, nxt)]).min(axis=0)
        nodes = nxt
    return float((cost + dist[nodes, HOME]).min())


def greedy_plan(instance: Instance) -> Plan:
    """What a hand taught cell does: geometric order, nearest configuration."""
    configs, cluster_nodes, _ = build_nodes(instance)
    dist = move_time_matrix(configs)
    positions = np.vstack([np.zeros(3), instance.points])
    geo = cartesian_distance_matrix(positions)
    unvisited = set(range(1, positions.shape[0]))
    order: list[int] = []
    current = 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: geo[current, j])
        unvisited.remove(nxt)
        order.append(nxt - 1)
        current = nxt
    nodes: list[int] = []
    cur_node = HOME
    for c in order:
        candidates = cluster_nodes[c]
        pick = int(candidates[int(np.argmin(dist[cur_node, candidates]))])
        nodes.append(pick)
        cur_node = pick
    return Plan("greedy", order, nodes, plan_seconds(dist, nodes))


def decoupled_plan(instance: Instance) -> Plan:
    """Optimal Cartesian tour first, optimal configurations second."""
    configs, cluster_nodes, _ = build_nodes(instance)
    dist = move_time_matrix(configs)
    positions = np.vstack([np.zeros(3), instance.points])
    order = [i - 1 for i in held_karp(cartesian_distance_matrix(positions))]
    seconds, nodes = branch_viterbi(dist, cluster_nodes, order)
    return Plan("decoupled", order, nodes, seconds)


def exact_plan(instance: Instance) -> Plan:
    """Jointly optimal order and configurations by a generalised TSP program.

    State is (set of visited task points, current node). Every branch of a
    task point is its own state, so the configuration decision is taken
    inside the ordering search rather than after it has been frozen.
    """
    configs, cluster_nodes, cluster_of = build_nodes(instance)
    dist = move_time_matrix(configs)
    n_clusters = len(cluster_nodes)
    n_nodes = configs.shape[0]
    size = 1 << n_clusters
    dp = np.full((size, n_nodes), np.inf)
    par = np.full((size, n_nodes), -1, dtype=np.int32)
    for c, nodes in enumerate(cluster_nodes):
        dp[1 << c, nodes] = dist[HOME, nodes]
        par[1 << c, nodes] = HOME
    arange = np.arange(n_nodes)
    for mask in range(1, size):
        row = dp[mask]
        if not np.isfinite(row).any():
            continue
        cand = row[:, None] + dist
        src = np.argmin(cand, axis=0)
        val = cand[src, arange]
        for c in range(n_clusters):
            if mask & (1 << c):
                continue
            target = mask | (1 << c)
            nodes = cluster_nodes[c]
            better = nodes[val[nodes] < dp[target, nodes]]
            if better.size:
                dp[target, better] = val[better]
                par[target, better] = src[better]
    full = size - 1
    closing = dp[full] + dist[:, HOME]
    node = int(np.argmin(closing))
    seconds = float(closing[node])
    nodes_rev: list[int] = []
    mask = full
    while node != HOME:
        nodes_rev.append(node)
        prev = int(par[mask, node])
        mask ^= 1 << int(cluster_of[node])
        node = prev
    nodes = list(reversed(nodes_rev))
    order = [int(cluster_of[n]) for n in nodes]
    return Plan("exact", order, nodes, seconds)


def _descend(dist, cluster_nodes, order, best, max_rounds):
    """2-opt plus segment relocation, each move scored after reselection."""
    n = len(order)
    for _ in range(max_rounds):
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                trial = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                seconds = viterbi_cost(dist, cluster_nodes, trial)
                if seconds < best - 1e-12:
                    order, best = trial, seconds
                    improved = True
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                rest = order[:i] + order[i + 1 :]
                trial = rest[:j] + [order[i]] + rest[j:]
                seconds = viterbi_cost(dist, cluster_nodes, trial)
                if seconds < best - 1e-12:
                    order, best = trial, seconds
                    improved = True
        if not improved:
            break
    return order, best


def _double_bridge(order, rng):
    """The classic four opt kick that 2-opt cannot undo in one move."""
    n = len(order)
    if n < 8:
        cut = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
        a, b = int(cut[0]), int(cut[1])
        return order[:a] + order[b:] + order[a:b]
    cuts = sorted(rng.choice(np.arange(1, n), size=3, replace=False))
    a, b, c = (int(x) for x in cuts)
    return order[:a] + order[b:c] + order[a:b] + order[c:]


def braid_plan(
    instance: Instance,
    max_rounds: int = 40,
    kicks: int = 24,
    seed: int = 7,
) -> Plan:
    """Iterated local search over orders with exact configuration reselection.

    Reaches point counts the exact program cannot, and keeps the two
    decisions coupled: every candidate order is scored after re-optimising
    the configurations along it, not before. Double bridge kicks escape the
    2-opt local optima that a single descent settles into.
    """
    configs, cluster_nodes, _ = build_nodes(instance)
    dist = move_time_matrix(configs)
    start = decoupled_plan(instance)
    order, best = _descend(
        dist, cluster_nodes, list(start.order), start.seconds, max_rounds
    )
    rng = np.random.default_rng(seed)
    for _ in range(kicks):
        kicked = _double_bridge(list(order), rng)
        seeded = viterbi_cost(dist, cluster_nodes, kicked)
        trial_order, trial_best = _descend(
            dist, cluster_nodes, kicked, seeded, max_rounds
        )
        if trial_best < best - 1e-12:
            order, best = trial_order, trial_best
    seconds, nodes = branch_viterbi(dist, cluster_nodes, order)
    assert abs(seconds - best) < 1e-9
    return Plan("braid", order, nodes, seconds)
