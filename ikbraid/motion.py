"""Point to point move timing for a joint interpolated arm.

An industrial controller executing a joint move (MoveJ on a UR, PTP on a
KUKA) ramps every joint through a trapezoidal velocity profile and
synchronises them, so the move takes as long as its slowest joint. That makes
the travel cost between two task points a function of the joint
configurations chosen at each end, not of the Cartesian distance between
them.
"""

from __future__ import annotations

import numpy as np

from .kinematics import JOINT_AMAX, JOINT_VMAX


def joint_move_time(
    q_from: np.ndarray,
    q_to: np.ndarray,
    vmax: np.ndarray = JOINT_VMAX,
    amax: np.ndarray = JOINT_AMAX,
) -> float:
    """Seconds for a synchronised trapezoidal joint move between two poses."""
    delta = np.abs(np.asarray(q_to, dtype=float) - np.asarray(q_from, dtype=float))
    # Distance needed to reach cruise speed and ramp back down.
    ramp = vmax * vmax / amax
    trapezoid = delta / vmax + vmax / amax
    triangle = 2.0 * np.sqrt(np.maximum(delta, 0.0) / amax)
    per_joint = np.where(delta >= ramp, trapezoid, triangle)
    return float(np.max(per_joint))


def move_time_matrix(
    configs: np.ndarray,
    vmax: np.ndarray = JOINT_VMAX,
    amax: np.ndarray = JOINT_AMAX,
) -> np.ndarray:
    """All pairs move times for a stack of joint configurations.

    ``configs`` is (n, 6). The result is (n, n) with a zero diagonal.
    """
    configs = np.asarray(configs, dtype=float)
    delta = np.abs(configs[:, None, :] - configs[None, :, :])
    ramp = vmax * vmax / amax
    trapezoid = delta / vmax + vmax / amax
    triangle = 2.0 * np.sqrt(delta / amax)
    per_joint = np.where(delta >= ramp, trapezoid, triangle)
    times = per_joint.max(axis=2)
    np.fill_diagonal(times, 0.0)
    return times


def cartesian_distance_matrix(points: np.ndarray) -> np.ndarray:
    """Euclidean tool position distances, the proxy cost a planner sees."""
    points = np.asarray(points, dtype=float)
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff * diff).sum(axis=2))
