"""Synthetic but geometrically faithful task point sets for a UR5 cell.

Each instance is a set of tool poses on a work surface in front of the robot,
of the kind a drilling, riveting, dispensing or inspection program visits.
Poses are kept only when the closed form inverse kinematics admits at least
``min_branches`` distinct arm configurations, because those are the points
where the configuration choice is an actual decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import fk, ik

# A conventional UR5 teach position: arm folded up over the base.
HOME_Q = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0, 0.0])


@dataclass
class Instance:
    """A task point set with its enumerated arm configurations."""

    name: str
    poses: list[np.ndarray]
    points: np.ndarray
    branches: list[np.ndarray]
    home_q: np.ndarray = field(default_factory=lambda: HOME_Q.copy())

    @property
    def n_points(self) -> int:
        return len(self.poses)

    @property
    def branch_counts(self) -> list[int]:
        return [len(b) for b in self.branches]


def _pose_from_approach(position, approach, roll: float) -> np.ndarray:
    """Build a tool pose whose z axis points along ``approach``."""
    z_axis = np.asarray(approach, dtype=float)
    z_axis = z_axis / np.linalg.norm(z_axis)
    seed = np.array([0.0, 0.0, 1.0])
    if abs(float(z_axis @ seed)) > 0.95:
        seed = np.array([1.0, 0.0, 0.0])
    x_axis = seed - float(seed @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    cr, sr = np.cos(roll), np.sin(roll)
    rolled_x = cr * x_axis + sr * y_axis
    rolled_y = np.cross(z_axis, rolled_x)
    pose = np.eye(4)
    pose[:3, 0] = rolled_x
    pose[:3, 1] = rolled_y
    pose[:3, 2] = z_axis
    pose[:3, 3] = np.asarray(position, dtype=float)
    return pose


def make_instance(
    name: str,
    n_points: int,
    seed: int,
    min_branches: int = 4,
    radius_range: tuple[float, float] = (0.34, 0.62),
    height_range: tuple[float, float] = (0.06, 0.52),
    azimuth_deg: float = 115.0,
) -> Instance:
    """Sample ``n_points`` reachable, multi-configuration task poses."""
    rng = np.random.default_rng(seed)
    poses: list[np.ndarray] = []
    branches: list[np.ndarray] = []
    attempts = 0
    while len(poses) < n_points and attempts < 4000:
        attempts += 1
        azimuth = np.deg2rad(rng.uniform(-azimuth_deg, azimuth_deg))
        radius = rng.uniform(*radius_range)
        height = rng.uniform(*height_range)
        position = np.array(
            [radius * np.cos(azimuth), radius * np.sin(azimuth), height]
        )
        # Tool points into the work surface: outward and downward from the base.
        approach = np.array(
            [
                np.cos(azimuth) * rng.uniform(0.2, 0.9),
                np.sin(azimuth) * rng.uniform(0.2, 0.9),
                -rng.uniform(0.3, 1.0),
            ]
        )
        pose = _pose_from_approach(position, approach, rng.uniform(-np.pi, np.pi))
        sols = ik(pose)
        if len(sols) < min_branches:
            continue
        if any(np.linalg.norm(position - p[:3, 3]) < 0.08 for p in poses):
            continue  # keep task points visually distinct
        poses.append(pose)
        branches.append(np.stack(sols))
    if len(poses) < n_points:
        raise RuntimeError(f"instance {name}: only {len(poses)} of {n_points} poses")
    points = np.stack([p[:3, 3] for p in poses])
    return Instance(name=name, poses=poses, points=points, branches=branches)


def make_suite(n_instances: int, n_points: int, seed0: int = 1000) -> list[Instance]:
    """A reproducible family of instances."""
    return [
        make_instance(f"cell{i:02d}", n_points, seed=seed0 + i)
        for i in range(n_instances)
    ]


def home_pose() -> np.ndarray:
    return fk(HOME_Q)
