"""Forward and inverse kinematics for the UR5 6-DOF arm.

Standard Denavit-Hartenberg parameters published by Universal Robots.
The inverse solution is closed form and enumerates all eight branches:
shoulder (left, right) x elbow (up, down) x wrist (flip, no flip).

Every candidate returned by ``ik`` is validated by running it back through
``fk``, so a branch is only reported when it reproduces the target pose.
"""

from __future__ import annotations

import numpy as np

# UR5 link parameters, metres and radians.
D1 = 0.089159
A2 = -0.425
A3 = -0.39225
D4 = 0.10915
D5 = 0.09465
D6 = 0.0823

DH_D = np.array([D1, 0.0, 0.0, D4, D5, D6])
DH_A = np.array([0.0, A2, A3, 0.0, 0.0, 0.0])
DH_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])

# Datasheet limits: all six joints rotate +/- 2 pi.
JOINT_LIMIT = np.full(6, 2.0 * np.pi)

# Datasheet maximum joint speeds, rad/s (180 deg/s wrist, 120 deg/s base trio).
JOINT_VMAX = np.array([2.0944, 2.0944, 3.1416, 3.1416, 3.1416, 3.1416])

# Controller acceleration limits used for point to point moves, rad/s^2.
JOINT_AMAX = np.array([8.0, 8.0, 12.0, 20.0, 20.0, 20.0])


def _dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fk(q) -> np.ndarray:
    """Return the 4x4 tool pose for joint vector ``q``."""
    t = np.eye(4)
    for i in range(6):
        t = t @ _dh_matrix(q[i], DH_D[i], DH_A[i], DH_ALPHA[i])
    return t


def _acos_safe(x: float) -> float:
    return float(np.arccos(np.clip(x, -1.0, 1.0)))


def _wrap(angle: float) -> float:
    """Map an angle into (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def ik(target: np.ndarray, tol: float = 1e-8) -> list[np.ndarray]:
    """Enumerate the closed form branches that reach ``target``.

    Returns a list of up to eight joint vectors, each verified against ``fk``
    and each inside the joint limits.
    """
    solutions: list[np.ndarray] = []
    p06 = target[:3, 3]
    # Origin of frame 5 lies d6 back along the tool approach axis.
    p05 = p06 - D6 * target[:3, 2]
    radius = float(np.hypot(p05[0], p05[1]))
    if radius < abs(D4):
        return solutions

    base = np.arctan2(p05[1], p05[0])
    offset = _acos_safe(D4 / radius)

    for theta1 in (_wrap(base + offset + np.pi / 2), _wrap(base - offset + np.pi / 2)):
        s1, c1 = np.sin(theta1), np.cos(theta1)
        arg5 = (p06[0] * s1 - p06[1] * c1 - D4) / D6
        if abs(arg5) > 1.0 + 1e-9:
            continue
        for theta5 in (_acos_safe(arg5), -_acos_safe(arg5)):
            s5 = np.sin(theta5)
            if abs(s5) < 1e-7:
                continue  # wrist singular, theta4 and theta6 are not separable
            # theta6 from the rotation of frame 6 expressed in frame 1.
            xx, xy = target[0, 0], target[1, 0]
            yx, yy = target[0, 1], target[1, 1]
            num_y = -(yx * s1 - yy * c1) / s5
            num_x = (xx * s1 - xy * c1) / s5
            if abs(num_x) < 1e-12 and abs(num_y) < 1e-12:
                continue
            theta6 = float(np.arctan2(num_y, num_x))

            # Reduce to a planar two link problem for joints 2, 3 and 4.
            t01 = _dh_matrix(theta1, DH_D[0], DH_A[0], DH_ALPHA[0])
            t45 = _dh_matrix(theta5, DH_D[4], DH_A[4], DH_ALPHA[4])
            t56 = _dh_matrix(theta6, DH_D[5], DH_A[5], DH_ALPHA[5])
            t14 = np.linalg.inv(t01) @ target @ np.linalg.inv(t45 @ t56)
            px, py = t14[0, 3], t14[1, 3]
            planar = float(np.hypot(px, py))
            arg3 = (planar * planar - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
            if abs(arg3) > 1.0 + 1e-9:
                continue
            for theta3 in (_acos_safe(arg3), -_acos_safe(arg3)):
                theta2 = float(
                    np.arctan2(-py, -px)
                    + np.arcsin(np.clip(A3 * np.sin(theta3) / planar, -1.0, 1.0))
                )
                t12 = _dh_matrix(theta2, DH_D[1], DH_A[1], DH_ALPHA[1])
                t23 = _dh_matrix(theta3, DH_D[2], DH_A[2], DH_ALPHA[2])
                t34 = np.linalg.inv(t12 @ t23) @ t14
                theta4 = float(np.arctan2(t34[1, 0], t34[0, 0]))
                q = np.array(
                    [
                        _wrap(theta1),
                        _wrap(theta2),
                        _wrap(theta3),
                        _wrap(theta4),
                        _wrap(theta5),
                        _wrap(theta6),
                    ]
                )
                if np.any(np.abs(q) > JOINT_LIMIT):
                    continue
                if pose_error(fk(q), target) > tol:
                    continue
                if not any(np.allclose(q, other, atol=1e-6) for other in solutions):
                    solutions.append(q)
    return solutions


def pose_error(a: np.ndarray, b: np.ndarray) -> float:
    """Combined position and orientation residual between two 4x4 poses."""
    pos = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rot = float(np.linalg.norm(a[:3, :3] - b[:3, :3]))
    return pos + rot
