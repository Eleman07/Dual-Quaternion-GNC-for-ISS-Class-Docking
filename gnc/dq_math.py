"""
dq_math.py — Dual Quaternion Mathematics Library
==================================================
Team: Applied Mathematician + Numerical Methods Expert

Layout convention (8-vector):
    [ w,  x,  y,  z  |  w_d,  x_d,  y_d,  z_d ]
      ←── real part ──   ←───── dual part ──────

Unit dual quaternion encodes rigid-body pose:
    q_r  — rotation (unit quaternion)
    q_d  — dual part = 0.5 * t_quat ⊗ q_r  (encodes translation t)

Orthogonality constraint (unit DQ):
    ‖q_r‖ = 1   and   <q_r, q_d> = 0
"""

import numpy as np


# ---------------------------------------------------------------------------
# Quaternion primitives  [w, x, y, z]
# ---------------------------------------------------------------------------

def quat_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product  p ⊗ q,  layout [w, x, y, z]."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ], dtype=np.float64)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate  [w, x, y, z] → [w, -x, -y, -z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_norm(q: np.ndarray) -> float:
    return float(np.linalg.norm(q))


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = quat_norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Unit quaternion from axis (unit 3-vec) and angle [rad]."""
    axis = axis / (np.linalg.norm(axis) + 1e-15)
    s = np.sin(angle / 2.0)
    return np.array([np.cos(angle / 2.0), s*axis[0], s*axis[1], s*axis[2]])


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix from unit quaternion [w, x, y, z]."""
    w, x, y, z = q / (np.linalg.norm(q) + 1e-15)
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Dual quaternion operations
# ---------------------------------------------------------------------------

def dq_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Dual quaternion product  p ⊗ q.

    p ⊗ q = [p_r ⊗ q_r  |  p_r ⊗ q_d + p_d ⊗ q_r]
    """
    pr, pd = p[:4], p[4:]
    qr, qd = q[:4], q[4:]
    return np.concatenate([
        quat_multiply(pr, qr),
        quat_multiply(pr, qd) + quat_multiply(pd, qr),
    ])


def dq_conjugate(q: np.ndarray) -> np.ndarray:
    """
    Dual quaternion conjugate  q* = [q_r* | q_d*].

    This is the TYPE-I conjugate (the one that forms the inverse for unit DQs):
        q ⊗ q* = [1, 0, 0, 0 | 0, 0, 0, 0]
    """
    qr, qd = q[:4], q[4:]
    return np.concatenate([
        quat_conjugate(qr),
        quat_conjugate(qd),
    ])


def dq_normalize(q: np.ndarray) -> np.ndarray:
    """
    Project onto the unit-dual-quaternion manifold.

    Two constraints must hold simultaneously:
        1.  ‖q_r‖ = 1          (unit rotation quaternion)
        2.  <q_r, q_d> = 0     (orthogonality — encodes pure translation)

    Step 1: normalise q_r and scale q_d by the same factor.
    Step 2: project q_d onto the plane orthogonal to q_r.

    Without step 2, numerical drift in q_d violates the unit-DQ constraint
    and the extracted translation accumulates unbounded error.
    """
    qr = q[:4].copy()
    qd = q[4:].copy()

    norm_r = np.linalg.norm(qr)
    if norm_r < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0])

    qr /= norm_r
    qd /= norm_r

    # Enforce orthogonality:  q_d -= <q_r, q_d> * q_r
    dot = float(np.dot(qr, qd))
    qd -= dot * qr

    return np.concatenate([qr, qd])


def dq_to_position(dq: np.ndarray) -> np.ndarray:
    """
    Extract translation vector from unit dual quaternion.
        t = 2 * q_d ⊗ q_r*   →  vector part [m]
    """
    qr = dq[:4]
    qd = dq[4:]
    t_quat = 2.0 * quat_multiply(qd, quat_conjugate(qr))
    return t_quat[1:].copy()


def dq_from_pose(qr: np.ndarray, position: np.ndarray) -> np.ndarray:
    """
    Build a unit dual quaternion from attitude + position.
        q_d = 0.5 * [0, t] ⊗ q_r
    """
    t_quat = np.array([0.0, position[0], position[1], position[2]])
    qd = 0.5 * quat_multiply(t_quat, qr)
    return dq_normalize(np.concatenate([qr, qd]))


def dq_identity() -> np.ndarray:
    """Identity dual quaternion — zero rotation, zero translation."""
    return np.array([1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0])


def dq_log(dq: np.ndarray) -> np.ndarray:
    """
    Logarithmic map of a unit dual quaternion → 6-vector (Lie algebra se(3)).

    log(dq) = [phi_r (3) | phi_d (3)]

    phi_r — rotation error (axis-angle, body frame) [rad]
    phi_d — translation error [m]

    For small errors:
        phi_r ≈ q_r_vec   (vector part of q_r)
        phi_d ≈ t         (translation, extracted from q_d)

    This is the correct logarithm on the unit-DQ group used as LQR error state.
    """
    qr = dq[:4]
    qd = dq[4:]

    # Rotation log — atan2 form (numerically stable near identity)
    vec_r  = qr[1:]
    norm_r = np.linalg.norm(vec_r)
    if norm_r < 1e-10:
        phi_r = 2.0 * vec_r          # small-angle approx
    else:
        phi_r = 2.0 * np.arctan2(norm_r, qr[0]) * vec_r / norm_r

    # Translation from dual part
    t_quat = 2.0 * quat_multiply(qd, quat_conjugate(qr))
    phi_d  = t_quat[1:]

    return np.concatenate([phi_r, phi_d])