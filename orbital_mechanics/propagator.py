"""
propagator.py — Numerical Integrator for Dual-Quaternion Rigid Body
====================================================================
Team: Numerical Methods Expert + Orbital Mechanics Researcher

FIX [INTEGRATOR — RK4]:
The original code used explicit Euler:  x_{k+1} = x_k + dt · f(x_k)
Euler is first-order and conditionally stable. For a stiff coupled
rotation-translation system (ISP loop at 2 Hz with large inertia ratios),
Euler produces energy drift that accumulates over the 1-hour maneuver,
causing the observed position error growth.

RK4 is fourth-order with much smaller global truncation error O(h⁴)
and remains stable over the full 3600 s horizon at dt = 0.5 s.

After each integration step we renormalise the dual quaternion to the
unit-DQ manifold (constraint enforcement), which further suppresses drift.

CW PERTURBATION:
Between GNC steps we also add the Clohessy-Wiltshire (CW) acceleration
due to orbital mechanics (tidal + Coriolis forces in LVLH frame). This is
the dominant source of relative drift in free-drift phases and must be
counteracted by the guidance law.
"""

import numpy as np
from dq_math import dq_normalize, dq_to_position
from dynamics import (
    SpacecraftModel,
    ISS_MEAN_MOTION,
    RHO_ATM,
    STARSHIP_CD,
    STARSHIP_DRAG_AREA,
    ISS_CD,
    ISS_DRAG_AREA,
    ISS_MASS,
    DT,
)


# ---------------------------------------------------------------------------
# Clohessy-Wiltshire (Hill's equations) perturbation
# ---------------------------------------------------------------------------

def cw_acceleration(position: np.ndarray, velocity: np.ndarray,
                    n: float = ISS_MEAN_MOTION) -> np.ndarray:
    """
    CW / Hill's equations relative acceleration in LVLH frame.

    x̄  — radial (V-bar), ȳ — along-track, z̄ — cross-track

        ẍ = 3n²x + 2nẏ
        ÿ = -2nẋ
        z̈ = -n²z
    """
    x, y, z    = position
    xd, yd, zd = velocity
    return np.array([
        3.0*n**2*x + 2.0*n*yd,
        -2.0*n*xd,
        -n**2*z,
    ])


def atmospheric_drag_accel(velocity_inertial: np.ndarray,
                            mass: float,
                            cd: float,
                            area: float,
                            rho: float = RHO_ATM) -> np.ndarray:
    """
    Atmospheric drag acceleration:  a_drag = -0.5 * ρ * Cd * A / m * v² * v̂
    Simplified: velocity in LVLH ≈ inertial for relative motion purposes.
    """
    v_mag = np.linalg.norm(velocity_inertial)
    if v_mag < 1e-6:
        return np.zeros(3)
    return -0.5 * rho * cd * area / mass * v_mag * velocity_inertial


# ---------------------------------------------------------------------------
# State vector packing / unpacking
# ---------------------------------------------------------------------------

def pack_state(sc: SpacecraftModel) -> np.ndarray:
    """Pack spacecraft state into flat vector for RK4."""
    return np.concatenate([
        sc.dual_quaternion,    # [0:8]
        sc.angular_velocity,   # [8:11]
        sc.linear_velocity,    # [11:14]
    ])


def unpack_state(x: np.ndarray, sc: SpacecraftModel) -> None:
    """Unpack flat state vector back into SpacecraftModel."""
    sc.dual_quaternion  = dq_normalize(x[0:8])
    sc.angular_velocity = x[8:11].copy()
    sc.linear_velocity  = x[11:14].copy()
    # Sync position from DQ
    sc.position = dq_to_position(sc.dual_quaternion)


# ---------------------------------------------------------------------------
# ODE right-hand side
# ---------------------------------------------------------------------------

def state_derivative(x: np.ndarray, wrench: np.ndarray,
                     sc: SpacecraftModel) -> np.ndarray:
    """
    Computes ẋ = f(x, u) for the rigid-body dual-quaternion system.

    x = [dq(8) | omega(3) | v(3)]
    u = wrench [tau(3) | F(3)]
    """
    # Temporarily unpack into sc for dynamics evaluation
    dq    = dq_normalize(x[0:8])
    omega = x[8:11]
    v     = x[11:14]

    # 1. Kinematics: dq̇ = 0.5 · dq ⊗ ω̂
    omega_hat = np.array([0.0, omega[0], omega[1], omega[2],
                          0.0, v[0],     v[1],     v[2]])
    dq_dot = 0.5 * _dq_multiply_fast(dq, omega_hat)

    # 2. Dynamics: M · dv̇ = wrench - coriolis
    M  = sc.inertia_operator
    Mw = M @ np.concatenate([omega, v])
    coriolis = np.concatenate([
        np.cross(omega, Mw[:3]),
        np.cross(omega, Mw[3:]),
    ])
    dv_dot = np.linalg.solve(M, wrench - coriolis)

    # 3. CW perturbation on linear velocity derivative (inertial coupling)
    pos = dq_to_position(dq)
    a_cw   = cw_acceleration(pos, v)
    a_drag = atmospheric_drag_accel(v, sc.mass, STARSHIP_CD, STARSHIP_DRAG_AREA)

    dv_dot[3:] += a_cw + a_drag     # add to linear accel part of dv_dot

    return np.concatenate([dq_dot, dv_dot])


def _dq_multiply_fast(p, q):
    """Inline DQ multiply to avoid import cycle."""
    pr, pd = p[:4], p[4:]
    qr, qd = q[:4], q[4:]
    pw, px, py, pz = pr
    qw, qx, qy, qz = qr
    rr = np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ])
    pw, px, py, pz = pr
    qw, qx, qy, qz = qd
    rdr = np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ])
    pw, px, py, pz = pd
    qw, qx, qy, qz = qr
    rrd = np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ])
    return np.concatenate([rr, rdr + rrd])


# ---------------------------------------------------------------------------
# RK4 integrator
# ---------------------------------------------------------------------------

def rk4_step(sc: SpacecraftModel, wrench: np.ndarray, dt: float = DT) -> None:
    """
    Fourth-order Runge-Kutta integration step.

    Advances the spacecraft state by dt seconds under the applied wrench.
    After integration, renormalises the dual quaternion to prevent manifold drift.

    Replaces the original explicit-Euler step which had O(h) error and
    required extremely small dt to remain stable.
    """
    x = pack_state(sc)

    k1 = state_derivative(x,             wrench, sc)
    k2 = state_derivative(x + 0.5*dt*k1, wrench, sc)
    k3 = state_derivative(x + 0.5*dt*k2, wrench, sc)
    k4 = state_derivative(x +     dt*k3, wrench, sc)

    x_new = x + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    # Normalise DQ back onto unit manifold
    x_new[0:8] = dq_normalize(x_new[0:8])

    unpack_state(x_new, sc)

    # Propellant consumption (based on total force applied)
    force_mag = np.linalg.norm(wrench[3:])
    sc.consume_propellant(force_mag, dt)