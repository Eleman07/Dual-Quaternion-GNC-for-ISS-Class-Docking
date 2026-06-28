"""
guidance.py — V-bar Rendezvous Guidance Law
============================================
Team: Principal Aerospace Engineer (GNC) + Robotics Researcher

V-bar approach: chaser approaches along the ISS velocity vector (+x LVLH).
Phased approach with two mandatory hold points for range-rate verification.

Dual quaternion pose error:
    dq_err = dq_des* ⊗ dq_cur

The logarithmic map converts the DQ error to a 6-vector (se(3)) suitable
as the LQR state error.
"""

import numpy as np
from dq_math import (
    dq_multiply, dq_conjugate, dq_normalize,
    quat_multiply, quat_conjugate, dq_log,
    dq_from_pose, dq_to_position,
)
from dynamics import (
    ISS_MEAN_MOTION,
    ISS_DOCKING_PORT_OFFSET,
    INITIAL_RELATIVE_POSITION,
    DT,
)

# =============================================================================
# GUIDANCE PARAMETERS
# =============================================================================
HOLD_POINT_1_DIST = 500.0
HOLD_POINT_2_DIST =  30.0
DOCKING_DIST      =   0.5

V_APPROACH_FAR    = -0.5     # [m/s]  5000 → 500 m
V_APPROACH_MID    = -0.1     # [m/s]   500 →  30 m
V_APPROACH_CLOSE  = -0.02    # [m/s]    30 →   0 m

T_HOLD = 300.0               # [s]  dwell at each hold point

KP_ATT = 2.0
KP_POS = 0.01


# =============================================================================
# GUIDANCE PHASES
# =============================================================================

class GuidancePhase:
    FAR_APPROACH   = 0
    HOLD_1         = 1
    MID_APPROACH   = 2
    HOLD_2         = 3
    CLOSE_APPROACH = 4
    DOCKED         = 5

    _NAMES = {
        0: "FAR_APPROACH",
        1: "HOLD_1",
        2: "MID_APPROACH",
        3: "HOLD_2",
        4: "CLOSE_APPROACH",
        5: "DOCKED",
    }

    @classmethod
    def name(cls, phase: int) -> str:
        return cls._NAMES.get(phase, "UNKNOWN")


# =============================================================================
# GUIDANCE ALGORITHM
# =============================================================================

class DualQuaternionGuidance:
    """
    V-bar rendezvous guidance using dual quaternion pose representation.

    compute() returns:
        dq_des  (8,)  desired pose as unit dual quaternion
        dv_des  (6,)  desired twist [omega_des(3) | v_des(3)]
    """

    def __init__(self):
        self.phase        = GuidancePhase.FAR_APPROACH
        self.t_hold_start = 0.0
        self.t_sim        = 0.0
        self._dq_dock     = self._build_docking_dq()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute(
        self,
        dq_cur: np.ndarray,
        dv_cur: np.ndarray,
        t_sim: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (dq_des, dv_des) for the current GNC cycle.
        """
        self.t_sim = t_sim

        pos_cur = dq_to_position(dq_cur)
        dist    = float(np.linalg.norm(pos_cur))

        self._update_phase(dist, t_sim)

        pos_des, vel_des = self._vbar_profile(pos_cur)
        qr_des           = self._desired_attitude()

        dq_des = dq_from_pose(qr_des, pos_des)
        dv_des = np.concatenate([np.zeros(3), vel_des])

        return dq_des, dv_des

    def compute_error(
        self,
        dq_cur: np.ndarray,
        dv_cur: np.ndarray,
        dq_des: np.ndarray,
        dv_des: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Pose error:   dq_err = dq_des* ⊗ dq_cur
        Twist error:  dv_err = dv_cur - dv_des

        Ensure shortest-path convention: flip if qr[0] < 0.
        """
        dq_err = dq_multiply(dq_conjugate(dq_des), dq_cur)
        dq_err = dq_normalize(dq_err)

        # Shortest-path convention on SO(3)
        if dq_err[0] < 0.0:
            dq_err = -dq_err

        dv_err = dv_cur - dv_des
        return dq_err, dv_err

    def log_of_dq_err(self, dq_err: np.ndarray) -> np.ndarray:
        """
        Logarithmic map of pose error → 6-vector LQR error state.
        Delegates to the centralised dq_log() in dq_math.
        """
        return dq_log(dq_err)

    @property
    def phase_name(self) -> str:
        return GuidancePhase.name(self.phase)

    @property
    def is_docked(self) -> bool:
        return self.phase == GuidancePhase.DOCKED

    # ------------------------------------------------------------------
    # Phase management
    # ------------------------------------------------------------------

    def _update_phase(self, dist: float, t_sim: float) -> None:
        p = self.phase
        if p == GuidancePhase.FAR_APPROACH:
            if dist <= HOLD_POINT_1_DIST:
                self.phase = GuidancePhase.HOLD_1
                self.t_hold_start = t_sim

        elif p == GuidancePhase.HOLD_1:
            if t_sim - self.t_hold_start >= T_HOLD:
                self.phase = GuidancePhase.MID_APPROACH

        elif p == GuidancePhase.MID_APPROACH:
            if dist <= HOLD_POINT_2_DIST:
                self.phase = GuidancePhase.HOLD_2
                self.t_hold_start = t_sim

        elif p == GuidancePhase.HOLD_2:
            if t_sim - self.t_hold_start >= T_HOLD:
                self.phase = GuidancePhase.CLOSE_APPROACH

        elif p == GuidancePhase.CLOSE_APPROACH:
            if dist <= DOCKING_DIST:
                self.phase = GuidancePhase.DOCKED

    # ------------------------------------------------------------------
    # Trajectory profile
    # ------------------------------------------------------------------

    def _vbar_profile(
        self, pos_cur: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Desired position and velocity along V-bar (LVLH +x axis).
        Position is clamped so we never overshoot the hold point.
        """
        p = self.phase

        if p == GuidancePhase.FAR_APPROACH:
            v   = V_APPROACH_FAR
            x   = max(pos_cur[0] + v * DT, HOLD_POINT_1_DIST)
            return np.array([x, 0.0, 0.0]), np.array([v, 0.0, 0.0])

        elif p == GuidancePhase.HOLD_1:
            return np.array([HOLD_POINT_1_DIST, 0.0, 0.0]), np.zeros(3)

        elif p == GuidancePhase.MID_APPROACH:
            v   = V_APPROACH_MID
            x   = max(pos_cur[0] + v * DT, HOLD_POINT_2_DIST)
            return np.array([x, 0.0, 0.0]), np.array([v, 0.0, 0.0])

        elif p == GuidancePhase.HOLD_2:
            return np.array([HOLD_POINT_2_DIST, 0.0, 0.0]), np.zeros(3)

        elif p == GuidancePhase.CLOSE_APPROACH:
            v   = V_APPROACH_CLOSE
            x   = max(pos_cur[0] + v * DT, 0.0)
            return np.array([x, 0.0, 0.0]), np.array([v, 0.0, 0.0])

        else:  # DOCKED
            return np.zeros(3), np.zeros(3)

    # ------------------------------------------------------------------
    # Attitude profile
    # ------------------------------------------------------------------

    def _desired_attitude(self) -> np.ndarray:
        """
        Desired attitude quaternion [w, x, y, z].

        Target: chaser −z axis aligned with ISS docking port (+x LVLH).
        This requires a 90° rotation about the body y-axis.
        Constant throughout all approach phases (no slew scheduled).
        """
        angle = np.pi / 2.0
        return np.array([np.cos(angle / 2.0), 0.0, np.sin(angle / 2.0), 0.0])

    # ------------------------------------------------------------------
    # Docking port DQ
    # ------------------------------------------------------------------

    @staticmethod
    def _build_docking_dq() -> np.ndarray:
        """Fixed pose of ISS docking port in LVLH frame."""
        angle = np.pi / 2.0
        qr    = np.array([np.cos(angle / 2.0), 0.0, np.sin(angle / 2.0), 0.0])
        return dq_from_pose(qr, ISS_DOCKING_PORT_OFFSET)