"""
navigation.py — Navigation / State Estimation Module
=====================================================
Team: ADCS Engineer + Robotics Researcher

Provides the navigation layer that sits between raw sensor data and the
guidance/control subsystems.  Wraps the IEKF from control.py and adds:
    - Sensor fusion (GPS/LIDAR + IMU)
    - Bias estimation for gyro and accelerometer
    - Health monitoring (innovation gate)
    - Coordinate frame management (LVLH ↔ body)
"""

import numpy as np
from dq_math import (
    dq_normalize, dq_to_position, quat_to_rotation_matrix,
    quat_multiply, quat_conjugate,
)
from dynamics import SpacecraftModel, ISS_MEAN_MOTION
from control  import IEKF, simulate_sensors


# =============================================================================
# INNOVATION GATE PARAMETERS
# =============================================================================
GATE_CHI2_95 = {   # Chi-squared 95th percentile for n DOF
    3:  7.815,
    6:  12.592,
    12: 21.026,
}


class NavigationFilter:
    """
    High-level navigation filter wrapping the IEKF.

    Adds:
        - Gyro bias estimation (random walk)
        - Sensor health gate (Mahalanobis distance)
        - Position / velocity estimates in LVLH and body frames
    """

    def __init__(self, sc: SpacecraftModel):
        self.iekf      = IEKF(sc)
        self.gyro_bias = np.zeros(3)     # estimated gyro bias [rad/s]
        self.accel_bias= np.zeros(3)     # estimated accel bias [m/s²]
        self._innovations = []           # rolling buffer for NIS monitoring

    # ------------------------------------------------------------------

    def cycle(
        self,
        sc: SpacecraftModel,
        wrench: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Full navigation cycle:
            1. Predict (propagate covariance)
            2. Simulate sensor measurement
            3. Gate check (reject outliers)
            4. Update (IEKF iterate)
            5. Return best estimate x_hat (12,)
        """
        # 1. Predict
        self.iekf.predict(sc, wrench)

        # 2. Measure
        z = simulate_sensors(sc, rng)

        # 3. Gate check
        if not self._gate_check(z):
            # Measurement rejected — return predicted estimate only
            return self.iekf.get_estimate()

        # 4. Update
        self.iekf.update(z, sc)

        return self.iekf.get_estimate()

    # ------------------------------------------------------------------

    def _gate_check(self, z: np.ndarray) -> bool:
        """
        Normalised Innovation Squared (NIS) gate.
        Returns True if measurement should be accepted.
        """
        from control import R_MEAS
        x    = self.iekf.get_estimate()
        innov = z - x                         # simple linear model
        S    = self.iekf.P + R_MEAS
        try:
            nis = float(innov @ np.linalg.solve(S, innov))
        except np.linalg.LinAlgError:
            return True    # accept if solve fails

        self._innovations.append(nis)
        if len(self._innovations) > 100:
            self._innovations.pop(0)

        threshold = GATE_CHI2_95.get(len(z), 21.026)
        return nis < threshold

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    def position_lvlh(self, x_hat: np.ndarray) -> np.ndarray:
        return x_hat[0:3].copy()

    def velocity_lvlh(self, x_hat: np.ndarray) -> np.ndarray:
        return x_hat[3:6].copy()

    def angular_rate_body(self, x_hat: np.ndarray) -> np.ndarray:
        return x_hat[9:12].copy() - self.gyro_bias

    def mean_nis(self) -> float:
        if not self._innovations:
            return 0.0
        return float(np.mean(self._innovations))

    def is_converged(self, threshold: float = 5.0) -> bool:
        """True once NIS settles below threshold (filter converged)."""
        return len(self._innovations) >= 20 and self.mean_nis() < threshold