"""
plant_simulator.py — GNC Plant Simulator
=========================================
Team: Software Architect + Senior Python Engineer

Runs the full GNC loop:
    Guidance → IEKF → LTV-LQR → Propagator

Outputs telemetry for post-processing and the view layer.
"""

import numpy as np
import time
import os
import sys


current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "gnc"))
sys.path.append(os.path.join(current_dir, "orbital_mechanics"))




from dynamics  import SpacecraftModel, DT, T_TOTAL
from guidance  import DualQuaternionGuidance
from control   import LTVLQRController, IEKF, simulate_sensors
from propagator import rk4_step
from dq_math   import dq_log, dq_to_position, quat_to_rotation_matrix


class GNCSimulator:
    """
    Full closed-loop GNC plant simulator.

    Usage:
        sim = GNCSimulator()
        sim.run()          # runs to T_TOTAL
        sim.step()         # single GNC cycle
    """

    def __init__(self, dt: float = DT, t_total: float = T_TOTAL):
        self.dt      = dt
        self.t_total = t_total
        self.t_sim   = 0.0
        self.step_n  = 0

        # Subsystems
        self.sc       = SpacecraftModel()
        self.guidance = DualQuaternionGuidance()
        self.control  = LTVLQRController()
        self.iekf     = IEKF(self.sc)
        self.rng      = np.random.default_rng(42)

        # Telemetry buffers
        self.tel_time      = []
        self.tel_pos_err   = []
        self.tel_att_err   = []
        self.tel_pos       = []
        self.tel_phase     = []
        self.tel_wrench    = []

        # (SplitAxisController computes gains on-the-fly)

    # ------------------------------------------------------------------

    def step(self) -> dict:
        """Single GNC cycle. Returns telemetry dict."""
        t = self.t_sim

        # 1. Sensor simulation
        z_meas = simulate_sensors(self.sc, self.rng)

        # 2. IEKF predict + update
        wrench_prev = self._last_wrench if hasattr(self, '_last_wrench') \
                      else np.zeros(6)
        self.iekf.predict(self.sc, wrench_prev)
        self.iekf.update(z_meas, self.sc)

        # 3. Guidance
        dq_cur = self.sc.dual_quaternion
        dv_cur = self.sc.dual_velocity
        dq_des, dv_des = self.guidance.compute(dq_cur, dv_cur, t)

        # 4. Pose error
        dq_err, dv_err = self.guidance.compute_error(
            dq_cur, dv_cur, dq_des, dv_des
        )

        # 5. Control (split attitude PD + translational LQR)
        # Errore di posizione in LVLH "vero" (frame fisso, non ruotato
        # dall'attitude desiderata). Vedi nota in control.compute_wrench.
        pos_des       = dq_to_position(dq_des)
        pos_err_lvlh  = self.sc.position - pos_des

        # Errore di velocita' in LVLH: sc.linear_velocity e' body-frame,
        # va ruotata in LVLH con la matrice di rotazione corrente prima
        # di confrontarla con vel_des (definita lungo il V-bar in LVLH
        # dalla guidance). Vedi nota in control.compute_wrench.
        R_b2l        = quat_to_rotation_matrix(dq_cur[:4])
        vel_cur_lvlh = R_b2l @ self.sc.linear_velocity
        vel_des_lvlh = dv_des[3:]
        vel_err_lvlh = vel_cur_lvlh - vel_des_lvlh

        wrench = self.control.compute_wrench(
            dq_err, dv_err, self.sc,
            pos_err_lvlh=pos_err_lvlh,
            vel_err_lvlh=vel_err_lvlh,
        )
        self._last_wrench = wrench.copy()

        # 6. Plant integration (RK4)
        rk4_step(self.sc, wrench, self.dt)

        # 7. Telemetry
        log_err  = dq_log(dq_err)
        pos_err  = float(np.linalg.norm(log_err[3:]))
        att_err  = float(np.linalg.norm(np.degrees(log_err[:3])))

        tel = {
            "t": t,
            "pos_err": pos_err,
            "att_err": att_err,
            "position": self.sc.position.copy(),
            "quaternion": self.sc.dual_quaternion[:4].copy(),
            "phase": self.guidance.phase_name,
            "wrench": wrench.copy(),
            "docked": self.guidance.is_docked,
        }

        self.tel_time.append(t)
        self.tel_pos_err.append(pos_err)
        self.tel_att_err.append(att_err)
        self.tel_pos.append(self.sc.position.copy())
        self.tel_phase.append(self.guidance.phase)
        self.tel_wrench.append(wrench.copy())

        self.t_sim  += self.dt
        self.step_n += 1

        return tel

    # ------------------------------------------------------------------

    def run(self, callback=None) -> None:
        """Run full simulation. Optional callback(tel) called each step."""
        n_steps = int(self.t_total / self.dt)
        for _ in range(n_steps):
            tel = self.step()
            if callback:
                callback(tel)
            if tel["docked"]:
                print(f"[GNC] DOCKED at t={tel['t']:.1f} s")
                break

    # ------------------------------------------------------------------

    @property
    def telemetry(self) -> dict:
        return {
            "time":    np.array(self.tel_time),
            "pos_err": np.array(self.tel_pos_err),
            "att_err": np.array(self.tel_att_err),
            "pos":     np.array(self.tel_pos),
            "phase":   np.array(self.tel_phase),
            "wrench":  np.array(self.tel_wrench),
        }