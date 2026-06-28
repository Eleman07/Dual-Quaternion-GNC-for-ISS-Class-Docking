"""
dynamics.py — Spacecraft Physical Model & Simulation Constants
==============================================================
Team: Principal Aerospace Engineer (GNC) + Orbital Mechanics Researcher

All constants are SI unless noted.
"""

import numpy as np
from dq_math import dq_multiply, dq_normalize, dq_from_pose

# =============================================================================
# SIMULATION CONSTANTS
# =============================================================================
DT       = 0.5              # Integration timestep [s]  — 2 Hz GNC loop
T_TOTAL  = 18000.0          # Maneuver horizon [s] — sufficiente per completare
                             # tutto il rendezvous (FAR_APPROACH + 2 hold point +
                             # MID/CLOSE_APPROACH) fino al DOCKED, che con le
                             # velocita' di approccio attuali avviene attorno a
                             # ~16200s. Il valore precedente (3600s) fermava la
                             # simulazione a meta' di FAR_APPROACH, ben prima che
                             # la Starship potesse avvicinarsi visibilmente.

MU_EARTH = 3.986004418e14   # Earth gravitational parameter [m³/s²]
R_EARTH  = 6.3781e6         # Earth mean equatorial radius [m]
J2       = 1.08263e-3       # J2 oblateness coefficient

# =============================================================================
# TARGET — ISS
# =============================================================================
ISS_MASS      = 419_725.0
ISS_DRAG_AREA = 2_500.0
ISS_CD        = 2.2

ISS_INERTIA = np.diag([9.0e8, 1.4e9, 1.1e9])

ISS_ALTITUDE     = 408e3
ISS_ORBIT_RADIUS = R_EARTH + ISS_ALTITUDE
ISS_INCLINATION  = np.deg2rad(51.6)
ISS_MEAN_MOTION  = np.sqrt(MU_EARTH / ISS_ORBIT_RADIUS**3)

ISS_DOCKING_PORT_OFFSET = np.array([0.0, 0.0, -10.0])

# =============================================================================
# CHASER — Starship Cargo Variant
# =============================================================================
STARSHIP_MASS_DRY  = 100_000.0
STARSHIP_MASS_PROP = 1_200_000.0
STARSHIP_MASS_INIT = STARSHIP_MASS_DRY + STARSHIP_MASS_PROP

STARSHIP_THRUST_MAX  = 6 * 1_961_000.0
STARSHIP_THRUST_RCS  = 6 *     9_000.0
STARSHIP_ISP_MAIN    = 380.0
STARSHIP_ISP_RCS     = 250.0
STARSHIP_EXHAUST_VEL = STARSHIP_ISP_MAIN * 9.80665

STARSHIP_DRAG_AREA = 478.0
STARSHIP_CD        = 2.0

STARSHIP_INERTIA = np.diag([8.5e7, 1.2e10, 1.2e10])

# =============================================================================
# INITIAL RELATIVE STATE
# =============================================================================
INITIAL_RELATIVE_POSITION    = np.array([5000.0, 0.0, 0.0])
INITIAL_RELATIVE_VELOCITY    = np.array([0.0,    0.0, 0.0])
INITIAL_ANGULAR_VELOCITY     = np.array([0.0,    0.0, 0.0])
INITIAL_LINEAR_VELOCITY      = np.array([0.0,    0.0, 0.0])

# Build initial dual quaternion properly: identity rotation + initial position
_qr0 = np.array([1.0, 0.0, 0.0, 0.0])
_t0  = INITIAL_RELATIVE_POSITION
INITIAL_RELATIVE_ATTITUDE_DQ = dq_from_pose(_qr0, _t0)

# =============================================================================
# SENSOR NOISE MODELS  (σ values)
# =============================================================================
POS_NOISE_SIGMA  = 0.05      # [m]
VEL_NOISE_SIGMA  = 0.005     # [m/s]
ATT_NOISE_SIGMA  = 1e-4      # [rad]
RATE_NOISE_SIGMA = 1e-5      # [rad/s]

# =============================================================================
# IEKF PARAMETERS
# =============================================================================
Q_DIAG = np.array([
    1e-8, 1e-8, 1e-8,    # position process noise
    1e-6, 1e-6, 1e-6,    # velocity process noise
    1e-9, 1e-9, 1e-9,    # attitude process noise
    1e-5, 1e-5, 1e-5,    # angular rate process noise
])
Q_PROC = np.diag(Q_DIAG)

R_DIAG = np.array([
    POS_NOISE_SIGMA**2,  POS_NOISE_SIGMA**2,  POS_NOISE_SIGMA**2,
    VEL_NOISE_SIGMA**2,  VEL_NOISE_SIGMA**2,  VEL_NOISE_SIGMA**2,
    ATT_NOISE_SIGMA**2,  ATT_NOISE_SIGMA**2,  ATT_NOISE_SIGMA**2,
    RATE_NOISE_SIGMA**2, RATE_NOISE_SIGMA**2, RATE_NOISE_SIGMA**2,
])
R_MEAS = np.diag(R_DIAG)

P0_DIAG = np.array([
    (1e-3)**2, (1e-3)**2, (1e-3)**2,
    (10.0)**2, (10.0)**2, (10.0)**2,
    (1e-4)**2, (1e-4)**2, (1e-4)**2,
    (0.5)**2,  (0.5)**2,  (0.5)**2,
])
P0 = np.diag(P0_DIAG)

# =============================================================================
# LTV-LQR WEIGHTS
# =============================================================================
Q_LQR = np.diag([
    1e2, 1e2, 1e2,     # rotation error  [rad]
    1e4, 1e4, 1e4,     # translation error [m]
    1e0, 1e0, 1e0,     # angular rate    [rad/s]
    1e2, 1e2, 1e2,     # linear velocity [m/s]
])

R_LQR = np.diag([
    1e-2, 1e-2, 1e-2,  # torque   [N·m]
    1e-4, 1e-4, 1e-4,  # force    [N]
])

N_HORIZON = 200

# =============================================================================
# ATMOSPHERE
# =============================================================================
RHO_ATM = 2.8e-12     # [kg/m³] mean density at ISS altitude
F10_7   = 150.0
AP      = 4.0

# =============================================================================
# RENDERING
# =============================================================================
RENDER_SCALE   = 1.0
CAMERA_NEAR    = 1.0
CAMERA_FAR     = 20000.0
CAMERA_FOV_DEG = 45.0

STARSHIP_MESH_SCALE = np.array([1.0/2.948,  1.0/1.520,  1.0/3.005])
ISS_MESH_SCALE      = np.array([1.0/27.121, 1.0/11.603, 1.0/29.293])

STARSHIP_BBOX_HALF = np.array([ 9.0,  9.0, 25.0])
ISS_BBOX_HALF      = np.array([55.0, 44.0, 73.0])

ASSET_STARSHIP = "assets/spacex_starship_cargo.glb"
ASSET_ISS      = "assets/international_space_station.glb"
ASSET_HDRI     = "assets/leo-orbit.jpg"


# =============================================================================
# SPACECRAFT MODEL
# =============================================================================

class SpacecraftModel:
    """
    Rigid-body spacecraft model using dual quaternion kinematics.

    State:
        dual_quaternion  (8,)  — unit DQ pose  [q_r | q_d]
        angular_velocity (3,)  — body-frame angular velocity  [rad/s]
        linear_velocity  (3,)  — body-frame linear velocity   [m/s]
        position         (3,)  — LVLH relative position       [m]
        mass             scalar — total wet mass               [kg]
    """

    def __init__(
        self,
        dual_quaternion  = None,
        angular_velocity = None,
        linear_velocity  = None,
    ):
        self.dual_quaternion  = np.array(
            dual_quaternion if dual_quaternion is not None else INITIAL_RELATIVE_ATTITUDE_DQ,
            dtype=np.float64,
        )
        self.angular_velocity = np.array(
            angular_velocity if angular_velocity is not None else INITIAL_ANGULAR_VELOCITY,
            dtype=np.float64,
        )
        self.linear_velocity  = np.array(
            linear_velocity if linear_velocity is not None else INITIAL_LINEAR_VELOCITY,
            dtype=np.float64,
        )
        self.mass      = STARSHIP_MASS_INIT
        self.prop_mass = STARSHIP_MASS_PROP
        self.inertia   = STARSHIP_INERTIA.copy()
        self.position  = INITIAL_RELATIVE_POSITION.copy()

        self.mesh_path  = ASSET_STARSHIP
        self.mesh_scale = STARSHIP_MESH_SCALE
        self.bbox_half  = STARSHIP_BBOX_HALF

    # ------------------------------------------------------------------
    # Composite state accessors
    # ------------------------------------------------------------------

    @property
    def dual_velocity(self) -> np.ndarray:
        """6-vector generalised velocity [omega | v]."""
        return np.concatenate((self.angular_velocity, self.linear_velocity))

    @property
    def inertia_operator(self) -> np.ndarray:
        """6×6 generalised inertia (mass matrix)."""
        return np.block([
            [self.inertia,          np.zeros((3, 3))],
            [np.zeros((3, 3)),  self.mass * np.eye(3)],
        ])

    def dual_velocity_to_dq(self) -> np.ndarray:
        """
        Pack body-frame twist into a pure dual quaternion:
            ω̂ = [0, ω | 0, v]
        """
        return np.array([
            0.0, self.angular_velocity[0], self.angular_velocity[1], self.angular_velocity[2],
            0.0, self.linear_velocity[0],  self.linear_velocity[1],  self.linear_velocity[2],
        ])

    # ------------------------------------------------------------------
    # Kinematics
    # ------------------------------------------------------------------

    def kinematics_equation(self) -> np.ndarray:
        """
        Dual quaternion kinematic equation (body-frame twist, right-product):

            dq̇ = 0.5 · dq ⊗ ω̂

        The RIGHT product is correct when ω is expressed in the BODY frame.
        The left product  0.5 · ω̂ ⊗ dq  applies only to INERTIAL-frame ω.
        Using the wrong order causes attitude precession in the wrong direction,
        producing a growing error that the LQR fights against → divergence.
        """
        omega_hat = self.dual_velocity_to_dq()
        return 0.5 * dq_multiply(self.dual_quaternion, omega_hat)

    # ------------------------------------------------------------------
    # Newton-Euler dynamics
    # ------------------------------------------------------------------

    def dynamics_equation(self, wrench: np.ndarray) -> np.ndarray:
        """
        Generalised Newton-Euler in body frame:

            M · dv̇ = wrench − ω × (M · dv)

        where M is the 6×6 inertia operator and dv = [ω | v].

        The Coriolis/gyroscopic term  ω × (M·dv) couples rotational
        and translational dynamics through the angular velocity.
        """
        M  = self.inertia_operator
        Mw = M @ self.dual_velocity
        omega = self.angular_velocity

        coriolis = np.concatenate([
            np.cross(omega, Mw[:3]),   # Euler term:  ω × (I·ω)
            np.cross(omega, Mw[3:]),   # ω × (m·v)   (small for rendezvous)
        ])

        return np.linalg.solve(M, wrench - coriolis)

    # ------------------------------------------------------------------
    # Propellant bookkeeping
    # ------------------------------------------------------------------

    def consume_propellant(self, thrust_mag: float, dt: float,
                           isp: float = STARSHIP_ISP_RCS) -> None:
        """Update mass via Tsiolkovsky: dm = -|F|/(g0·Isp) · dt."""
        g0      = 9.80665
        mdot    = thrust_mag / (g0 * isp)
        dm      = mdot * dt
        dm      = min(dm, self.prop_mass)   # don't go below dry mass
        self.prop_mass -= dm
        self.mass      -= dm
        # Rebuild inertia (simplified: scale with mass fraction)
        frac         = self.mass / STARSHIP_MASS_INIT
        self.inertia = STARSHIP_INERTIA * frac