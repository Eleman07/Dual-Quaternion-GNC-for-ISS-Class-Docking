import numpy as np
from scipy.linalg import solve_discrete_are

from dq_math import (
    dq_log, dq_to_position,
    quat_to_rotation_matrix,
)
from dynamics import (
    SpacecraftModel,
    Q_PROC, R_MEAS, P0,
    Q_LQR, R_LQR,
    ISS_MEAN_MOTION, DT,
    STARSHIP_THRUST_RCS, STARSHIP_INERTIA,
)

_Iyy = STARSHIP_INERTIA[1, 1]
_omega_n_att = 0.005
_zeta_att    = 1.0

ATT_KP = _Iyy * _omega_n_att**2
ATT_KD = 2.0 * _zeta_att * _Iyy * _omega_n_att

TAU_MAX = 6 * 9_000.0 * 15.0
F_MAX = STARSHIP_THRUST_RCS

def compute_attitude_torque(
    dq_err: np.ndarray,
    omega_err: np.ndarray,
) -> np.ndarray:
    phi_r = dq_log(dq_err)[:3]
    tau = -ATT_KP * phi_r - ATT_KD * omega_err
    return np.clip(tau, -TAU_MAX, TAU_MAX)

class SplitAxisController:
    def __init__(self):
        self.pos_integral = np.zeros(3)
        # Cache dei guadagni LQR: solve_discrete_are e' relativamente
        # costosa (~0.5-1ms) e veniva richiamata ad OGNI singolo step
        # GNC (ogni 0.5s simulati), anche se l'unico parametro che
        # cambia (la massa, per consumo propellente) varia pochissimo
        # da uno step all'altro. Ricalcoliamo K solo quando la massa e'
        # cambiata di una frazione apprezzabile rispetto all'ultimo
        # calcolo, altrimenti riusiamo il valore in cache. Questo
        # riduce di molto il carico per step e libera tempo CPU reale
        # per il thread di rendering (importante perche' i due thread
        # competono per il GIL di Python).
        self._K_cache = None
        self._m_cache = None
        self._MASS_RECOMPUTE_FRAC = 0.005   # ricalcola se massa cambia >0.5%

    def _get_gains(self, m: float) -> np.ndarray:
        if (self._K_cache is not None and self._m_cache is not None and
                abs(m - self._m_cache) < self._MASS_RECOMPUTE_FRAC * self._m_cache):
            return self._K_cache

        n = ISS_MEAN_MOTION

        Ac = np.zeros((6, 6))
        Ac[0:3, 3:6] = np.eye(3)
        Ac[3, 0] = 3 * n**2
        Ac[3, 4] = 2 * n
        Ac[4, 3] = -2 * n
        Ac[5, 2] = -n**2

        Bc = np.zeros((6, 3))
        Bc[3:6, :] = np.eye(3) / m

        A = np.eye(6) + DT * Ac
        B = DT * Bc

        Q = np.diag([1e4, 1e4, 1e4, 1e2, 1e2, 1e2])
        R = np.diag([1e-2, 1e-2, 1e-2])

        try:
            P = solve_discrete_are(A, B, Q, R)
            K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        except np.linalg.LinAlgError:
            K = np.zeros((3, 6))
            K[:, :3] = 5.0 * np.eye(3)
            K[:, 3:6] = 50.0 * np.eye(3)

        self._K_cache = K
        self._m_cache = m
        return K

    def compute_wrench(
        self,
        dq_err: np.ndarray,
        dv_err: np.ndarray,
        sc: SpacecraftModel,
        pos_err_lvlh: np.ndarray = None,
        vel_err_lvlh: np.ndarray = None,
    ) -> np.ndarray:
        omega_err = dv_err[:3]
        vel_err   = dv_err[3:]

        log = dq_log(dq_err)

        if pos_err_lvlh is not None:
            # Errore di posizione in LVLH "vero" (frame fisso).
            # log[3:] del dq_err composto e' invece l'errore di posizione
            # espresso nel frame RUOTATO della pose desiderata (qui ruotata
            # di 90 deg attorno a y per l'attitude di docking): usarlo
            # direttamente nell'LQR traslazionale, che e' progettato in
            # coordinate LVLH (matrice CW), manda la forza nella direzione
            # sbagliata e il chaser resta fermo / non converge mai.
            pos_err = pos_err_lvlh
        else:
            pos_err = log[3:]

        if vel_err_lvlh is not None:
            # sc.linear_velocity (da cui viene dv_err[3:]) e' espressa in
            # BODY frame (vedi dynamics.dual_velocity_to_dq), mentre
            # vel_des della guidance e' definita lungo il V-bar in LVLH.
            # Sottrarre i due direttamente (il vecchio vel_err) mescola
            # due frame diversi: l'errore risultante ruota progressivamente
            # rispetto a LVLH man mano che l'attitude del chaser ruota
            # verso il target di docking (90 deg), causando una spinta
            # mal indirizzata che cresce proprio mentre l'assetto
            # converge - il drift cross-track osservato in simulazione.
            vel_err = vel_err_lvlh

        tau = compute_attitude_torque(dq_err, omega_err)

        m = sc.mass

        # NOTA SU STATO AUMENTATO CON INTEGRATORE (rimosso):
        # La formulazione precedente aggiungeva un terzo blocco di stato
        # (integrale dell'errore di posizione) al modello LQR a 9 stati.
        # Questo e' lo schema giusto per un REGOLATORE con riferimento
        # fisso, ma qui il riferimento (V-bar) si muove a velocita'
        # costante durante FAR/MID/CLOSE_APPROACH: l'integratore non
        # converge a un valore costante, deriva linearmente nel tempo
        # (osservato: crescita illimitata, fino a 1e5+ in pochi minuti),
        # e i guadagni LQR risultanti hanno un autovalore di anello chiuso
        # quasi-marginale (|eig|~0.9995) INDIPENDENTEMENTE dal peso R
        # scelto - sintomo di un problema strutturale nel modello, non di
        # tuning. Combinato con la saturazione dell'attuatore RCS, questo
        # produceva windup e divergenza completa della posizione.
        # Soluzione: PD puro su (pos_err, vel_err) con matrice CW a 6
        # stati. Senza lo stato integrale spurio l'anello chiuso e'
        # nettamente piu' stabile (|eig|~0.99) e l'errore di stato
        # stazionario residuo (piccolo, dovuto a CW/drag non modellati
        # esattamente) e' comunque trascurabile rispetto alle distanze in
        # gioco.
        #
        # I guadagni K sono ora calcolati da _get_gains(), che li mette
        # in cache e li ricalcola solo se la massa e' cambiata sopra
        # una soglia apprezzabile (vedi __init__) invece di risolvere
        # la Riccati equation ad ogni singolo step GNC.
        K = self._get_gains(m)

        x = np.concatenate([pos_err, vel_err])
        F_lvlh = -K @ x
        F_lvlh = np.clip(F_lvlh, -F_MAX, F_MAX)

        if vel_err_lvlh is not None or pos_err_lvlh is not None:
            # F e' stata calcolata in LVLH (coerente con pos_err/vel_err
            # passati in LVLH); ruotarla nel BODY frame del chaser prima
            # di restituirla, perche' dynamics_equation/RK4 applicano il
            # wrench in coordinate body. R_b2l e' la matrice body->LVLH
            # estratta dalla parte rotazionale della DQ corrente; la sua
            # trasposta (= inversa, essendo una rotazione) porta da LVLH
            # a body.
            R_b2l = quat_to_rotation_matrix(sc.dual_quaternion[:4])
            F = R_b2l.T @ F_lvlh
        else:
            F = F_lvlh

        F = np.clip(F, -F_MAX, F_MAX)

        return np.concatenate([tau, F])

LTVLQRController = SplitAxisController

class IEKF:
    MAX_ITER = 5
    CONV_TOL = 1e-8

    def __init__(self, sc: SpacecraftModel):
        self.x_hat = self._extract_state(sc)
        self.P     = P0.copy()

    def predict(self, sc: SpacecraftModel, wrench: np.ndarray) -> None:
        A12 = np.eye(12)
        A12[0:3, 3:6]  = DT * np.eye(3)
        A12[9:12, 9:12] = np.eye(3)
        self.x_hat = A12 @ self.x_hat
        self.P = A12 @ self.P @ A12.T + Q_PROC

    def update(self, z_meas: np.ndarray, sc: SpacecraftModel) -> None:
        H = np.eye(12)
        R = R_MEAS
        x_iter = self.x_hat.copy()

        for _ in range(self.MAX_ITER):
            innov = z_meas - H @ x_iter
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.solve(S, np.eye(12))
            x_new = self.x_hat + K @ innov
            if np.linalg.norm(x_new - x_iter) < self.CONV_TOL:
                x_iter = x_new
                break
            x_iter = x_new

        I_KH = np.eye(12) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.x_hat = x_iter

    def get_estimate(self) -> np.ndarray:
        return self.x_hat.copy()

    @staticmethod
    def _extract_state(sc: SpacecraftModel) -> np.ndarray:
        return np.concatenate([
            sc.position,
            sc.linear_velocity,
            np.zeros(3),
            sc.angular_velocity,
        ])

def simulate_sensors(sc: SpacecraftModel, rng: np.random.Generator) -> np.ndarray:
    from dynamics import (
        POS_NOISE_SIGMA, VEL_NOISE_SIGMA,
        ATT_NOISE_SIGMA, RATE_NOISE_SIGMA,
    )
    pos   = sc.position         + rng.normal(0, POS_NOISE_SIGMA,  3)
    vel   = sc.linear_velocity  + rng.normal(0, VEL_NOISE_SIGMA,  3)
    att   = sc.dual_quaternion[1:4] + rng.normal(0, ATT_NOISE_SIGMA,  3)
    omega = sc.angular_velocity + rng.normal(0, RATE_NOISE_SIGMA, 3)
    return np.concatenate([pos, vel, att, omega])