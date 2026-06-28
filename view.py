import os
import sys
import math
import threading
import queue
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "gnc"))
sys.path.append(os.path.join(current_dir, "orbital_mechanics"))

try:
    import moderngl
    import moderngl_window as mglw
    HAS_MGL = True
except ImportError:
    HAS_MGL = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False

from dq_math import quat_to_rotation_matrix
from dynamics import (
    STARSHIP_MESH_SCALE, ISS_MESH_SCALE,
    STARSHIP_BBOX_HALF, ISS_BBOX_HALF,
    CAMERA_FOV_DEG, CAMERA_NEAR, CAMERA_FAR,
)

VERT_SHADER = """
#version 330 core
in vec3 in_position;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
void main() {
    gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
}
"""

FRAG_SHADER = """
#version 330 core
uniform vec3 u_color;
out vec4 frag_color;
void main() {
    frag_color = vec4(u_color, 1.0);
}
"""

SKY_VERT = """
#version 330 core
in vec3 in_position;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_texcoord;
void main() {
    v_texcoord = in_position;
    mat4 static_view = mat4(mat3(u_view));
    vec4 pos = u_proj * static_view * vec4(in_position, 1.0);
    gl_Position = pos.xyww;
}
"""

SKY_FRAG = """
#version 330 core
in vec3 v_texcoord;
uniform sampler2D u_hdri;
out vec4 frag_color;
void main() {
    vec3 v = normalize(v_texcoord);
    float phi = atan(v.z, v.x);
    float theta = acos(clamp(v.y, -1.0, 1.0));
    vec2 uv = vec2((phi + 3.14159265) / (2.0 * 3.14159265), theta / 3.14159265);
    frag_color = texture(u_hdri, uv);
}
"""

WIRE_VERT = """
#version 330 core
in vec3 in_position;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(in_position, 1.0); }
"""

WIRE_FRAG = """
#version 330 core
uniform vec3 u_color;
out vec4 frag_color;
void main() { frag_color = vec4(u_color, 1.0); }
"""

def _box_geometry(half):
    hx, hy, hz = half
    faces = [
        ([+1, 0, 0], [+hx, -hy, -hz], [+hx, +hy, -hz], [+hx, +hy, +hz], [+hx, -hy, +hz]),
        ([-1, 0, 0], [-hx, -hy, +hz], [-hx, +hy, +hz], [-hx, +hy, -hz], [-hx, -hy, -hz]),
        ([0, +1, 0], [-hx, +hy, -hz], [-hx, +hy, +hz], [+hx, +hy, +hz], [+hx, +hy, -hz]),
        ([0, -1, 0], [-hx, -hy, +hz], [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, -hy, +hz]),
        ([0, 0, +1], [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz]),
        ([0, 0, -1], [+hx, -hy, -hz], [-hx, -hy, -hz], [-hx, +hy, -hz], [+hx, +hy, -hz]),
    ]
    verts = []
    norms = []
    uvs = []
    indices = []
    base = 0
    for n, v0, v1, v2, v3 in faces:
        for v in [v0, v1, v2, v3]:
            verts.extend(v)
            norms.extend(n)
        uvs.extend([0, 0, 1, 0, 1, 1, 0, 1])
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
        base += 4
    return (
        np.array(verts, dtype="f4"),
        np.array(norms, dtype="f4"),
        np.array(uvs, dtype="f4"),
        np.array(indices, dtype="i4"),
    )

def _skybox_cube():
    v = np.array([
        -1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1, -1,
        -1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1,
    ], dtype="f4")
    ind = np.array([
        0, 1, 2, 0, 2, 3, 1, 5, 6, 1, 6, 2, 5, 4, 7, 5, 7, 6,
        4, 0, 3, 4, 3, 7, 3, 2, 6, 3, 6, 7, 4, 5, 1, 4, 1, 0
    ], dtype="i4")
    return v, ind

def _perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    nf = 1.0 / (near - far)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) * nf, 2 * far * near * nf],
        [0, 0, -1, 0],
    ], dtype="f4").T

def _look_at(eye, target, up):
    eye = np.asarray(eye, dtype="f4")
    target = np.asarray(target, dtype="f4")
    up = np.asarray(up, dtype="f4")

    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-12)
    r = np.cross(f, up)
    r = r / max(np.linalg.norm(r), 1e-12)
    u = np.cross(r, f)

    M = np.eye(4, dtype="f4")
    M[0, :3] = r
    M[0, 3] = -np.dot(r, eye)
    M[1, :3] = u
    M[1, 3] = -np.dot(u, eye)
    M[2, :3] = -f
    M[2, 3] = np.dot(f, eye)
    return M

def _rotation_matrix_4x4(R):
    M = np.eye(4, dtype="f4")
    M[:3, :3] = R.astype("f4")
    return M

def _translation_matrix(t):
    t = np.asarray(t, dtype="f4")
    M = np.eye(4, dtype="f4")
    M[:3, 3] = t
    return M

def _scale_matrix(s):
    M = np.eye(4, dtype="f4")
    if isinstance(s, (list, tuple, np.ndarray)):
        M[0, 0] = float(s[0])
        M[1, 1] = float(s[1])
        M[2, 2] = float(s[2])
    else:
        M[0, 0] = float(s)
        M[1, 1] = float(s)
        M[2, 2] = float(s)
    return M

if HAS_MGL:
    class GNCWindowApp(mglw.WindowConfig):
        title = "Starship Autopilot GNC — ModernGL 3D"
        gl_version = (3, 3)
        window_size = (1280, 720)
        aspect_ratio = 1280 / 720
        resizable = True
        resource_dir = current_dir

        _orbit_theta = 30.0
        _orbit_phi = 20.0
        _orbit_dist = 150.0
        _drag = False
        _last_mouse = (0, 0)

        _sc_position = np.zeros(3, dtype="f4")
        _sc_quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype="f4")
        _phase_name = "INIT"
        _pos_err = 0.0
        _att_err_deg = 0.0
        _tel_queue = None

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            ctx = self.ctx

            self._prog = ctx.program(vertex_shader=VERT_SHADER, fragment_shader=FRAG_SHADER)
            self._sky_prog = ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
            self._wprog = ctx.program(vertex_shader=WIRE_VERT, fragment_shader=WIRE_FRAG)

            self._load_mesh(os.path.join(current_dir, "assets", "spacex_starship_cargo.glb"), STARSHIP_BBOX_HALF, "sc")
            self._load_mesh(os.path.join(current_dir, "assets", "international_space_station.glb"), ISS_BBOX_HALF, "iss")

            sv, si = _skybox_cube()
            self._sky_vbo = ctx.buffer(sv.tobytes())
            self._sky_ibo = ctx.buffer(si.tobytes())
            self._sky_vao = ctx.vertex_array(self._sky_prog, [(self._sky_vbo, "3f", "in_position")], self._sky_ibo)

            self._hdri_tex = None
            hdri_path = os.path.join(current_dir, "assets", "leo-orbit.jpg")
            if os.path.exists(hdri_path):
                try:
                    from PIL import Image
                    img = Image.open(hdri_path).convert("RGB")
                    self._hdri_tex = ctx.texture(img.size, 3, img.tobytes())
                    self._hdri_tex.build_mipmaps()
                    self._hdri_tex.repeat_x = False
                    self._hdri_tex.repeat_y = False
                except Exception:
                    self._hdri_tex = None

            corr = np.array([
                0, -20, -20, 5000, -20, -20,
                0, +20, -20, 5000, +20, -20,
                0, +20, +20, 5000, +20, +20,
                0, -20, +20, 5000, -20, +20,
                0, -20, -20, 0, +20, -20,
                0, +20, -20, 0, +20, +20,
                0, +20, +20, 0, -20, +20,
                0, -20, +20, 0, -20, -20,
                5000, -20, -20, 5000, +20, -20,
                5000, +20, -20, 5000, +20, +20,
                5000, +20, +20, 5000, -20, +20,
                5000, -20, +20, 5000, -20, -20,
            ], dtype="f4")
            self._corr_vbo = ctx.buffer(corr.tobytes())
            self._corr_vao = ctx.vertex_array(self._wprog, [(self._corr_vbo, "3f", "in_position")])

            axes = np.array([
                0, 0, 0, 100, 0, 0,
                0, 0, 0, 0, 100, 0,
                0, 0, 0, 0, 0, 100,
            ], dtype="f4")
            self._axes_vbo = ctx.buffer(axes.tobytes())
            self._axes_vao = ctx.vertex_array(self._wprog, [(self._axes_vbo, "3f", "in_position")])

            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.CULL_FACE)

        def _load_mesh(self, filename, fallback_half, prefix):
            ctx = self.ctx

            try:
                if not HAS_TRIMESH or not os.path.exists(filename):
                    raise RuntimeError("missing")

                mesh = trimesh.load(filename, force="mesh", process=True)

                if isinstance(mesh, trimesh.Scene):
                    mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])

                vertices = np.asarray(mesh.vertices, dtype="f4")
                faces = np.asarray(mesh.faces, dtype="i4")

                if len(vertices) == 0 or len(faces) == 0:
                    raise RuntimeError("empty")

                vertices -= vertices.mean(axis=0)

                s = np.max(np.linalg.norm(vertices, axis=1))
                vertices /= (s + 1e-12)

                indices = faces.astype("i4").reshape(-1)

            except Exception:
                vertices, _, _, indices = _box_geometry(fallback_half)

            vbo_v = ctx.buffer(vertices.tobytes())
            ibo = ctx.buffer(indices.tobytes())

            vao = ctx.vertex_array(
                self._prog,
                [(vbo_v, "3f", "in_position")],
                ibo
            )

            setattr(self, f"_{prefix}_vao", vao)

        # Distanza visiva massima 'comoda': oltre questa soglia la
        # compressione satura, cosi' anche a 5000m reali la Starship
        # resta a una distanza visiva gestibile sullo schermo. Sotto
        # questa soglia (in particolare nelle fasi finali di approccio,
        # < 30-50m) la mappatura e' quasi lineare/fedele, perche'
        # D_VIS_MAX >> d_real e d_vis ≈ d_real: l'avvicinamento finale
        # al docking resta visivamente accurato.
        D_VIS_MAX = 120.0

        @staticmethod
        def _compress_distance(pos_real: np.ndarray, d_max: float) -> np.ndarray:
            """
            Comprime la norma del vettore posizione mantenendo la direzione:
                d_vis = d_max * d_real / (d_real + d_max)
            Asintotica: d_vis -> d_real per d_real << d_max (vicino, fedele),
            d_vis -> d_max per d_real >> d_max (lontano, satura comodamente).
            """
            d_real = float(np.linalg.norm(pos_real))
            if d_real < 1e-6:
                return pos_real.copy()
            d_vis = d_max * d_real / (d_real + d_max)
            return pos_real * (d_vis / d_real)

        def on_render(self, time: float, frame_time: float):
            if self._tel_queue is not None:
                try:
                    while True:
                        tel = self._tel_queue.get_nowait()
                        self._sc_position = np.asarray(tel.get("position", self._sc_position), dtype="f4")
                        self._phase_name = tel.get("phase", self._phase_name)
                        self._pos_err = float(tel.get("pos_err", self._pos_err))
                        self._att_err_deg = float(tel.get("att_err", self._att_err_deg))
                        if "quaternion" in tel:
                            self._sc_quaternion = np.asarray(tel["quaternion"], dtype="f4")
                except queue.Empty:
                    pass

            ctx = self.ctx
            ctx.clear(0.0, 0.0, 0.0, 1.0)

            proj = _perspective(CAMERA_FOV_DEG, self.aspect_ratio, CAMERA_NEAR, CAMERA_FAR)
            theta = math.radians(self._orbit_theta)
            phi = math.radians(self._orbit_phi)

            # sc_position_vis e' la posizione "compressa" usata SOLO per il
            # rendering (camera + modello Starship); la fisica/telemetria
            # reale (self._sc_position, pos_err, dist stampata in console)
            # resta quella vera, non alterata.
            sc_position_vis = self._compress_distance(self._sc_position, self.D_VIS_MAX)
            dist_current = float(np.linalg.norm(self._sc_position))
            dist_vis     = float(np.linalg.norm(sc_position_vis))
            d = max(self._orbit_dist, dist_vis * 1.3)

            # Inquadra il punto medio tra ISS (origine) e Starship (posizione
            # compressa), cosi' la Starship resta sempre visibile e a una
            # distanza visiva comoda nel frustum, indipendentemente da
            # quanto sia lontana fisicamente (5000m, 500m, 30m...).
            focus = (sc_position_vis * 0.5).astype("f4")

            dir_vec = np.array([
                math.cos(phi) * math.sin(theta),
                math.sin(phi),
                math.cos(phi) * math.cos(theta),
            ], dtype="f4")
            eye = (focus + dir_vec * d).astype("f4")
            view = _look_at(eye, focus, [0, 1, 0])
            # _look_at/_translation_matrix/_scale_matrix costruiscono le matrici
            # in convenzione matematica "row-major" (M[riga, colonna]), componibili
            # correttamente tra loro con l'operatore @ in quell'ordine.
            # ModernGL/GLSL invece leggono i buffer .write() come column-major
            # standard OpenGL: bisogna trasporre, ma SOLO alla fine, dopo aver
            # fatto tutte le composizioni @ in convenzione matematica.
            # (_perspective fa già .T internamente, quindi proj NON va trasposta di nuovo.)
            view_gl = view.T.copy()

            if self._hdri_tex is not None:
                ctx.disable(moderngl.DEPTH_TEST)
                self._hdri_tex.use(0)
                self._sky_prog["u_proj"].write(proj.tobytes())
                self._sky_prog["u_view"].write(view_gl.tobytes())
                self._sky_prog["u_hdri"].value = 0
                self._sky_vao.render()
                ctx.enable(moderngl.DEPTH_TEST)

            light_dir = np.array([0.6, -1.0, 0.4], dtype="f4")
            light_dir = light_dir / max(np.linalg.norm(light_dir), 1e-12)

            self._prog["u_view"].write(view_gl.astype("f4").tobytes())
            self._prog["u_proj"].write(proj.astype("f4").tobytes())

            iss_model = _translation_matrix([0, 0, 0]) @ _scale_matrix(30.0)
            self._prog["u_model"].write(iss_model.T.copy().astype("f4").tobytes())
            self._prog["u_color"].value = (0.2, 0.6, 1.0)
            self._iss_vao.render()

            # self._sc_quaternion arriva dalla telemetria (sc.dual_quaternion[:4],
            # l'attitude REALE del chaser rispetto a LVLH) ma prima non veniva
            # mai usato per orientare il modello: sc_model includeva solo
            # traslazione + scala, quindi la Starship veniva sempre renderizzata
            # con attitude identita', indipendentemente da come ruotava nella
            # simulazione (che converge da 90 deg di errore iniziale a ~0,
            # puntando -z body verso il V-bar/ISS). MESH_CORRECTION e' una
            # rotazione fissa aggiuntiva nel caso l'asse longitudinale del
            # modello .glb non sia allineato con l'asse -z body assunto dalla
            # guidance (_desired_attitude): se dopo questa fix la Starship
            # punta ancora nella direzione sbagliata, e' questo il valore da
            # cambiare, non la logica di attitude della simulazione (che e'
            # numericamente corretta, vedi att_err->0 in telemetria).
            MESH_CORRECTION = quat_to_rotation_matrix(np.array([0.0, 0.0, 1.0, 0.0], dtype="f4")).astype("f4")  # 180 deg attorno a y

            R_sc = quat_to_rotation_matrix(self._sc_quaternion) @ MESH_CORRECTION
            sc_model = (
                _translation_matrix(sc_position_vis)
                @ _rotation_matrix_4x4(R_sc)
                @ _scale_matrix(30.0)
            )
            self._prog["u_model"].write(sc_model.T.copy().astype("f4").tobytes())
            self._prog["u_color"].value = (1.0, 0.8, 0.2)
            self._sc_vao.render()

            # proj è già GL-ready (column-major); view non lo è -> trasponiamo
            # prima di moltiplicare, così il prodotto proj @ view_gl è corretto.
            mvp = (proj @ view_gl).astype("f4")
            self._wprog["u_mvp"].write(mvp.tobytes())
            self._wprog["u_color"].value = (0.2, 0.9, 0.2)
            self._corr_vao.render(moderngl.LINES)
            self._wprog["u_color"].value = (1.0, 1.0, 0.0)
            self._axes_vao.render(moderngl.LINES)


            print(
                f"\r[GNC] t={time:7.1f}s | Phase={self._phase_name:<14} | dist={dist_current:8.1f}m | pos_err={self._pos_err:8.2f}m | att_err={self._att_err_deg:7.2f}deg",
                end="",
                flush=True,
            )

        def mouse_press_event(self, x, y, button):
            if button == 1:
                self._drag = True
                self._last_mouse = (x, y)

        def mouse_release_event(self, x, y, button):
            if button == 1:
                self._drag = False

        def mouse_drag_event(self, x, y, dx, dy):
            if self._drag:
                self._orbit_theta -= dx * 0.4
                self._orbit_phi = max(-89, min(89, self._orbit_phi + dy * 0.4))

        def mouse_scroll_event(self, x_offset, y_offset):
            self._orbit_dist = max(10, self._orbit_dist * (1.0 - y_offset * 0.1))

        def key_event(self, key, action, modifiers):
            if action == self.wnd.keys.ACTION_PRESS:
                if key == self.wnd.keys.SPACE:
                    self._orbit_theta = 30.0
                    self._orbit_phi = 20.0
                    self._orbit_dist = 150.0
                elif key == self.wnd.keys.ESCAPE:
                    self.wnd.close()

        def resize(self, width: int, height: int):
            self.aspect_ratio = width / max(height, 1)
            self.ctx.viewport = (0, 0, width, height)

class GNCView:
    def __init__(self, steps_per_push: int = 8):
        if not HAS_MGL:
            raise RuntimeError("Missing ModernGL libraries")
        self._q = queue.Queue(maxsize=4)
        # Quanti step fisici GNC eseguire tra un invio di telemetria e il
        # successivo. Il rendering gira a centinaia di FPS ma non ha
        # bisogno di un aggiornamento ad ogni singolo step fisico (0.5s
        # simulati); inviare la telemetria solo ogni N step riduce
        # l'overhead di callback/queue Python (che compete per il GIL
        # col thread di rendering) e fa avanzare il tempo simulato molto
        # piu' velocemente rispetto al tempo reale, senza perdere
        # precisione fisica (la dinamica viene comunque integrata ad
        # ogni singolo step di DT=0.5s, solo la telemetria visualizzata
        # viene campionata meno spesso).
        self._steps_per_push = max(1, steps_per_push)

    def run_with_sim(self, sim) -> None:
        sim_thread = threading.Thread(target=self._sim_worker, args=(sim,), daemon=True)
        sim_thread.start()
        GNCWindowApp._tel_queue = self._q
        mglw.run_window_config(GNCWindowApp)

    def _sim_worker(self, sim) -> None:
        n_steps = int(sim.t_total / sim.dt)
        spp = self._steps_per_push
        for i in range(n_steps):
            tel = sim.step()
            if (i + 1) % spp == 0 or tel["docked"]:
                try:
                    self._q.put_nowait(tel)
                except queue.Full:
                    pass
            if tel["docked"]:
                print(f"[GNC] DOCKED at t={tel['t']:.1f} s")
                break

if __name__ == "__main__":
    from plant_simulator import GNCSimulator
    sim = GNCSimulator()
    if HAS_MGL:
        view = GNCView()
        view.run_with_sim(sim)
        import matplotlib.pyplot as plt
        tel = sim.telemetry
        if len(tel["time"]) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle("GNC Autonomous Controller — Final Results", fontsize=13)
            axes[0].plot(tel["time"], tel["pos_err"], "b-")
            axes[0].set_title("Position Error [m]")
            axes[0].set_xlabel("Time [s]")
            axes[0].grid(True)
            axes[1].plot(tel["time"], tel["att_err"], "r-")
            axes[1].set_title("Attitude Error [deg]")
            axes[1].set_xlabel("Time [s]")
            axes[1].grid(True)
            plt.tight_layout()
            plt.show()