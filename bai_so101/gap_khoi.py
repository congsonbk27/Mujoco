"""SO-101 (LeRobot) gắp một khối nhỏ đặt vào ô đích — bản đơn giản nhất.

    python bai_so101/gap_khoi.py --xem              # mở cửa sổ xem
    python bai_so101/gap_khoi.py --tron             # khối trụ tròn thay cho khối vuông
    python bai_so101/gap_khoi.py --ngau-nhien 5     # vị trí khối + góc xoay ngẫu nhiên

Không camera: biết sẵn vị trí khối (lấy từ mô phỏng). IK tự viết (damped least squares)
trên 5 khớp, ép kẹp chĩa thẳng xuống và hàm kẹp thẳng hàng với cạnh khối.
"""
import argparse
import pathlib
import time

import mujoco
import mujoco.viewer
import numpy as np

GOC = pathlib.Path(__file__).resolve().parent.parent
MODEL = GOC / "bai_piper/mujoco_menagerie/robotstudio_so101/scene.xml"

CANH = 0.025                      # khối 2,5 cm (in 3D)
DICH = np.array([0.20, -0.12])    # tâm ô đích trên bàn
KEP_MO, KEP_DONG = 0.6, 0.05      # góc khớp kẹp: mở ~6 cm, đóng ~2 cm (siết nhẹ; siết mạnh làm khối trượt)
Z_TREN = 0.08                     # độ cao đi lại phía trên khối
Z_KEP = CANH / 2                  # điểm kẹp trùng tâm khối
# Tư thế gập gọn chờ việc: tổng mômen giữ 0,53 Nm, so với 1,19 Nm khi đứng thẳng (q = 0).
# Tắt hẳn động cơ ở tư thế này thì tay chỉ rũ ~0,1 rad rồi nằm yên trên bàn.
Q_GAP = np.array([0.0, -1.65, 1.55, 1.0, 0.0])
# Camera trên cao: bên hông khu làm việc, nhìn chéo xuống. Đặt phía trước tay thì lúc gắp
# chính cánh tay che mất khối; nhìn từ hông thấy cả khối, ô đích và kẹp.
CAM_VI_TRI, CAM_NHIN = np.array([0.20, -0.33, 0.33]), np.array([0.17, 0.02, 0.02])
CO_ANH = (240, 320)               # (cao, rộng) ảnh camera


def tao_model(tron, xy, goc):
    m = tao_spec(tron, xy, goc).compile()
    return m, mujoco.MjData(m)


def tao_spec(tron, xy, goc):
    sp = mujoco.MjSpec.from_file(str(MODEL))
    w = sp.worldbody
    # Nền trắng trơn như mặt bàn thật (thay sàn ô vuông của Menagerie), trời xám nhạt.
    san = sp.geom("floor")
    san.material, san.rgba = "", [0.85, 0.85, 0.84, 1]
    for t in sp.textures:
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            t.rgb1, t.rgb2 = [0.95, 0.95, 0.95], [0.8, 0.8, 0.8]
    z = CAM_VI_TRI - CAM_NHIN
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    w.add_camera(name="tren_cao", pos=CAM_VI_TRI, xyaxes=[*x, *np.cross(z, x)], fovy=60)
    # Điểm kẹp: gripperframe có sẵn nằm lệch ~2 cm khỏi hàm cố định, hạ xuống là hàm cố định
    # đè lên khối. Đặt điểm mới cách mặt trong hàm cố định (x = -8,1 mm) nửa cạnh khối + 3 mm,
    # lùi 9 mm từ đầu ngón (z = -101 mm) -> tâm khối nằm giữa hai hàm, ngón ôm nửa dưới khối.
    sp.body("gripper").add_site(name="tam_kep", pos=[-0.0081 + CANH / 2 + 0.003, 0, -0.092],
                                quat=[1, 0, 1, 0], group=3)
    b = w.add_body(name="khoi", pos=[*xy, CANH / 2], quat=[np.cos(goc / 2), 0, 0, np.sin(goc / 2)])
    b.add_freejoint()
    g = b.add_geom(name="khoi", rgba=[0.9, 0.3, 0.1, 1], mass=0.015, friction=[1.5, 0.05, 0.005],
                   condim=4, solref=[0.01, 1])
    if tron:
        # Va chạm trụ tròn - hàm kẹp trong MuJoCo hay rung, khối văng. Va chạm dùng lăng trụ
        # 16 cạnh (mặt phẳng, ổn định), còn hình hiển thị vẫn là trụ tròn.
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        dinh = [[CANH / 2 * np.cos(t), CANH / 2 * np.sin(t), z] for z in (-CANH / 2, CANH / 2) for t in a]
        sp.add_mesh(name="lang_tru", uservert=np.ravel(dinh).tolist())
        g.type, g.meshname, g.group = mujoco.mjtGeom.mjGEOM_MESH, "lang_tru", 3
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CANH / 2, CANH / 2, 0],
                   rgba=g.rgba, contype=0, conaffinity=0, mass=0)
    else:
        g.type, g.size = mujoco.mjtGeom.mjGEOM_BOX, [CANH / 2] * 3
    w.add_geom(name="o_dich", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, 0.0005],
               pos=[*DICH, 0.0005], rgba=[0.1, 0.8, 0.2, 0.5], contype=0, conaffinity=0)
    return sp


class OCamera:
    """Chụp ảnh camera trên cao + cổ tay, hiện thành hai ô ở góc dưới phải cửa sổ xem."""
    CAM = [("tren_cao", "TREN CAO"), ("wrist_cam", "CO TAY")]

    def __init__(self, m):
        self.r = mujoco.Renderer(m, *CO_ANH)

    def chup(self, d, ten):
        self.r.update_scene(d, camera=ten)
        return self.r.render()

    def ve(self, viewer, d):
        if viewer.viewport is None:
            return
        ds, x = [], viewer.viewport.width - 10
        for ten, nhan in self.CAM:
            x -= CO_ANH[1]
            ds.append((mujoco.MjrRect(x, 10, CO_ANH[1], CO_ANH[0]), self.chup(d, ten)))
            x -= 8
        viewer.set_images(ds)
        viewer.set_texts([(None, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                           "camera co tay          camera tren cao", None)])


class Tay:
    def __init__(self, m, d, viewer=None):
        self.m, self.d, self.viewer = m, d, viewer
        self.site = m.site("tam_kep").id
        self.ctrl = d.ctrl.copy()
        self.t_xem = time.time()
        self.o_cam = OCamera(m) if viewer is not None else None

    def ik(self, p, goc_ham, q0):
        """Khớp 0-4 để điểm kẹp tới p, trục x (hướng ngón) chĩa xuống, trục y theo góc_ham."""
        m, d = self.m, self.d
        luu = d.qpos.copy()
        q = q0.copy()
        xd = np.array([0, 0, -1.0])
        yd = np.array([np.cos(goc_ham), np.sin(goc_ham), 0])
        J = np.zeros((6, m.nv))
        for _ in range(300):
            d.qpos[:5] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.site].reshape(3, 3)
            e = np.r_[p - d.site_xpos[self.site], np.cross(R[:, 0], xd) + np.cross(R[:, 1], yd)]
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, J[:3], J[3:], self.site)
            A = J[:, :5]
            q += A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), e)
            q = np.clip(q, m.jnt_range[:5, 0], m.jnt_range[:5, 1])
        d.qpos[:] = luu
        mujoco.mj_kinematics(m, d)
        return q, np.linalg.norm(e[:3])

    def chay(self, giay):
        for _ in range(int(giay / self.m.opt.timestep)):
            self.d.ctrl[:] = self.ctrl
            mujoco.mj_step(self.m, self.d)
            if self.viewer is not None and self.d.time % 0.02 < self.m.opt.timestep:
                if self.d.time % 0.2 < self.m.opt.timestep:
                    self.o_cam.ve(self.viewer, self.d)
                self.viewer.sync()
                du = self.d.time - (time.time() - self.t_xem)
                if du > 0:
                    time.sleep(du)

    def toi(self, q, giay=1.5):
        """Đi mượt trong không gian khớp tới q (5 khớp tay)."""
        q_dau = self.ctrl[:5].copy()
        n = int(giay / 0.02)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.ctrl[:5] = q_dau + s * (q - q_dau)
            self.chay(0.02)
        self.chay(0.3)

    def kep(self, v, giay=0.8):
        self.ctrl[5] = v
        self.chay(giay)


def goc_ham_gan(goc_khoi, q_pan):
    """Chọn hướng hàm kẹp thẳng cạnh khối (bội 90°) gần hướng tự nhiên của tay nhất."""
    tu_nhien = q_pan + np.pi / 2
    k = np.round((tu_nhien - goc_khoi) / (np.pi / 2))
    return goc_khoi + k * np.pi / 2


def vi_tri_khoi(seed=None):
    """Vị trí (x, y) và góc xoay của khối: cố định, hoặc ngẫu nhiên trong tầm với theo seed."""
    if seed is None:
        return np.array([0.22, 0.08]), 0.3
    rng = np.random.default_rng(seed)
    r, phi = rng.uniform(0.17, 0.27), rng.uniform(-0.2, 0.9)
    return np.array([r * np.cos(phi), r * np.sin(phi)]), rng.uniform(-np.pi, np.pi)


def gap_dat(tay):
    """Gắp khối đặt vào ô đích rồi gập gọn tay (Q_GAP)."""
    m, d = tay.m, tay.d
    tay.ctrl[5] = KEP_MO
    tay.chay(0.5)

    # vị trí khối thật từ mô phỏng (bản dùng camera sẽ thay chỗ này)
    kid = m.body("khoi").id
    p_khoi = d.xpos[kid].copy()
    goc_khoi = np.arctan2(d.xmat[kid][3], d.xmat[kid][0])
    q = d.qpos[:5].copy()
    gh = goc_ham_gan(goc_khoi, np.arctan2(p_khoi[1], p_khoi[0]))
    gh_dich = np.arctan2(DICH[1], DICH[0]) + np.pi / 2

    buoc = [("tới trên khối", [*p_khoi[:2], Z_TREN], gh, None),
            ("hạ xuống", [*p_khoi[:2], Z_KEP], gh, None),
            ("kẹp", None, None, KEP_DONG),
            ("nhấc lên", [*p_khoi[:2], Z_TREN], gh, None),
            ("tới trên ô đích", [*DICH, Z_TREN], gh_dich, None),
            ("hạ xuống", [*DICH, Z_KEP + 0.002], gh_dich, None),
            ("thả", None, None, KEP_MO),
            ("nhấc lên", [*DICH, Z_TREN], gh_dich, None)]
    for ten, p, g, k in buoc:
        print(ten)
        if k is not None:
            tay.kep(k)
            continue
        q, sai = tay.ik(np.array(p), g, q)
        if sai > 2e-3:
            print(f"  IK không tới được (sai {sai * 1000:.1f} mm)")
        tay.toi(q, 1.0 if ten == "hạ xuống" else 1.5)
    print("gập gọn tay")
    tay.toi(np.zeros(5))           # qua tư thế đứng thẳng trước, tránh quét tay qua khối
    tay.ctrl[5] = 0.0
    tay.toi(Q_GAP, 2.0)


def kiem_tra(m, d):
    """In và trả về True nếu khối nằm đứng trong ô đích (lệch tâm < 1,5 cm)."""
    kid = m.body("khoi").id
    lech = np.linalg.norm(d.xpos[kid][:2] - DICH)
    ok = lech < 0.015 and d.xpos[kid][2] < CANH
    print(f"Khối cách tâm ô đích {lech * 1000:.1f} mm -> {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xem", action="store_true")
    ap.add_argument("--tron", action="store_true", help="khối trụ tròn thay cho khối vuông")
    ap.add_argument("--ngau-nhien", type=int, metavar="SEED")
    a = ap.parse_args()

    m, d = tao_model(a.tron, *vi_tri_khoi(a.ngau_nhien))
    viewer = mujoco.viewer.launch_passive(m, d) if a.xem else None
    tay = Tay(m, d, viewer)
    gap_dat(tay)
    ok = kiem_tra(m, d)
    if viewer is not None:
        while viewer.is_running():
            tay.chay(0.1)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
