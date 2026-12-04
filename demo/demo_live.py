"""Demo live cho khách: robot 6DOF xếp kim tự tháp 3 cốc bằng camera, khách được "phá".

Chạy:
    python demo/demo_live.py              # mở viewer, chạy liên tục
    python demo/demo_live.py --thu 50     # không cửa sổ: chạy 50 lần, tự bấm phím ngẫu nhiên, đếm lỗi
    python demo/demo_live.py --piper      # dùng cánh tay AgileX PiPER (cần model Menagerie, xem bai_piper)

Phím (bấm trong cửa sổ viewer):
    Space   tạm dừng / chạy tiếp
    R       rải lại cốc ngẫu nhiên, chạy lại từ đầu
    1 2 3   dời cốc C1 / C2 / C3 tới chỗ ngẫu nhiên (cốc chưa xếp, tay chưa cầm)
    T       làm đổ một cốc chưa xếp -> robot thấy cốc nằm, tự dựng lại (cần 6DOF)
    N       bật/tắt nhiễu camera mạnh (10 mm)
    E       bật/tắt lệch encoder 2° mọi khớp -> bản nâng cấp tự hiệu chỉnh lại
    C       chuyển bản nâng cấp <-> bản cũ (so sánh ngay trước mặt khách)
    V       bật/tắt 6 khối nhiều cỡ, cùng màu 3 cốc trên bàn: lọc màu HSV nhận nhầm khối là cốc, YOLO (--yolo) thì không

Tay cầm chơi game (nếu cắm, /dev/input/js*; xem tay_cam.py):
    Start   bật chế độ LÁI TAY (robot dừng tự xếp); bấm lại -> rải lại cốc, robot tự xếp từ đầu như phím R
    cần trái  tay tiến/lùi, trái/phải     cần phải (dọc)  lên/xuống     LB / RB  xoay cổ tay
    nút 2   đóng kẹp                      nút 3  mở kẹp

Các phím này trùng phím tắt hiển thị của viewer MuJoCo (T = trong suốt, C = điểm tiếp xúc, 1-3 = nhóm
geom...). Demo tự trả các cờ hiển thị về như cũ, nên bấm phím không làm cảnh bị đổi.
"""

import argparse
import pathlib
import sys
import time
import unicodedata

import mujoco
import numpy as np

GOC = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC / "bai_camera"))
sys.path.insert(0, str(GOC / "bai_coc_nam"))
import xep_coc_camera as X  # noqa: E402
from coc_nam import dat_coc_nam, ke_hoach_dung_coc  # noqa: E402
from gap_do import KHOP_TAY  # noqa: E402
from realsense import CameraRealSense  # noqa: E402
from tu_hieu_chinh import tu_hieu_chinh  # noqa: E402
from xep_coc import CAO, NGON_MO, TEN_COC, vi_tri_kim_tu_thap  # noqa: E402
from tay_cam import TayCam  # noqa: E402
from giam_sat import CanhDoi, GiamSat  # noqa: E402

NHIEU_THUONG, NHIEU_MANH = 0.002, 0.010
LECH_ENCODER = 2.0      # độ
SO_LAN_THU = 10         # mỗi cốc: số lần nhìn-gắp-đặt tối đa
PHIM = {32: "space", ord("R"): "R", ord("1"): "1", ord("2"): "2", ord("3"): "3",
        ord("T"): "T", ord("N"): "N", ord("E"): "E", ord("C"): "C", ord("V"): "V"}
# phím V: khối gây nhiễu, khối i cùng màu cốc i % 3. Nửa cạnh (x, y, z) m, trong khoảng YOLO đã gặp khi
# huấn luyện (bai_yolo/sinh_du_lieu.py). 3 khối đầu là bản cũ 5x5x10 cm.
CO_KHOI = [(0.025, 0.025, 0.05)] * 3 + [(0.015, 0.015, 0.03), (0.035, 0.02, 0.025), (0.04, 0.04, 0.06)]
KHOI_NHIEU = [f"khoi_nhieu_{i + 1}" for i in range(len(CO_KHOI))]
KC_KHOI_DAT, KC_KHOI_DOI = 0.15, 0.13   # m: đặt khối cách tâm cốc >= 15 cm; cốc lăn tới < 13 cm thì dời khối
SAI_SO_NGON = 1e-6      # lệnh ngón cách NGON_MO ít hơn mức này = kẹp đang mở hẳn (không đang đóng / đang kẹp)


class LechLon(Exception):
    """Camera thấy tay lệch bất thường: bộ bù encoder không còn đúng, cần hiệu chỉnh lại."""


class ChayLai(Exception):
    pass


def khong_dau(s):
    """Font của viewer MuJoCo chỉ có ASCII -> bỏ dấu tiếng Việt."""
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


class BuocDemo:
    """Trộn vào lớp robot: mỗi bước mô phỏng xử lý phím / tạm dừng / vẽ lớp phủ."""

    def __init__(self, demo, *a, **k):
        super().__init__(*a, **k)
        self.demo = demo

    def buoc(self, n):
        for _ in range(n):
            self.demo.xu_ly()
            super().buoc(1)
            if self.demo.ghi is not None and int(round(self.d.time / self.m.opt.timestep)) % 20 == 0:
                self.demo.quay_khung()                 # 20 bước x 2 ms = 25 khung/giây thời gian mô phỏng


class RoBotDemo(BuocDemo, X.RoBot):
    # Tư thế chờ khi chụp: quay đế ra phía sau (không có cốc). Tư thế của bài camera (đế = 0) làm cánh
    # tay che dải y ~ 0 -> chỉ thấy nửa cốc nằm, nhận nhầm là cốc đứng (đo: bỏ sót 5/40 -> 1/40).
    Q_CHO = np.r_[2.6, X.Q_CHO[1:]]


class Demo:
    def __init__(self, xem=True, seed=0, quay=None, piper=False):
        self.piper = piper
        self.m = self.tao_model(piper)
        self.lech_enc_piper = np.zeros(6)
        self.ghi, self.anh_cuoi, self.kich_ban, self.tu_bam = None, None, [], False
        if quay:
            self.chuan_bi_quay(quay)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.cam = CameraRealSense(self.m, seed=seed)
        self.giam_sat = GiamSat(self.m, self.cam, seed)
        self.pha = None                           # việc tay đang làm: "gap", "cam", "dung", "hieu_chinh" hoặc None
        self.dang_dung = None                     # cốc đang được dựng lại
        if piper:
            self.cam_cotay = CameraRealSense(self.m, "realsense_cotay")
        self.lenh = []                            # phím chờ xử lý (viewer gọi từ luồng khác)
        self.tam_dung = False
        self.nang_cap, self.nhieu_manh, self.lech_enc, self.co_khoi = True, False, False, False
        self.can_hieu_chinh = True
        self.bu = np.zeros(len(KHOP_TAY))
        self.so_lan = self.so_dat = 0
        self.trang_thai = ""
        self.da_xep, self.dang_cam = set(), None
        self.dem = 0
        self.viewer = self.mo_viewer() if xem else None
        self.tay_cam = TayCam() if xem else None
        if self.tay_cam is not None and self.tay_cam.co():
            print(f"Tay cầm: {self.tay_cam.ten} (Start = lái tay)")

    def tao_model(self, piper):
        if piper:
            # PiPER (bai_piper): cần model Menagerie; camera trên cao điều khiển, như xep_coc_piper_camera.tao_model
            sys.path.insert(0, str(GOC / "bai_piper"))
            import xep_coc_piper_camera as C
            self.C = C
            spec = C.P.tao_spec()
            X.gan_camera(spec, "link6", z_tai=0.0, kc=C.TayPiper.KC_MARKER)
            C.gan_cam_cotay(spec)
        else:
            spec = mujoco.MjSpec.from_file(str(X.XML_GOC))
            X.gan_camera(spec, "ban_tay")          # luôn gắn marker; bản cũ chỉ không dùng tới
        for ten, co in zip(KHOI_NHIEU, CO_KHOI):   # phím V: khối không va chạm, chỉ để nhìn
            b = spec.worldbody.add_body(name=ten, pos=[0, 0, -1])
            b.add_geom(name=ten, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(co),
                       pos=[0, 0, co[2]], contype=0, conaffinity=0)
        m = spec.compile()
        # giữ kích thước cảnh như model gốc: khối cất dưới sàn làm đổi stat.extent -> đổi znear/zfar camera
        # -> ảnh depth khác chút -> kết quả không còn khớp bản trước khi có phím V
        goc = self.C.tao_model() if piper else X.tao_model(nang_cap=True)
        m.stat.extent, m.stat.center[:] = goc.stat.extent, goc.stat.center
        for i, ten in enumerate(KHOI_NHIEU):       # tô cùng màu cốc (material nếu có)
            g = m.geom(m.body(TEN_COC[i % 3]).geomadr[0])
            m.geom_rgba[m.geom(ten).id] = m.mat_rgba[g.matid[0]] if g.matid[0] >= 0 else g.rgba
        return m

    def chuan_bi_quay(self, quay):
        """Renderer + camera + file video + font cho chế độ quay video."""
        import imageio
        from PIL import ImageFont
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 1280, 720
        self.rd = mujoco.Renderer(self.m, 720, 1280)
        self.cam_quay = mujoco.MjvCamera()
        self.cam_quay.lookat[:] = [0.22, 0.0, 0.25]      # nhìn chéo từ trước-trái: thấy cốc, tay, chỗ xếp tháp
        self.cam_quay.distance, self.cam_quay.azimuth, self.cam_quay.elevation = 1.55, -150, -30
        self.ghi = imageio.get_writer(quay, fps=25, quality=7, macro_block_size=8)
        self.font = self.font_nho = None
        for ten in ("arial.ttf", "DejaVuSans.ttf"):   # font có dấu tiếng Việt (Windows / Ubuntu)
            try:
                self.font, self.font_nho = ImageFont.truetype(ten, 26), ImageFont.truetype(ten, 20)
                break
            except OSError:
                pass

    def mo_viewer(self):
        import mujoco.viewer as mjv
        v = mjv.launch_passive(self.m, self.d, key_callback=self.phim)
        with v.lock():
            self.co0 = v.opt.flags.copy()
            self.nhom0 = v.opt.geomgroup.copy()
        v.cam.lookat[:] = [0.2, 0.05, 0.12]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.5, -105, -30
        return v

    # ---------------- phím ----------------
    def phim(self, ma):
        if ma in PHIM:
            self.lenh.append(PHIM[ma])

    def xu_ly(self):
        if self.tay_cam is not None and 9 in self.tay_cam.doc() and getattr(self, "robot", None) is not None:
            self.lai_tay()
        while self.lenh:
            self.lam(self.lenh.pop(0))
        while self.tam_dung and self.viewer is not None and self.viewer.is_running():
            while self.lenh:
                self.lam(self.lenh.pop(0))
            self.ve()
            self.viewer.sync()
            time.sleep(0.02)
        self.dem += 1
        if self.viewer is not None and self.dem % 125 == 0:
            self.anh_truc_tiep()
        if self.dem % 25 == 0:
            if self.co_khoi:
                self.tranh_khoi()
            self.ve()
        self.buoc_giam_sat()

    def buoc_giam_sat(self):
        """Giám sát camera giữa 2 lần nhìn (chỉ bản nâng cấp), ở mọi việc tay đang làm: theo dõi cốc chưa xếp,
        trừ cốc đang cầm và cốc đang dựng. Chỉ khi đang tiến tới cốc với kẹp mở hẳn mới được ngắt (GiamSat
        ném CanhDoi); lúc khác chỉ báo, robot làm xong việc đang làm rồi lần nhìn sau xử lý."""
        rb = getattr(self, "robot", None)
        if rb is None or not self.nang_cap:
            return
        gap = self.pha == "gap"
        theo_doi = [c for c in TEN_COC if c not in self.da_xep and c != self.dang_dung and (gap or c != self.dang_cam)]
        duoc_ngat = gap and abs(self.d.ctrl[rb.act_ngon] - rb.NGON_MO) < SAI_SO_NGON
        so_cu = len(self.giam_sat.su_kien)
        try:
            self.giam_sat.buoc(self.d, theo_doi, self.dang_cam if gap else None, duoc_ngat)
        finally:
            if len(self.giam_sat.su_kien) > so_cu:
                self.hien_khung_giam_sat()

    def hien_khung_giam_sat(self):
        """Khung giám sát vừa báo sự kiện: hiện lên ô camera (khoanh đỏ cốc nằm), như ảnh của một lần nhìn."""
        if self.viewer is None and self.ghi is None:
            return
        color, thay = self.giam_sat.khung_cuoi
        self.anh_cuoi, self.anh_cao_truc_tiep = self.anh_camera(color, thay), False
        self.ve(self.anh_cuoi)

    def lai_tay(self):
        """Chế độ lái tay bằng tay cầm: cần analog dời đích TCP, IK (seed = góc hiện tại) ra góc khớp.
        Thoát (Start) -> ChayLai: cảnh đã bị đổi nên robot chạy lại từ đầu."""
        rb, tc, m, d = self.robot, self.tay_cam, self.m, self.d
        print(">>> LÁI TAY bằng tay cầm (Start để thoát)")
        ngon = d.ctrl[rb.act_ngon]
        n = 10                                         # bước mô phỏng mỗi vòng
        dt = n * m.opt.timestep
        # Tư thế lúc bấm Start có thể không chúc xuống (vd. Q_CHO dựng đứng) -> IK bước nhỏ không tới được.
        # Đi trong không gian khớp tới tư thế chúc xuống phía trước bàn rồi mới lái (không gọi rb.toi_khop:
        # nó gọi buoc -> xu_ly -> đọc tay cầm lồng nhau).
        p, goc = np.array([0.35, 0.0, 0.30]), np.pi / 2
        q0, q1 = rb.q.copy(), rb.giai_ik_moi(p, [0.0, 1.0, 0.0])
        for i in range(1, 101):
            s = 3 * (i / 100) ** 2 - 2 * (i / 100) ** 3
            d.ctrl[rb.act_tay] = rb.lenh_khop((1 - s) * q0 + s * q1)
            for _ in range(n):
                mujoco.mj_step(m, d)
                if not rb.nhip(d):
                    raise SystemExit(0)
        rb.q = q1
        while self.viewer.is_running():
            bam = tc.doc()
            if 9 in bam or not tc.co():
                print(">>> Thoát lái tay -> chạy lại từ đầu")
                raise ChayLai()
            v = np.array([-tc.truc_chet(1), -tc.truc_chet(0), -tc.truc_chet(3)]) * [0.15, 0.15, 0.10]
            p_moi = p + v * dt
            p_moi[2] = max(p_moi[2], 0.02)
            goc_moi = goc + (tc.nut[5] - tc.nut[4]) * 1.0 * dt
            y = np.array([np.cos(goc_moi), np.sin(goc_moi), 0.0])
            q, ss = rb.ik.giai(rb.q, p_moi, y)
            if ss < 5e-3:                              # ngoài tầm với -> đứng yên chỗ cũ
                rb.q, p, goc = q, p_moi, goc_moi
            if tc.nut[1]:
                ngon = rb.NGON_DONG
            if tc.nut[2]:
                ngon = rb.NGON_MO
            d.ctrl[rb.act_tay] = rb.lenh_khop(rb.q)
            d.ctrl[rb.act_ngon] = ngon
            for _ in range(n):
                mujoco.mj_step(m, d)
                if not rb.nhip(d):
                    raise SystemExit(0)
            self.trang_thai = "LAI TAY: can trai/phai di chuyen, LB/RB xoay, nut 2/3 kep/mo, Start thoat"
            self.dem += 1
            if self.dem % 125 == 0:
                self.anh_truc_tiep()
            if self.dem % 5 == 0:
                self.ve()

    def anh_truc_tiep(self):
        """Ô camera trực tiếp ~4 lần/giây. Cổ tay PiPER: luôn (chỉ để xem, điều khiển dùng camera trên cao).
        Trên cao: chỉ tới lần chụp đầu (sau tự hiệu chỉnh); từ đó ô này là ảnh chụp có khoanh cốc."""
        if self.piper:
            c = self.cam_cotay
            c.r_mau.update_scene(self.d, c.cam, c.tuy_chon)
            self.anh_cotay = self.C.anh_nho(c.r_mau.render(), {}, "CAMERA CO TAY")
        if self.anh_cuoi is None or getattr(self, "anh_cao_truc_tiep", False):
            c = self.cam
            c.r_mau.update_scene(self.d, c.cam, c.tuy_chon)
            self.anh_cuoi, self.anh_cao_truc_tiep = self.anh_camera(c.r_mau.render(), {}), True

    def lam(self, k):
        """Xử lý một phím (xem docstring đầu file)."""
        if k == "space":
            self.tam_dung = not self.tam_dung
            print("TẠM DỪNG" if self.tam_dung else "Chạy tiếp")
        elif k == "R":
            self.tam_dung = False
            raise ChayLai()
        elif k in "123":
            self.khach_doi_coc(TEN_COC[int(k) - 1])
        elif k == "T":
            self.khach_lam_do()
        elif k == "N":
            self.nhieu_manh = not self.nhieu_manh
            self.cam.nhieu = NHIEU_MANH if self.nhieu_manh else NHIEU_THUONG
            print(f">>> Nhiễu camera: {self.cam.nhieu * 1000:.0f} mm")
        elif k == "E":
            self.doi_lech_encoder()
        elif k == "C":
            self.doi_ban()
        elif k == "V":
            self.co_khoi = not self.co_khoi
            self.dat_khoi()
            print(f">>> Khối cùng màu cốc: {'BẬT' if self.co_khoi else 'tắt'}")

    def dat_khoi(self, chi=KHOI_NHIEU):
        """Đặt các khối gây nhiễu `chi` vào chỗ trống (tránh cốc, khu xếp tháp, các khối còn lại),
        hoặc cất xuống dưới sàn nếu đang tắt."""
        m, d = self.m, self.d
        coc = self.tam_coc() + [d.site_xpos[m.site("dich").id][:2].copy()]
        khoi = [m.body_pos[m.body(k).id][:2].copy() for k in KHOI_NHIEU
                if k not in chi and m.body_pos[m.body(k).id][2] > -0.5]
        for ten in chi:
            xy = None
            for _ in range(300 if self.co_khoi else 0):
                # khối chỉ cần camera trên cao thấy, không cần tay với tới -> rải rộng hơn vùng cốc
                r, g = self.rng.uniform(0.2, 0.65), self.rng.uniform(-1.6, 1.2)
                p = np.array([r * np.cos(g), r * np.sin(g)])
                if all(np.linalg.norm(p - q) > KC_KHOI_DAT for q in coc) and \
                        all(np.linalg.norm(p - q) > 0.10 for q in khoi) and self.trong_anh(p):
                    xy = p
                    break
            if xy is not None:
                khoi.append(xy)
            m.body_pos[m.body(ten).id] = [xy[0], xy[1], 0] if xy is not None else [0, 0, -1]
        mujoco.mj_kinematics(m, d)

    def trong_anh(self, xy, le=40):
        """Điểm xy trên mặt bàn nằm trong ảnh camera trên cao, cách mép >= le điểm ảnh."""
        c, d = self.cam, self.d
        q = d.cam_xmat[c.cam].reshape(3, 3).T @ (np.r_[xy, 0.0] - d.cam_xpos[c.cam])
        if q[2] >= 0:
            return False
        u, v = c.cx + c.fx * q[0] / -q[2], c.cy - c.fy * q[1] / -q[2]
        return le <= u <= 2 * c.cx - le and le <= v <= 2 * c.cy - le

    def tam_coc(self, ten=TEN_COC):
        """Tâm hình học các cốc (geom, không phải gốc body: cốc nằm đổ thì gốc ở miệng, thân dài 9 cm)."""
        return [self.d.geom_xpos[self.m.body(c).geomadr[0]][:2].copy() for c in ten]

    def tranh_khoi(self):
        """Cốc chưa xếp lăn / bị dời tới sát khối (khối không va chạm: cốc lọt vào trong, mặt khối che mặt cốc,
        robot gắp vào khối) -> dời khối đó đi chỗ khác. Khối chỉ là nhiễu thị giác, không được thành vật cản."""
        coc = self.tam_coc([c for c in TEN_COC if c not in self.da_xep and c != self.dang_cam])
        gan = [k for k in KHOI_NHIEU if self.m.body_pos[self.m.body(k).id][2] > -0.5
               and any(np.linalg.norm(self.m.body_pos[self.m.body(k).id][:2] - q) < KC_KHOI_DOI for q in coc)]
        if gan:
            self.dat_khoi(gan)
            print(f">>> Cốc lăn sát khối -> dời {len(gan)} khối ra chỗ trống")

    def khach_doi_coc(self, ten):
        m, d = self.m, self.d
        if ten in self.da_xep or ten == self.dang_cam:
            print(f">>> Khách dời {ten}: cốc đã xếp / đang cầm -> bỏ qua")
            return
        xy = self.cho_trong(ten)
        if xy is None:
            return
        a = m.joint(m.body(ten).jntadr[0]).qposadr[0]
        d.qpos[a:a + 7] = [xy[0], xy[1], 0.0, 1, 0, 0, 0]
        d.qvel[m.joint(m.body(ten).jntadr[0]).dofadr[0]:][:6] = 0
        print(f">>> Khách dời {ten} tới {np.round(xy, 2)}")

    def khach_lam_do(self):
        m, d = self.m, self.d
        ung_vien = [c for c in TEN_COC if c not in self.da_xep and c != self.dang_cam]
        if not ung_vien:
            print(">>> Không còn cốc nào để làm đổ")
            return
        ten = ung_vien[int(self.rng.integers(len(ung_vien)))]
        dat_coc_nam(m, d, ten, d.body(ten).xpos[:2].copy(), self.rng.uniform(-np.pi, np.pi))
        d.qvel[m.joint(m.body(ten).jntadr[0]).dofadr[0]:][:6] = 0
        print(f">>> Khách làm đổ {ten}")

    def doi_lech_encoder(self):
        m = self.m
        self.lech_enc = not self.lech_enc
        dau = self.rng.choice([-1, 1], size=len(KHOP_TAY))
        if self.piper:
            # PiPER có khâu tích phân bám ENCODER -> lệch encoder mô phỏng bằng sai số đọc encoder
            # (biasprm như tay tự dựng sẽ bị khâu tích phân bù mất)
            self.lech_enc_piper = np.radians(LECH_ENCODER) * dau * self.lech_enc
            self.robot.lech_enc = self.lech_enc_piper.copy()
        for i, j in enumerate(KHOP_TAY if not self.piper else []):
            a = m.actuator(j).id
            m.actuator_biasprm[a, 0] = (m.actuator_gainprm[a, 0] * np.radians(LECH_ENCODER) * dau[i]
                                        if self.lech_enc else 0.0)
        self.can_hieu_chinh = True
        print(f">>> Encoder: {'LỆCH 2 độ' if self.lech_enc else 'chuẩn'}")

    def doi_ban(self):
        self.nang_cap = not self.nang_cap
        if self.nang_cap:
            self.can_hieu_chinh = True
        else:
            self.bu[:] = 0
            self.robot.bu[:] = 0
            self.cam.R_sua, self.cam.t_sua = np.eye(3), np.zeros(3)
        print(f">>> Chuyển sang bản {'NÂNG CẤP' if self.nang_cap else 'CŨ'}")

    def cho_trong(self, ten):
        """Chỗ ngẫu nhiên trong tầm với, cách cốc khác và khu xếp tháp >= 16 cm."""
        khac = [self.d.body(c).xpos[:2] for c in TEN_COC if c != ten] + [self.tam]
        r0, r1, kc = (*self.C.P.R_RAI, 0.15) if self.piper else (0.3, 0.46, 0.16)   # PiPER tầm với ngắn hơn
        for _ in range(200):
            r, g = self.rng.uniform(r0, r1), self.rng.uniform(-1.2, 0.0)
            xy = np.array([r * np.cos(g), r * np.sin(g)])
            if all(np.linalg.norm(xy - q) > kc for q in khac) and (not self.piper or self.C.P.trong_khu(xy)):
                return xy
        return None

    # ---------------- lớp phủ ----------------
    def ve(self, anh=None):
        v = self.viewer
        if v is None:
            return
        with v.lock():
            v.opt.flags[:] = self.co0                  # chặn phím tắt hiển thị của viewer
            v.opt.geomgroup[:] = self.nhom0
        trai = "Trang thai\nBan\nCamera\nEncoder\nKet qua"
        phai = "\n".join([
            khong_dau(self.trang_thai)[:70] + ("   [TAM DUNG]" if self.tam_dung else ""),
            "NANG CAP (tu hieu chinh + chinh tay bang camera)" if self.nang_cap else "CU (khong hieu chinh)",
            "nhieu manh 10 mm" if self.nhieu_manh else "binh thuong",
            "LECH 2 do" if self.lech_enc else "chuan",
            f"{self.so_dat}/{self.so_lan} lan dat"])
        phim = "Space dung | R chay lai | 1 2 3 doi coc | T lam do coc | N nhieu | E encoder | C cu/moi"
        if self.tay_cam is not None and self.tay_cam.co():
            phim += " | tay cam: Start lai tay"
        v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT, trai, phai),
                     (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, phim, None)])
        o = [a for a in (anh if anh is not None else self.anh_cuoi, getattr(self, "anh_cotay", None))
             if a is not None]
        if o and v.viewport is not None and (anh is not None or self.dem % 125 == 0):
            ds, x = [], v.viewport.width - 10           # ô camera trên cao sát mép phải, ô cổ tay bên trái nó
            for a in o:
                h, w = a.shape[:2]
                x -= w
                ds.append((mujoco.MjrRect(x, 40, w, h), a))
                x -= 8
            v.set_images(ds)

    def anh_camera(self, color, thay):
        """Ảnh camera thu nhỏ 1/2, đánh dấu cốc tìm được (xanh = đứng, đỏ = nằm)."""
        from PIL import Image, ImageDraw
        im = Image.fromarray(color[::2, ::2].copy())
        ve = ImageDraw.Draw(im)
        for ten, t in thay.items():
            u, v = t["uv"][0] / 2, t["uv"][1] / 2
            mau = (255, 40, 40) if t.get("nam") else (0, 255, 0)
            ve.ellipse([u - 9, v - 9, u + 9, v + 9], outline=mau, width=2)
            ve.text((u + 11, v - 6), ten.upper() + (" NAM" if t.get("nam") else ""), fill=mau,
                    stroke_width=2, stroke_fill=(0, 0, 0))
        ve.text((6, 4), "REALSENSE", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        return np.asarray(im)

    # ---------------- một lần xếp tháp ----------------
    def nhin(self):
        ghi = []
        thay = X.nhin(self.robot, self.cam, ghi)
        self.giam_sat.cap_nhat(ghi[-1][0], ghi[-1][1], thay)
        if self.viewer is not None or self.ghi is not None:
            self.anh_cuoi, self.anh_cao_truc_tiep = self.anh_camera(ghi[-1][0], thay), False
            self.ve(self.anh_cuoi)
        return thay

    def quay_khung(self):
        """Một khung video: cảnh 3D + dòng trạng thái (có dấu) + ô camera."""
        from PIL import Image, ImageDraw
        self.rd.update_scene(self.d, self.cam_quay)
        im = Image.fromarray(self.rd.render())
        if self.anh_cuoi is not None:
            o = Image.fromarray(self.anh_cuoi)
            im.paste(o, (1280 - o.width - 16, 720 - o.height - 16))
        ve = ImageDraw.Draw(im)
        f, fn = self.font, self.font_nho
        chu = (khong_dau if f is None else str)
        dong = [chu(self.trang_thai)[:80],
                "Bản: " + ("NÂNG CẤP (tự hiệu chỉnh + chỉnh tay bằng camera)" if self.nang_cap else "CŨ"),
                "Camera: " + ("nhiễu mạnh 10 mm" if self.nhieu_manh else "bình thường")
                + "    Encoder: " + ("LỆCH 2°" if self.lech_enc else "chuẩn"),
                f"Kết quả: {self.so_dat}/{self.so_lan} lần đạt"]
        ve.rectangle([0, 0, 1280, 132], fill=(0, 0, 0))
        for i, s in enumerate(dong):
            ve.text((16, 8 + i * 30), chu(s), font=f if i == 0 else fn, fill=(255, 255, 255) if i else (255, 220, 80))
        self.ghi.append_data(np.asarray(im))

    def dung_coc(self, ten, t, khac=()):
        print(f"Thấy {ten} NẰM ĐỔ -> dựng lại (xoay bàn tay 90 độ)")
        self.pha, self.dang_dung = "dung", ten
        self.giam_sat.quen(ten)                        # cốc này sắp đứng ở chỗ mới: mốc cũ không còn đúng
        try:
            self.dung_coc_nam(t, khac)
        finally:
            self.pha, self.dang_dung = None, None

    def dung_coc_nam(self, t, khac):
        """Các động tác dựng một cốc nằm (thấy ở t) lên."""
        rb = self.robot
        if self.piper:                                 # PiPER: nghiêng ±45° (cổ tay chỉ ±70°), xem bai_piper
            self.C.dung_coc(rb, t["mieng"], t["truc"], khac)
            return
        buoc = ke_hoach_dung_coc(t["mieng"], t["truc"])
        _, p, y, _, n, T = buoc[0]
        rb.toi_khop(rb.giai_ik_moi(p, y), n, T=1.5)
        for _, p, y, z, n, T in buoc[1:]:
            rb.toi(p, n, T, y=y, z=z)

    def rai_coc(self, seed):
        """Đặt lại tay + rải 3 cốc ngẫu nhiên (theo seed) trong vùng với tới, cách nhau và cách tháp."""
        m, d = self.m, self.d
        rng = np.random.default_rng(seed)
        if self.piper:                                 # model PiPER không có keyframe: đặt tay ở tư thế chờ
            C = self.C
            mujoco.mj_resetData(m, d)
            d.qpos[[m.joint(j).qposadr[0] for j in C.P.KHOP]] = C.TayPiper.Q_CHO
            d.ctrl[[m.actuator(j).id for j in C.P.KHOP]] = C.TayPiper.Q_CHO
            vung = (*C.P.R_RAI, -1.2, 0.2, 0.15)
        else:
            mujoco.mj_resetDataKeyframe(m, d, m.key("san_sang").id)
            vung = (0.28, 0.5, -1.3, 0.1, 0.16)
        r0, r1, g0, g1, kc = vung
        da_dat, lan = [], 0
        while len(da_dat) < 3:
            lan += 1
            if lan % 200 == 0:                         # vùng nhỏ (PiPER): 2 cốc đầu có thể chiếm hết chỗ
                da_dat = []
            r, g = rng.uniform(r0, r1), rng.uniform(g0, g1)
            p = np.array([r * np.cos(g), r * np.sin(g)])
            if all(np.linalg.norm(p - q) > kc for q in da_dat) and \
                    (not self.piper or (np.linalg.norm(p - self.C.P.TAM_THAP) > 0.15 and self.C.P.trong_khu(p))):
                da_dat.append(p)
        for c, p in zip(TEN_COC, da_dat):
            a = m.joint(m.body(c).jntadr[0]).qposadr[0]
            d.qpos[a:a + 2] = p
        mujoco.mj_forward(m, d)
        if self.co_khoi:                               # rải lại cốc: dời khối theo, tránh chồng lên cốc mới
            self.dat_khoi()

    def tao_robot(self):
        """Robot mới cho lần chạy này (giữ bộ bù đã hiệu chỉnh), hẹn sẵn các phím phá."""
        lop = type("PiperDemo", (BuocDemo, self.C.TayPiper), {}) if self.piper else RoBotDemo
        self.robot = rb = lop(self, self.m, self.d, self.viewer)
        rb.bu = self.bu.copy()
        if self.piper:
            rb.lech_enc = self.lech_enc_piper.copy()
        if self.tu_bam:
            self.hen_phim(rb)
        for t, p in self.kich_ban:                     # chế độ quay video: phím hẹn sẵn theo kịch bản
            rb.su_kien.append((self.d.time + t, lambda p=p: self.lenh.append(p)))
        return rb

    def tu_hieu_chinh(self, rb):
        print("Tự hiệu chỉnh encoder + camera...")
        self.can_hieu_chinh = False   # xoá TRƯỚC: bấm E giữa chừng thì lần sau hiệu chỉnh lại
        # Đo từ trạng thái "chưa bù": nếu còn bộ bù cũ, kết quả là phần lệch CÒN LẠI chứ không
        # phải lệch thật -> ghi đè lên bộ bù làm sai số cộng dồn mỗi lần bấm E (2 -> 4 -> 7 độ...).
        rb.bu[:] = 0
        self.cam.R_sua, self.cam.t_sua = np.eye(3), np.zeros(3)
        self.pha = "hieu_chinh"
        try:
            delta = tu_hieu_chinh(rb, self.cam)[0]
        finally:
            self.pha = None
        if delta is not None and np.degrees(np.abs(delta)).max() < 6:
            self.bu = rb.bu.copy()
            print(f"Tự hiệu chỉnh xong: lệch encoder {np.round(np.degrees(delta), 1)} độ")
        else:                         # kết quả vô lý (bị phá giữa chừng...) -> bỏ, lần sau làm lại
            rb.bu[:] = 0
            self.bu[:] = 0
            self.cam.R_sua, self.cam.t_sua = np.eye(3), np.zeros(3)
            self.can_hieu_chinh = True
            print("Tự hiệu chỉnh không tin được -> bỏ, sẽ làm lại")

    def thu_mot_lan(self, rb, i, ten, dich):
        """Một lần nhìn - xử lý cho cốc `ten`. Trả về True khi đã đặt xong cốc."""
        thay = self.nhin()
        nam = [c for c, t in thay.items() if t.get("nam") and c not in self.da_xep]
        if nam:
            self.dung_coc(nam[0], thay[nam[0]], [t for c, t in thay.items() if c != nam[0]])
            return False
        if ten not in thay:
            print(f"Camera không thấy {ten}")
            return False
        self.dang_cam = ten
        p_gap = thay[ten]["goc"]
        self.pha = "gap"
        try:
            if not X.gap(rb, p_gap, self.nang_cap, self.cam, self.bao_lech_lon()):
                return False
        except LechLon:
            self.can_hieu_chinh = True            # tay đang trống -> vòng thử sau hiệu chỉnh ngay
            return False
        except CanhDoi as e:
            self.nhac_tay_trong(rb, e)
            return False
        finally:
            self.pha = "cam"
        p_dat = dich[i]
        if ten == "coc3" and "coc1" in thay and "coc2" in thay:
            p_dat = (thay["coc1"]["goc"] + thay["coc2"]["goc"]) / 2 + np.array([0, 0, CAO])
        try:
            if X.dat(rb, p_dat, self.cam, self.nang_cap, self.bao_lech_lon()):
                self.da_xep.add(ten)
                return True
        except LechLon:
            # Hiệu chỉnh khi đang kẹp cốc làm cốc xê dịch trong kẹp (PiPER servo mềm) -> trả cốc về
            # chỗ vừa gắp (chắc chắn trống), nhả ra, rồi hiệu chỉnh với tay trống.
            self.tra_coc(rb, p_gap)
            self.can_hieu_chinh = True
        return False

    def bao_lech_lon(self):
        """PiPER + bản nâng cấp: hàm báo lệch bất thường cho chinh_tay; tay 6DOF giữ cách cũ."""
        if not (self.piper and self.nang_cap):
            return None

        def bao():
            print("    (lệch bất thường -> nghi encoder đổi, hiệu chỉnh lại)")
            raise LechLon()
        return bao

    def nhac_tay_trong(self, rb, e):
        """Ngắt giữa lúc tiến tới cốc (tay trống, kẹp mở): lấy lại tư thế từ encoder (động tác bị ngắt
        nên rb.q / rb.p chưa cập nhật), rồi nhấc thẳng lên độ cao di chuyển nếu đang thấp hơn."""
        self.pha = None
        print(f"    -> ngắt: {e.ten} {'đổ' if e.loai == 'do' else 'bị dời'}, nhấc tay lên rồi nhìn lại")
        rb.q = rb.doc_encoder() + rb.bu
        rb.cap_nhat_tcp()
        rb.ngon = rb.NGON_MO
        if rb.p[2] < rb.Z_DI:
            rb.toi([rb.p[0], rb.p[1], rb.Z_DI], rb.NGON_MO, T=0.8)

    def tra_coc(self, rb, p):
        """Đặt cốc đang cầm về vị trí p, nhả kẹp, nhấc tay lên."""
        x, y, z = p
        rb.cho_toi([x, y], rb.NGON_DONG)
        rb.toi([x, y, z + rb.Z_KEP + rb.THA_CAO], rb.NGON_DONG, T=1.8)
        rb.toi([x, y, z + rb.Z_KEP + rb.THA_CAO], rb.NGON_MO, T=0.6)
        rb.toi([x, y, rb.Z_DI], rb.NGON_MO, T=1.2)

    def xep_mot_coc(self, rb, i, ten, dich):
        """Thử tối đa SO_LAN_THU lần cho cốc `ten`. Trả về True khi đặt xong."""
        print(f"Xếp {ten}")
        for _ in range(SO_LAN_THU):
            if self.nang_cap and self.can_hieu_chinh:
                self.tu_hieu_chinh(rb)
            try:
                if self.thu_mot_lan(rb, i, ten, dich):
                    return True
            except AssertionError as e:           # IK không tới được (cốc lăn ra ngoài tầm với)
                print(f"Cốc ngoài tầm với ({e}) -> nhìn lại")
                rb.toi(rb.p + [0, 0, 0.05], NGON_MO, T=0.5)
            finally:
                self.dang_cam, self.pha = None, None
        print(f"Không xếp được {ten} sau {SO_LAN_THU} lần")
        return False

    def mot_lan(self, seed):
        """Một lần xếp tháp từ đầu. Trả về True nếu tháp đứng vững."""
        self.rai_coc(seed)
        rb = self.tao_robot()
        self.tam = self.d.site_xpos[self.m.site("dich").id][:2].copy()
        dich = vi_tri_kim_tu_thap(self.tam, np.array([1.0, 0.0, 0.0]))
        self.da_xep, self.dang_cam = set(), None
        self.giam_sat.bat_dau_luot()
        for i, ten in enumerate(TEN_COC):
            if not self.xep_mot_coc(rb, i, ten, dich):
                return False
        rb.toi_khop(rb.Q_CHO, NGON_MO, T=1.5)
        rb.buoc(int(2.0 / self.m.opt.timestep))
        return X.thap_dung_vung(self.d)[0]

    def chay(self, so_lan=None, tu_bam=False):
        k = 0
        while so_lan is None or k < so_lan:
            if self.viewer is not None and not self.viewer.is_running():
                break
            k += 1
            self.tu_bam = tu_bam
            try:
                ok = self.mot_lan(self.seed * 1000 + k)
            except ChayLai:
                print("Chạy lại từ đầu")
                continue
            self.so_lan += 1
            self.so_dat += ok
            print(f"KIM TỰ THÁP: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}  ({self.so_dat}/{self.so_lan})")
            if self.viewer is not None:
                try:                                   # đứng yên chờ khách bấm R
                    while self.viewer.is_running():
                        self.robot.buoc(10)
                except ChayLai:
                    pass

    def hen_phim(self, rb):
        """Chế độ thử: hẹn 0-2 lần "khách bấm phím" ngẫu nhiên trong lần chạy này."""
        cac = ["1", "2", "3", "T", "N", "E"]
        for _ in range(int(self.rng.integers(0, 3))):
            p = cac[int(self.rng.integers(len(cac)))]
            rb.su_kien.append((self.d.time + self.rng.uniform(3, 40), lambda p=p: self.lenh.append(p)))


class GhiTrangThai:
    """Thay sys.stdout: in ra terminal như thường, đồng thời lấy dòng cuối làm dòng trạng thái trên màn hình."""

    def __init__(self, demo, thuc):
        self.demo, self.thuc = demo, thuc

    def write(self, s):
        self.thuc.write(s)
        if s.strip():
            self.demo.trang_thai = s.strip().splitlines()[-1]

    def flush(self):
        self.thuc.flush()


def quay_video(demo, seed):
    """Kịch bản video (thời điểm tính bằng giây mô phỏng kể từ đầu mỗi lần chạy):
      lần 1: tự hiệu chỉnh (~23 s) -> khách làm đổ 1 cốc -> robot dựng lại -> khách dời C3, xếp xong
      lần 2: bật lệch encoder 2° + nhiễu camera -> robot tự hiệu chỉnh lại, vẫn xếp được"""
    for lan, (truoc, hen) in enumerate([([], [(25, "T"), (48, "3")]), (["E", "N"], [])], start=1):
        for p in truoc:
            demo.lam(p)
        demo.kich_ban = hen
        ok = demo.mot_lan(seed * 1000 + lan)
        demo.so_lan += 1
        demo.so_dat += ok
        print(f"KIM TỰ THÁP: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
        demo.robot.buoc(int(3 / demo.m.opt.timestep))   # dừng 3 s trên kết quả
    demo.ghi.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thu", type=int, metavar="N", help="không cửa sổ: chạy N lần, tự bấm phím ngẫu nhiên")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--piper", action="store_true", help="dùng cánh tay AgileX PiPER (cần model Menagerie)")
    ap.add_argument("--quay", metavar="FILE.mp4", help="không cửa sổ: quay video dự phòng theo kịch bản cố định")
    ap.add_argument("--yolo", action="store_true", help="nhận dạng bằng YOLO (bai_yolo) thay cho lọc màu")
    ap.add_argument("--khoi", action="store_true", help="bật sẵn 6 khối cùng màu cốc (như bấm phím V ngay từ đầu)")
    a = ap.parse_args()
    if a.yolo:                                   # nhận dạng bằng YOLO thay cho lọc màu (bai_yolo)
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bai_yolo"))
        import yolo_mat_na
        yolo_mat_na.bat_yolo()

    demo = Demo(xem=a.thu is None and a.quay is None, seed=a.seed, quay=a.quay, piper=a.piper)
    demo.co_khoi = a.khoi
    thuc = sys.stdout
    sys.stdout = GhiTrangThai(demo, thuc)
    if a.quay:
        quay_video(demo, a.seed)
        sys.stdout = thuc
        print(f"Đã lưu {a.quay}: đạt {demo.so_dat}/{demo.so_lan}")
        return 0
    if a.thu is None:
        demo.chay()
        return 0
    demo.chay(a.thu, tu_bam=True)
    sys.stdout = thuc
    print(f"\nTHỬ {a.thu} LẦN: đạt {demo.so_dat}/{demo.so_lan}")
    return 0 if demo.so_lan == a.thu else 1


if __name__ == "__main__":
    raise SystemExit(main())
