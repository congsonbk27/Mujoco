"""Giám sát camera trên cao trong lúc robot đang làm việc: phát hiện cốc đổ / cốc đích bị dời ngay khi xảy ra.

Robot chỉ tìm cốc kỹ (xep_coc_camera.nhin) khi tay đã lùi về chỗ chờ. Giữa hai lần nhìn đó, lớp này chụp một
khung mỗi CHU_KY giây mô phỏng và so với lần nhìn rõ gần nhất:
  - cốc chưa xếp đang ĐỨNG mà thấy NẰM ở SO_LAN_XAC_NHAN khung liên tiếp  -> "do"
  - cốc đích (đang tiến tới để gắp) lệch > LECH_DOI ở SO_LAN_XAC_NHAN khung -> "doi"
Cánh tay hay che một phần cốc: cốc hiện ít hơn TI_LE_THAY_DU số điểm ảnh lúc nhìn rõ thì bỏ qua khung đó,
vì đám điểm bị che một nửa có thể trông dài như cốc nằm. Không thấy cốc không bao giờ được coi là cốc đổ.

Camera giám sát là camera riêng (cùng vị trí, cùng hiệu chỉnh với camera chính) có bộ sinh nhiễu riêng:
chụp thêm không làm đổi nhiễu các ảnh của camera chính, nên khi không có sự kiện robot chạy y như cũ.
"""

import numpy as np

from nhan_dang import mat_na, tim_coc
from realsense import CameraRealSense

CHU_KY = 0.2              # s mô phỏng giữa 2 lần chụp giám sát
SO_LAN_XAC_NHAN = 2       # số khung liên tiếp phải thấy cùng thay đổi
TI_LE_THAY_DU = 0.8       # cốc phải hiện >= 80% số điểm ảnh lúc nhìn rõ, ít hơn = đang bị tay che
LECH_DOI = 0.03           # m: cốc đích lệch hơn 3 cm so với lần nhìn rõ = bị dời
SO_BAO_SAI_TOI_DA = 2     # số lần ngắt mà lần nhìn lại không xác nhận, quá số này thì thôi ngắt trong lượt
SEED_RIENG = 10_000       # cộng vào seed camera chính: nhiễu giám sát độc lập với nhiễu camera chính


class CanhDoi(Exception):
    """Cảnh thay đổi trong lúc tay trống đang tiến tới cốc: robot cần ngắt động tác và nhìn lại."""

    def __init__(self, loai, ten):
        super().__init__(f"{ten} {loai}")
        self.loai, self.ten = loai, ten


def dem_diem_anh(mat_na_coc, depth):
    """Số điểm ảnh có depth của từng cốc (bỏ marker)."""
    return {ten: int((m & (depth > 0)).sum()) for ten, m in mat_na_coc.items() if ten != "marker"}


class GiamSat:
    def __init__(self, m, cam_chinh, seed):
        self.cam = CameraRealSense(m, seed=seed + SEED_RIENG)
        self.cam_chinh = cam_chinh
        self.so_buoc_moi_lan = int(round(CHU_KY / m.opt.timestep))
        self.bat_dau_luot()

    def bat_dau_luot(self):
        """Đầu mỗi lần xếp tháp: quên cảnh cũ, cho phép ngắt lại."""
        self.ro = {}            # cốc -> {'nam', 'xy', 'diem'} của lần nhìn rõ gần nhất
        self.dem = {}           # (loai, cốc) -> số khung liên tiếp thấy thay đổi đó
        self.dem_buoc = 0
        self.so_bao_sai = 0
        self.cho_xac_nhan = None   # (loai, cốc, mốc cũ của cốc) vừa gây ngắt, chờ lần nhìn rõ sau xác nhận
        self.su_kien = []          # (thời điểm, loai, cốc) đã báo, để đo độ trễ
        self.khung_cuoi = None     # (color, thay) của khung vừa báo sự kiện, để hiện lên màn hình

    def cap_nhat(self, color, depth, thay):
        """Sau mỗi lần nhìn ở chỗ chờ: kiểm lần ngắt trước có đúng không, ghi lại cảnh làm mốc."""
        diem = dem_diem_anh(mat_na(color), depth)
        if self.cho_xac_nhan is not None and not self.dung_la_doi(*self.cho_xac_nhan, thay):
            self.so_bao_sai += 1
            print(f"    (giám sát báo sai lần {self.so_bao_sai}: nhìn lại không thấy thay đổi)")
        self.cho_xac_nhan = None
        self.ro = {ten: {"nam": bool(t.get("nam")), "xy": t["goc"][:2].copy(), "diem": diem.get(ten, 0)}
                   for ten, t in thay.items()}
        self.dem = {}

    def quen(self, ten):
        """Bỏ mốc của cốc `ten` (robot sắp tự đổi chỗ / tư thế cốc này) tới lần nhìn rõ sau."""
        self.ro.pop(ten, None)

    def dung_la_doi(self, loai, ten, cu, thay):
        """Lần nhìn rõ có xác nhận thay đổi `loai` của cốc `ten` so với mốc `cu` (mốc TRƯỚC lúc báo) không."""
        t = thay.get(ten)
        if t is None or cu is None:
            return True          # cốc ra khỏi tầm nhìn: cảnh đã đổi thật
        if loai == "do":
            return bool(t.get("nam"))
        return np.linalg.norm(t["goc"][:2] - cu["xy"]) > LECH_DOI

    def buoc(self, d, theo_doi, dich, duoc_ngat):
        """Gọi mỗi bước mô phỏng.
        theo_doi: các cốc cần theo dõi; dich: cốc đang tiến tới gắp (None nếu không có), chỉ cốc này được kiểm
        "bị dời" (khi tay che cốc đích, khung đó bị bỏ qua theo TI_LE_THAY_DU);
        duoc_ngat: tay trống đang tiến tới cốc, ngắt được. Ném CanhDoi khi cần ngắt."""
        if not self.ro:
            return
        self.dem_buoc += 1
        if self.dem_buoc % self.so_buoc_moi_lan or not any(c in self.ro for c in theo_doi):
            return               # chưa tới lúc chụp, hoặc không còn cốc nào để so (chụp ~0.2 s CPU mỗi khung)
        moi = self.kiem_tra(d, theo_doi, dich)
        for loai, ten, _ in moi:
            self.su_kien.append((d.time, loai, ten))
            print(f">>> Giám sát: {ten} {'ĐỔ' if loai == 'do' else 'BỊ DỜI'} (phát hiện lúc t = {d.time:.1f} s)")
        if moi and duoc_ngat and self.so_bao_sai < SO_BAO_SAI_TOI_DA:
            self.cho_xac_nhan = moi[0]
            raise CanhDoi(*moi[0][:2])

    def chup(self, d):
        """Một khung giám sát: (thay, số điểm ảnh từng cốc). Hiệu chỉnh lấy từ camera chính mỗi lần chụp."""
        for ten in ("R_lech", "t_lech", "R_sua", "t_sua", "nhieu", "ti_le_thung"):
            setattr(self.cam, ten, getattr(self.cam_chinh, ten))
        self.cam.cap_nhat_ngoai(d)
        color, depth = self.cam.chup(d)
        mn = mat_na(color)
        thay = tim_coc(self.cam, color, depth, mat_na_san=mn)
        self.khung = (color, thay)
        return thay, dem_diem_anh(mn, depth)

    def kiem_tra(self, d, theo_doi, dich):
        """Chụp một khung; trả về các thay đổi (loai, cốc, mốc trước khi báo) vừa đủ SO_LAN_XAC_NHAN khung liên tiếp."""
        thay, diem = self.chup(d)
        moi = []
        for ten in theo_doi:
            cu = self.ro.get(ten)
            if cu is None:
                continue
            loai = self.thay_doi(ten, cu, thay.get(ten), diem.get(ten, 0), ten == dich)
            self.dem_lien_tiep(ten, loai)
            if loai is not None and self.dem[(loai, ten)] == SO_LAN_XAC_NHAN:
                moi.append((loai, ten, dict(cu)))
                self.ghi_nhan(loai, ten, thay[ten])
        if moi:
            self.khung_cuoi = self.khung
        return moi

    def dem_lien_tiep(self, ten, loai):
        """Tăng bộ đếm khung liên tiếp của thay đổi `loai`, đặt lại bộ đếm của loại kia."""
        for k in ("do", "doi"):
            if k == loai:
                self.dem[(k, ten)] = self.dem.get((k, ten), 0) + 1
            else:
                self.dem[(k, ten)] = 0

    def thay_doi(self, ten, cu, t, diem, la_dich):
        """'do', 'doi' hoặc None cho một cốc trong khung giám sát, so với lần nhìn rõ `cu`."""
        if t is None or cu["nam"] or diem < TI_LE_THAY_DU * cu["diem"]:
            return None          # không thấy rõ, hoặc đã biết là nằm từ trước
        if t.get("nam"):
            return "do"
        if la_dich and np.linalg.norm(t["goc"][:2] - cu["xy"]) > LECH_DOI:
            return "doi"
        return None

    def ghi_nhan(self, loai, ten, t):
        """Cập nhật mốc sau khi báo, để không báo lại cùng một thay đổi."""
        if loai == "do":
            self.ro[ten]["nam"] = True
        else:
            self.ro[ten]["xy"] = t["goc"][:2].copy()
