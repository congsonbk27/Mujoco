"""Bộ tạo mặt nạ bằng YOLO-seg, thay cho lọc màu HSV trong bai_camera/nhan_dang.py.

Dùng:
    import yolo_mat_na
    yolo_mat_na.bat_yolo()          # từ giờ nhan_dang.mat_na() chạy YOLO
Đầu vào / đầu ra giống mat_na_hsv: ảnh color H x W x 3 -> {coc1, coc2, coc3, marker}: mảng bool H x W.
Mọi bước sau (chiếu 3D, cốc đứng / nằm, gom cụm marker) không đổi.
"""

import os
import pathlib
import sys

import numpy as np

THU_MUC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(THU_MUC.parent / "bai_camera"))
import nhan_dang  # noqa: E402

LOP = ["coc1", "coc2", "coc3", "marker"]       # khớp thứ tự lớp lúc train (sinh_du_lieu.LOP)
# Ngưỡng tin cậy theo lớp. Marker nhỏ (~10 điểm ảnh), hay bị che một phần -> YOLO ít tự tin hơn:
# ngưỡng 0.5 bỏ sót 24/255 marker trên tập thử, 0.3 còn ~7/255 mà gần như không báo nhầm thêm.
NGUONG_TIN_CAY = {"coc1": 0.5, "coc2": 0.5, "coc3": 0.5, "marker": 0.3}
MODEL_MAC_DINH = THU_MUC / "yolo_coc.pt"
# Marker (đĩa tròn ~10 điểm ảnh): mặt nạ YOLO sinh ở 1/4 độ phân giải rồi phóng lên -> mép lệch ~0.5 mm
# có hệ thống, đủ làm tự hiệu chỉnh sai cổ tay ~0.5°. Ba cách lấy mặt nạ marker (biến môi trường YOLO_MARKER):
#   lai  (mặc định): YOLO tìm hộp bao, mặt nạ = lọc màu HSV trong hộp (nới NOI_HOP điểm ảnh) -> tâm chính xác như HSV
#   hop : elip nội tiếp hộp bao;  mask: mặt nạ YOLO
CACH_MARKER = os.environ.get("YOLO_MARKER", "lai")
NOI_HOP = 3


class MatNaYolo:
    def __init__(self, duong_dan=MODEL_MAC_DINH):
        import torch
        tuy_chon_in = np.get_printoptions()
        from ultralytics import YOLO
        np.set_printoptions(**tuy_chon_in)   # ultralytics đổi kiểu in số của numpy -> log robot khác hẳn bản HSV
        self.model = YOLO(str(duong_dan))
        self.imgsz = self.model.overrides.get("imgsz", 640)   # cỡ ảnh lúc train (lưu trong file model)
        self.thiet_bi = 0 if torch.cuda.is_available() else "cpu"

    def __call__(self, color):
        H, W = color.shape[:2]
        kq = {ten: np.zeros((H, W), bool) for ten in LOP}
        # ultralytics nhận ảnh numpy theo thứ tự BGR (kiểu OpenCV); camera trả RGB -> đảo kênh
        r = self.model.predict(color[..., ::-1], imgsz=self.imgsz, conf=min(NGUONG_TIN_CAY.values()), device=self.thiet_bi,
                               retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return kq
        mn = r.masks.data.cpu().numpy() > 0.5          # N x H x W (retina_masks: đúng cỡ ảnh gốc)
        for k, tin, hop, m in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(),
                                  r.boxes.xyxy.cpu().numpy(), mn):
            if tin < NGUONG_TIN_CAY[LOP[k]]:
                continue
            if LOP[k] == "marker" and CACH_MARKER == "hop":
                m = elip_trong_hop(hop, H, W)
            elif LOP[k] == "marker" and CACH_MARKER == "lai":
                x0, y0, x1, y1 = hop
                m = np.zeros((H, W), bool)
                v0, v1 = max(int(y0) - NOI_HOP, 0), min(int(np.ceil(y1)) + NOI_HOP, H)
                u0, u1 = max(int(x0) - NOI_HOP, 0), min(int(np.ceil(x1)) + NOI_HOP, W)
                # lọc màu từng điểm ảnh: chỉ cần tính trong hộp (cả ảnh 640x480 tốn ~20 ms mỗi lần)
                m[v0:v1, u0:u1] = nhan_dang.mat_na_hsv(color[v0:v1, u0:u1])["marker"]
            kq[LOP[k]] |= m                                 # nhiều vùng cùng lớp (2 marker) -> gộp, như HSV
        return kq


def elip_trong_hop(hop, H, W):
    """Mặt nạ elip nội tiếp hộp bao (x0, y0, x1, y1), toạ độ liên tục (tâm điểm ảnh i ở i + 0.5)."""
    x0, y0, x1, y1 = hop
    v, u = np.mgrid[0:H, 0:W] + 0.5
    return ((u - (x0 + x1) / 2) / max((x1 - x0) / 2, 0.5)) ** 2 + ((v - (y0 + y1) / 2) / max((y1 - y0) / 2, 0.5)) ** 2 <= 1


def bat_yolo(duong_dan=None):
    """Chuyển nhan_dang sang dùng YOLO cho mọi lần nhìn sau đó.
    Model: duong_dan, hoặc biến môi trường YOLO_MODEL, hoặc bai_yolo/yolo_coc.pt."""
    duong_dan = duong_dan or os.environ.get("YOLO_MODEL") or MODEL_MAC_DINH
    nhan_dang.BO_MAT_NA = MatNaYolo(duong_dan)
    print(f"Nhận dạng: YOLO ({pathlib.Path(duong_dan).name})")
