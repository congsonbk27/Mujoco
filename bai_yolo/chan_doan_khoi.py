"""Chẩn đoán: khi có 6 khối cùng màu cốc (phím V của demo), bộ nhận dạng tìm cốc lệch bao nhiêu so với thật?

    MUJOCO_GL=egl python bai_yolo/chan_doan_khoi.py [--so-seed 40] [--bo HSV YOLO]

Mỗi seed: rải 3 cốc + 6 khối như demo_live (PiPER), lùi tay về chỗ chờ, chụp, tìm cốc.
So vị trí xy tìm được với vị trí thật của cốc (tâm geom). Lệch > NGUONG_NHAM = nhầm (gắp sẽ trượt).
"""

import argparse
import contextlib
import io
import pathlib
import sys

import numpy as np

GOC = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(GOC / "demo"), str(GOC / "bai_camera"), str(GOC / "bai_yolo")]

NGUONG_LECH = 0.015      # m: cốc đứng lệch tới 15 mm vẫn coi là đúng
NGUONG_LECH_NAM = 0.06   # m: cốc nằm dài 9 cm, "gốc" là tâm vành miệng cách tâm thân tới ~5 cm
TEN_COC = ["coc1", "coc2", "coc3"]


def chon_bo(ten):
    """Đặt bộ nhận dạng HSV hoặc YOLO cho mọi lần nhìn sau đó."""
    import nhan_dang
    if ten == "YOLO":
        import yolo_mat_na
        with contextlib.redirect_stdout(io.StringIO()):
            yolo_mat_na.bat_yolo()
    else:
        nhan_dang.BO_MAT_NA = nhan_dang.mat_na_hsv


def lam_do_coc(demo, rng, xac_suat):
    """Mỗi cốc đổ nằm với xác suất `xac_suat` (như phím T), hướng ngẫu nhiên. Trả về tập tên cốc đã đổ."""
    from coc_nam import dat_coc_nam
    do = set()
    for ten in TEN_COC:
        if rng.random() < xac_suat:
            dat_coc_nam(demo.m, demo.d, ten, demo.d.body(ten).xpos[:2].copy(), rng.uniform(-np.pi, np.pi))
            do.add(ten)
    return do


def chup_mot_seed(demo, seed, xac_suat_do):
    """Rải cảnh theo seed, chụp, trả về {cốc: (lệch xy m hoặc None, nằm?, thật sự nằm?)} so với vị trí thật."""
    demo.rai_coc(seed)
    do = lam_do_coc(demo, np.random.default_rng(7000 + seed), xac_suat_do)
    demo.tao_robot()
    that = dict(zip(TEN_COC, demo.tam_coc()))
    import xep_coc_camera as X
    ghi = []
    with contextlib.redirect_stdout(io.StringIO()):
        thay = X.nhin(demo.robot, demo.cam, ghi)
    demo.anh_loi = ghi[-1][0]                 # ảnh color của lần chụp này, để lưu khi nhận sai
    kq = {}
    for ten in TEN_COC:
        if ten not in thay:
            kq[ten] = (None, False)
            continue
        lech = np.linalg.norm(thay[ten]["goc"][:2] - that[ten])
        lech = lech - (NGUONG_LECH_NAM - NGUONG_LECH) * (ten in do)   # cốc nằm: dung sai rộng hơn
        kq[ten] = (lech, bool(thay[ten].get("nam")))
    return kq


def phan_loai(lech):
    """'tot' (lệch nhỏ), 'nham' (lệch lớn: nghi lấy khối), 'mat' (không thấy)."""
    if lech is None:
        return "mat"
    return "tot" if lech < NGUONG_LECH else "nham"


def luu_anh_loi(demo, bo, seed):
    """Lưu ảnh lúc nhận sai và in các hộp YOLO thô (lớp, độ tin cậy, hộp) để xem YOLO thấy gì."""
    from PIL import Image
    import nhan_dang
    duong_dan = GOC / "logs" / f"loi_{bo}_{seed}.png"
    duong_dan.parent.mkdir(exist_ok=True)
    Image.fromarray(demo.anh_loi).save(duong_dan)
    print(f"  ảnh lỗi: {duong_dan}")
    if bo != "YOLO":
        return
    mn = nhan_dang.BO_MAT_NA
    r = mn.model.predict(demo.anh_loi[..., ::-1], imgsz=mn.imgsz, conf=0.2, device=mn.thiet_bi, retina_masks=True, verbose=False)[0]
    ten = ["coc1", "coc2", "coc3", "marker"]
    for k, tin, hop in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
        print(f"    YOLO {ten[k]:<6} tin cậy {tin:.2f}  hộp {np.round(hop).astype(int).tolist()}")


def chay_bo(demo, bo, cac_seed, xac_suat_do):
    """Chạy các seed với bộ `bo`; in từng seed bị nhầm; trả về đếm tot / nham / mat."""
    chon_bo(bo)
    dem = {"tot": 0, "nham": 0, "mat": 0}
    for seed in cac_seed:
        kq = chup_mot_seed(demo, seed, xac_suat_do)
        xau = {t: v for t, v in kq.items() if phan_loai(v[0]) != "tot"}
        for t, (lech, nam) in kq.items():
            dem[phan_loai(lech)] += 1
        if xau:
            luu_anh_loi(demo, bo, seed)
            chi_tiet = ", ".join(f"{t}: " + ("không thấy" if v[0] is None else f"lệch {v[0] * 1000:.0f} mm") +
                                 (" (báo NẰM)" if v[1] else "") for t, v in xau.items())
            print(f"  [{bo}] seed {seed}: {chi_tiet}")
    print(f"[{bo}] {len(cac_seed)} seed x 3 cốc: đúng {dem['tot']}, nhầm {dem['nham']}, không thấy {dem['mat']}")
    return dem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-seed", type=int, default=40)
    ap.add_argument("--bo", nargs="+", default=["HSV", "YOLO"])
    ap.add_argument("--do", type=float, default=0.0, help="xác suất mỗi cốc bị làm đổ nằm (như phím T)")
    ap.add_argument("--nhieu-manh", action="store_true", help="camera nhiễu 10 mm (phím N)")
    ap.add_argument("--khong-khoi", action="store_true", help="đối chứng: tắt khối")
    a = ap.parse_args()
    import demo_live
    demo = demo_live.Demo(xem=False, seed=0, piper=True)
    demo.co_khoi = not a.khong_khoi
    if a.nhieu_manh:
        demo.cam.nhieu = demo_live.NHIEU_MANH
    for bo in a.bo:
        chay_bo(demo, bo, range(1, a.so_seed + 1), a.do)


if __name__ == "__main__":
    main()
