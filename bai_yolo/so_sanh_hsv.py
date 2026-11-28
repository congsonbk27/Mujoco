"""Một vòng kiểm tra YOLO so với HSV (dùng sau mỗi lần train). In bảng + ĐẠT / CHƯA ĐẠT theo tiêu chí.

    MUJOCO_GL=egl python bai_yolo/so_sanh_hsv.py [--model bai_yolo/yolo_coc.pt]

Ba phép đo (cùng seed cho HSV và YOLO):
  1. Lệch tâm marker 3D so với vị trí thật (tay 6DOF chúc xuống, 80 tư thế ngẫu nhiên).
  2. Tự hiệu chỉnh: 6DOF không lệch (5 seed) + PiPER lệch encoder 2° (4 seed); kèm kết quả xếp tháp.
Tiêu chí "xấp xỉ HSV": lệch marker <= 0.25 mm; 6DOF sai <= 0.2°; PiPER sai <= HSV + 0.2°; tháp đạt hết.
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THU_MUC = pathlib.Path(__file__).resolve().parent
GOC = THU_MUC.parent


def lech_marker(model):
    """Lệch trung bình (mm, x y) của tâm marker đo được so với thật, cho HSV và YOLO."""
    import mujoco
    sys.path[:0] = [str(GOC / "bai_camera"), str(GOC / "bai_gap_do"), str(THU_MUC)]
    import nhan_dang
    import tu_hieu_chinh as T
    import xep_coc_camera as X
    import yolo_mat_na as Y
    from gap_do import GiaiIK
    from realsense import CameraRealSense
    m = X.tao_model(True)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("san_sang").id)
    cam, ik, rng = CameraRealSense(m, seed=0), GiaiIK(m, X.KHOP_TAY), np.random.default_rng(3)
    qadr = [m.joint(j).qposadr[0] for j in X.KHOP_TAY]
    gm = [m.geom("marker_trai").id, m.geom("marker_phai").id]
    bo = {"HSV": nhan_dang.mat_na_hsv, "YOLO": Y.MatNaYolo(model)}
    loi = {k: [] for k in bo}
    for _ in range(80):
        r, g = rng.uniform(0.25, 0.5), rng.uniform(-1.3, 0.3)
        p = np.array([r * np.cos(g), r * np.sin(g), rng.uniform(0.1, 0.35)])
        a = np.arctan2(p[1], p[0]) + rng.choice([0, np.pi / 2])
        y = np.array([-np.sin(a), np.cos(a), 0])
        q = min((ik.giai(ik.lo + (ik.hi - ik.lo) * rng.random(6), p, y, so_vong=150) for _ in range(8)),
                key=lambda k: k[1])[0]
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        cam.cap_nhat_ngoai(d)
        color, depth = cam.chup(d)
        that = [d.geom_xpos[k] for k in gm]
        for ten, ham in bo.items():
            nhan_dang.BO_MAT_NA = ham
            for p3 in T.do_marker_3d(cam, color, depth):
                gan = min(that, key=lambda t: np.linalg.norm(t[:2] - p3[:2]))
                if np.linalg.norm(gan[:2] - p3[:2]) < 0.02:
                    loi[ten].append((p3 - gan)[:2] * 1000)
    return {k: np.mean(v, axis=0) for k, v in loi.items()}


def chay(lenh, model):
    env = dict(os.environ, MUJOCO_GL="egl", YOLO_MODEL=str(model))
    return subprocess.run([sys.executable, *lenh], cwd=GOC, env=env, capture_output=True, text=True).stdout


def so(s):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d*)?", s)])


def hieu_chinh(model):
    """{bộ: (sai 6DOF lớn nhất mỗi seed, sai PiPER 3 khớp đầu mỗi seed, số lần xếp tháp đạt / tổng)}."""
    viec = []
    for bo in ("HSV", "YOLO"):
        co = [] if bo == "HSV" else ["--yolo"]
        viec += [(bo, "6dof", ["bai_camera/xep_coc_camera.py", "--ngau-nhien", str(s), "--nang-cap", *co])
                 for s in range(1, 6)]
        viec += [(bo, "piper", ["bai_piper/xep_coc_piper_camera.py", "--ngau-nhien", str(s), "--nang-cap",
                                "--lech-encoder", "2", *co]) for s in range(1, 5)]
    with ThreadPoolExecutor(6) as ex:
        ra = list(ex.map(lambda v: chay(v[2], model), viec))
    kq = {b: ([], [], [0, 0]) for b in ("HSV", "YOLO")}
    for (bo, loai, _), t in zip(viec, ra):
        e6, ep, dat = kq[bo]
        dat[1] += 1
        if "Kim tự tháp" not in t:
            print(f"!! {bo} {loai} chạy lỗi:\n{t[-500:]}")
            continue
        dat[0] += bool(re.search(r"Kim tự tháp: ĐẠT", t))
        if loai == "6dof":
            k = re.search(r"lệch encoder = \[([^\]]*)\]", t)
            e6.append(np.abs(so(k.group(1))).max() if k else np.nan)   # nan: tự hiệu chỉnh bị bỏ qua
        else:
            k1, k2 = re.search(r"Encoder lệch \[([^\]]*)\]", t), re.search(r"ước lượng \[([^\]]*)\]", t)
            ep.append(np.abs(so(k1.group(1)) - so(k2.group(1)))[:3].max() if k1 and k2 else np.nan)
    return kq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(THU_MUC / "yolo_coc.pt"))
    a = ap.parse_args()
    lm = lech_marker(a.model)
    hc = hieu_chinh(a.model)
    np.set_printoptions(precision=2, suppress=True)
    for b in ("HSV", "YOLO"):
        e6, ep, dat = hc[b]
        print(f"{b:5s} lệch marker xy {lm[b]} mm | 6DOF sai max {np.max(e6):.2f}° {np.round(e6, 2)} | "
              f"PiPER sai max {np.max(ep):.2f}° {np.round(ep, 2)} | tháp đạt {dat[0]}/{dat[1]}")
    y, h = hc["YOLO"], hc["HSV"]
    tieu_chi = {
        "lệch marker <= 0.25 mm": np.abs(lm["YOLO"]).max() <= 0.25,
        "6DOF sai <= 0.2°": np.max(y[0]) <= 0.2,
        "PiPER sai <= HSV + 0.2°": np.max(y[1]) <= np.max(h[1]) + 0.2,
        "tháp đạt bằng HSV": y[2][0] >= h[2][0],
    }
    for k, v in tieu_chi.items():
        print(f"  {'✓' if v else '✗'} {k}")
    print("KẾT LUẬN:", "ĐẠT" if all(tieu_chi.values()) else "CHƯA ĐẠT")


if __name__ == "__main__":
    main()
