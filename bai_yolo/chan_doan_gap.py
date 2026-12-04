"""Chẩn đoán gắp nhầm: chạy demo PiPER (có khối cùng màu cốc), mỗi lần robot RA TAY gắp / dựng cốc thì
so đích với vị trí THẬT trong mô phỏng: đích gần cốc thật nào nhất, gần khối nào nhất.

    MUJOCO_GL=egl python bai_yolo/chan_doan_gap.py --seed 3 [--bo HSV|YOLO] [--khong-khoi]

In các dòng "GAP-CHECK ..."; đích cách cốc thật gần nhất > NGUONG_NHAM thì in "NHAM" (và nói khối nào gần hơn).
"""

import argparse
import pathlib
import sys

import numpy as np

GOC = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(GOC / "demo"), str(GOC / "bai_camera"), str(GOC / "bai_yolo")]

NGUONG_NHAM = 0.03       # m: đích cách mọi cốc thật > 3 cm = gắp nhầm


def vi_tri_that(demo):
    """(tâm 3 cốc, tâm các khối đang đặt trên bàn), mỗi thứ là mảng N x 2."""
    m = demo.m
    coc = np.array(demo.tam_coc())
    khoi = [m.body_pos[m.body(k).id][:2] for k in KHOI_NHIEU if m.body_pos[m.body(k).id][2] > -0.5]
    return coc, np.array(khoi).reshape(-1, 2)


def kiem_tra_dich(demo, loai, xy):
    """In khoảng cách từ đích `xy` tới cốc thật gần nhất và khối gần nhất; cảnh báo NHAM khi xa mọi cốc."""
    coc, khoi = vi_tri_that(demo)
    d_coc = np.linalg.norm(coc - xy, axis=1).min()
    d_khoi = np.linalg.norm(khoi - xy, axis=1).min() if len(khoi) else np.inf
    nham = d_coc > NGUONG_NHAM
    print(f"GAP-CHECK {loai}: cách cốc thật {d_coc * 1000:.0f} mm, cách khối {d_khoi * 1000:.0f} mm"
          + (f"  <-- NHAM ({'khối gần hơn' if d_khoi < d_coc else 'không gần khối nào'})" if nham else ""))


def gan_bo_do(demo):
    """Bọc X.gap và C.dung_coc để mỗi lần ra tay đều đo đích."""
    import xep_coc_camera as X
    gap_goc, dung_goc = X.gap, demo.C.dung_coc

    def gap(rb, p_coc, *a, **k):
        kiem_tra_dich(demo, "gap", np.asarray(p_coc)[:2])
        return gap_goc(rb, p_coc, *a, **k)

    def dung(rb, mieng, *a, **k):
        kiem_tra_dich(demo, "dung", np.asarray(mieng)[:2])
        return dung_goc(rb, mieng, *a, **k)

    X.gap, demo.C.dung_coc = gap, dung


def hen_nhieu_phim(demo, rb):
    """Bản hen_phim dày hơn: 4-8 lần "khách" dời cốc (1 2 3) hoặc làm đổ cốc (T) trong 3-60 s đầu."""
    for _ in range(int(demo.rng.integers(4, 9))):
        phim = "123T"[int(demo.rng.integers(4))]
        rb.su_kien.append((demo.d.time + demo.rng.uniform(3, 60), lambda p=phim: demo.lenh.append(p)))


def hen_phim_khach(demo, rb, bo_phim):
    """Khách bấm bất cứ lúc nào: 5-10 phím ngẫu nhiên trong 1-70 s. Phím đầu là V (thay bằng phím khác nếu
    bo_phim không có V), nên cùng seed thì bản có V và bản đối chứng bấm cùng thời điểm, chỉ khác V."""
    rng = demo.rng
    phim = ["V"] + ["VT123NE"[int(rng.integers(7))] for _ in range(int(rng.integers(4, 10)))]
    thay_v = list("T123NE")
    phim = [p if p in bo_phim else thay_v[int(rng.integers(len(thay_v)))] for p in phim]
    for p in phim:
        rb.su_kien.append((demo.d.time + demo.rng.uniform(1, 70), lambda p=p: demo.lenh.append(p)))


def main():
    global KHOI_NHIEU
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bo", default="YOLO", choices=["HSV", "YOLO"])
    ap.add_argument("--khong-khoi", action="store_true")
    ap.add_argument("--nhieu-phim", action="store_true", help="khách bấm phím dày hơn (stress)")
    ap.add_argument("--phim-khach", action="store_true", help="khách bấm V/T/1/2/3/N/E ngẫu nhiên, khối bắt đầu tắt")
    ap.add_argument("--bo-phim", default="VT123NE", help="phím khách được bấm (đối chứng: T123NE)")
    a = ap.parse_args()
    import demo_live
    from chan_doan_khoi import chon_bo
    KHOI_NHIEU = demo_live.KHOI_NHIEU
    chon_bo(a.bo)
    demo = demo_live.Demo(xem=False, seed=a.seed, piper=True)
    demo.co_khoi = not a.khong_khoi
    gan_bo_do(demo)
    if a.phim_khach:
        demo.co_khoi = False
        demo.hen_phim = lambda rb: hen_phim_khach(demo, rb, a.bo_phim)
    elif a.nhieu_phim:
        demo.hen_phim = lambda rb: hen_nhieu_phim(demo, rb)
    demo.chay(1, tu_bam=True)
    print(f"\nTHỬ 1 LẦN: đạt {demo.so_dat}/{demo.so_lan}")


if __name__ == "__main__":
    main()
