"""Thu dữ liệu học bắt chước (PiPER v2): chương trình v1 (xep_coc_piper_camera, bản nâng cấp) làm "thầy".

Mỗi lượt xếp tháp THÀNH CÔNG được lưu thành một file .npz, ghi ở 10 Hz:
  anh_tren   (T, 240, 320, 3) uint8   ảnh camera trên cao (khu làm việc chỉ chiếm một phần ảnh)
  anh_cotay  (T, 120, 160, 3) uint8   ảnh camera cổ tay
  khop       (T, 7) float32           6 góc khớp đọc từ encoder + độ mở ngón (joint7)
  lenh       (T, 7) float32           6 góc khớp ra lệnh (trước khâu tích phân servo) + lệnh ngón
Đoạn tự hiệu chỉnh lúc đầu không được ghi (policy không cần học nó).

    python bai_hoc_bat_chuoc/thu_du_lieu.py --so-luot 200 --ra du_lieu [--ti-le-do 0.3] [--tien-trinh 8]
"""
import argparse
import multiprocessing as mp
import pathlib
import sys

import numpy as np

GOC = pathlib.Path(__file__).resolve().parent.parent
for thu_muc in ("bai_piper", "bai_camera", "bai_xep_coc", "bai_gap_do", "bai_coc_nam"):
    sys.path.insert(0, str(GOC / thu_muc))

HZ = 10
CO_ANH = {"realsense": (320, 240), "realsense_cotay": (160, 120)}   # (rộng, cao)


def mot_luot(viec):
    seed, do_coc, ra = viec
    import contextlib
    import io

    import mujoco
    import xep_coc_piper_camera as C
    from realsense import CameraRealSense

    ghi = {"anh_tren": [], "anh_cotay": [], "khop": [], "lenh": []}
    trang_thai = {"ghi": False, "cam": None}
    buoc_goc = C.TayPiper.buoc
    chu_ky = int(round(1.0 / HZ / 0.002))

    def buoc(self, n):
        for _ in range(n):
            buoc_goc(self, 1)
            if not trang_thai["ghi"] or int(round(self.d.time / self.m.opt.timestep)) % chu_ky:
                continue
            if trang_thai["cam"] is None:
                trang_thai["cam"] = [CameraRealSense(self.m, t, *CO_ANH[t]) for t in CO_ANH]
            for c, k in zip(trang_thai["cam"], ("anh_tren", "anh_cotay")):
                c.r_mau.update_scene(self.d, c.cam, c.tuy_chon)
                ghi[k].append(c.r_mau.render().copy())
            doc = self.d.qpos[self.ik.qadr] - self.lech_enc
            ngon = self.d.qpos[self.m.joint(self.KHOP_NGON).qposadr[0]]
            muc = getattr(self, "muc", doc)
            ghi["khop"].append(np.r_[doc, ngon])
            ghi["lenh"].append(np.r_[muc, self.d.ctrl[self.act_ngon]])

    hieu_chinh_goc = C.tu_hieu_chinh

    def tu_hieu_chinh(*a, **k):
        kq = hieu_chinh_goc(*a, **k)
        trang_thai["ghi"] = True          # chỉ ghi phần xếp tháp
        return kq

    C.TayPiper.buoc, C.tu_hieu_chinh = buoc, tu_hieu_chinh
    with contextlib.redirect_stdout(io.StringIO()):
        ok = C.chay(seed=seed, nang_cap=True, do_coc=do_coc)
    if not ok or not ghi["khop"]:
        return seed, False, 0
    np.savez_compressed(pathlib.Path(ra) / f"luot_{seed:05d}.npz",
                        anh_tren=np.array(ghi["anh_tren"], np.uint8), anh_cotay=np.array(ghi["anh_cotay"], np.uint8),
                        khop=np.array(ghi["khop"], np.float32), lenh=np.array(ghi["lenh"], np.float32),
                        do_coc=do_coc, hz=HZ)
    return seed, True, len(ghi["khop"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--so-luot", type=int, default=200, help="số lượt chạy v1 (chỉ lượt thành công được lưu)")
    ap.add_argument("--seed-dau", type=int, default=1)
    ap.add_argument("--ti-le-do", type=float, default=0.3, help="tỉ lệ lượt có 1 cốc đổ sẵn")
    ap.add_argument("--tien-trinh", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--ra", default=str(GOC / "bai_hoc_bat_chuoc" / "du_lieu"))
    a = ap.parse_args()
    pathlib.Path(a.ra).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    viec = [(s, bool(rng.random() < a.ti_le_do), a.ra) for s in range(a.seed_dau, a.seed_dau + a.so_luot)]
    viec = [v for v in viec if not (pathlib.Path(a.ra) / f"luot_{v[0]:05d}.npz").exists()]   # chạy tiếp sau khi dừng
    dat = 0
    with mp.get_context("spawn").Pool(a.tien_trinh) as pool:
        for seed, ok, n in pool.imap_unordered(mot_luot, viec):
            dat += ok
            print(f"seed {seed}: {'lưu ' + str(n) + ' bước' if ok else 'v1 không xếp xong, bỏ'}", flush=True)
    print(f"Xong: lưu {dat}/{a.so_luot} lượt vào {a.ra}")


if __name__ == "__main__":
    main()
