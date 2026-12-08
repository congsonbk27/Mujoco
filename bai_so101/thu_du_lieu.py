"""Thu dữ liệu học bắt chước (ACT) cho SO-101: gap_khoi.py làm "thầy".

Mỗi lượt gắp-đặt THÀNH CÔNG lưu thành một file .npz, ghi ở 30 Hz (cả đoạn gập gọn cuối lượt):
  anh_tren   (T, 240, 320, 3) uint8   camera trên cao (bên hông)
  anh_cotay  (T, 240, 320, 3) uint8   camera cổ tay
  khop       (T, 6) float32           góc 5 khớp + kẹp đọc từ mô phỏng (observation.state)
  lenh       (T, 6) float32           lệnh vị trí gửi cho 6 động cơ (action)
Seed lẻ: khối vuông, seed chẵn: trụ tròn. Seed 1001-1050 để dành đo policy, đừng dùng ở đây.

    MUJOCO_GL=egl python bai_so101/thu_du_lieu.py --tu 1 --den 200 --ra bai_so101/du_lieu [--tien-trinh 2]
"""
import argparse
import contextlib
import io
import multiprocessing as mp
import pathlib
import time

import numpy as np

HZ = 30


def mot_luot(viec):
    seed, ra = viec
    import mujoco
    import gap_khoi as G

    class TayGhi(G.Tay):
        def __init__(self, m, d):
            super().__init__(m, d)
            self.o_cam = G.OCamera(m)
            self.ghi = {"anh_tren": [], "anh_cotay": [], "khop": [], "lenh": []}
            self.t_ghi = 0.0
            mujoco.mj_forward(m, d)       # chưa bước lần nào thì vị trí vật chưa tính, ảnh đầu trống

        def chay(self, giay):
            for _ in range(int(giay / self.m.opt.timestep)):
                if self.d.time >= self.t_ghi - 1e-9:     # chụp TRƯỚC khi bước: ảnh + khớp lúc ra lệnh
                    self.ghi["anh_tren"].append(self.o_cam.chup(self.d, "tren_cao"))
                    self.ghi["anh_cotay"].append(self.o_cam.chup(self.d, "wrist_cam"))
                    self.ghi["khop"].append(self.d.qpos[:6].astype(np.float32))
                    self.ghi["lenh"].append(self.ctrl.astype(np.float32))
                    self.t_ghi += 1.0 / HZ
                self.d.ctrl[:] = self.ctrl
                mujoco.mj_step(self.m, self.d)

    m, d = G.tao_model(seed % 2 == 0, *G.vi_tri_khoi(seed))
    tay = TayGhi(m, d)
    with contextlib.redirect_stdout(io.StringIO()):
        G.gap_dat(tay)
        ok = G.kiem_tra(m, d)
    if ok:
        np.savez_compressed(pathlib.Path(ra) / f"luot_{seed:04d}.npz",
                            **{k: np.stack(v) for k, v in tay.ghi.items()})
    return seed, ok, len(tay.ghi["khop"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tu", type=int, default=1)
    ap.add_argument("--den", type=int, default=200)
    ap.add_argument("--ra", default=str(pathlib.Path(__file__).parent / "du_lieu"))
    ap.add_argument("--tien-trinh", type=int, default=2, help="tối đa 2 trên máy 15 GB RAM (xem CLAUDE.md)")
    a = ap.parse_args()
    pathlib.Path(a.ra).mkdir(parents=True, exist_ok=True)

    viec = [(s, a.ra) for s in range(a.tu, a.den + 1)
            if not (pathlib.Path(a.ra) / f"luot_{s:04d}.npz").exists()]   # chạy tiếp được nếu bị ngắt
    t0, dat, hong = time.time(), 0, []
    with mp.get_context("spawn").Pool(a.tien_trinh, maxtasksperchild=20) as pool:
        for i, (seed, ok, n) in enumerate(pool.imap_unordered(mot_luot, viec), 1):
            dat += ok
            if not ok:
                hong.append(seed)
            print(f"[{i}/{len(viec)}] seed {seed}: {'ĐẠT' if ok else 'hỏng, bỏ'} ({n} khung) "
                  f"{time.time() - t0:.0f} s", flush=True)
    print(f"Xong: lưu {dat}/{len(viec)} lượt vào {a.ra}. Hỏng: {hong}")


if __name__ == "__main__":
    main()
