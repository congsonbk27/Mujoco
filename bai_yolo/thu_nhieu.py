"""Thử nhiễu thị giác: HSV và YOLO trên CÙNG bố trí cốc (cùng seed), tay 6DOF, --nang-cap.

    MUJOCO_GL=egl python bai_yolo/thu_nhieu.py [--so-seed 10] [--so-tien-trinh 6]

Mức nhiễu:
    sach   : cảnh như cũ
    den    : đèn tối / sáng (x0.4..1.6) và ngả màu (mỗi kênh x0.8..1.2)
    vat    : thêm 3 khối 5x5x10 cm (cao hơn cốc 9 cm) cùng màu 3 cốc nằm trên bàn (chỉ để nhìn, không va chạm)
    ca_hai : cả hai
In số lần xếp tháp đạt / tổng cho từng mức và từng bộ nhận dạng.
"""

import argparse
import contextlib
import io
import multiprocessing as mp
import pathlib
import sys

import mujoco
import numpy as np

THU_MUC = pathlib.Path(__file__).resolve().parent
GOC = THU_MUC.parent
MUC = ["sach", "den", "vat", "ca_hai"]
TEN_VAT = ["nhieu_1", "nhieu_2", "nhieu_3"]


def them_vat_nhieu(tao_model_goc):
    """Bọc X.tao_model: thêm 3 khối tĩnh (đặt tạm dưới sàn, tuy_chinh dời lên bàn)."""
    def tao_model(nang_cap=False):
        import xep_coc_camera as X
        spec = mujoco.MjSpec.from_file(str(X.XML_GOC))
        X.gan_camera(spec, "ban_tay" if nang_cap else None)
        for ten in TEN_VAT:
            b = spec.worldbody.add_body(name=ten, pos=[0, 0, -1])
            b.add_geom(name=ten, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, 0.05],
                       pos=[0, 0, 0.05], contype=0, conaffinity=0)
        return spec.compile()
    return tao_model


def lam_nhieu(muc, seed):
    rng = np.random.default_rng(50_000 + seed)

    def tuy_chinh(m, d, cam):
        if muc in ("den", "ca_hai"):
            m.light_diffuse[:] *= rng.uniform(0.4, 1.6) * rng.uniform(0.8, 1.2, 3)
        if muc in ("vat", "ca_hai"):
            coc = [d.body(f"coc{i}").xpos[:2].copy() for i in (1, 2, 3)]
            cam_ky = coc + [d.site("dich").xpos[:2].copy()]     # tránh cốc và chỗ xếp tháp
            for i, ten in enumerate(TEN_VAT):
                for _ in range(500):
                    r, g = rng.uniform(0.25, 0.55), rng.uniform(-1.4, 1.4)
                    p = np.array([r * np.cos(g), r * np.sin(g)])
                    if all(np.linalg.norm(p - q) > 0.13 for q in cam_ky):
                        break
                cam_ky.append(p)
                m.body_pos[m.body(ten).id] = [p[0], p[1], 0]
                gc = m.geom(f"coc{i + 1}")
                m.geom_rgba[m.geom(ten).id] = m.mat_rgba[gc.matid[0]] if gc.matid[0] >= 0 else gc.rgba
            mujoco.mj_forward(m, d)
    return tuy_chinh


_bo_hien_tai = None


def mot_lan(viec):
    global _bo_hien_tai
    bo, muc, seed = viec
    sys.path[:0] = [str(GOC / "bai_camera"), str(THU_MUC)]
    import nhan_dang
    import xep_coc_camera as X
    if not hasattr(X, "_tao_model_goc"):
        X._tao_model_goc = X.tao_model
        X.tao_model = them_vat_nhieu(X.tao_model)
    if bo != _bo_hien_tai:
        if bo == "YOLO":
            import yolo_mat_na
            with contextlib.redirect_stdout(io.StringIO()):
                yolo_mat_na.bat_yolo()
        else:
            nhan_dang.BO_MAT_NA = nhan_dang.mat_na_hsv
        _bo_hien_tai = bo
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ok = X.chay(seed=seed, nang_cap=True, tuy_chinh=lam_nhieu(muc, seed))
    except Exception:
        ok = False
    return bo, muc, seed, bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-seed", type=int, default=10)
    ap.add_argument("--so-tien-trinh", type=int, default=6)
    a = ap.parse_args()
    viec = [(bo, muc, s) for bo in ("HSV", "YOLO") for muc in MUC for s in range(1, a.so_seed + 1)]
    with mp.get_context("spawn").Pool(a.so_tien_trinh) as p:
        kq = p.map(mot_lan, viec, chunksize=1)
    print(f"{'mức':<8}{'HSV':>8}{'YOLO':>8}   seed trượt (HSV | YOLO)")
    for muc in MUC:
        dong = {bo: [s for b, mm, s, ok in kq if b == bo and mm == muc and not ok] for bo in ("HSV", "YOLO")}
        print(f"{muc:<8}" + "".join(f"{a.so_seed - len(dong[bo]):>5}/{a.so_seed}" for bo in ("HSV", "YOLO"))
              + f"   {dong['HSV']} | {dong['YOLO']}")


if __name__ == "__main__":
    main()
