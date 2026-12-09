"""Chạy policy ACT đã train trong MuJoCo: chỉ nhìn 2 camera + góc khớp, không biết vị trí khối.

    MUJOCO_GL=egl ~/venv-lerobot/bin/python bai_so101/chay_policy.py --do 10     # đo 10 seed từ 1001
    ~/venv-lerobot/bin/python bai_so101/chay_policy.py --ngau-nhien 1001 --xem   # xem trực tiếp

Seed lẻ: khối vuông, seed chẵn: trụ tròn (giống lúc thu dữ liệu). Mặc định lấy checkpoint mới nhất.
"""
import argparse
import pathlib
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

import gap_khoi as G

HZ = 30
GIAY = 18.0      # một lượt của thầy dài 16 s, cho thêm 2 s


def mot_luot(policy, truoc, sau, seed, xem):
    m, d = G.tao_model(seed % 2 == 0, *G.vi_tri_khoi(seed))
    mujoco.mj_forward(m, d)
    cam = G.OCamera(m)
    viewer = mujoco.viewer.launch_passive(m, d) if xem else None
    policy.reset()
    t_lenh, t_that = 0.0, time.time()
    while d.time < GIAY:
        if d.time >= t_lenh - 1e-9:
            obs = {"observation.state": torch.from_numpy(d.qpos[:6].astype(np.float32))}
            for khoa, ten in (("tren", "tren_cao"), ("cotay", "wrist_cam")):
                anh = torch.from_numpy(cam.chup(d, ten).copy())
                obs[f"observation.images.{khoa}"] = anh.permute(2, 0, 1).float() / 255
            with torch.inference_mode():
                d.ctrl[:] = sau(policy.select_action(truoc(obs)))[0].cpu().numpy()
            t_lenh += 1.0 / HZ
            if viewer is not None:
                cam.ve(viewer, d)
                viewer.sync()
                time.sleep(max(0.0, d.time - (time.time() - t_that)))
        mujoco.mj_step(m, d)
    print(f"seed {seed} ({'trụ' if seed % 2 == 0 else 'vuông'}): ", end="")
    ok = G.kiem_tra(m, d)
    if viewer is not None:
        while viewer.is_running():
            time.sleep(0.1)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(pathlib.Path(__file__).parent / "train_act/checkpoints/last/pretrained_model"))
    ap.add_argument("--ngau-nhien", type=int, default=1001, metavar="SEED")
    ap.add_argument("--do", type=int, default=1, metavar="N", help="đo N seed liên tiếp")
    ap.add_argument("--xem", action="store_true")
    a = ap.parse_args()

    policy = ACTPolicy.from_pretrained(a.model).eval()
    truoc, sau = make_pre_post_processors(policy.config, pretrained_path=a.model)
    dat = sum(mot_luot(policy, truoc, sau, s, a.xem) for s in range(a.ngau_nhien, a.ngau_nhien + a.do))
    print(f"Đạt {dat}/{a.do}")


if __name__ == "__main__":
    main()
