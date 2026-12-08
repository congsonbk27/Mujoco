"""Chuyển dữ liệu npz (thu_du_lieu.py) sang LeRobotDataset để train ACT.

Chạy bằng venv riêng có lerobot:
    ~/venv-lerobot/bin/python bai_so101/chuyen_lerobot.py [--vao bai_so101/du_lieu] [--ra bai_so101/du_lieu_lerobot]
"""
import argparse
import pathlib
import shutil

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

TEN_KHOP = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30


def dac_trung(cao, rong):
    anh = {"dtype": "video", "shape": (cao, rong, 3), "names": ["height", "width", "channels"]}
    so = {"dtype": "float32", "shape": (6,), "names": TEN_KHOP}
    return {"observation.images.tren": anh, "observation.images.cotay": anh,
            "observation.state": so, "action": so}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vao", default="bai_so101/du_lieu")
    p.add_argument("--ra", default="bai_so101/du_lieu_lerobot")
    a = p.parse_args()

    tep = sorted(pathlib.Path(a.vao).glob("luot_*.npz"))
    ra = pathlib.Path(a.ra)
    if ra.exists():
        shutil.rmtree(ra)
    cao, rong = np.load(tep[0])["anh_tren"].shape[1:3]
    ds = LeRobotDataset.create("local/so101_gap_khoi", FPS, dac_trung(cao, rong), root=ra,
                               robot_type="so101", use_videos=True, image_writer_threads=4)
    for i, t in enumerate(tep):
        seed = int(t.stem.split("_")[1])
        nhiem_vu = "gap khoi tru tron dat vao o xanh" if seed % 2 == 0 else "gap khoi vuong dat vao o xanh"
        z = dict(np.load(t))
        for k in range(len(z["khop"])):
            ds.add_frame({"observation.images.tren": z["anh_tren"][k],
                          "observation.images.cotay": z["anh_cotay"][k],
                          "observation.state": z["khop"][k],
                          "action": z["lenh"][k],
                          "task": nhiem_vu})
        ds.save_episode()
        print(f"{i + 1}/{len(tep)} {t.name}", flush=True)
    ds.finalize()
    print("xong:", ra, "| so luot:", ds.meta.total_episodes, "| so khung:", ds.meta.total_frames)


if __name__ == "__main__":
    main()
