"""Teleop leader–follower như bộ SO-101 thật của LeRobot, trong MuJoCo.

Tay leader (xanh dương, bên trái) không chạm vào gì; ở đây nó tự chạy theo kế hoạch
gắp-đặt của gap_khoi.py thay cho tay người. Tay follower (bên phải, có khối) KHÔNG biết
kế hoạch: mỗi 20 ms nó chỉ đọc góc 6 khớp của leader và đặt làm lệnh cho mình.

    python bai_so101/hai_tay.py --xem [--tron] [--ngau-nhien SEED]
"""
import argparse
import contextlib
import io
import time

import mujoco
import mujoco.viewer
import numpy as np

import gap_khoi as G

LECH_LEADER = [0.0, 0.42, 0.0]    # leader đặt cách follower 42 cm theo trục y
CHU_KY = 0.02                     # follower đọc leader mỗi 20 ms (50 Hz, như teleop thật)


class GhiLenh(G.Tay):
    """Chạy kế hoạch trên một mô hình riêng chỉ có follower, ghi lại lệnh mỗi CHU_KY."""
    def __init__(self, m, d):
        super().__init__(m, d)
        self.lenh = []

    def chay(self, giay):
        n = int(round(giay / CHU_KY))
        for _ in range(n):
            self.lenh.append(self.ctrl.copy())
            super().chay(CHU_KY)


def ke_hoach(tron, xy, goc):
    m, d = G.tao_model(tron, xy, goc)
    tay = GhiLenh(m, d)
    with contextlib.redirect_stdout(io.StringIO()):
        G.gap_dat(tay)
    return np.array(tay.lenh)


def tao_model_hai_tay(tron, xy, goc):
    sp = G.tao_spec(tron, xy, goc)
    ld = mujoco.MjSpec.from_file(str(G.MODEL.with_name("so101.xml")))
    for g in ld.geoms:                       # leader: màu xanh dương, không va chạm
        g.material, g.rgba = "", [0.25, 0.45, 0.9, 1]
        g.contype = g.conaffinity = 0
    sp.worldbody.add_frame(pos=LECH_LEADER).attach_body(ld.body("base"), "leader_", "")
    m = sp.compile()
    return m, mujoco.MjData(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xem", action="store_true")
    ap.add_argument("--tron", action="store_true")
    ap.add_argument("--ngau-nhien", type=int, metavar="SEED")
    a = ap.parse_args()

    xy, goc = G.vi_tri_khoi(a.ngau_nhien)
    lenh = ke_hoach(a.tron, xy, goc)
    m, d = tao_model_hai_tay(a.tron, xy, goc)
    lead = [m.actuator("leader_" + m.actuator(i).name).id for i in range(6)]
    khop_lead = [m.jnt_qposadr[m.joint("leader_" + m.joint(i).name).id] for i in range(6)]

    viewer = mujoco.viewer.launch_passive(m, d) if a.xem else None
    if viewer is not None:
        viewer.cam.lookat[:] = [0.12, 0.21, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.95, 205, -30
        o_cam = G.OCamera(m)
    t0 = time.time()
    moi_chu_ky = int(round(CHU_KY / m.opt.timestep))
    for k in range(len(lenh) + int(1.0 / CHU_KY)):
        d.ctrl[lead] = lenh[min(k, len(lenh) - 1)]       # "người" lái leader
        d.ctrl[:6] = d.qpos[khop_lead]                    # follower bám góc khớp leader
        for _ in range(moi_chu_ky):
            mujoco.mj_step(m, d)
        if viewer is not None:
            if not viewer.is_running():
                return 0
            if k % 10 == 0:                                # ô camera follower ~5 lần/giây
                o_cam.ve(viewer, d)
            viewer.sync()
            du = d.time - (time.time() - t0)
            if du > 0:
                time.sleep(du)

    ok = G.kiem_tra(m, d)
    if viewer is not None:
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(m.opt.timestep)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
