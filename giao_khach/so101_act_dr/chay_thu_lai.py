"""Run the ACT SO-101 policy and retry the grasp when the gripper closes on nothing.

    python chay_thu_lai.py --model PATH --ngau-nhien 1001 --do 50 [--lan 2] [--xem] [--holdout]

--lan 1 gives the first-try success rate and counts how often a miss is reported on a successful run.
Seeds 7001-7100 are the hold-out: they need --holdout and each (model, --lan) pair is measured on them once, whatever the time limit; an interrupted run counts.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import mujoco  # imported before torch: on Windows the MuJoCo DLLs must load first
import mujoco.viewer
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SO101_DIR", os.path.dirname(os.path.abspath(__file__))))
import gap_khoi as G

HZ = 30
GIAY_MOI_LAN = 18.0            # time limit of one grasp attempt, same as chay_policy.py
LENH_DONG = 0.08               # a gripper command below this value means "close"
SO_BUOC_CHO = 15               # control steps (0.5 s) to wait after the close command before judging
SAI_LECH_HUT = 0.004           # rad; empty jaws reach the command, jaws on a block stay at least 0.008 above it
HOLDOUT = (7001, 7100)
HOLDOUT_LOG = os.environ.get("HOLDOUT_LOG",
                             os.path.join(os.path.dirname(os.path.abspath(__file__)), "holdout_done.log"))


SO_BUOC_ANH = 6                  # the viewer refreshes its two camera images every this many control steps
SEED_HIEN_TAI = {"seed": None}   # seed of the episode that is running, used by the randomized scene


# Build the policy observation from the two cameras and the joint angles.
def tao_quan_sat(d, cam):
    obs = {"observation.state": torch.from_numpy(d.qpos[:6].astype(np.float32))}
    for khoa, ten in (("tren", "tren_cao"), ("cotay", "wrist_cam")):
        anh = torch.from_numpy(cam.chup(d, ten).copy())
        obs[f"observation.images.{khoa}"] = anh.permute(2, 0, 1).float() / 255
    return obs


# Observation for the policy, built only on the steps where it predicts a new chunk of actions. On the other steps
# the policy returns the next queued action and ignores its input, so the two camera renders are skipped.
def quan_sat_khi_can(policy, truoc, buoc, d, cam):
    if buoc % policy.config.n_action_steps != 0:
        return {}
    return truoc(tao_quan_sat(d, cam))


# Judge the first closing of an attempt once: True only when the jaws reached the command (nothing between them).
def kep_hut(trang_thai, lenh, goc):
    if trang_thai["xong"]:
        return False
    trang_thai["buoc_dong"] = trang_thai["buoc_dong"] + 1 if lenh < LENH_DONG else 0
    if trang_thai["buoc_dong"] < SO_BUOC_CHO:
        return False
    # One judgement only: a held cylinder can later slide down to the commanded angle while it is carried.
    trang_thai["xong"] = True
    return goc - lenh < SAI_LECH_HUT


# Advance the simulation by one control period with the given joint command.
def mot_buoc(m, d, lenh):
    d.ctrl[:] = lenh
    den = d.time + 1.0 / HZ
    while d.time < den - 1e-9:
        mujoco.mj_step(m, d)


# Show the current state in the viewer at real-time speed (no-op without a viewer).
# The two small camera images are software-rendered and slow, so they refresh every SO_BUOC_ANH steps and the
# wait covers only what is left of the control period.
def ve(viewer, cam, d, buoc, bat_dau):
    if viewer is None:
        return
    if buoc % SO_BUOC_ANH == 0:
        cam.ve(viewer, d)
    viewer.sync()
    time.sleep(max(0.0, 1.0 / HZ - (time.perf_counter() - bat_dau)))


# Run the policy for one attempt; return "hut" on a detected empty grasp (when stopping on it), else "het_gio".
def chay_mot_lan(m, d, mo_hinh, cam, viewer, dung_khi_hut):
    policy, truoc, sau = mo_hinh
    policy.reset()
    trang_thai = {"xong": False, "buoc_dong": 0, "hut": False}
    for buoc in range(int(GIAY_MOI_LAN * HZ)):
        bat_dau = time.perf_counter()
        with torch.inference_mode():
            lenh = sau(policy.select_action(quan_sat_khi_can(policy, truoc, buoc, d, cam)))[0].cpu().numpy()
        mot_buoc(m, d, lenh)
        ve(viewer, cam, d, buoc, bat_dau)
        if kep_hut(trang_thai, lenh[5], d.qpos[5]):
            trang_thai["hut"] = True
            if dung_khi_hut:
                return "hut", True
    return "het_gio", trang_thai["hut"]


# Open the gripper, move the arm smoothly back to the start pose and close the gripper there.
def ve_tu_the_dau(m, d, cam, viewer, q_dau):
    mo = d.ctrl.copy()
    mo[5] = G.KEP_MO
    dich = q_dau.copy()
    dich[5] = G.KEP_MO
    buoc = 0
    for tu, den, giay in ((mo, mo, 0.5), (mo, dich, 1.5), (dich, q_dau, 0.8)):
        n = int(giay * HZ)
        for i in range(1, n + 1):
            bat_dau = time.perf_counter()
            s = i / n
            s = s * s * (3 - 2 * s)
            mot_buoc(m, d, tu + s * (den - tu))
            ve(viewer, cam, d, buoc, bat_dau)
            buoc += 1


# Run one seed with up to so_lan attempts; return (success, attempts used, miss reported).
def mot_luot(mo_hinh, seed, so_lan, xem):
    SEED_HIEN_TAI["seed"] = seed
    m, d = G.tao_model(seed % 2 == 0, *G.vi_tri_khoi(seed))
    mujoco.mj_forward(m, d)
    cam = G.OCamera(m)
    viewer =mujoco.viewer.launch_passive(m, d) if xem else None
    q_dau = d.qpos[:6].copy()
    co_hut = False
    for lan in range(1, so_lan + 1):
        ket_qua, hut = chay_mot_lan(m, d, mo_hinh, cam, viewer, dung_khi_hut=lan < so_lan)
        co_hut = co_hut or hut
        if ket_qua != "hut":
            break
        print(f"seed {seed}: empty grasp on attempt {lan}, retrying", flush=True)
        ve_tu_the_dau(m, d, cam, viewer, q_dau)
    with contextlib.redirect_stdout(io.StringIO()):
        ok = G.kiem_tra(m, d)
    if viewer is not None:
        print(f"seed {seed}: {'OK' if ok else 'FAIL'} - close the window to continue", flush=True)
        while viewer.is_running():
            time.sleep(0.1)
    return ok, lan, co_hut


# Refuse hold-out seeds without --holdout, or a second measurement of the same model and attempt count.
def kiem_holdout(a):
    cuoi = a.ngau_nhien + a.do - 1
    if cuoi < HOLDOUT[0] or a.ngau_nhien > HOLDOUT[1]:
        return None
    if not a.holdout:
        sys.exit(f"refuse: seeds {a.ngau_nhien}-{cuoi} touch the hold-out {HOLDOUT}; pass --holdout")
    khoa = f"{os.path.realpath(a.model)}#lan={a.lan}"
    if os.path.exists(HOLDOUT_LOG):
        with open(HOLDOUT_LOG) as f:
            done = f.read().split()
        if any(entry == khoa or entry.startswith(khoa + "#") for entry in done):
            sys.exit(f"refuse: {khoa} is already measured on the hold-out ({HOLDOUT_LOG})")
    return khoa


# Record the hold-out key before the first seed runs, so an interrupted run still counts as a measurement.
def ghi_khoa_holdout(khoa):
    with open(HOLDOUT_LOG, "a") as f:
        f.write(khoa + "\n")
        f.flush()
        os.fsync(f.fileno())


# Load the policy and its pre/post processors.
def nap_policy(duong_dan):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = ACTPolicy.from_pretrained(duong_dan).eval()
    truoc, sau = make_pre_post_processors(policy.config, pretrained_path=duong_dan)
    return policy, truoc, sau


# Print the success count and how the retry behaved over all seeds.
def in_tong_ket(a, kq):
    dat = [s for s, (ok, _, _) in kq.items() if ok]
    hong = [s for s, (ok, _, _) in kq.items() if not ok]
    bao_hut = [s for s, (_, _, hut) in kq.items() if hut]
    print(f"THU_LAI lan={a.lan} giay={a.giay:g} model={a.model} seeds={a.ngau_nhien}+{a.do} dat {len(dat)}/{len(kq)} "
          f"vuong {sum(s % 2 for s in dat)} tru {sum(s % 2 == 0 for s in dat)} hong {hong}")
    if a.lan == 1:
        print(f"HUT bao {len(bao_hut)} lan, trong do luot van dat (bao nham) {[s for s in bao_hut if kq[s][0]]}")
    else:
        lai = [s for s, (_, lan, _) in kq.items() if lan > 1]
        print(f"HUT gap lai {len(lai)} seed {lai}, dat sau gap lai {[s for s in lai if kq[s][0]]}")


# Switch to the parallel gripper: its command is a half opening in metres, so the miss thresholds change too.
def dung_kep_song_song():
    global LENH_DONG, SAI_LECH_HUT
    import kep_song_song
    kep_song_song.use_parallel_gripper()
    LENH_DONG, SAI_LECH_HUT = 0.015, 0.001


# Give every episode its own light, table colour, block colour, top camera pose and camera noise, drawn from its seed.
def dung_canh_ngau_nhien():
    global tao_quan_sat
    import ngau_nhien_hoa as R
    tao_model_goc, quan_sat_goc = G.tao_model, tao_quan_sat
    rng = np.random.default_rng(0)

    def tao_model(tron, xy, g):
        m, d = tao_model_goc(tron, xy, g)
        R.ap_dung(m, SEED_HIEN_TAI["seed"])
        return m, d

    def quan_sat(d, cam):
        obs = quan_sat_goc(d, cam)
        muc = R.rut_tham_so(SEED_HIEN_TAI["seed"])["nhieu"]
        for khoa in ("observation.images.tren", "observation.images.cotay"):
            nhieu = torch.from_numpy(rng.standard_normal(obs[khoa].shape).astype(np.float32) * muc)
            obs[khoa] = (obs[khoa] + nhieu).clamp(0, 1)
        return obs
    G.tao_model, tao_quan_sat = tao_model, quan_sat


# Parse arguments, run every seed, print the summary.
def main():
    global GIAY_MOI_LAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngau-nhien", type=int, default=1001, metavar="SEED")
    ap.add_argument("--do", type=int, default=1, metavar="N", help="number of consecutive seeds")
    ap.add_argument("--lan", type=int, default=2, help="maximum grasp attempts per seed")
    ap.add_argument("--xem", action="store_true")
    ap.add_argument("--holdout", action="store_true", help="allow seeds 7001-7100")
    ap.add_argument("--giay", type=float, default=GIAY_MOI_LAN, help="time limit of one attempt in seconds")
    ap.add_argument("--kep", choices=("stock", "parallel"), default="stock", help="gripper of the model")
    ap.add_argument("--canh-ngau-nhien", action="store_true",
                    help="randomize light, colours, top camera pose and camera noise per seed")
    a = ap.parse_args()
    GIAY_MOI_LAN = a.giay
    if a.kep == "parallel":
        dung_kep_song_song()
    if a.canh_ngau_nhien:
        dung_canh_ngau_nhien()
    khoa_holdout = kiem_holdout(a)
    if khoa_holdout:
        ghi_khoa_holdout(khoa_holdout)
    mo_hinh = nap_policy(a.model)
    kq = {}
    for seed in range(a.ngau_nhien, a.ngau_nhien + a.do):
        kq[seed] = mot_luot(mo_hinh, seed, a.lan, a.xem)
        ok, lan, hut = kq[seed]
        print(f"seed {seed}: {'OK' if ok else 'FAIL'} attempts={lan} miss={hut}", flush=True)
    in_tong_ket(a, kq)


if __name__ == "__main__":
    main()
