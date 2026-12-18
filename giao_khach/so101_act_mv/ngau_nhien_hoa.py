"""Randomization of the SO-101 scene: every seed gets its own light, table colour, block colour and top camera pose.

    import ngau_nhien_hoa as R
    R.ap_dung(model, seed)        # edits the compiled model in place, the same seed always gives the same scene

The ranges cover brightness, colours and the top camera pose. A joint offset (a robot that is not calibrated) is not
randomized: the policy cannot observe it, so the joint calibration must be correct.
"""
import mujoco
import numpy as np

SANG = (0.4, 1.8)                    # factor on the brightness of every light
DOI_CAMERA = 0.03                    # m, shift of the top camera along its own x axis
XOAY_CAMERA = 5.0                    # degrees, turn of the top camera about its own x axis
BAN_XAM = (0.2, 0.95)                # grey level of the table
BAN_SAC = 0.12                       # largest per-channel tint on the table (white, grey and wood tones)
MIN_TUONG_PHAN = 0.5                 # smallest colour distance between the block and the table
SO_LAN_THU = 20
NHIEU = (0.0, 0.05)                  # standard deviation of the pixel noise in [0, 1], drawn per episode


# Scale the brightness of every light and of the headlight.
def anh_sang(m, he_so):
    m.light_diffuse[:] *= he_so
    m.vis.headlight.diffuse[:] *= he_so
    m.vis.headlight.ambient[:] *= he_so


# Set the colour of the table.
def mau_ban(m, rgb):
    m.geom_rgba[m.geom("floor").id, :3] = rgb


# Set the colour of every geom of the block.
def mau_khoi(m, rgb):
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name == "khoi":
            m.geom_rgba[i, :3] = rgb


# Move the top camera by this many metres along its own x axis.
def camera_doi(m, met):
    i = m.camera("tren_cao").id
    huong = np.zeros(3)
    mujoco.mju_rotVecQuat(huong, np.array([1.0, 0, 0]), m.cam_quat[i])
    m.cam_pos[i] += met * huong


# Turn the top camera by this many degrees about its own x axis.
def camera_xoay(m, do):
    i = m.camera("tren_cao").id
    quay = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quay, np.array([1.0, 0, 0]), np.deg2rad(do))
    ket_qua = np.zeros(4)
    mujoco.mju_mulQuat(ket_qua, m.cam_quat[i], quay)
    m.cam_quat[i] = ket_qua


# Draw a saturated block colour that differs from the table colour; keep the last draw if none is far enough.
def chon_mau_khoi(rng, rgb_ban):
    for _ in range(SO_LAN_THU):
        mau = rng.uniform(0.05, 1.0, 3)
        if mau.max() - mau.min() > 0.4 and np.linalg.norm(mau - rgb_ban) > MIN_TUONG_PHAN:
            break
    return mau


# Draw the parameters of one scene from the seed.
def rut_tham_so(seed):
    rng = np.random.default_rng([seed, 20261215])
    ban = np.clip(rng.uniform(*BAN_XAM) + rng.uniform(-BAN_SAC, BAN_SAC, 3), 0.05, 1.0)
    return {"sang": float(rng.uniform(*SANG)), "ban": ban, "khoi": chon_mau_khoi(rng, ban),
            "doi": float(rng.uniform(-DOI_CAMERA, DOI_CAMERA)), "xoay": float(rng.uniform(-XOAY_CAMERA, XOAY_CAMERA)),
            "nhieu": float(rng.uniform(*NHIEU))}


# Add gaussian noise of this standard deviation (in [0, 1] units) to a uint8 image.
def them_nhieu(anh, do_lech, rng):
    nhieu = rng.standard_normal(anh.shape, dtype=np.float32)       # float32: this runs for every rendered frame
    nhieu *= do_lech * 255
    nhieu += anh
    return np.clip(nhieu, 0, 255).astype(np.uint8)


# Apply the randomization of this seed to the model and return the drawn parameters.
def ap_dung(m, seed):
    p = rut_tham_so(seed)
    anh_sang(m, p["sang"])
    mau_ban(m, p["ban"])
    mau_khoi(m, p["khoi"])
    camera_doi(m, p["doi"])
    camera_xoay(m, p["xoay"])
    return p
