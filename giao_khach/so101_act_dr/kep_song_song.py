"""SO-101 with a parallel gripper (two sliding fingers) in place of the hinged jaw, for simulation studies.

    use_parallel_gripper() switches gap_khoi to the modified model; use_stock_gripper() switches back.

The two fingers move symmetrically about the grasp point of the stock model, driven by one actuator. Joint "gripper"
is the half opening in metres. This is a model to measure the idea, not a printable design.
"""
import pathlib
import tempfile
import xml.etree.ElementTree as ET

import gap_khoi as G

STOCK_MODEL, STOCK_OPEN, STOCK_CLOSED = G.MODEL, G.KEP_MO, G.KEP_DONG
OPEN, CLOSED = 0.025, 0.010            # half opening: 50 mm open, 20 mm commanded when holding the 25 mm block
GRASP_X = -0.0081 + G.CANH / 2 + 0.003  # grasp point of gap_khoi, in the gripper body frame
FINGER_HALF = (0.002, 0.008, 0.0225)   # half thickness, half width, half length of a finger
FINGER_Z = -0.101 + FINGER_HALF[2]     # finger tips at the same height as the stock jaw tip
YELLOW = "1 0.82 0.12 1"
OLD_GEOM_PREFIXES = ("fixed_jaw",)
OLD_MESHES = ("wrist_roll_follower_so101_v1", "wrist_roll_follower_so101_gripper_v1")


# True for the geoms of the stock fixed jaw.
def is_stock_jaw(element):
    return (element.tag == "geom" and (element.get("name", "").startswith(OLD_GEOM_PREFIXES)
                                       or element.get("mesh") in OLD_MESHES))


# One finger body that slides along the gripper x axis, away from the grasp point for a positive joint value.
def finger(name, joint, side):
    body = ET.Element("body", name=name, pos=f"{GRASP_X + side * FINGER_HALF[0]} 0 {FINGER_Z}")
    ET.SubElement(body, "joint", name=joint, type="slide", axis=f"{side} 0 0", range="0 0.027", damping="2")
    size = " ".join(str(v) for v in FINGER_HALF)
    ET.SubElement(body, "geom", {"class": "collision_gripper", "type": "box", "size": size, "mass": "0.01"})
    ET.SubElement(body, "geom", {"class": "visual", "type": "box", "size": size, "rgba": YELLOW})
    return body


# Replace the stock jaws of the model tree with two coupled sliding fingers.
def edit_model(tree):
    root = tree.getroot()
    gripper = root.find(".//body[@name='gripper']")
    for element in list(gripper):
        if is_stock_jaw(element) or element.get("name") == "moving_jaw_so101_v1":
            gripper.remove(element)
    ET.SubElement(gripper, "geom", {"class": "visual", "type": "box", "size": "0.036 0.016 0.006",
                                    "pos": f"{GRASP_X} 0 {FINGER_Z + FINGER_HALF[2] + 0.006}", "rgba": YELLOW})
    gripper.append(finger("finger_a", "gripper", 1))
    gripper.append(finger("finger_b", "gripper_follow", -1))
    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "joint", joint1="gripper_follow", joint2="gripper", solref="0.005 1")
    tendon = ET.SubElement(ET.SubElement(root, "tendon"), "fixed", name="jaws")
    for joint in ("gripper", "gripper_follow"):                # one actuator drives both fingers alike, like a rack
        ET.SubElement(tendon, "joint", joint=joint, coef="0.5")
    actuator = root.find(".//actuator/*[@name='gripper']")
    actuator.attrib.pop("class", None)
    actuator.attrib.pop("joint", None)
    actuator.tag = "position"
    actuator.attrib.update(tendon="jaws", kp="1000", kv="20", ctrlrange="0 0.027",
                           forcerange="-20 20")
    root.find("compiler").set("meshdir", str(STOCK_MODEL.parent / "assets"))


# Write the modified model next to a copy of the scene and return the scene path.
def build_scene():
    out = pathlib.Path(tempfile.mkdtemp(prefix="so101_parallel_"))
    tree = ET.parse(STOCK_MODEL.parent / "so101.xml")
    edit_model(tree)
    tree.write(out / "so101.xml")
    (out / "scene.xml").write_text(STOCK_MODEL.read_text(encoding="utf-8"), encoding="utf-8")
    return out / "scene.xml"


# Make gap_khoi build its world with the parallel gripper.
def use_parallel_gripper():
    G.MODEL, G.KEP_MO, G.KEP_DONG = build_scene(), OPEN, CLOSED


# Make gap_khoi build its world with the stock gripper again.
def use_stock_gripper():
    G.MODEL, G.KEP_MO, G.KEP_DONG = STOCK_MODEL, STOCK_OPEN, STOCK_CLOSED
