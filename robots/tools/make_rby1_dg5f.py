#!/usr/bin/env python3
"""Build RB-Y1 with both parallel grippers replaced by Tesollo DG-5F-M hands (standard library only).

    python3 robots/tools/make_rby1_dg5f.py                      # writes robots/rby1_dg5f/rby1_dg5f.urdf
    python3 robots/tools/make_rby1_dg5f.py --base robots/rby1/model_v1.1.urdf --mount-z 0.010 --yaw-right 90
    python3 robots/tools/make_rby1_dg5f.py --right robots/dg5fs/dg5fs_right.urdf --left robots/dg5fs/dg5fs_left.urdf \
        --out robots/rby1_dg5fs/rby1_dg5fs.urdf --hand DG-5F-S --suffix _dg5fs       # DG-5F-S (smaller) hands

What it does:
  1. reads the RB-Y1 URDF (default robots/rby1/model_v1.2.urdf, Rainbow Robotics rby1-sdk, model A),
  2. removes each gripper: links ee_<side>, ee_finger_<s>1/2 and joints tool_<side>, gripper_finger_<s>1/2,
  3. adds robots/dg5f/dg5f_right.urdf on the right arm and dg5f_left.urdf on the left arm (Tesollo dg5f_ros2),
     with a fixed joint from link_<side>_arm_6 to the hand's mount link,
  4. rewrites every mesh path relative to the output file, so the URDF works from any directory.

Mount: RB-Y1's tool flange is 0.1261 m below link_<side>_arm_6 along -Z (where the stock gripper body starts, see
ee_right in the stock URDF), and the stock gripper points along -Z. The DG-5F-M points along its own +Z, so it is
flipped 180 deg about X there. An adapter plate adds --mount-z (m, further along the tool axis). The rotation of the
hand about the tool axis depends on how your adapter is bolted: set --yaw-right / --yaw-left (deg) to match your robot.
"""
import argparse
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROBOTS = HERE.parent
FLANGE_Z = -0.1261  # tool flange below link_*_arm_6 (origin of the stock gripper body ee_*)


def rel_meshes(root, src_dir, out_dir):
    for m in root.iter("mesh"):
        f = m.get("filename")
        if f.startswith(("package://", "file://", "/")):
            raise SystemExit(f"Unexpected mesh path {f}: make it relative first")
        m.set("filename", os.path.relpath((src_dir / f).resolve(), out_dir).replace(os.sep, "/"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(ROBOTS / "rby1/model_v1.2.urdf"))
    ap.add_argument("--right", default=str(ROBOTS / "dg5f/dg5f_right.urdf"))
    ap.add_argument("--left", default=str(ROBOTS / "dg5f/dg5f_left.urdf"))
    ap.add_argument("--out", default=str(ROBOTS / "rby1_dg5f/rby1_dg5f.urdf"))
    ap.add_argument("--hand", default="DG-5F-M", help="hand name for comments (e.g. DG-5F-S)")
    ap.add_argument("--suffix", default="_dg5f", help="appended to the robot name")
    ap.add_argument("--mount-z", type=float, default=0.0, help="adapter thickness in m along the tool axis")
    ap.add_argument("--yaw-right", type=float, default=0.0, help="hand rotation about the tool axis, deg")
    ap.add_argument("--yaw-left", type=float, default=0.0, help="hand rotation about the tool axis, deg")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    base_path = Path(a.base).resolve()
    robot = ET.parse(base_path).getroot()
    rel_meshes(robot, base_path.parent, out.parent)
    drop_links, drop_joints = set(), set()
    for s, side in (("r", "right"), ("l", "left")):
        drop_links |= {f"ee_{side}", f"ee_finger_{s}1", f"ee_finger_{s}2"}
        drop_joints |= {f"tool_{side}", f"gripper_finger_{s}1", f"gripper_finger_{s}2"}
    names = {e.get("name") for e in robot}
    missing = (drop_links | drop_joints) - names
    if missing:
        raise SystemExit(f"{base_path.name}: gripper elements not found: {sorted(missing)}")
    for e in list(robot):
        if (e.tag == "link" and e.get("name") in drop_links) or (e.tag == "joint" and e.get("name") in drop_joints):
            robot.remove(e)

    for side, path, yaw in (("right", a.right, a.yaw_right), ("left", a.left, a.yaw_left)):
        hp = Path(path).resolve()
        hand = ET.parse(hp).getroot()
        rel_meshes(hand, hp.parent, out.parent)
        children = {j.find("child").get("link") for j in hand.findall("joint")}
        roots = [l.get("name") for l in hand.findall("link") if l.get("name") not in children]
        if len(roots) != 1:
            raise SystemExit(f"{hp.name}: expected one root link, got {roots}")
        clash = {e.get("name") for e in hand} & {e.get("name") for e in robot}
        if clash:
            raise SystemExit(f"name clash: {sorted(clash)}")
        robot.append(ET.Comment(f" Tesollo {a.hand} {side} hand ({hp.name}), replaces the stock gripper "))
        j = ET.SubElement(robot, "joint", name=f"{side}_hand_mount", type="fixed")
        ET.SubElement(j, "origin", xyz=f"0 0 {FLANGE_Z - a.mount_z:.6g}", rpy=f"{math.pi:.10f} 0 {math.radians(yaw):.10f}")
        ET.SubElement(j, "parent", link=f"link_{side}_arm_6")
        ET.SubElement(j, "child", link=roots[0])
        for e in hand:
            if e.tag in ("link", "joint"):
                robot.append(e)

    robot.set("name", robot.get("name", "rby1") + a.suffix)
    ET.indent(robot, "  ")
    header = (f"<?xml version=\"1.0\"?>\n<!-- Generated by robots/tools/make_rby1_dg5f.py from {base_path.name} + "
              f"{Path(a.right).name} + {Path(a.left).name}; mount_z={a.mount_z} yaw_right={a.yaw_right} "
              f"yaw_left={a.yaw_left}. Do not edit by hand: re-run the script. -->\n")
    out.write_text(header + ET.tostring(robot, encoding="unicode") + "\n", encoding="utf-8")
    n_l, n_j = len(robot.findall("link")), len(robot.findall("joint"))
    n_a = sum(j.get("type") not in ("fixed",) for j in robot.findall("joint"))
    print(f"wrote {out} ({n_l} links, {n_j} joints, {n_a} movable)")


if __name__ == "__main__":
    main()
