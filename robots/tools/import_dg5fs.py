#!/usr/bin/env python3
"""Import the Tesollo DG-5F-S hand URDFs into robots/dg5fs/ with the DG-5F-M naming (standard library only).

    python3 robots/tools/import_dg5fs.py <path to a dg5f_s_ros2 checkout>

Source: https://github.com/tesollodelto/dg5f_s_ros2 (BSD-3-Clause), package dg5f_s_description, 20-DoF right/left
hands without the mount plate (dg5fs_right.urdf, dg5fs_left.urdf).

What it changes, nothing else:
  - names: link_base -> {s}l_dg_base, link_F_K -> {s}l_dg_F_K, joint_F_K -> {s}j_dg_F_K (s = r / l), so the GUI code,
    which looks for the DG-5F-M names (rl_dg_*, rj_dg_*), works for both hands and the two hands do not clash;
  - adds a fixed, massless frame {s}l_dg_palm at the base (the GUI uses it only as a rigid hand frame);
  - mesh paths: package://dg5f_s_description/meshes/... -> ./meshes/... next to the URDF; copies those meshes.
"""
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[1]
OUT = ROBOTS / "dg5fs"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1]).resolve() / "dg5f_s_description"
    OUT.mkdir(exist_ok=True)
    shutil.copy2(src.parent / "LICENSE", OUT / "LICENSE")
    for side, s in (("right", "r"), ("left", "l")):
        f = src / "urdf" / f"dg5fs_{side}.urdf"
        text = f.read_text(encoding="utf-8")
        root = ET.fromstring(text)

        def link(n):
            return re.sub(r"^link_", f"{s}l_dg_", n)

        for e in root.iter("link"):
            e.set("name", link(e.get("name")))
        for e in root.iter("joint"):
            e.set("name", re.sub(r"^joint_", f"{s}j_dg_", e.get("name")))
            for tag in ("parent", "child"):
                e.find(tag).set("link", link(e.find(tag).get("link")))
        used = set()
        for m in root.iter("mesh"):
            fn = m.get("filename")
            mm = re.match(r"package://dg5f_s_description/meshes/(.+)$", fn)
            if not mm:
                raise SystemExit(f"unexpected mesh path {fn}")
            used.add(mm.group(1))
            m.set("filename", "./meshes/" + mm.group(1))
        palm = ET.SubElement(root, "link", name=f"{s}l_dg_palm")
        j = ET.SubElement(root, "joint", name=f"{s}j_dg_palm", type="fixed")
        ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(j, "parent", link=f"{s}l_dg_base")
        ET.SubElement(j, "child", link=palm.get("name"))
        root.set("name", f"dg5fs_{side}")
        ET.indent(root, "  ")
        head = (f"<?xml version=\"1.0\"?>\n<!-- Tesollo DG-5F-S {side} hand, from dg5f_s_ros2 dg5f_s_description/urdf/"
                f"{f.name} (BSD-3-Clause, see LICENSE). Renamed to the DG-5F-M scheme and mesh paths made relative "
                f"by robots/tools/import_dg5fs.py. -->\n")
        (OUT / f"dg5fs_{side}.urdf").write_text(head + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
        for rel in sorted(used):
            dst = OUT / "meshes" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "meshes" / rel, dst)
        print(f"wrote {OUT / f'dg5fs_{side}.urdf'} ({len(used)} meshes)")


if __name__ == "__main__":
    main()
