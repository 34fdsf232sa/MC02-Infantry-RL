"""Build CAD-accurate multi-convex-hull collision meshes and v5 MuJoCo XML variants.

Replaces the oversized axis-aligned collision boxes on ``base_link`` and
``gimbal_yaw_link`` with anatomical outward-oriented convex hulls computed directly
from the v4 CAD STL meshes, while leaving all immutable v4 XMLs untouched.
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
import trimesh


HERE = pathlib.Path(__file__).resolve().parent
MESH_DIR = HERE / "meshes_v4"
OUT_DIR = HERE.parent / "urdf_v5_cad"

BASE_PARTS = (
    ("col_base_center", lambda v: (np.abs(v[:, 1]) <= 0.105) & (v[:, 0] >= -0.105) & (v[:, 0] <= 0.105)),
    ("col_base_front", lambda v: (np.abs(v[:, 1]) <= 0.105) & (v[:, 0] >= 0.095)),
    ("col_base_rear", lambda v: (np.abs(v[:, 1]) <= 0.105) & (v[:, 0] <= -0.095)),
    ("col_base_left_hip", lambda v: (v[:, 1] >= 0.098) & (v[:, 1] <= 0.215)),
    ("col_base_right_hip", lambda v: (v[:, 1] <= -0.098) & (v[:, 1] >= -0.215)),
    ("col_base_left_wing", lambda v: v[:, 1] >= 0.210),
    ("col_base_right_wing", lambda v: v[:, 1] <= -0.210),
)

YAW_PARTS = (
    ("col_yaw_base", lambda v: v[:, 2] <= 0.030),
    ("col_yaw_rear", lambda v: (v[:, 2] >= 0.022) & (v[:, 0] <= -0.024)),
    ("col_yaw_left_ear", lambda v: (v[:, 2] >= 0.022) & (v[:, 0] >= -0.034) & (v[:, 1] >= 0.018)),
    ("col_yaw_right_ear", lambda v: (v[:, 2] >= 0.022) & (v[:, 0] >= -0.034) & (v[:, 1] <= -0.018)),
)

VARIANTS = (
    ("recovery_0N_v4_360_head.xml", "recovery_0N_v5_cad_hull.xml"),
    ("recovery_250N_v4_360_head.xml", "recovery_250N_v5_cad_hull.xml"),
)


def make_outward_hull(pts: np.ndarray) -> trimesh.Trimesh:
    """Return a watertight convex hull mesh with outward-pointing face winding."""
    if len(pts) < 4:
        raise ValueError(f"Expected >= 4 points for convex hull, got {len(pts)}")
    hull = ConvexHull(pts)
    used = hull.vertices
    remap = np.full(len(pts), -1, dtype=int)
    remap[used] = np.arange(len(used))
    verts = pts[used]
    faces = remap[hull.simplices].copy()
    center = verts.mean(axis=0)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    centroids = (v0 + v1 + v2) / 3.0
    flip = np.einsum("ij,ij->i", normals, centroids - center) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def export_part_hulls(stl_name: str, parts: tuple[tuple[str, object], ...]) -> tuple[list[str], np.ndarray]:
    """Partition ``stl_name`` vertices and write binary convex-hull STL files."""
    mesh = trimesh.load(str(MESH_DIR / stl_name), force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    names = []
    for part_name, selector in parts:
        subset = verts[selector(verts)]
        hull_mesh = make_outward_hull(subset)
        out_path = MESH_DIR / f"{part_name}.stl"
        hull_mesh.export(str(out_path))
        names.append(part_name)
    return names, verts


def patch_xml(src_name: str, dst_name: str, base_names: list[str], yaw_names: list[str]) -> pathlib.Path:
    """Clone ``src_name`` into ``OUT_DIR/dst_name`` swapping base_link and gimbal_yaw_link collision geoms."""
    tree = ET.parse(HERE / src_name)
    root = tree.getroot()
    comp = root.find("compiler")
    if comp is None:
        raise RuntimeError(f"Missing <compiler> in {src_name}")
    comp.attrib["meshdir"] = "../urdf_reexport/meshes_v4"
    asset = root.find("asset")
    if asset is None:
        raise RuntimeError(f"Missing <asset> in {src_name}")

    for part_name in base_names + yaw_names:
        ET.SubElement(asset, "mesh", {"name": part_name, "file": f"{part_name}.stl"})

    replacements = {
        "base_link": ("base_link_col_", base_names),
        "gimbal_yaw_link": ("gimbal_yaw_link_col_", yaw_names),
    }
    found = set()
    for body in root.iter("body"):
        bname = body.attrib.get("name", "")
        if bname not in replacements:
            continue
        found.add(bname)
        prefix, part_names = replacements[bname]
        # Preserve child bodies after collision geoms: find insertion index where old col geoms started.
        children = list(body)
        insert_at = len(children)
        for idx, child in enumerate(children):
            if child.tag == "geom" and child.attrib.get("name", "").startswith(prefix):
                insert_at = min(insert_at, idx)
        for child in list(body.findall("geom")):
            if child.attrib.get("name", "").startswith(prefix):
                body.remove(child)
        for offset, part_name in enumerate(part_names):
            geom = ET.Element(
                "geom",
                {
                    "name": part_name,
                    "type": "mesh",
                    "mesh": part_name,
                    "contype": "2",
                    "conaffinity": "1",
                    "group": "3",
                },
            )
            body.insert(insert_at + offset, geom)

    if found != set(replacements):
        raise RuntimeError(f"Missing expected bodies in {src_name}: {set(replacements) - found}")

    ET.indent(tree, space="  ")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst_path = OUT_DIR / dst_name
    tree.write(str(dst_path), encoding="utf-8", xml_declaration=True)
    return dst_path


def verify_model(xml_path: pathlib.Path, base_tree: cKDTree, yaw_tree: cKDTree) -> dict:
    """Verify mass integrity and <= 1.0 mm contact-to-CAD gap across 7 settled poses."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    total_mass = float(m.body_mass.sum())
    if abs(total_mass - 16.163963) > 1e-5:
        raise AssertionError(f"{xml_path.name} mass drift: {total_mass:.8f}")

    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    yaw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gimbal_yaw_link")

    cases = [
        ("UPRIGHT", [1.0, 0.0, 0.0, 0.0], 0.44),
        ("LEFT_SIDE", [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], 0.35),
        ("RIGHT_SIDE", [np.cos(np.pi / 4), -np.sin(np.pi / 4), 0.0, 0.0], 0.35),
        ("FRONT", [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0], 0.35),
        ("BACK", [np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0], 0.35),
        ("INVERTED", [0.0, 1.0, 0.0, 0.0], 0.40),
        ("DIAG_45_FR", [np.cos(np.pi / 4), 0.5, 0.5, 0.0], 0.35),
    ]
    max_base_gap = 0.0
    max_yaw_gap = 0.0
    per_pose = {}
    for label, quat, z0 in cases:
        q = np.asarray(quat, dtype=np.float64)
        q /= np.linalg.norm(q)
        mujoco.mj_resetData(m, d)
        d.qpos[2] = z0
        d.qpos[3:7] = q
        for _ in range(500):
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise AssertionError(f"Non-finite state in {xml_path.name} pose {label}")
        if any(int(x) != 0 for x in d.warning.number):
            raise AssertionError(f"MuJoCo warning in {xml_path.name} pose {label}: {d.warning.number.tolist()}")
        pose_base = 0.0
        pose_yaw = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            gid = c.geom2 if c.geom1 == 0 else c.geom1
            bid = int(m.geom_bodyid[gid])
            bpos = d.xpos[bid]
            bmat = d.xmat[bid].reshape(3, 3)
            cloc = (c.pos - bpos) @ bmat
            if bid == base_bid:
                gap_mm = float(base_tree.query(cloc)[0]) * 1000.0
                pose_base = max(pose_base, gap_mm)
                max_base_gap = max(max_base_gap, gap_mm)
            elif bid == yaw_bid:
                gap_mm = float(yaw_tree.query(cloc)[0]) * 1000.0
                pose_yaw = max(pose_yaw, gap_mm)
                max_yaw_gap = max(max_yaw_gap, gap_mm)
        per_pose[label] = {
            "base_z": round(float(d.qpos[2]), 4),
            "ncon": int(d.ncon),
            "base_gap_mm": round(pose_base, 3),
            "yaw_gap_mm": round(pose_yaw, 3),
        }

    assert max_base_gap <= 1.0, f"{xml_path.name} base_max_gap={max_base_gap:.3f}mm > 1.0mm"
    assert max_yaw_gap <= 1.0, f"{xml_path.name} yaw_max_gap={max_yaw_gap:.3f}mm > 1.0mm"
    return {
        "xml": xml_path.name,
        "mass_kg": round(total_mass, 6),
        "max_base_gap_mm": round(max_base_gap, 3),
        "max_yaw_gap_mm": round(max_yaw_gap, 3),
        "per_pose": per_pose,
    }


def main() -> None:
    base_names, base_verts = export_part_hulls("base_link.stl", BASE_PARTS)
    yaw_names, yaw_verts = export_part_hulls("gimbal_yaw_link.stl", YAW_PARTS)
    base_tree = cKDTree(base_verts)
    yaw_tree = cKDTree(yaw_verts)
    for src_name, dst_name in VARIANTS:
        dst_path = patch_xml(src_name, dst_name, base_names, yaw_names)
        summary = verify_model(dst_path, base_tree, yaw_tree)
        print(f"VERIFIED {summary['xml']}: mass={summary['mass_kg']}kg, max_base_gap={summary['max_base_gap_mm']}mm, max_yaw_gap={summary['max_yaw_gap_mm']}mm")
        for lbl, ps in summary["per_pose"].items():
            print(f"  {lbl:12s}: z={ps['base_z']:.4f} ncon={ps['ncon']:2d} base_gap={ps['base_gap_mm']:.3f}mm yaw_gap={ps['yaw_gap_mm']:.3f}mm")


if __name__ == "__main__":
    main()
