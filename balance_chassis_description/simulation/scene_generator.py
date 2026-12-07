"""Generate the standalone multi-scene MuJoCo MJCF from simulation/balance.xml.

Never modifies simulation/balance.xml. Produces:
- simulation/balance_multiscene.xml
- simulation/rough_hfield.png
- simulation/balance_multiscene_zones.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np


def build_rough_heightfield(size_px: int = 128, seed: int = 42) -> np.ndarray:
    """Create a smooth multi-frequency bumpy heightfield normalized to [0, 1]."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-1.0, 1.0, size_px)
    ys = np.linspace(-1.0, 1.0, size_px)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    h = np.zeros_like(xx)
    for freq, amp in ((3.0, 0.35), (7.0, 0.30), (13.0, 0.20)):
        phase_x = rng.uniform(0, 2 * math.pi)
        phase_y = rng.uniform(0, 2 * math.pi)
        h += amp * np.sin(freq * math.pi * xx + phase_x) * np.cos(freq * math.pi * yy + phase_y)

    noise = rng.normal(0.0, 0.25, size=(size_px, size_px))
    for _ in range(2):
        padded = np.pad(noise, 1, mode="edge")
        noise = sum(
            padded[i : i + size_px, j : j + size_px]
            for i in range(3)
            for j in range(3)
        ) / 9.0
    h += noise

    edge = np.clip((1.0 - np.maximum(np.abs(xx), np.abs(yy))) / 0.15, 0.0, 1.0)
    h = h * edge
    h = h - h.min()
    if h.max() > 1e-8:
        h = h / h.max()
    return np.clip(h, 0.0, 1.0)


def write_grayscale_png(path: Path, arr_01: np.ndarray) -> None:
    """Write a 2D [0,1] array as an 8-bit grayscale PNG using only stdlib + numpy."""
    img = np.clip(np.round(arr_01 * 255.0), 0, 255).astype(np.uint8)
    height, width = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def add_box(
    worldbody: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rgba: str = ".52 .56 .60 1",
) -> None:
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": name,
            "type": "box",
            "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
            "size": f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
            "euler": f"{euler[0]:.5f} {euler[1]:.5f} {euler[2]:.5f}",
            "rgba": rgba,
            "contype": "1",
            "conaffinity": "2",
        },
    )



BODY_MESH_RGBA = {
    "base_link": ".23 .28 .35 1",
    "left_wheel": ".13 .14 .16 1",
    "right_wheel": ".13 .14 .16 1",
    "left_thigh": ".70 .74 .80 1",
    "right_thigh": ".70 .74 .80 1",
    "left_shin": ".66 .70 .76 1",
    "right_shin": ".66 .70 .76 1",
    "left_front_crank": ".35 .56 .82 1",
    "right_front_crank": ".35 .56 .82 1",
    "left_three_hole_rocker": ".48 .56 .66 1",
    "right_three_hole_rocker": ".48 .56 .66 1",
    "left_upper_tie": ".54 .60 .68 1",
    "right_upper_tie": ".54 .60 .68 1",
    "left_two_hole_coupler": ".54 .60 .68 1",
    "right_two_hole_coupler": ".54 .60 .68 1",
}

# Exact CAD hole centers for 15-6-250 250N gas springs transformed to body-local frames
GAS_SPRING_SITES = {
    "left": {
        "top": "0.00569 -0.00889 -0.04257",
        "bot": "0.03497 0.00252 -0.02842",
    },
    "right": {
        "top": "0.00573 0.00889 -0.04256",
        "bot": "0.03497 -0.00252 -0.02842",
    },
}
GAS_SPRING_STAND_LEN = 0.20664
GAS_SPRING_NOMINAL_STIFFNESS = 600.0  # N/m at 250N nominal (~1.22 K-factor nitrogen progression)


def generate_multiscene(
    base_xml: Path,
    out_xml: Path,
    gas_spring_force_n: float = 250.0,
    rough_max_height: float = 0.065,
    seed: int = 42,
) -> dict:
    """Build balance_multiscene.xml and companion zone metadata from balance.xml."""
    tree = ET.parse(base_xml)
    root = tree.getroot()
    root.set("model", "balance_chassis_multiscene")

    opt = root.find("option")
    if opt is not None:
        opt.set("timestep", "0.002")
        opt.set("iterations", "30")

    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(1, asset)

    hfield_arr = build_rough_heightfield(size_px=128, seed=seed)
    hfield_png = out_xml.parent / "rough_hfield.png"
    write_grayscale_png(hfield_png, hfield_arr)

    ET.SubElement(
        asset,
        "hfield",
        {
            "name": "rough_hfield",
            "file": hfield_png.name,
            "size": f"6.0 6.0 {rough_max_height:.4f} 0.05",
        },
    )

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Expected <worldbody> in base XML")

    ground = worldbody.find("geom[@name='ground']")
    if ground is not None:
        ground.set("size", "40 40 .05")

    # Zone 1: Slopes / Ramps around (15, 0)
    slope_specs = [
        ("slope_6deg", (10.5, -3.2), 6.0),
        ("slope_10deg", (10.5, 3.2), 10.0),
        ("slope_14deg", (19.5, -3.2), 14.0),
        ("slope_18deg", (19.5, 3.2), 18.0),
    ]
    ramp_half_len = 1.6
    ramp_half_w = 1.4
    ramp_half_t = 0.04
    top_half_len = 0.65
    slope_spawns = []
    for name, (cx, cy), deg in slope_specs:
        ang = math.radians(deg)
        rise = ramp_half_len * math.sin(ang)
        top_z = 2.0 * rise
        dx = top_half_len + ramp_half_len * math.cos(ang) - ramp_half_t * math.sin(ang)
        add_box(
            worldbody,
            f"{name}_up",
            (cx - dx, cy, rise - ramp_half_t * math.cos(ang)),
            (ramp_half_len, ramp_half_w, ramp_half_t),
            (0.0, -ang, 0.0),
            rgba=".45 .58 .65 1",
        )
        add_box(
            worldbody,
            f"{name}_top",
            (cx, cy, top_z - ramp_half_t),
            (top_half_len, ramp_half_w, ramp_half_t),
            (0.0, 0.0, 0.0),
            rgba=".45 .58 .65 1",
        )
        add_box(
            worldbody,
            f"{name}_down",
            (cx + dx, cy, rise - ramp_half_t * math.cos(ang)),
            (ramp_half_len, ramp_half_w, ramp_half_t),
            (0.0, ang, 0.0),
            rgba=".45 .58 .65 1",
        )
        entry_x = cx - top_half_len - 2.0 * ramp_half_len * math.cos(ang) - 0.45
        slope_spawns.append([round(entry_x, 3), cy, 0.0])
        slope_spawns.append([cx, cy, round(top_z, 4)])

    # Zone 2: Steps / Curbs around (-15, 0)
    step_specs = [
        ("curb_3cm", (-12.5, -3.0), (0.6, 1.5), 0.03),
        ("curb_4_5cm", (-12.5, 3.0), (0.6, 1.5), 0.045),
        ("curb_6cm", (-17.5, -3.0), (0.6, 1.5), 0.06),
        ("curb_7_5cm", (-17.5, 3.0), (0.6, 1.5), 0.075),
    ]
    for name, (cx, cy), (hx, hy), h in step_specs:
        add_box(worldbody, name, (cx, cy, h * 0.5), (hx, hy, h * 0.5), rgba=".65 .54 .42 1")

    for idx, h in enumerate((0.03, 0.06, 0.09)):
        add_box(
            worldbody,
            f"stair_{idx}",
            (-15.0 + idx * 0.85, 0.0, h * 0.5),
            (0.45, 1.4, h * 0.5),
            rgba=".68 .52 .38 1",
        )

    # Zone 3: Rough / Bumpy terrain around (0, 15)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "rough_terrain",
            "type": "hfield",
            "hfield": "rough_hfield",
            "pos": "0.0 15.0 0.0",
            "rgba": ".55 .60 .50 1",
            "contype": "1",
            "conaffinity": "2",
        },
    )

    # Zone 4: Mixed terrain around (0, -15)
    add_box(worldbody, "mixed_curb_4cm", (-2.0, -15.0, 0.02), (0.5, 2.2, 0.02), rgba=".58 .50 .58 1")
    add_box(worldbody, "mixed_curb_6cm", (2.0, -15.0, 0.03), (0.5, 2.2, 0.03), rgba=".58 .50 .58 1")
    m_ang = math.radians(8.0)
    m_half_len = 1.2
    m_half_t = 0.03
    m_top_half = 0.6
    m_rise = m_half_len * math.sin(m_ang)
    m_top_z = 2.0 * m_rise
    m_dx = m_top_half + m_half_len * math.cos(m_ang) - m_half_t * math.sin(m_ang)
    add_box(
        worldbody,
        "mixed_ramp_up",
        (-m_dx, -18.5, m_rise - m_half_t * math.cos(m_ang)),
        (m_half_len, 1.2, m_half_t),
        (0.0, -m_ang, 0.0),
        rgba=".50 .56 .64 1",
    )
    add_box(
        worldbody,
        "mixed_ramp_top",
        (0.0, -18.5, m_top_z - m_half_t),
        (m_top_half, 1.2, m_half_t),
        (0.0, 0.0, 0.0),
        rgba=".50 .56 .64 1",
    )
    add_box(
        worldbody,
        "mixed_ramp_down",
        (m_dx, -18.5, m_rise - m_half_t * math.cos(m_ang)),
        (m_half_len, 1.2, m_half_t),
        (0.0, m_ang, 0.0),
        rgba=".50 .56 .64 1",
    )

    # Move analytical collision primitives to group 3 so complete CAD visual meshes display cleanly in group 0
    for body_el in worldbody.findall(".//body"):
        bname = body_el.get("name", "")
        for g in body_el.findall("geom"):
            g.set("group", "3")
        if bname in BODY_MESH_RGBA:
            mesh_file = out_xml.parent.parent / "meshes_visual" / f"{bname}.stl"
            rel_mesh = f"../meshes_visual/{bname}.stl" if mesh_file.exists() else f"../meshes/{bname}.stl"
            ET.SubElement(
                asset,
                "mesh",
                {"name": f"{bname}_cad_mesh", "file": rel_mesh},
            )
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": f"{bname}_visual",
                    "type": "mesh",
                    "mesh": f"{bname}_cad_mesh",
                    "group": "0",
                    "contype": "0",
                    "conaffinity": "0",
                    "rgba": BODY_MESH_RGBA[bname],
                },
            )

    # Full hardware actuator ctrlrange: Xiaomi Tiedan 32 N m hips, DJI M3508 + 15.8:1 (4.5 N m) wheels
    act_root = root.find("actuator")
    if act_root is not None:
        for mot in act_root.findall("motor"):
            mname = mot.get("name", "")
            if "hip" in mname:
                mot.set("ctrlrange", "-32 32")
            elif "wheel" in mname:
                mot.set("ctrlrange", "-4.5 4.5")

    # Exact CAD 15-6-250 250N gas spring sites & spatial tendons (L=250mm, S=80..85mm, range=[0.165, 0.250]m)
    for side in ("left", "right"):
        thigh = worldbody.find(f".//body[@name='{side}_thigh']")
        shin = worldbody.find(f".//body[@name='{side}_shin']")
        if thigh is None or shin is None:
            raise ValueError(f"Missing {side}_thigh or {side}_shin in XML")
        ET.SubElement(
            thigh,
            "site",
            {"name": f"{side}_gas_spring_top", "pos": GAS_SPRING_SITES[side]["top"], "size": "0.0045", "rgba": ".95 .35 .15 1"},
        )
        ET.SubElement(
            shin,
            "site",
            {"name": f"{side}_gas_spring_bot", "pos": GAS_SPRING_SITES[side]["bot"], "size": "0.0045", "rgba": ".95 .35 .15 1"},
        )

    tendon = root.find("tendon")
    if tendon is None:
        tendon = ET.Element("tendon")
        act_idx = list(root).index(root.find("actuator"))
        root.insert(act_idx, tendon)

    f_nom = max(0.0, float(gas_spring_force_n))
    stiffness = GAS_SPRING_NOMINAL_STIFFNESS * (f_nom / 250.0) if f_nom > 0.0 else 0.0
    spring_len = GAS_SPRING_STAND_LEN + (250.0 / GAS_SPRING_NOMINAL_STIFFNESS)
    for side in ("left", "right"):
        sp = ET.SubElement(
            tendon,
            "spatial",
            {
                "name": f"{side}_gas_spring",
                "stiffness": f"{stiffness:.4f}",
                "damping": "12.0" if f_nom > 0.0 else "0.5",
                "springlength": f"{spring_len:.5f}",
                "limited": "true",
                "range": "0.1650 0.2500",
                "width": "0.0055",
                "rgba": ".92 .36 .14 1",
            },
        )
        ET.SubElement(sp, "site", {"site": f"{side}_gas_spring_top"})
        ET.SubElement(sp, "site", {"site": f"{side}_gas_spring_bot"})

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)

    zones = {
        "flat": {"center": [0.0, 0.0], "spawn_radius": 2.0, "z_offset": 0.0},
        "slopes": {"center": [15.0, 0.0], "spawn_points": slope_spawns},
        "steps": {"center": [-15.0, 0.0], "spawn_points": [[-11.0, -3.0, 0.0], [-11.0, 3.0, 0.0], [-16.0, -3.0, 0.0], [-16.0, 3.0, 0.0], [-16.3, 0.0, 0.0]]},
        "rough": {"center": [0.0, 15.0], "spawn_radius": 2.5, "z_offset": rough_max_height},
        "mixed": {"center": [0.0, -15.0], "spawn_points": [[-3.2, -15.0, 0.0], [0.0, -15.0, 0.0], [3.2, -15.0, 0.0], [-2.8, -18.5, 0.0], [0.0, -18.5, round(m_top_z, 4)]]},
    }
    zones_path = out_xml.with_name(out_xml.stem + "_zones.json")
    zones_path.write_text(json.dumps(zones, indent=2), encoding="utf-8")
    return zones


def main() -> None:
    sim_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=sim_dir / "balance.xml")
    parser.add_argument("--out", type=Path, default=sim_dir / "balance_multiscene.xml")
    parser.add_argument("--gas-spring-force", type=float, default=250.0, help="Nominal gas spring force (N), e.g. 250.0")
    parser.add_argument("--rough-height", type=float, default=0.065, help="Max rough terrain height (m)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    zones = generate_multiscene(args.base, args.out, args.gas_spring_force, args.rough_height, args.seed)
    print(f"Generated {args.out} with zones: {list(zones.keys())}")


if __name__ == "__main__":
    main()
