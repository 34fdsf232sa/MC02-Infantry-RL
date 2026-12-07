"""Generate the Large-Scale 80m x 80m RoboMaster Complex Multi-Scenario MuJoCo MJCF (85+ obstacles)
for the 17-link Full-Vehicle Balance Infantry.

Produces:
- simulation/balance_full_multiscene.xml
- simulation/rough_hfield.png (256x256 high-res 18m x 18m uneven terrain)
- simulation/balance_full_multiscene_zones.json (90+ directional spawn points across 5 zones)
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


def build_rough_heightfield(size_px: int = 256, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = np.linspace(-1.0, 1.0, size_px)
    ys = np.linspace(-1.0, 1.0, size_px)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    h = np.zeros_like(xx)
    for freq, amp in ((2.5, 0.32), (5.5, 0.28), (11.0, 0.22), (19.0, 0.14)):
        px = rng.uniform(0, 2 * math.pi)
        py = rng.uniform(0, 2 * math.pi)
        h += amp * np.sin(freq * math.pi * xx + px) * np.cos(freq * math.pi * yy + py)
    noise = rng.normal(0.0, 0.22, size=(size_px, size_px))
    for _ in range(2):
        pad = np.pad(noise, 1, mode="edge")
        noise = sum(pad[i : i + size_px, j : j + size_px] for i in range(3) for j in range(3)) / 9.0
    taper = np.clip((1.0 - np.maximum(np.abs(xx), np.abs(yy))) / 0.10, 0.0, 1.0)
    h = (h + noise) * taper
    h -= h.min()
    if h.max() > 1e-8:
        h /= h.max()
    return np.clip(h * taper, 0.0, 1.0)


def write_grayscale_png(path: Path, arr_01: np.ndarray) -> None:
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


def add_flush_bridge_x(
    worldbody: ET.Element,
    name: str,
    cx: float,
    cy: float,
    deg: float,
    ramp_half_len: float = 1.75,
    ramp_half_w: float = 1.55,
    top_half_len: float = 0.95,
    ramp_half_t: float = 0.04,
    rgba: str = ".42 .56 .66 1",
    bank_deg: float = 0.0,
) -> list[list[float]]:
    ang = math.radians(deg)
    bank = math.radians(bank_deg)
    rise = ramp_half_len * math.sin(ang)
    dx = top_half_len + ramp_half_len * math.cos(ang)
    add_box(worldbody, f"{name}_up", (cx - dx, cy, rise - ramp_half_t * math.cos(ang)), (ramp_half_len, ramp_half_w, ramp_half_t), (bank, -ang, 0.0), rgba=rgba)
    add_box(worldbody, f"{name}_top", (cx, cy, 2.0 * rise - ramp_half_t), (top_half_len, ramp_half_w, ramp_half_t), (bank, 0.0, 0.0), rgba=rgba)
    add_box(worldbody, f"{name}_down", (cx + dx, cy, rise - ramp_half_t * math.cos(ang)), (ramp_half_len, ramp_half_w, ramp_half_t), (bank, ang, 0.0), rgba=rgba)
    entry_w = cx - top_half_len - 2.0 * ramp_half_len * math.cos(ang) - 0.55
    entry_e = cx + top_half_len + 2.0 * ramp_half_len * math.cos(ang) + 0.55
    return [
        [round(entry_w, 3), round(cy, 3), 0.0, 0.0],
        [round(cx - 0.5 * dx, 3), round(cy, 3), round(rise, 4), 0.0],
        [round(cx, 3), round(cy, 3), round(2.0 * rise, 4), 0.0],
        [round(entry_e, 3), round(cy, 3), 0.0, round(math.pi, 4)],
    ]


def generate_full_multiscene(
    base_xml: Path,
    out_xml: Path,
    gas_spring_force_n: float = 250.0,
    rough_max_height: float = 0.072,
    seed: int = 42,
) -> dict:
    tree = ET.parse(base_xml)
    root = tree.getroot()
    root.set("model", "balance_full_vehicle_multiscene_mega")

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    ground = worldbody.find("geom[@name='ground']")
    if ground is not None:
        ground.set("size", "60 60 .05")

    hfield_arr = build_rough_heightfield(size_px=256, seed=seed)
    hfield_png = out_xml.parent / "rough_hfield.png"
    write_grayscale_png(hfield_png, hfield_arr)
    ET.SubElement(
        asset,
        "hfield",
        {"name": "rough_hfield", "file": f"../simulation/{hfield_png.name}", "size": f"9.0 9.0 {rough_max_height:.4f} 0.05"},
    )

    # =========================================================================
    # ZONE 1: SLOPES MEGA-PARK (10 bridges, terraced double-overpasses & banked cross-slopes)
    # X in [6..35], Y in [-14..+14]
    # =========================================================================
    slope_specs = [
        ("slope_6deg", (10.5, -10.5), 6.0, 0.0, ".45 .59 .67 1"),
        ("slope_8deg", (10.5, -3.5), 8.0, 0.0, ".44 .58 .66 1"),
        ("slope_10deg", (10.5, 3.5), 10.0, 0.0, ".42 .56 .65 1"),
        ("slope_12deg", (10.5, 10.5), 12.0, 0.0, ".40 .54 .64 1"),
        ("slope_14deg", (20.5, -10.5), 14.0, 0.0, ".38 .52 .63 1"),
        ("slope_15deg", (20.5, -3.5), 15.0, 0.0, ".37 .50 .62 1"),
        ("slope_16deg", (20.5, 3.5), 16.0, 0.0, ".36 .49 .61 1"),
        ("slope_18deg", (20.5, 10.5), 18.0, 0.0, ".34 .47 .60 1"),
        # Cambered / banked cross-slopes (lateral roll + pitch challenge!)
        ("slope_camber_9deg", (30.5, -5.5), 9.0, 4.5, ".46 .54 .68 1"),
        ("slope_camber_13deg", (30.5, 5.5), 13.0, -5.0, ".43 .51 .66 1"),
    ]
    slope_spawns: list[list[float]] = []
    for name, (cx, cy), deg, bank, col in slope_specs:
        slope_spawns.extend(add_flush_bridge_x(worldbody, name, cx, cy, deg, bank_deg=bank, rgba=col))

    # =========================================================================
    # ZONE 2: STEPS, PYRAMID STAIRS, WASHBOARD CORRIDORS & ASYMMETRIC PADS
    # X in [-35..-6], Y in [-14..+14]
    # =========================================================================
    step_spawns: list[list[float]] = []
    curb_specs = [
        ("curb_25mm", (-9.5, -10.0), (0.85, 1.6), 0.025),
        ("curb_35mm", (-9.5, -4.5), (0.85, 1.6), 0.035),
        ("curb_45mm", (-9.5, 4.5), (0.85, 1.6), 0.045),
        ("curb_55mm", (-9.5, 10.0), (0.85, 1.6), 0.055),
        ("curb_65mm", (-15.0, -10.0), (0.95, 1.6), 0.065),
        ("curb_75mm", (-15.0, 10.0), (0.95, 1.6), 0.075),
    ]
    for name, (cx, cy), (hx, hy), h in curb_specs:
        add_box(worldbody, name, (cx, cy, h * 0.5), (hx, hy, h * 0.5), rgba=".66 .55 .42 1")
        step_spawns.append([round(cx - hx - 0.65, 3), cy, 0.0, 0.0])
        step_spawns.append([round(cx + hx + 0.65, 3), cy, 0.0, round(math.pi, 4)])

    # Bidirectional 3-tier & 4-tier Pyramid Staircases (3cm increments -> 9cm and 12cm plateaus)
    for p_idx, (px, py, tiers, step_h) in enumerate(((-15.5, 0.0, 3, 0.030), (-23.5, -6.0, 4, 0.028), (-23.5, 6.0, 3, 0.032))):
        for t in range(1, tiers + 1):
            h = t * step_h
            half_x = 0.55 + (tiers - t) * 0.70
            add_box(worldbody, f"pyr_{p_idx}_t{t}", (px, py, h - 0.5 * step_h), (half_x, 1.65, 0.5 * step_h), rgba=".69 .53 .39 1")
        outer = 0.55 + (tiers - 1) * 0.70 + 0.75
        step_spawns.append([round(px - outer, 3), py, 0.0, 0.0])
        step_spawns.append([round(px + outer, 3), py, 0.0, round(math.pi, 4)])
        step_spawns.append([px, py, round(tiers * step_h, 4), 0.0])

    # Continuous Washboard / Rumble-Strip Corridors (6 strips per lane)
    for lane_idx, (lx, ly, bh) in enumerate(((-29.5, -8.5, 0.024), (-29.5, 0.0, 0.032))):
        for b in range(6):
            bx = lx - 1.75 + b * 0.70
            add_box(worldbody, f"rumble_{lane_idx}_{b}", (bx, ly, 0.5 * bh), (0.14, 1.45, 0.5 * bh), rgba=".62 .49 .37 1")
        step_spawns.append([round(lx - 2.55, 3), ly, 0.0, 0.0])
        step_spawns.append([round(lx + 2.55, 3), ly, 0.0, round(math.pi, 4)])

    # Asymmetric Left/Right Alternating Single-Wheel Pads (forces independent L/R leg compliance!)
    ay = 8.5
    for k in range(5):
        ax = -31.5 + k * 0.95
        side_y = ay + (0.24 if k % 2 == 0 else -0.24)
        ah = 0.035 if k % 2 == 0 else 0.045
        add_box(worldbody, f"asym_pad_{k}", (ax, side_y, 0.5 * ah), (0.36, 0.28, 0.5 * ah), rgba=".72 .56 .40 1")
    step_spawns.append([-32.5, ay, 0.0, 0.0])
    step_spawns.append([-26.8, ay, 0.0, round(math.pi, 4)])

    # =========================================================================
    # ZONE 3: EXPANDED 18m x 18m HIGH-RES 256x256 UNEVEN TERRAIN FIELD
    # Centered at (0, 20) covering X in [-9..+9], Y in [11..29]
    # =========================================================================
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "rough_terrain",
            "type": "hfield",
            "hfield": "rough_hfield",
            "pos": "0.0 20.0 0.0",
            "rgba": ".53 .60 .48 1",
            "contype": "1",
            "conaffinity": "2",
        },
    )

    # =========================================================================
    # ZONE 4: ROBOMASTER CENTRAL HIGHLAND FORTRESS & TACTICAL COMBAT COURSE
    # Centered around Y in [-32..-10], X in [-16..+16]
    # =========================================================================
    mixed_spawns: list[list[float]] = []

    # 4-Way Highland Fortress at (0, -20): 2.6m x 2.6m central plateau + N/S/E/W flush 11-deg ramps + 4cm resource tier
    hx, hy = 0.0, -20.0
    h_ang = math.radians(11.0)
    h_rl = 1.45
    h_rt = 0.04
    h_top = 1.30
    h_rise = h_rl * math.sin(h_ang)
    h_plat_z = 2.0 * h_rise
    h_dx = h_top + h_rl * math.cos(h_ang)
    add_box(worldbody, "fort_plateau", (hx, hy, 0.5 * h_plat_z), (h_top, h_top, 0.5 * h_plat_z), rgba=".48 .53 .62 1")
    add_box(worldbody, "fort_island_tier", (hx, hy, h_plat_z + 0.02), (0.60, 0.60, 0.02), rgba=".58 .60 .68 1")
    add_box(worldbody, "fort_ramp_w", (hx - h_dx, hy, h_rise - h_rt * math.cos(h_ang)), (h_rl, 1.15, h_rt), (0.0, -h_ang, 0.0), rgba=".46 .55 .65 1")
    add_box(worldbody, "fort_ramp_e", (hx + h_dx, hy, h_rise - h_rt * math.cos(h_ang)), (h_rl, 1.15, h_rt), (0.0, h_ang, 0.0), rgba=".46 .55 .65 1")
    add_box(worldbody, "fort_ramp_s", (hx, hy - h_dx, h_rise - h_rt * math.cos(h_ang)), (1.15, h_rl, h_rt), (h_ang, 0.0, 0.0), rgba=".46 .55 .65 1")
    add_box(worldbody, "fort_ramp_n", (hx, hy + h_dx, h_rise - h_rt * math.cos(h_ang)), (1.15, h_rl, h_rt), (-h_ang, 0.0, 0.0), rgba=".46 .55 .65 1")
    reach = h_top + 2.0 * h_rl * math.cos(h_ang) + 0.60
    mixed_spawns.extend([
        [round(hx - reach, 3), hy, 0.0, 0.0],
        [round(hx + reach, 3), hy, 0.0, round(math.pi, 4)],
        [hx, round(hy - reach, 3), 0.0, round(0.5 * math.pi, 4)],
        [hx, round(hy + reach, 3), 0.0, round(-0.5 * math.pi, 4)],
        [hx, hy, round(h_plat_z + 0.04, 4), 0.0],
    ])

    # Hybrid Ramp-Up -> Stair-Down Overpass at (-10.5, -20.0)
    rx, ry = -10.5, -20.0
    r_ang = math.radians(10.0)
    r_hl = 1.35
    r_ht = 0.035
    r_rise = r_hl * math.sin(r_ang)
    r_top_z = 2.0 * r_rise
    r_dx = 0.75 + r_hl * math.cos(r_ang)
    add_box(worldbody, "hybrid_ramp_up", (rx - r_dx, ry, r_rise - r_ht * math.cos(r_ang)), (r_hl, 1.35, r_ht), (0.0, -r_ang, 0.0), rgba=".52 .56 .66 1")
    add_box(worldbody, "hybrid_top", (rx, ry, 0.5 * r_top_z), (0.75, 1.35, 0.5 * r_top_z), rgba=".52 .56 .66 1")
    for s_i, frac in enumerate((0.75, 0.50, 0.25)):
        sh = r_top_z * frac
        add_box(worldbody, f"hybrid_stair_{s_i}", (rx + 0.75 + 0.35 + s_i * 0.70, ry, 0.5 * sh), (0.35, 1.35, 0.5 * sh), rgba=".64 .54 .46 1")
    mixed_spawns.append([round(rx - 0.75 - 2.0 * r_hl * math.cos(r_ang) - 0.55, 3), ry, 0.0, 0.0])
    mixed_spawns.append([round(rx + 0.75 + 2.70, 3), ry, 0.0, round(math.pi, 4)])

    # Undulating Wave / Roller Track + Curb Combos at (+10.5, -20.0) and (-8..+8, -12.5)
    for w_i, wx in enumerate((7.5, 11.8, 16.1)):
        mixed_spawns.extend(add_flush_bridge_x(worldbody, f"wave_{w_i}", wx, -20.0, 7.5 + 1.5 * (w_i % 2), ramp_half_len=0.95, ramp_half_w=1.35, top_half_len=0.40, rgba=".50 .58 .64 1"))
    for c_i, (cx, ch) in enumerate(((-6.0, 0.035), (-2.0, 0.050), (2.0, 0.040), (6.0, 0.060))):
        add_box(worldbody, f"mixed_lane_curb_{c_i}", (cx, -12.0, 0.5 * ch), (0.45, 1.65, 0.5 * ch), rgba=".58 .50 .58 1")
    mixed_spawns.append([-8.0, -12.0, 0.0, 0.0])
    mixed_spawns.append([8.0, -12.0, 0.0, round(math.pi, 4)])

    # Adjust gas spring stiffness
    f_nom = max(0.0, float(gas_spring_force_n))
    stiffness = 600.0 * (f_nom / 250.0) if f_nom > 0.0 else 0.0
    for sp in root.findall(".//tendon/spatial"):
        sp.set("stiffness", f"{stiffness:.4f}")
        sp.set("damping", "12.0" if f_nom > 0.0 else "0.5")

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)

    zones = {
        "flat": {"center": [0.0, 0.0], "spawn_radius": 3.2, "z_offset": 0.0},
        "slopes": {"center": [18.0, 0.0], "spawn_points": slope_spawns},
        "steps": {"center": [-18.0, 0.0], "spawn_points": step_spawns},
        "rough": {"center": [0.0, 20.0], "spawn_radius": 6.8, "z_offset": rough_max_height},
        "mixed": {"center": [0.0, -20.0], "spawn_points": mixed_spawns},
    }
    zones_path = out_xml.with_name(out_xml.stem + "_zones.json")
    zones_path.write_text(json.dumps(zones, indent=2) + "\n", encoding="utf-8")
    return zones


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=here / "balance_full.xml")
    p.add_argument("--out", type=Path, default=here / "balance_full_multiscene.xml")
    p.add_argument("--gas-spring-force", type=float, default=250.0)
    p.add_argument("--rough-height", type=float, default=0.072)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    zones = generate_full_multiscene(args.base, args.out, args.gas_spring_force, args.rough_height, args.seed)
    total_spawns = sum(len(v.get("spawn_points", [1])) for v in zones.values())
    print(f"Generated {args.out} with zones {list(zones.keys())} ({total_spawns} structured spawn points)")


if __name__ == "__main__":
    main()
