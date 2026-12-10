# SJTU Jiaolong RM2025 Guide-Wheel (`导轮`) Reference & STL Extraction Notes

- **Source Archive**: `E:\Download\【RM2025-串联腿步兵机器人机械结构开源】上海交通大学-交龙战队.zip`
- **Inspected Document**: `RM2025串联腿平衡步兵机械开源 -上海交通大学 交龙战队.pdf` (26 pages; streamed directly in-memory via Python `zipfile` without extracting the 219 MB `平衡总装.SLDPRT` or MP4 files)
- **Additional Checked Document**: `结构件设计流程经验总结.pdf` (8 pages; covers hip machining part FEA/impact testing, no guide-wheel details)

---

## 1. SJTU Jiaolong Guide-Wheel Design Summary (PDF pp. 13–18)

### 1.1 Design Philosophy (Section 2.2.3 `承力结构设计`, pp. 17–18)
- Rather than adding heavy wall thickness to the `1 mm`-wall aluminum square-tube frame (`~2 kg`), SJTU Jiaolong uses sacrificial/elastic edge structures ("卸掉冲击、吸收冲击") plus passive rolling guide wheels (`导轮`) to protect the chassis bottom and crossbeams during terrain traversal (fly-slopes, steps, curbs, failed climbs).
- **Three Functional Groups** (matching MC02 `v4` 20-wheel layout):
  1. **Fly-Slope Guide Wheels (`飞坡导轮`, `Ø40×10 mm` × 4)**: Mounted at the four outer chassis corners on cantilever/hinged carbon-plate arms (`导轮板 + 挂载板 + 保险杠`) so high-speed ramp/curb impacts deform two-layer carbon plates elastically while the roller guides the chassis up/off obstacles.
     - *Iteration 1 → 2 → 3 (p. 18)*: Evolved from rigid `导轮板–挂载板` joint to dual-hinged joints (vertical hinge-line alignment) with symmetric upper/lower brackets and thicker carbon plates to absorb vertical and lateral shock without bending the aluminum frame.
  2. **Belly / Under-Chassis Guide Wheels (`中部腹部导轮`, `Ø30×10 mm` × 8)** & **Front-Lower Guide Wheels (`前下部导轮`, `Ø30×10 mm` × 8)**: Mounted as paired/flanking rollers on vertical carbon brackets along the chassis bottom and front-lower crossbeam (visible in p. 14 `车体框架` front view and p. 18 `导轮结构示意图` side view) to prevent the front square-tube crossbeam (`前横梁`) and chassis belly from snagging or taking direct impact during failed terrain climbs.

### 1.2 Roller Construction & Bearing/Material Details (Observed in CAD Renders, pp. 14, 17, 18)
- **Roller Body**: Dark machined polymer (POM / Delrin / nylon-style outer roller) with flat cylindrical rolling tread (`10 mm` width), `45°` outer rim chamfers, and symmetrical circular hub recesses on both side faces.
- **Hub / Fastener Interface**: Symmetrical `1.5 mm`-deep side counterbores housing the bearing/flange/spacer stack on an `M4` shaft/screw bore (`Ø4.2 mm` clearance bore through a `4 mm` central inner web, stepped out to `Ø9–10 mm` bearing/spacer seats and `Ø15–18 mm` outer hub recess).
- **Mass Consistency**: At POM density (`~1.42 g/cm³`) plus bearing/spacer hardware, the modeled volumes (`11.40 cm³` for `Ø40×10`, `6.23 cm³` for `Ø30×10`) match `~0.018 kg` (`Ø40×10`) and `~0.010 kg` (`Ø30×10`).

---

## 2. Generated & Verified Binary STL Meshes

Both meshes are centered at `(0, 0, 0)` with rotation axis along **`+Y` (`0 1 0`)**, `N = 96` circumferential segments (hitting exact `0°, 90°, 180°, 270°` extrema), closed 2-manifold topology (`non_manifold_edges = 0`, `degen = 0`, Euler characteristic `V - E + F = 0`), outward normals (positive signed volume), and verified clean load via `mujoco.MjModel.from_xml_string`.

| Property | `guide_wheel_40x10.stl` | `guide_wheel_30x10.stl` |
|---|---|---|
| **Role** | Fly-slope corner guide wheel (`飞坡导轮`) | Belly & front-lower guide wheel (`腹部 / 前下部导轮`) |
| **Outer Diameter × Width** | `Ø40.0 × 10.0 mm` | `Ø30.0 × 10.0 mm` |
| **X Bounds (m)** | `[-0.020000, +0.020000]` | `[-0.015000, +0.015000]` |
| **Y Bounds (m, axis)** | `[-0.005000, +0.005000]` | `[-0.005000, +0.005000]` |
| **Z Bounds (m)** | `[-0.020000, +0.020000]` | `[-0.015000, +0.015000]` |
| **Outer Rim Chamfer** | `0.8 mm × 45°` | `0.6 mm × 45°` |
| **Hub Recess (both faces)** | `Ø18.0 mm × 1.5 mm` deep (`0.3 mm` lip bevel) | `Ø15.0 mm × 1.5 mm` deep (`0.3 mm` lip bevel) |
| **Bearing Seat / M4 Bore** | `Ø10.0 mm` seat / `Ø4.2 mm` M4 bore (`4.0 mm` web) | `Ø9.0 mm` seat / `Ø4.2 mm` M4 bore (`4.0 mm` web) |
| **Vertices / Edges / Triangles** | `1,344` / `4,032` / `2,688` | `1,344` / `4,032` / `2,688` |
| **Euler (`V - E + F`)** | `0` (watertight 2-manifold) | `0` (watertight 2-manifold) |
| **Solid Volume** | `11.3987 cm³` | `6.2328 cm³` |
| **File Size** | `134,484` bytes | `134,484` bytes |
| **SHA256** | `6a9acb9cf52c9334e176b7059067e34860de51e167a23f7d542a5a00df2db5d6` | `bcaa5f773d488d5a109576bd898f9fe931f4bfe8495a0a28c47d8e979c109e69` |

### Output Paths (100% Byte-for-Byte Parity Verified)
- `C:\Users\Administrator\.gemini\antigravity\scratch\mc02-infantry-colab\repo\balance_full_vehicle_description\meshes_visual\guide_wheel_40x10.stl`
- `C:\Users\Administrator\.gemini\antigravity\scratch\mc02-infantry-colab\repo\balance_full_vehicle_description\meshes_visual\guide_wheel_30x10.stl`
- `C:\Users\Administrator\.gemini\antigravity\scratch\mc02-infantry-colab\repo\balance_full_vehicle_description\meshes\guide_wheel_40x10.stl`
- `C:\Users\Administrator\.gemini\antigravity\scratch\mc02-infantry-colab\repo\balance_full_vehicle_description\meshes\guide_wheel_30x10.stl`
