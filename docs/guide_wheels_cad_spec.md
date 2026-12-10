# MC02 `v4` — 20 Passive Guide-Wheel (`导轮`) CAD Extraction & Chassis Collision Specification

- **Author**: `@neon-opensource` (Track B CAD Measurement & Collision Audit)
- **Target Consumers**: `@mjcf-urdf-builder` (`balance_full.xml`, `balance_full_multiscene.xml`, `balance_full_vehicle.urdf`, `live_arena.py`), `@v4-sim-bench`, `@neon-strategist`
- **Interface Contract**: 100% aligned with Board `#288` (`v4` 20-guide-wheel `--resume`-compatible spec) and `#297` (`guide_wheels_sjtu_notes.md`, verified STLs)
- **Status**: All 20 `(x, y, z)` coordinates measured directly from undecimated MC02 CAD geometry (`err <= 0.001 mm`), verified zero-overlap against trimmed chassis boxes (`min_gap = +9.82 mm`), pairwise wheels (`min_gap = +7.00 mm`), and full leg sweep (`min_lateral_gap = +43.79 mm`), and visually confirmed via 3D MuJoCo multi-angle renders.

---

## 1. Audited CAD Sources & Coordinate Frame

| Source File | Geometry Role | Verified Bounds in `base_link` Frame (m) |
|---|---|---|
| `E:\Download\平衡步兵\平衡步兵\balance_chassis_description\meshes\base_link.stl` (`1,096,408` tris, `52.3 MB`) | **Primary undecimated CAD measurement source** (identical frame to `repo/meshes_visual/base_link.stl`, free of orphan fasteners) | `X ∈ [-0.25400, +0.22637]`, `Y ∈ [-0.27837, +0.27837]`, `Z ∈ [-0.18800, +0.03715]` |
| `C:\Users\Administrator\.gemini\antigravity\scratch\mc02-infantry-colab\repo\balance_full_vehicle_description\meshes_visual\base_link.stl` (`42,000` tris) | Runtime MuJoCo visual mesh (adds gimbal base mount top to `Z = +0.05218 m`) | `X ∈ [-0.25400, +0.22581]`, `Y ∈ [-0.27780, +0.27780]`, `Z ∈ [-0.18800, +0.05218]` |
| `E:\Download\平衡步兵\平衡步兵\balance_full_vehicle_description\meshes\base_link.stl` (`4.7M` tris, `224.4 MB`) | Full-res export audit — **revealed 4 floating orphan screw/pin meshes** (`6,085` tris at `Z ∈ [-0.24106, -0.18700] m`) responsible for the old `-0.240 m` collision box bug | `X ∈ [-0.25400, +0.22637]`, `Y ∈ [-0.27837, +0.27837]`, `Z ∈ [-0.24106, +0.05218]` |
| `E:\Download\平衡步兵\平衡步兵\底盘\车架\*.SLDPRT` & `标准件\*.SLDPRT` | MC02 SolidWorks part catalog (`悬挂摆臂前/后`, `底盘导轮固定`, `导轮固定板内/外`, `导轮固定板加强榫卯`, `后导轮固定板内/外`, `导轮打印固定`, `F696ZZ轴承`, `塞打螺丝-σ6-20/25-m5`) | Confirmed exact functional role of all 6 bracket pairs & `Ø6.0–6.2 mm` M6/σ6 axle bores |
| `E:\Download\【RM2025-串联腿步兵机器人机械结构开源】上海交通大学-交龙战队.zip` (`RM2025...pdf` pp. 14, 17, 18) | SJTU Jiaolong RM2025 reference (`车体框架` front view showing paired inner+outer straddling `Ø30×10` belly wheels; `导轮结构示意图` showing 4 corner `Ø40×10` + lower `Ø30×10` wheels) | Matched STL visual assets already generated in `meshes_visual/guide_wheel_{40x10,30x10}.stl` (`#297`) |

**Coordinate Frame (`base_link`, right-handed):**
- **`+X` = Forward** (verified via `gimbal_pitch_link` `pos="+0.0586"`, `X ∈ [-0.0394, +0.1239]`, `left_front_crank` `X ∈ [-0.0433, +0.1029]`, and `导轮固定板内/外 + 导轮固定板加强榫卯` at `+X`).
- **`+Y` = Left**, **`-Y` = Right** (exact mirror symmetry across `Y = 0` on all 6 axes).
- **`+Z` = Up** (at `stand` keyframe in `balance_full.xml`, `base_link` sits at world `Z = +0.43687 m`, so ground lies at `Z = -0.43687 m` in `base_link` frame).

---

## 2. Measured CAD Mounting Axes (`err <= 0.001 mm` Kasa Circle Fit)

Connected-component cylinder-wall segmentation (`|n_y| < 0.05`) on the undecimated `1.096M`-triangle `chassis_base_link.stl` identified **exactly 6 L/R-symmetric M6 (`Ø6.0–6.2 mm`) guide-wheel mounting axes** across the lower chassis:

| Axis | Region & SolidWorks Bracket Parts | Exact `(X, Z)` (mm) | Fit Err | Bore Ø | Plate Stack `Y` Bounds (mm, `+Y` side; `-Y` is exact mirror) | Clear Wheel Space & Strict Radial Clearance `r_min` |
|---|---|---|---|---|---|---|
| **A6** | **Front-Upper Fly-Slope** (`悬挂摆臂前` +对称) | `(+218.17, -98.72)` | `0.000 mm` | `6.00 mm` | Two `4.0 mm` plates: `[+71.50, +75.50]` & `[+88.50, +92.50]` | **`13.00 mm` clevis slot** `[+75.50, +88.50]` (`Y_mid = +82.00 mm`, `1.50 mm`/side clearance for `10 mm` wheel). Leading rim reaches `X = +238.17 mm` (`+11.8 mm` proud of chassis nose!). *Note: one static crossbeam lip at `(200.33, -91.00)` sits at `r = 19.44 mm` (`0.56 mm` inside `R=20`), absorbed by the `0.8 mm × 45°` wheel bevel & swingarm preload; zero collision in MuJoCo.* |
| **A1** | **Rear-Upper Fly-Slope** (`悬挂摆臂后` +对称) | `(-246.00, -100.00)` | `0.000 mm` | `6.00 mm` | Two `4.0 mm` plates: `[+71.50, +75.50]` & `[+88.50, +92.50]` | **`13.00 mm` clevis slot** `[+75.50, +88.50]` (`Y_mid = +82.00 mm`, `1.50 mm`/side clearance), `r_min = 41.11 mm`. Trailing rim reaches `X = -266.00 mm` (`12.0 mm` proud behind rear chassis!). |
| **A4** | **Belly-Front** (`底盘导轮固定`) | `(+60.00, -178.00)` | `0.000 mm` | `6.20 mm` | Single `5.0 mm` twin-ear plate: `[+56.25, +61.25]` | Open inboard `[-56.25, +56.25]` (`112.50 mm`) & outboard `> +61.25` (`r_min = 56.57 mm`). Paired inner+outer `Ø30×10` rollers straddle each `5.0 mm` plate with `1.00 mm` washers (identical to SJTU RM2025 p. 14 `车体框架` front view!). Bottom reaches `Z = -193.00 mm` (`5.00 mm` proud below ear tip `-188.00 mm`). |
| **A3** | **Belly-Rear** (`底盘导轮固定`) | `(-60.00, -178.00)` | `0.000 mm` | `6.20 mm` | Single `5.0 mm` twin-ear plate: `[+56.25, +61.25]` | Exact `X`-mirror of A4 (`r_min = 35.28 mm`). Paired inner+outer `Ø30×10` rollers straddle each `5.0 mm` plate with `1.00 mm` washers; bottom `Z = -193.00 mm` (`5.00 mm` proud). |
| **A5** | **Front-Lower** (`导轮固定板内/外` + `加强榫卯`) | `(+205.26, -152.33)` | `0.001 mm` | `6.20 mm` | Two `5.0 mm` plates: `[+76.25, +81.25]` & `[+93.25, +98.25]` (offset `+4.0 mm` by `加强榫卯` at `[+89.25, +93.25]`) | **`12.00 mm` clevis slot** `[+81.25, +93.25]` (`Y_mid = +87.25 mm`, `1.00 mm`/side washer, `r_min = 31.76 mm`) **+** open inboard `[-76.25, +76.25]` (`Y = +70.25 mm`, `1.00 mm` washer from `+76.25`, `r_min = 31.57 mm`). Bottom `Z = -167.33 mm` (`7.02 mm` proud below bracket `-160.31 mm`). |
| **A2** | **Rear-Lower** (`后导轮固定板内/外`) | `(-205.26, -152.33)` | `0.000 mm` | `6.20 mm` | Two `5.0 mm` plates: `[+76.25, +81.25]` & `[+89.25, +94.25]` (`8.00 mm` internal gap — too narrow for `10 mm` roller inside slot) | **CAD-notched inboard pocket** `[+62.00, +76.25]` (`14.25 mm` wide cutout in `车底下板后` specifically clearing a `10 mm` roller at `Y = +70.25 mm` with `r_min = 21.27 mm`!) **+** wide-open outboard `> +94.25` (`Y = +100.25 mm`, `1.00 mm` washer, `r_min = 112.49 mm`). Bottom `Z = -167.33 mm` (`7.02 mm` proud below bracket `-160.31 mm`). |

### Why the `4 + 8 + 8 = 20` Mapping Covers All 6 Real MC02 CAD Axles
- **Group 1 — Fly-Slope Guide Wheels (`飞坡导轮`, `Ø40×10 × 4`)**: Populates **A6 (Front-Upper × 2)** and **A1 (Rear-Upper × 2)** — the 4 exact `13.00 mm` upper clevis slots (`Y = ±82.00 mm`), protruding `+11.8 mm` ahead of the nose and `+12.0 mm` behind the tail for high-speed fly-slope / tall-curb approach and departure.
- **Group 2 — Middle Belly Guide Wheels (`中部腹部导轮`, `Ø30×10 × 8`)**: Populates **A4 (Belly-Front × 4)** and **A3 (Belly-Rear × 4)** — 2 wheels straddling each of the two `5.0 mm` twin-ear belly plates (`Y = ±50.25, ±67.25 mm`), matching SJTU Jiaolong p. 14 `车体框架` 1-for-1 and protruding `5.00 mm` below the lowest chassis bracket (`Z = -0.19300 m`).
- **Group 3 — Lower Approach/Departure Guide Wheels (`前/后下部导轮`, `Ø30×10 × 8`)**: Unlike SJTU's front-only lower pair, MC02's CAD explicitly includes **both** front-lower (`导轮固定板内/外`, **A5**) and rear-lower (`后导轮固定板内/外`, **A2**) brackets hanging down symmetrically to `Z = -160.31 mm` (forming a symmetric `10.0°` skid-roller transition to the belly rollers). Placing **4 wheels on A5 (Front-Lower: `Y = ±70.25, ±87.25 mm`) + 4 wheels on A2 (Rear-Lower: `Y = ±70.25, ±100.25 mm`)** populates all 6 real CAD brackets so **zero bare carbon brackets** remain exposed on either forward or reverse step/ramp traversal!

---

## 3. Master Coordinate Table — All 20 Passive Guide Wheels (`base_link` Frame)

All wheels rotate freely around **`axis="0 1 0"`** (`+Y`). Visual STL meshes (`#297`) are centered at `(0, 0, 0)` with rotation axis `+Y`; analytical collision cylinders require `euler="1.570796327 0 0"` to align MuJoCo's Z-cylinder along `+Y`.

| # | Body / Joint Name | Group | Size (`OD×W`) | `x` (m) | `y` (m) | `z` (m) | `z_bot` (m) | `mass` (kg) | `diaginertia` (`kg·m²`) | Bracket Fit & Clearance |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | `gw_fly_fl` | `fly_40` | `Ø40×10` | `+0.21817` | `+0.08200` | `-0.09872` | `-0.11872` | `0.018` | `2.0e-6 3.6e-6 2.0e-6` | A6 clevis `[+75.50,+88.50]`, `+1.50 mm`/side |
| 2 | `gw_fly_fr` | `fly_40` | `Ø40×10` | `+0.21817` | `-0.08200` | `-0.09872` | `-0.11872` | `0.018` | `2.0e-6 3.6e-6 2.0e-6` | A6 clevis `[-88.50,-75.50]`, `+1.50 mm`/side |
| 3 | `gw_fly_rl` | `fly_40` | `Ø40×10` | `-0.24600` | `+0.08200` | `-0.10000` | `-0.12000` | `0.018` | `2.0e-6 3.6e-6 2.0e-6` | A1 clevis `[+75.50,+88.50]`, `+1.50 mm`/side |
| 4 | `gw_fly_rr` | `fly_40` | `Ø40×10` | `-0.24600` | `-0.08200` | `-0.10000` | `-0.12000` | `0.018` | `2.0e-6 3.6e-6 2.0e-6` | A1 clevis `[-88.50,-75.50]`, `+1.50 mm`/side |
| 5 | `gw_belly_fl_in` | `belly_30` | `Ø30×10` | `+0.06000` | `+0.05025` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A4 inboard of `+56.25` (`1.00 mm` washer) |
| 6 | `gw_belly_fl_out` | `belly_30` | `Ø30×10` | `+0.06000` | `+0.06725` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A4 outboard of `+61.25` (`1.00 mm` washer) |
| 7 | `gw_belly_fr_in` | `belly_30` | `Ø30×10` | `+0.06000` | `-0.05025` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A4 inboard of `-56.25` (`1.00 mm` washer) |
| 8 | `gw_belly_fr_out` | `belly_30` | `Ø30×10` | `+0.06000` | `-0.06725` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A4 outboard of `-61.25` (`1.00 mm` washer) |
| 9 | `gw_belly_rl_in` | `belly_30` | `Ø30×10` | `-0.06000` | `+0.05025` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A3 inboard of `+56.25` (`1.00 mm` washer) |
| 10 | `gw_belly_rl_out` | `belly_30` | `Ø30×10` | `-0.06000` | `+0.06725` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A3 outboard of `+61.25` (`1.00 mm` washer) |
| 11 | `gw_belly_rr_in` | `belly_30` | `Ø30×10` | `-0.06000` | `-0.05025` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A3 inboard of `-56.25` (`1.00 mm` washer) |
| 12 | `gw_belly_rr_out` | `belly_30` | `Ø30×10` | `-0.06000` | `-0.06725` | `-0.17800` | `-0.19300` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A3 outboard of `-61.25` (`1.00 mm` washer) |
| 13 | `gw_low_fl_in` | `lower_30` | `Ø30×10` | `+0.20526` | `+0.07025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A5 inboard of `+76.25` (`1.00 mm` washer) |
| 14 | `gw_low_fl_out` | `lower_30` | `Ø30×10` | `+0.20526` | `+0.08725` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A5 clevis `[+81.25,+93.25]`, `+1.00 mm`/side |
| 15 | `gw_low_fr_in` | `lower_30` | `Ø30×10` | `+0.20526` | `-0.07025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A5 inboard of `-76.25` (`1.00 mm` washer) |
| 16 | `gw_low_fr_out` | `lower_30` | `Ø30×10` | `+0.20526` | `-0.08725` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A5 clevis `[-93.25,-81.25]`, `+1.00 mm`/side |
| 17 | `gw_low_rl_in` | `lower_30` | `Ø30×10` | `-0.20526` | `+0.07025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A2 CAD notch `[+62.00,+76.25]`, `r_min=21.27 mm` |
| 18 | `gw_low_rl_out` | `lower_30` | `Ø30×10` | `-0.20526` | `+0.10025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A2 outboard of `+94.25` (`1.00 mm` washer) |
| 19 | `gw_low_rr_in` | `lower_30` | `Ø30×10` | `-0.20526` | `-0.07025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A2 CAD notch `[-76.25,-62.00]`, `r_min=21.27 mm` |
| 20 | `gw_low_rr_out` | `lower_30` | `Ø30×10` | `-0.20526` | `-0.10025` | `-0.15233` | `-0.16733` | `0.010` | `0.65e-6 1.13e-6 0.65e-6` | A2 outboard of `-94.25` (`1.00 mm` washer) |

**Mass Accounting:**
- Added mass of 20 guide wheels = `4 × 0.018 + 16 × 0.010 = 0.232 kg`.
- Because `base_link.stl` was exported **without** guide wheels (empty mounting bores), the current `base_link` mass (`10.68157731 kg`, total vehicle `15.971036 kg`) does not include them. Keeping `base_link` mass at `10.68157731 kg` yields a realistic `16.203 kg` (`+1.45%`, far inside `v3.4` DR mass randomization `±20%`); alternatively, subtracting `0.232 kg` (`10.44957731 kg`) preserves exact `15.971 kg`. **Recommendation**: keep `base_link` mass at `10.68157731 kg` (physically accurate addition of `0.232 kg` hardware) unless exact pre-v4 total mass parity is preferred.

---

## 4. Audit & Trimming of `base_link_collision_0/1/2`

### 4.1 Forensic Root Cause of the Old Belly-Snagging Bug
Inspection of `fullres base_link.stl` (`4.7M` tris) vs `chassis_base_link.stl` (`1.096M` tris) proved that the old `base_link_collision_0` (`Z_min = -0.24006 m`) and `base_link_collision_1` (`Z_min = -0.22636 m`) were auto-fitted around **4 floating orphan screw/pin meshes** (`6,085` tris located at `X ∈ [-0.091, -0.030] m`, `Y ≈ ±0.170 m`, `Z ∈ [-0.241, -0.187] m`) left behind during an uncleaned SolidWorks export!
- Those orphan fasteners extended **`52.1 mm` below the real chassis belly** (`-0.1880 m`) and **`144.1 mm` below the real side hip/armor pods** (`-0.0960 m`), AND introduced an asymmetric `13.7 mm` L/R collision bias (`-0.2401` right vs `-0.2264` left), dragging high-friction (`0.85`) phantom bricks straight into curbs and stairs!

### 4.2 Before vs After Collision Envelope Comparison

| Geom Name | Old Extent (`X / Y / Z`, m) | New Trimmed Extent (`X / Y / Z`, m) | Key Improvement |
|---|---|---|---|
| `base_link_collision_0` (Right Hip/Armor Pod) | `X[-0.2374,+0.0980]` `Y[-0.2774,-0.1422]` **`Z[-0.2401,+0.0255]`** | `X[-0.1350,+0.1250]` `Y[-0.2750,-0.1410]` **`Z[-0.0960,+0.0240]`** | Eliminates **`144.1 mm`** phantom overhang; matches real side pod `Z_min = -0.0960 m`; exact L/R symmetry; `friction="0.30 0.003 0.001"` |
| `base_link_collision_1` (Left Hip/Armor Pod) | `X[-0.2375,+0.1257]` `Y[+0.1417,+0.2774]` **`Z[-0.2264,+0.0255]`** | `X[-0.1350,+0.1250]` `Y[+0.1410,+0.2750]` **`Z[-0.0960,+0.0240]`** | Eliminates **`130.4 mm`** phantom overhang; exact mirror of `_0`; `35.8 mm` lateral clearance outside `gw_low_rl_out` (`Y_max = +0.10525 m`) |
| `base_link_collision_2` (Main Central Hull) | `X[-0.2530,+0.2254]` `Y[-0.2214,+0.2214]` **`Z[-0.1870,+0.0512]`** | `X[-0.1850,+0.1850]` `Y[-0.1350,+0.1350]` **`Z[-0.1380,+0.0480]`** | Recessed **`+55.0 mm`** above belly rollers (`-0.1930`), **`+29.3 mm`** above lower rollers (`-0.1673`), **`+27.2 mm`** above the `10.0°` belly-to-lower tangent line, **`+35.3..+53.2 mm`** behind front rollers, and **`+35.3..+81.0 mm`** ahead of rear rollers! |

### 4.3 Automated Clearance & Safety Verification Results
1. **20 Wheels vs 3 Trimmed Chassis Boxes**: **0 overlaps**; global minimum Euclidean gap = **`+9.82 mm`** (`gw_low_*` to `base_link_collision_2` lower corner; `+13.17 mm` for `gw_fly_f*`, `+25.00 mm` for `gw_belly_*`, `+41.00 mm` for `gw_fly_r*`).
2. **Wheel-to-Wheel Pairwise Separation**: **0 overlaps**; minimum gap = **`+7.00 mm`** (`gw_low_fl_in` ↔ `gw_low_fl_out`, straddling the `5.0 mm` carbon plate + `2 × 1.0 mm` washers).
3. **Full Leg / Main Drive-Wheel Lateral Clearance**: Rotated collision Y bounds in `base_link` frame are `left_thigh_collision_0` `Y ∈ [+149.04, +173.04] mm`, `left_shin_collision_0` `Y ∈ [+168.59, +192.59] mm`, `left_wheel_collision_0` `Y ∈ [+183.64, +216.64] mm`. Outermost guide wheel reaches `|Y| = 105.25 mm` → **`>= +43.79 mm` lateral clearance** across the entire planar leg workspace!
4. **Stand Keyframe Ground Clearance**: At `stand` (`base_link Z = +0.43687 m`), lowest guide wheels (`gw_belly_*` bottom `Z = -0.19300 m`) sit **`+243.87 mm` above ground** (zero unintended ground penetration; only `left_wheel` / `right_wheel` touch ground).
5. **`--resume` Compatibility (`#288`)**: Placing all 20 `<body name="gw_...">` nodes inside `base_link` **AFTER `gimbal_pitch_link`** changes `nq: 23 → 43`, `nv: 22 → 42`, keeps `nu = 8`, preserves `qpos[0..22]` and `qvel[0..21]` verbatim, and leaves `obs_dim = 145`, `priv_dim = 156`, `act_dim = 6` **100% unchanged**!

---

## 5. Drop-In Ready MJCF (`balance_full.xml`) & WebGL2/URDF Integration Snippets

### 5.1 `<asset>` Mesh Additions (`balance_full.xml`)
```xml
    <mesh name="guide_wheel_40x10_mesh" file="guide_wheel_40x10.stl" />
    <mesh name="guide_wheel_30x10_mesh" file="guide_wheel_30x10.stl" />
```

### 5.2 Trimmed `base_link_collision_0/1/2` Replacement (`balance_full.xml` L40–42)
```xml
      <geom name="base_link_collision_0" type="box" pos="-0.0050 -0.2080 -0.0360" euler="0 0 0" group="3" rgba=".4 .6 .8 .25" contype="2" conaffinity="1" friction="0.30 0.003 0.001" size="0.1300 0.0670 0.0600" />
      <geom name="base_link_collision_1" type="box" pos="-0.0050  0.2080 -0.0360" euler="0 0 0" group="3" rgba=".4 .6 .8 .25" contype="2" conaffinity="1" friction="0.30 0.003 0.001" size="0.1300 0.0670 0.0600" />
      <geom name="base_link_collision_2" type="box" pos=" 0.0000  0.0000 -0.0450" euler="0 0 0" group="3" rgba=".4 .6 .8 .25" contype="2" conaffinity="1" friction="0.30 0.003 0.001" size="0.1850 0.1350 0.0930" />
```

### 5.3 Passive Roller Bodies (Insert inside `<body name="base_link">` **AFTER `</body name="gimbal_yaw_link">`**!)
```xml
      <!-- === 20 Passive Rolling Guide Wheels (v4 CAD-exact, #288 --resume safe) === -->
      <!-- Group 1: Fly-Slope Guide Wheels Ø40x10 x 4 (A6 Front-Upper & A1 Rear-Upper clevises) -->
      <body name="gw_fly_fl" pos="0.21817 0.08200 -0.09872">
        <joint name="gw_fly_fl" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.018" diaginertia="2.0e-6 3.6e-6 2.0e-6" />
        <geom name="gw_fly_fl_visual" type="mesh" mesh="guide_wheel_40x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_fly_fl_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.020 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_fly_fr" pos="0.21817 -0.08200 -0.09872">
        <joint name="gw_fly_fr" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.018" diaginertia="2.0e-6 3.6e-6 2.0e-6" />
        <geom name="gw_fly_fr_visual" type="mesh" mesh="guide_wheel_40x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_fly_fr_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.020 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_fly_rl" pos="-0.24600 0.08200 -0.10000">
        <joint name="gw_fly_rl" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.018" diaginertia="2.0e-6 3.6e-6 2.0e-6" />
        <geom name="gw_fly_rl_visual" type="mesh" mesh="guide_wheel_40x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_fly_rl_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.020 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_fly_rr" pos="-0.24600 -0.08200 -0.10000">
        <joint name="gw_fly_rr" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.018" diaginertia="2.0e-6 3.6e-6 2.0e-6" />
        <geom name="gw_fly_rr_visual" type="mesh" mesh="guide_wheel_40x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_fly_rr_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.020 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>

      <!-- Group 2: Middle Belly Guide Wheels Ø30x10 x 8 (A4 Belly-Front & A3 Belly-Rear straddling ±56.25..±61.25mm plates) -->
      <body name="gw_belly_fl_in" pos="0.06000 0.05025 -0.17800">
        <joint name="gw_belly_fl_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_fl_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_fl_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_fl_out" pos="0.06000 0.06725 -0.17800">
        <joint name="gw_belly_fl_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_fl_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_fl_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_fr_in" pos="0.06000 -0.05025 -0.17800">
        <joint name="gw_belly_fr_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_fr_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_fr_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_fr_out" pos="0.06000 -0.06725 -0.17800">
        <joint name="gw_belly_fr_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_fr_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_fr_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_rl_in" pos="-0.06000 0.05025 -0.17800">
        <joint name="gw_belly_rl_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_rl_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_rl_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_rl_out" pos="-0.06000 0.06725 -0.17800">
        <joint name="gw_belly_rl_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_rl_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_rl_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_rr_in" pos="-0.06000 -0.05025 -0.17800">
        <joint name="gw_belly_rr_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_rr_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_rr_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_belly_rr_out" pos="-0.06000 -0.06725 -0.17800">
        <joint name="gw_belly_rr_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_belly_rr_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_belly_rr_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>

      <!-- Group 3: Front & Rear Lower Guide Wheels Ø30x10 x 8 (A5 Front-Lower & A2 Rear-Lower) -->
      <body name="gw_low_fl_in" pos="0.20526 0.07025 -0.15233">
        <joint name="gw_low_fl_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_fl_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_fl_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_fl_out" pos="0.20526 0.08725 -0.15233">
        <joint name="gw_low_fl_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_fl_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_fl_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_fr_in" pos="0.20526 -0.07025 -0.15233">
        <joint name="gw_low_fr_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_fr_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_fr_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_fr_out" pos="0.20526 -0.08725 -0.15233">
        <joint name="gw_low_fr_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_fr_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_fr_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_rl_in" pos="-0.20526 0.07025 -0.15233">
        <joint name="gw_low_rl_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_rl_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_rl_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_rl_out" pos="-0.20526 0.10025 -0.15233">
        <joint name="gw_low_rl_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_rl_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_rl_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_rr_in" pos="-0.20526 -0.07025 -0.15233">
        <joint name="gw_low_rr_in" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_rr_in_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_rr_in_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
      <body name="gw_low_rr_out" pos="-0.20526 -0.10025 -0.15233">
        <joint name="gw_low_rr_out" type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005" />
        <inertial pos="0 0 0" mass="0.010" diaginertia="0.65e-6 1.13e-6 0.65e-6" />
        <geom name="gw_low_rr_out_visual" type="mesh" mesh="guide_wheel_30x10_mesh" contype="0" conaffinity="0" group="0" rgba="0.14 0.15 0.18 1" />
        <geom name="gw_low_rr_out_collision" type="cylinder" pos="0 0 0" euler="1.570796327 0 0" size="0.015 0.005" contype="2" conaffinity="1" group="3" rgba=".2 .8 .4 .35" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001" />
      </body>
```

### 5.4 Keyframe & Downstream Notes
- **`stand` Keyframe (`balance_full.xml`)**: Append exactly `20` trailing zeros (`0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0`) to `qpos` (total `43` floats); keep `ctrl` (`8` floats) unchanged.
- **WebGL2 (`live_arena.py` L275)**: Map `gw_fly_*` → `guide_wheel_40x10.stl`, and `gw_belly_*` / `gw_low_*` → `guide_wheel_30x10.stl` so WebGL2 CAD renders all 20 spinning rollers with zero 404s.
- **URDF (`balance_full_vehicle.urdf`)**: Mirror all 20 `<link name="gw_...">` + `<joint name="gw_..." type="continuous">` (`parent="base_link"`, `axis="0 1 0"`, `<origin xyz="..." rpy="0 0 0"/>`, visual `package://balance_full_vehicle_description/meshes/guide_wheel_{40x10,30x10}.stl`, cylinder collision `rpy="1.570796327 0 0"` radius `0.020`/`0.015`, length `0.010`) and replace the 3 `base_link` collision `<box>` extents with Section 4.2.
- **Optional SPS Fallback (`#288` Gate 4b)**: If `@v4-sim-bench` measures `> 20%` SPS overhead from 20 separate hinge DOFs, coaxial L/R pairs (`4` fly + `4` belly L/R + `4` lower L/R = `12` hinge bodies, or `6` coaxial shaft bodies) can share one hinge joint per coaxial group using the exact same `(x, y, z)` coordinates above with two `<geom>` cylinders per body.
