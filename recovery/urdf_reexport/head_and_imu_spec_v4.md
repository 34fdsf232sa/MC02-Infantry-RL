# L00–L17 · vehicle and head stage

Total mass **16.1639630558 kg**. Both simulations use a free L00, 18 meshes and 4 site-pair constraints. Load the stand keyframe to initialize the mechanism. Lengths are in metres and angles in radians unless indicated.

## Link data

| Link | Parent / joint | Motion | Mass (kg) | Local centre of mass (m) | Collision shapes |
|---|---|---|---:|---|---|
| L00 | world | free | 10.2704064029 | -0.0193335263 -0.0029863887 -0.0564449516 | 3 × box |
| L01 | L00 / J00 | continuous | 0.4497479605 | -0.0896935492 -0.0091617103 -0.0441510439 | 1 × cylinder |
| L02 | L01 / J01 | revolute | 0.7917589901 | 0.1141964263 0.0169418019 -0.0999076781 | 1 × cylinder |
| L03 | L02 / J02 | continuous | 0.2756000000 | 8.6353e-06 -0.0010462617 -8.78679e-05 | 1 × cylinder |
| L04 | L01 / J03 | revolute | 0.1011136296 | 0.0233873437 0.0086393762 -0.0143362305 | 1 × box |
| L05 | L04 / J04 | revolute | 0.0565376503 | -0.0550657842 -0.0024406206 -0.0285623192 | 1 × box |
| L06 | L00 / J05 | continuous | 0.1680815326 | 0.0179604217 -0.0062893726 -0.008817599 | 1 × box |
| L07 | L06 / J06 | revolute | 0.0566161970 | -0.0429942882 -0.0014406269 -0.040843454 | 1 × box |
| L08 | L00 / J07 | continuous | 0.4497479605 | -0.0896447893 0.0091617191 -0.0442499621 | 1 × cylinder |
| L09 | L08 / J08 | revolute | 0.7917589901 | 0.1141361107 -0.0173757315 -0.099927627 | 1 × cylinder |
| L10 | L09 / J09 | continuous | 0.2756000000 | -8.6353e-06 0.0010462617 -8.78679e-05 | 1 × cylinder |
| L11 | L08 / J10 | revolute | 0.1011136296 | 0.0233909868 -0.0086393681 -0.0143302854 | 1 × box |
| L12 | L11 / J11 | revolute | 0.0565376503 | -0.0550342422 0.0024406319 -0.0286230475 | 1 × box |
| L13 | L00 / J12 | continuous | 0.1680815326 | 0.0179605648 0.0062893784 -0.0088173079 | 1 × box |
| L14 | L13 / J13 | revolute | 0.0566161970 | -0.0429589356 0.0014406319 -0.0408806363 | 1 × box |
| L15 | L00 / J14 | continuous | 0.7686733134 | -0.0476332298 0.006368707 0.045135632 | 4 × box |
| L16 | L15 / J15 | revolute | 1.1509714193 | 0.0413710726 0.0001952774 0.040862228 | 5 × box |
| L17 | L16 / J16 | fixed | 0.1750000000 | 0.0561602003 -6.471e-07 -0.0019937951 | 1 × box |

The 6-inch L03 and L10 wheels have a 75 mm contact radius, 39 mm visual width and 33 mm contact width. Each uses Iyy = 0.000829653195 kg·m², armature 0.0045, damping 0.005 and friction loss 0.10.

## Drives and constraints

| Drive | Joints | Internal reduction | Efficiency | URDF effort (N·m) | MJCF cap (N·m) | Speed limit (rad/s) |
|---|---|---:|---:|---:|---:|---:|
| M_A | J00 J05 J07 J12 | 9.0 | 1.0 | 26.0 | ±32.0 | 23.038346 |
| M_B | J02 J09 | 15.8 | 0.85 | 4.1633 | ±4.2 | 61.350000 |
| M_C | J14 | 10.0 | 0.95 | 7.0 | ±6.65 | 20.944000 |
| M_D | J15 | 30.0 | 0.95 | 3.91 | ±3.91 | 25.630000 |

M_C drives J14 about +Z through a 1:1 synchronous belt. M_D drives J15 about +Y through an inverting four-bar with nominal motor-to-joint differential ratio −0.6333. Positive J15 lowers the front. The simulated torque caps apply at the joints.

J05/J00 and J12/J07 are front/rear pairs. All four permit continuous 360° travel. The mean q_mid = (front + rear)/2 changes freely during co-rotation. Keep q_diff = front − rear in [−1.2, 1.1] through control. The eight passive hinges keep their specified bounds. The URDF represents the tree. MJCF closes P0–P3.

Control order is J05 J00 J12 J07 J02 J09 J14 J15 S_A S_B. S_A and S_B are constant-force commands in newtons on spatial tendons. Maintain the final two commands at 0 or 250 after loading stand. Each tendon retains 12 N·s/m damping and 0.165–0.250 m travel.

## Head geometry and sensor frame

J16 welds L17 to L16 at (0.09416, 0, 0.02282) m. Its quaternion and the L16 boxes use wxyz (0.990280, 0, −0.139088, 0). The opt_ring_tip site is 0.113627 m along L17 +X. The fragment expects L00 in the host and uses paths relative to its own directory.

| Box | Local centre (m) | Local half-extents (m) | Y rotation (rad) |
|---|---|---|---:|
| L15_col_base | -0.0386 0.0017 0.0125 | 0.0723 0.0332 0.0125 | 0.0 |
| L15_col_rear_tower | -0.068 0.0065 0.0754 | 0.04 0.038 0.0504 | 0.0 |
| L15_col_left_ear | -0.002 0.0372 0.07 | 0.03 0.0112 0.045 | 0.0 |
| L15_col_right_ear | -0.002 -0.0371 0.07 | 0.03 0.0111 0.045 | 0.0 |
| L16_col_lower_housing | 0.017508 -0.0003 0.006786 | 0.0634 0.0637 0.0226 | -0.27908 |
| L16_col_deck_plate | 0.063552 0.0 0.049575 | 0.10025 0.0592 0.00585 | -0.27908 |
| L16_col_imu_rear_block | -0.017086 0.0025 0.051277 | 0.0337 0.0365 0.018 | -0.27908 |
| L16_col_upper_optic | 0.058226 0.0 0.089763 | 0.0493 0.034 0.03425 | -0.27908 |
| L16_col_front_collar | 0.102246 5e-05 0.033252 | 0.02705 0.02825 0.0205 | -0.27908 |
| L17_col_ring | 0.056813 0.0 0.0 | 0.056813 0.0217 0.0212 | 0.0 |

MJCF half-extents and URDF full lengths retain independent source rounding. Robot collision masks are 2/1 in group 3. Visuals use 0/0 in group 0. The 1/2 ground mask admits ground contact and excludes robot-to-robot collisions by design.

head_imu sits at (−0.01632, 0, 0.03553) m in L16 with the J16 orientation. The forward +X axis rises 0.27908 rad above horizontal at stand, corresponding to a right-handed rotation of −0.27908 rad about +Y. +Y points left and +Z follows the deck normal. URDF comments mark both sites without adding links.

| Channel | Indices | Frame and units |
|---|---|---|
| head_imu_quat | 0–3 | Site orientation in world, wxyz |
| head_imu_gyro | 4–6 | Local angular rate, rad/s |
| head_imu_accel | 7–9 | Local specific force, m/s² |

## Verification

| Stand | Steps | Initial max residual (m) | Peak pin error (mm) | Final L00 height (m) | Self-contacts | Warnings |
|---|---:|---:|---:|---:|---:|---:|
| 0N | 300 | 2.251e-13 | 0.1866 | 0.42980 | 0 | 0 |
| 250N | 300 | 2.251e-13 | 0.2384 | 0.43635 | 0 | 0 |

Both holds use free-base PD control and wheel feedback. The stand key is kinematically closed. At reset the unloaded wheels give nearly zero specific force in 0N. The static test balances generalized bias and tendon load to hold the key motionless.

Supported IMU magnitude was 9.81000 m/s² with quaternion error 4.07e-07 and zero angular rate. Under 1 and 2 Hz excitation, subtracting base rotation and projecting onto the two joint axes gave correlations 1.0 1.0 with maximum vector error 2.03e-14 rad/s.

The 0N suspension holds L00 near 1.5 m. After transitioning from stand, q_mid passed ±π and continued to ±3.65 before ending at +3.5. This allows each offset hip to cross both ±π. Measured q_diff ranged from 0.75251 to 0.76825. Peak pin error was 0.2859 mm with 0 joint limit rows.

### Floor response

The free-base tests command J14 between ±1 and J15 from −0.38 to +0.48 with braking near the endpoints. The report includes measured travel and per-contact peak normal forces. Each comparison repeats the trajectory with J15 torque disabled. Pitch is the Y component of the rotation vector in the initial L00 frame.

| Pose | Peak clearance of all L00 boxes (mm) | Time (s) | Pitch change (°) | Difference vs J15 off (°) | M_C / M_D peaks (N·m) | Warnings |
|---|---:|---:|---:|---:|---|---:|
| prone | 0.082 | 0.240 | -11.74 | -1.66 | 1.801 / 3.910 | 0 |
| side_inverted | 14.909 | 1.280 | 53.71 | 12.33 | 6.650 / 3.910 | 0 |

In the prone test L00 pivots and the initially supporting front edge rises 8.41 mm at peak clearance. Whole-base separation is brief and small in this pose. The rolled test shows full separation during head contact. These tests measure transient push-off only.

## Reproduction

Run `python build.py` then `python verify.py` sequentially from this directory. Both scripts set the three math thread counts to one before importing numerical modules. The audit accepts a project regex through NEUTRAL_AUDIT_REGEX. The task provided no prescribed term list. The report records scan coverage and the pattern fingerprint.

---

## Semantic Mapping Appendix (`v4` De-Anonymized Models)

Files staged under `recovery/urdf_reexport/`:
- URDF: `balance_4310_4438_full_v4_fine_head.urdf` (`meshes_v4/*.stl`)
- Springless MJCF: `recovery_0N_v4_360_head.xml` (`ntendon=0`, `nu=8`)
- Assisted MJCF: `recovery_250N_v4_360_head.xml` (`ntendon=2`, `nu=10`, `250 N` tendons)

### Links (`L00..L17`)
| Anonymous | Semantic Name |
|---|---|
| `L00` | `base_link` |
| `L01` | `left_thigh` |
| `L02` | `left_shin` |
| `L03` | `left_wheel` |
| `L04` | `left_three_hole_rocker` |
| `L05` | `left_upper_tie` |
| `L06` | `left_front_crank` |
| `L07` | `left_two_hole_coupler` |
| `L08` | `right_thigh` |
| `L09` | `right_shin` |
| `L10` | `right_wheel` |
| `L11` | `right_three_hole_rocker` |
| `L12` | `right_upper_tie` |
| `L13` | `right_front_crank` |
| `L14` | `right_two_hole_coupler` |
| `L15` | `gimbal_yaw_link` |
| `L16` | `gimbal_pitch_link` |
| `L17` | `speed_monitor_17mm` |

### Joints (`J00..J16`), Pins (`P0..P3`), Springs (`S_A/S_B`)
| Anonymous | Semantic Name |
|---|---|
| `J00` | `left_rear_hip` |
| `J01` | `left_shin_joint` |
| `J02` | `left_wheel` |
| `J03` | `left_three_hole_rocker_joint` |
| `J04` | `left_upper_tie_joint` |
| `J05` | `left_front_hip` |
| `J06` | `left_two_hole_coupler_joint` |
| `J07` | `right_rear_hip` |
| `J08` | `right_shin_joint` |
| `J09` | `right_wheel` |
| `J10` | `right_three_hole_rocker_joint` |
| `J11` | `right_upper_tie_joint` |
| `J12` | `right_front_hip` |
| `J13` | `right_two_hole_coupler_joint` |
| `J14` | `gimbal_yaw` |
| `J15` | `gimbal_pitch` |
| `J16` | `speed_monitor_17mm_joint` |
| `P0` | `left_C_pin` |
| `P1` | `left_Q_pin` |
| `P2` | `right_C_pin` |
| `P3` | `right_Q_pin` |
| `S_A` | `left_gas_spring` (`left_spring_force`) |
| `S_B` | `right_gas_spring` (`right_spring_force`) |
