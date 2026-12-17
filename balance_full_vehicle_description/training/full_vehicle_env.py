"""Vectorized MuJoCo RL environment for the 17-link Wheel-Legged Robot Full Vehicle (v3 Springless).

Features:
- Complete CAD dynamics: chassis + upper payload bay + lower carrier + 2-DOF articulated pan-tilt Gimbal (minus NUC)
- 4x Xiaomi Tiedan / CyberGear hip drives (32 N m peak, 26 N m working cap, 220 rpm = 23.0383 rad/s, 1:1 20T chain)
- 2x DJI M3508 + 15.8:1 HKUST 26 wheel drives (4.2 N m cap, 61.35 rad/s) + 6-inch pneumatic tires (R=0.075 m)
- True 0 N springless option (tendon_stiffness=0.0, tendon_damping=0.0, auto-computed springless equilibrium FF)
- Springless motor rewards: mechanical power regularization, >75% torque-saturation hinge, 2nd-order action jerk
- Verified sagittal-plane (y -> -y) symmetry permutation and sign tables from MJCF joint axes
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco as mj
from mujoco import rollout
import numpy as np

CHASSIS_ACTUATORS = (
    "left_front_hip",
    "left_rear_hip",
    "right_front_hip",
    "right_rear_hip",
    "left_wheel",
    "right_wheel",
)
GIMBAL_ACTUATORS = (
    "gimbal_yaw",
    "gimbal_pitch",
)
ALL_ZONES = ("flat", "slopes", "steps", "rough", "mixed")

# Verified sagittal-plane (y -> -y) mirror tables from balance_full_multiscene.xml joint axes
# (all 4 hips, 2 wheels, and gimbal_pitch share axis=[0, 1, 0]; gimbal_yaw has axis=[0, 0, 1]).
OBS_FRAME_SYM_IDX: tuple[int, ...] = (
    0, 1, 2,           # ang_vel * 0.25
    3, 4, 5,           # up_in_body
    6, 7, 8,           # cmd_scaled [vx, 0.5*wz, 10*dh]
    11, 12, 9, 10,     # hq_n [lf, lr, rf, rr] -> [rf, rr, lf, lr]
    15, 16, 13, 14,    # hv_n * 0.12
    18, 17,            # wv_n * 0.05 [lw, rw] -> [rw, lw]
    19, 20, 21, 22,    # gimbal_obs [sin(qy), cos(qy), 2*qp, 0.2*dqy]
    25, 26, 23, 24, 28, 27,  # last_act [lf, lr, rf, rr, lw, rw]
)
OBS_FRAME_SYM_SIGN: tuple[float, ...] = (
    -1.0, 1.0, -1.0,   # ang_vel
    1.0, -1.0, 1.0,    # up
    1.0, -1.0, 1.0,    # cmd
    1.0, 1.0, 1.0, 1.0,  # hq_n
    1.0, 1.0, 1.0, 1.0,  # hv_n
    1.0, 1.0,            # wv_n
    -1.0, 1.0, 1.0, -1.0,  # gimbal_obs
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # last_act
)


def build_obs_sym_mapping(frame_stack: int = 5) -> tuple[tuple[int, ...], tuple[float, ...]]:
    idx = tuple(i + 29 * k for k in range(frame_stack) for i in OBS_FRAME_SYM_IDX)
    sign = OBS_FRAME_SYM_SIGN * frame_stack
    return idx, sign


OBS_SYM_IDX, OBS_SYM_SIGN = build_obs_sym_mapping(5)
PRIV_EXTRA_SYM_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
PRIV_EXTRA_SYM_SIGN: tuple[float, ...] = (
    1.0, -1.0, 1.0,    # lin_vel_b [vx, vy, vz]
    1.0,               # z_err
    -1.0, 1.0,         # g_err [yaw_err, 0.2*dq_pitch]
    1.0, 1.0, 1.0, 1.0, 1.0,  # zone_oh
)
ACT_SYM_IDX: tuple[int, ...] = (2, 3, 0, 1, 5, 4)
ACT_SYM_SIGN: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


@dataclass
class FullVehicleDynamics:
    # Xiaomi Tiedan / CyberGear hip motors & CAD differential guard (springless PD defaults)
    hip_limit: float = 26.0
    hip_front_ratio: float = 1.0
    hip_rear_ratio: float = 1.0
    hip_efficiency: float = 0.96
    hip_speed_limit: float = 23.0383
    hip_kp: float = 80.0
    hip_kd: float = 2.6
    hip_diff_min: float = -1.20
    hip_diff_max: float = 1.10
    hip_diff_abort_margin: float = 0.04
    hip_span: float = 0.35

    # DJI M3508 + 15.8:1 HKUST 26 gearbox wheel drives
    wheel_output_limit: float = 4.2
    wheel_rotor_limit: float = 0.31
    wheel_no_load_speed: float = 61.35
    wheel_ratio: float = 15.8
    wheel_efficiency: float = 0.85

    # 2-DOF Gimbal pan-tilt tracking PD (yaw + pitch head)
    gimbal_active: int = 1
    yaw_limit: float = 3.0
    yaw_kp: float = 5.5
    yaw_kd: float = 0.45
    pitch_limit: float = 6.0
    pitch_kp: float = 14.0
    pitch_kd: float = 0.70
    gimbal_retarget_s: float = 2.2

    # 0 N springless default in v3 (set 250.0 to re-enable 15-6-250 gas springs)
    gas_spring_force: float = 0.0

    # Control timing & episode horizon
    control_dt: float = 0.020
    episode_seconds: float = 10.0

    # Multi-scene commands & 5-stage curriculum
    scenes: str = "flat,slopes,steps,rough,mixed"
    curriculum: int = 1
    initial_level: int = 0
    cmd_vx_max: float = 1.25
    cmd_wz_max: float = 2.40
    cmd_height_span: float = 0.06
    zero_cmd_prob: float = 0.20

    # Sim2Real delays, noise & domain randomization
    frame_stack: int = 5
    obs_delay_steps: int = 1
    action_delay_steps: int = 1
    delay_jitter: int = 1
    motor_strength_rand: float = 0.12
    pd_rand: float = 0.12
    payload_mass_rand: float = 1.2
    com_offset_rand: float = 0.018
    hip_zero_rand: float = 0.02
    tilt_noise: float = 0.045
    push_impulse: float = 0.06
    push_interval_s: float = 3.5
    obs_noise_gyro: float = 0.05
    obs_noise_up: float = 0.02
    obs_noise_joint: float = 0.02
    obs_noise_vel: float = 0.15

    # Straight tracking. Yaw thresholds are in rad/s, stagger in m, torque in Nm.
    hip_asym_flat_weight: float = 0.20
    hip_asym_complex_weight: float = 0.003
    wheel_x_asym_weight: float = 1.5
    yaw_tracking_sharpness: float = 4.0
    zero_yaw_weight: float = 0.50
    wheel_couple_weight: float = 0.005
    zero_yaw_threshold: float = 0.05
    turn_yaw_threshold: float = 0.25

    # Full-scale sliding coefficients and multipliers of each wheel DOF's nominal.
    sliding_friction_min: float = 0.45
    sliding_friction_max: float = 1.15
    wheel_friction_imbalance: float = 0.08
    wheel_damping_min: float = 0.5
    wheel_damping_max: float = 2.0
    wheel_frictionloss_min: float = 0.4
    wheel_frictionloss_max: float = 1.8
    wheel_armature_min: float = 0.7
    wheel_armature_max: float = 1.4

    # Optional flat starts, with all times in seconds.
    crouch_start_prob: float = 0.0
    crouch_fold_min: float = 0.55
    crouch_fold_max: float = 0.85
    crouch_pitch_rand: float = 0.14
    crouch_roll_rand: float = 0.08
    crouch_ramp_s: float = 0.90
    crouch_grace_s: float = 1.40
    crouch_hold_cmd_s: float = 1.20

    def wheel_dof_ranges(self):
        return ((self.wheel_damping_min, self.wheel_damping_max),
                (self.wheel_frictionloss_min, self.wheel_frictionloss_max),
                (self.wheel_armature_min, self.wheel_armature_max))


def multiply_quat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av = a[:, :1], a[:, 1:]
    bw, bv = b[:, :1], b[:, 1:]
    return np.concatenate(
        (aw * bw - (av * bv).sum(1, keepdims=True), aw * bv + bw * av + np.cross(av, bv)),
        axis=1,
    )


def world_to_body(q: np.ndarray, v_world: np.ndarray) -> np.ndarray:
    q_conj = np.concatenate((q[:, :1], -q[:, 1:]), axis=1)
    w = q_conj[:, :1]
    u = q_conj[:, 1:]
    t = 2.0 * np.cross(u, v_world)
    return v_world + w * t + np.cross(u, t)


def up_in_body(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=1)


def quat_yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_pi(ang: np.ndarray) -> np.ndarray:
    return (ang + math.pi) % (2.0 * math.pi) - math.pi


def springless_equilibrium(m, dh=0.):
    """Vertical wheel reactions. Close pins and center both axles under COM."""
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("stand").id)
    d.qpos[2] += dh
    wheels = [m.body(side + "_wheel").id for side in ("left", "right")]
    independent = np.setdiff1d(np.arange(7, m.nq - 2), m.jnt_qposadr[m.actuator_trnid[4:6, 0]])

    def residual(x):
        d.qpos[independent] = x
        mj.mj_forward(m, d)
        return np.r_[d.efc_pos[:12].reshape(4, 3)[:, [0, 2]].ravel(),
                     d.xpos[wheels, 2] - .075, d.xpos[wheels, 0] - d.subtree_com[1, 0]]

    x = d.qpos[independent].copy()
    for _ in range(12):
        err = residual(x)
        if abs(err).max() < 1e-12:
            break
        jac = np.column_stack([(residual(x + dx) - err) / 1e-7 for dx in np.eye(len(x)) * 1e-7])
        x -= np.linalg.solve(jac, err)
    if abs(residual(x)).max() > 1e-10:
        raise ValueError("Springless stand IK did not converge")
    # Generalized gravity = pins + two floor normals + motor torques.
    cols = [d.efc_J.reshape(-1, m.nv)[:12].T]
    for body in wheels:
        jac = np.zeros((3, m.nv))
        mj.mj_jacBody(m, d, jac, None, body)
        cols.append(jac[2:, :].T)
    cols.append(np.eye(m.nv)[:, m.jnt_dofadr[m.actuator_trnid[:, 0]]])
    A = np.column_stack(cols)
    forces = np.linalg.lstsq(A, d.qfrc_bias, rcond=None)[0]
    error = np.max(abs(A @ forces - d.qfrc_bias))
    if error > 1e-9 or min(forces[12:14]) <= 0:
        raise ValueError("Unbalanced springless stand")
    tau = forces[-8:-4]
    return d, tau, error



class FullVehicleBalanceBatch:
    """Headless vectorized MuJoCo environment for full 17-link Wheel-Legged Robot RL (v3 Springless)."""

    act_dim = 6

    def __init__(
        self,
        xml_path: str | Path,
        num_envs: int,
        threads: int,
        seed: int = 0,
        tuning: FullVehicleDynamics | None = None,
    ):
        p = tuning or FullVehicleDynamics()
        self._validate_params(p, num_envs, threads)
        self.params = p
        self.scene = Path(xml_path)
        # Avoid duplicating the large visual-only CAD meshes for each DR model.
        spec = mj.MjSpec.from_file(str(self.scene))
        spec.compiler.discardvisual = True
        self.m = spec.compile()
        self._configure_gas_springs(p.gas_spring_force)

        self.n = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.d = [mj.MjData(self.m) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)

        m = self.m
        self.state_type = int(mj.mjtState.mjSTATE_FULLPHYSICS)
        self.nsub = max(1, int(round(p.control_dt / m.opt.timestep)))
        self.dt = self.nsub * m.opt.timestep
        self.max_steps = int(round(p.episode_seconds / self.dt))

        self.chassis_act = np.array([mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, x) for x in CHASSIS_ACTUATORS], dtype=np.int32)
        self.gimbal_act = np.array([mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, x) for x in GIMBAL_ACTUATORS], dtype=np.int32)
        if (self.chassis_act < 0).any() or (self.gimbal_act < 0).any():
            raise ValueError("Expected 6 chassis and 2 gimbal actuators in full-vehicle MJCF")

        c_jnt = m.actuator_trnid[self.chassis_act, 0]
        g_jnt = m.actuator_trnid[self.gimbal_act, 0]
        self.hq = m.jnt_qposadr[c_jnt]
        self.hv = m.jnt_dofadr[c_jnt]
        self.gq = m.jnt_qposadr[g_jnt]
        self.gv = m.jnt_dofadr[g_jnt]

        # Keep m as the nominal template. A partial reset only changes its own
        # rollout slots, including when switching back to zero randomization.
        self._models = [m] * self.n
        self._wheel_bodies = m.jnt_bodyid[c_jnt[4:]]
        collides = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self._ground_geoms = np.flatnonzero(collides & (m.geom_bodyid == 0))
        self._wheel_geoms = tuple(np.flatnonzero(collides & (m.geom_bodyid == b))
                                  for b in self._wheel_bodies)
        self._friction_geoms = np.concatenate((self._ground_geoms, *self._wheel_geoms))
        self._nom_friction = m.geom_friction[self._friction_geoms, 0].copy()
        self._nom_wheel_dof = np.array([x[self.hv[4:]] for x in
                                        (m.dof_damping, m.dof_frictionloss, m.dof_armature)])

        free = int(np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)[0])
        self.rootq = int(m.jnt_qposadr[free])
        self.rootv = int(m.jnt_dofadr[free])
        self.base_body = int(m.jnt_bodyid[free])
        self.body = self.base_body

        self.chassis_gain = m.actuator_gear[self.chassis_act, 0].copy()
        self.gimbal_gain = m.actuator_gear[self.gimbal_act, 0].copy()
        self.hip_ratio = np.array([p.hip_front_ratio, p.hip_rear_ratio, p.hip_front_ratio, p.hip_rear_ratio], dtype=np.float64)
        self.torque_cap = np.r_[p.hip_limit * self.hip_ratio * p.hip_efficiency, [p.wheel_output_limit, p.wheel_output_limit]]
        self.chassis_lo = m.actuator_ctrlrange[self.chassis_act, 0].copy()
        self.chassis_hi = m.actuator_ctrlrange[self.chassis_act, 1].copy()
        self.gimbal_lo = m.actuator_ctrlrange[self.gimbal_act, 0].copy()
        self.gimbal_hi = m.actuator_ctrlrange[self.gimbal_act, 1].copy()

        # Load stand keyframe and compute spring-matched equilibrium feedforward
        self.key = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "stand")
        if self.key < 0:
            raise ValueError("Missing 'stand' keyframe in full-vehicle MJCF")
        ref = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, ref, self.key)
        mj.mj_forward(m, ref)

        self.nom_hips = ref.qpos[self.hq[:4]].copy()
        self.nom_gimbal = ref.qpos[self.gq[:2]].copy()
        self.z0 = float(ref.qpos[self.rootq + 2])
        self.up0 = up_in_body(ref.qpos[None, self.rootq + 3 : self.rootq + 7])[0]
        self.mass = float(m.body_mass.sum())
        self.initial = np.empty(mj.mj_stateSize(m, self.state_type), dtype=np.float64)
        mj.mj_getState(m, ref, self.initial, self.state_type)

        self.gimbal_ff = np.array(m.key_ctrl[self.key, self.gimbal_act], copy=True) * self.gimbal_gain
        if self.scene.name in ("recovery_0N_springless_v3.xml", "chassis_only_0N_v6.xml"):
            if p.gas_spring_force != 0.0 or m.ntendon:
                raise ValueError("Expected springless v3 model and zero gas spring force")
            ref, tau, _ = springless_equilibrium(m)
            self.nom_hips = ref.qpos[self.hq[:4]].copy()
            mj.mj_getState(m, ref, self.initial, self.state_type)
            self.chassis_ff = np.r_[tau, 0., 0.]
        elif p.gas_spring_force >= 249.0:
            self.chassis_ff = np.array(m.key_ctrl[self.key, self.chassis_act], copy=True) * self.chassis_gain
        else:
            self.chassis_ff = self._solve_equilibrium_ff(p.gas_spring_force)

        self._build_terrain_grid(half_extent=38.0, res=0.05)

        zones_file = self.scene.with_name(self.scene.stem + "_zones.json")
        if zones_file.exists():
            self.zones = json.loads(zones_file.read_text(encoding="utf-8"))
        else:
            self.zones = {"flat": {"center": [0.0, 0.0], "spawn_radius": 1.8, "z_offset": 0.0}}
        req = [z.strip() for z in p.scenes.split(",") if z.strip()]
        self.enabled_zones = [z for z in req if z in self.zones] or ["flat"]

        self.curriculum_level = int(np.clip(p.initial_level, 0, 4))
        self.zone_idx = np.zeros(self.n, dtype=np.int32)
        self.zone_success_ema = np.full(len(ALL_ZONES), 0.5, dtype=np.float64)

        self.state = np.tile(self.initial, (self.n, 1))
        self.age = np.zeros(self.n, dtype=np.int32)
        self.ret = np.zeros(self.n, dtype=np.float64)
        self.last = np.zeros((self.n, 6), dtype=np.float64)
        self.prev_last = np.zeros((self.n, 6), dtype=np.float64)
        self.cmd = np.zeros((self.n, 3), dtype=np.float64)
        self.has_corridor = np.zeros(self.n, dtype=bool)
        self.corridor_origin = np.zeros((self.n, 2), dtype=np.float64)
        self.corridor_yaw = np.zeros(self.n, dtype=np.float64)
        self.corridor_dither = np.zeros(self.n, dtype=np.float64)

        self.gimbal_target = np.zeros((self.n, 2), dtype=np.float64)
        self.retarget_steps = max(15, int(round(p.gimbal_retarget_s / self.dt)))
        self.next_retarget = np.zeros(self.n, dtype=np.int32)

        self.max_obs_delay = max(0, int(p.obs_delay_steps))
        self.max_act_delay = max(0, int(p.action_delay_steps))
        self.obs_delay = np.zeros(self.n, dtype=np.int32)
        self.act_delay = np.zeros(self.n, dtype=np.int32)
        self.frame_dim = 29
        self.obs_hist = np.zeros((self.n, max(1, p.frame_stack) + self.max_obs_delay, self.frame_dim), dtype=np.float32)
        self.act_hist = np.zeros((self.n, self.max_act_delay + 1, 6), dtype=np.float64)

        self.motor_scale = np.ones((self.n, 6), dtype=np.float64)
        self.kp_scale = np.ones((self.n, 4), dtype=np.float64)
        self.kd_scale = np.ones((self.n, 4), dtype=np.float64)
        self.payload_fz = np.zeros(self.n, dtype=np.float64)
        self.com_torque = np.zeros((self.n, 2), dtype=np.float64)
        self.hip_zero_off = np.zeros((self.n, 4), dtype=np.float64)
        self.push_interval_steps = max(10, int(round(p.push_interval_s / self.dt)))
        self.next_push = np.zeros(self.n, dtype=np.int32)
        self.push_force = np.zeros((self.n, 2), dtype=np.float64)

        self.control_spec = int(mj.mjtState.mjSTATE_CTRL) | int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        self.controls = np.zeros((self.n, self.nsub, m.nu + 6 * m.nbody), dtype=np.float64)
        self._last_hip_cap = np.full((self.n, 4), p.hip_limit * p.hip_efficiency, dtype=np.float64)
        self.prev_c_tau = np.tile(self.chassis_ff, (self.n, 1))
        self.obstruct_streak = np.zeros(self.n, dtype=np.int32)
        self.dr_scale: float = (
            0.0
            if (p.curriculum and self.curriculum_level == 0)
            else (0.15 if (p.curriculum and self.curriculum_level == 1) else (0.75 if p.curriculum else 1.0))
        )
        self.spawn_ema = {
            zn: np.full(len(zi["spawn_points"]), 0.5, dtype=np.float64)
            for zn, zi in self.zones.items()
            if "spawn_points" in zi and len(zi["spawn_points"]) > 0
        }
        self.spawn_pt_idx = np.full(self.n, -1, dtype=np.int32)
        self.stall_steps = np.zeros(self.n, dtype=np.int32)
        self.ctbc_ff_scale: float = 0.0
        self.ctbc_pulse_step = np.zeros(self.n, dtype=np.int32)
        self.ctbc_pulse_cd = np.zeros(self.n, dtype=np.int32)

        if p.crouch_start_prob > 0:
            self.crouch_bank = self._build_crouch_bank()
            self.is_crouch_ep = np.zeros(self.n, dtype=bool)
            self.crouch_hip_start = np.tile(self.nom_hips, (self.n, 1))
            self.crouch_z_start = np.full(self.n, self.z0)
            self.crouch_saved_cmd = np.zeros_like(self.cmd)

        self.reset(np.arange(self.n))
        self.obs_dim = self.observe().shape[1]
        self.priv_dim = self.observe_privileged().shape[1]

    def _build_crouch_bank(self) -> np.ndarray:
        """Settle the closed linkages under gravity with unpowered wheels."""
        p, m = self.params, self.m
        d = mj.MjData(m)
        hips = self.chassis_act[:4]
        rq = self.rootq
        bank = []
        for fold in np.linspace(p.crouch_fold_min, p.crouch_fold_max, 5):
            target = self.nom_hips + fold * np.array([-1., 1., -1., 1.])
            for pitch in (-.08, 0., .08):
                mj.mj_resetData(m, d)
                mj.mj_setState(m, d, self.initial, self.state_type)
                d.qpos[rq+3:rq+7] = [math.cos(pitch/2), 0., math.sin(pitch/2), 0.]
                for _ in range(500):
                    tau = 300. * (target - d.qpos[self.hq[:4]]) - 3. * d.qvel[self.hv[:4]]
                    d.ctrl[hips] = np.clip(tau, -24., 24.) / self.chassis_gain[:4]
                    mj.mj_step(m, d)
                d.qvel[:] = 0.
                mj.mj_forward(m, d)
                q = d.qpos
                diff = q[self.hq[:4:2]] - q[self.hq[1:4:2]]
                up = up_in_body(q[None, rq+3:rq+7])[0] @ self.up0
                if not (np.isfinite(q).all() and np.isfinite(d.qacc).all() and d.ncon
                        and .16 <= q[rq+2] <= .28 and up > math.cos(math.radians(25))
                        and np.all((p.hip_diff_min <= diff) & (diff <= p.hip_diff_max))):
                    raise ValueError(f"Invalid settled crouch at {fold=}, {pitch=}, z={q[rq+2]}, {up=}, {diff=}")
                bank.append(q.copy())
        return np.stack(bank)

    def _reset_crouch(self, ids, q_yaw, spawn_xy, footprint_z):
        p, rq = self.params, self.rootq
        mask = (self.zone_idx[ids] == 0) & (self.rng.random(len(ids)) < p.crouch_start_prob)
        self.is_crouch_ep[ids] = mask
        self.crouch_hip_start[ids] = self.nom_hips
        self.crouch_z_start[ids] = self.z0
        self.crouch_saved_cmd[ids] = 0.
        rows = ids[mask]
        if not len(rows):
            return
        q = self.crouch_bank[self.rng.integers(len(self.crouch_bank), size=len(rows))]
        q[:, rq:rq+2] = spawn_xy[mask]
        q[:, rq+2] += footprint_z[mask]
        pitch = self.rng.uniform(-p.crouch_pitch_rand, p.crouch_pitch_rand, len(rows))
        roll = self.rng.uniform(-p.crouch_roll_rand, p.crouch_roll_rand, len(rows))
        cp, sp = np.cos(pitch/2), np.sin(pitch/2)
        cr, sr = np.cos(roll/2), np.sin(roll/2)
        tilt = np.stack((cp*cr, cp*sr, sp*cr, -sp*sr), axis=1)
        rot = slice(rq+3, rq+7)
        # A full roll/pitch sample can lift the opposite wheel by several
        # centimetres. Back off the tilt when floor clearance would require
        # dropping the folded linkage more than 4 mm at episode start.
        d = self.d[0]
        for pose, yaw, delta in zip(q, q_yaw[mask], tilt):
            settled = pose[rot].copy()
            for _ in range(8):
                mj.mju_mulQuat(pose[rot], delta, settled)
                mj.mju_mulQuat(pose[rot], yaw, pose[rot].copy())
                d.qpos[:] = pose
                mj.mj_fwdPosition(self.m, d)
                depth = max((-c.dist for c in d.contact if 0 in self.m.geom_bodyid[c.geom]), default=0.)
                if depth <= .004:
                    break
                delta[0] += 1.
                delta /= np.linalg.norm(delta)
            pose[rq+2] += max(0., depth) + .0001
        self.q[rows] = q
        self.v[rows] = 0.
        self.crouch_hip_start[rows] = q[:, self.hq[:4]]
        self.crouch_z_start[rows] = q[:, rq+2] - self._support_terrain_height(q)
        if p.crouch_hold_cmd_s > 0:
            self.crouch_saved_cmd[rows] = self.cmd[rows]
            self.cmd[rows] = 0.

    def _crouch_progress(self):
        u = np.clip(self.age * self.dt / max(.001, self.params.crouch_ramp_s), 0., 1.)
        return np.where(self.is_crouch_ep, u * u * (3. - 2. * u), 1.)

    def _solve_equilibrium_ff(self, gas_spring_force: float) -> np.ndarray:
        """Compute L/R-symmetrized minimum-norm static standing hip feedforward torques."""
        d_eq = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m, d_eq, self.key)
        mj.mj_forward(self.m, d_eq)

        nom_x = float(d_eq.qpos[self.rootq])
        nom_quat = d_eq.qpos[self.rootq + 3 : self.rootq + 7].copy()
        dt_sim = float(self.m.opt.timestep)
        i_err = np.zeros(4, dtype=np.float64)
        hip_ff = np.zeros(4, dtype=np.float64)
        for _ in range(1000):
            # Hold base orientation and planar position steady while solving leg gravity balance
            d_eq.qpos[self.rootq] = nom_x
            d_eq.qpos[self.rootq + 1] = 0.0
            d_eq.qpos[self.rootq + 3 : self.rootq + 7] = nom_quat
            d_eq.qvel[self.rootv : self.rootv + 2] = 0.0
            d_eq.qvel[self.rootv + 3 : self.rootv + 6] = 0.0

            err = self.nom_hips - d_eq.qpos[self.hq[:4]]
            # Leaky integrator prevents 5-bar null-space windup so torques settle near minimum norm
            i_err = 0.999 * i_err + err * dt_sim
            tau_h = np.clip(220.0 * err + 350.0 * i_err - 12.0 * d_eq.qvel[self.hv[:4]], -self.torque_cap[:4], self.torque_cap[:4])
            tau_g = np.array([
                self.gimbal_ff[0] + 5.5 * (self.nom_gimbal[0] - d_eq.qpos[self.gq[0]]) - 0.45 * d_eq.qvel[self.gv[0]],
                self.gimbal_ff[1] + 14.0 * (self.nom_gimbal[1] - d_eq.qpos[self.gq[1]]) - 0.70 * d_eq.qvel[self.gv[1]],
            ])
            d_eq.ctrl[self.chassis_act] = np.clip(np.r_[tau_h, 0.0, 0.0] / self.chassis_gain, self.chassis_lo, self.chassis_hi)
            d_eq.ctrl[self.gimbal_act] = np.clip(tau_g / self.gimbal_gain, self.gimbal_lo, self.gimbal_hi)
            mj.mj_step(self.m, d_eq)
            hip_ff = tau_h

        # Symmetrize L/R pairs [lf, lr, rf, rr] so passive feed-forward introduces zero yaw/roll bias
        ff_front = 0.5 * (hip_ff[0] + hip_ff[2])
        ff_rear = 0.5 * (hip_ff[1] + hip_ff[3])
        return np.array([ff_front, ff_rear, ff_front, ff_rear, 0.0, 0.0], dtype=np.float64)

    @staticmethod
    def _validate_params(p: FullVehicleDynamics, num_envs: int, threads: int) -> None:
        if not 0 <= p.crouch_start_prob <= 1:
            raise ValueError("Invalid crouch probability")
        if p.crouch_start_prob and not (0 <= p.crouch_fold_min <= p.crouch_fold_max < math.inf
                and all(0 <= v < math.inf for v in (p.crouch_pitch_rand, p.crouch_roll_rand,
                                                    p.crouch_ramp_s, p.crouch_grace_s, p.crouch_hold_cmd_s))):
            raise ValueError("Invalid crouch folds, angles or timing")
        if num_envs <= 0 or threads <= 0:
            raise ValueError("num_envs and threads must be positive")
        if p.hip_limit > 32.0 + 1e-6 or p.hip_speed_limit > 220.0 * 2 * math.pi / 60.0 + 1e-6:
            raise ValueError("Hip caps exceed Xiaomi Tiedan physical maxima (32 N m, 220 rpm)")
        if not p.hip_diff_min < 0 < p.hip_diff_max:
            raise ValueError("Invalid hip differential guard interval")
        if not 0 < p.zero_yaw_threshold < p.turn_yaw_threshold:
            raise ValueError("Expected 0 < zero_yaw_threshold < turn_yaw_threshold")
        if not 0 <= p.wheel_friction_imbalance <= 1:
            raise ValueError("Invalid wheel friction imbalance")
        for lo, hi in ((p.sliding_friction_min, p.sliding_friction_max), *p.wheel_dof_ranges()):
            if not 0 <= lo <= hi < math.inf:
                raise ValueError("Invalid friction or wheel DOF range")

    def _configure_gas_springs(self, force_n: float) -> None:
        f_nom = max(0.0, float(force_n))
        for side in ("left", "right"):
            tid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_TENDON, f"{side}_gas_spring")
            if tid >= 0:
                if f_nom <= 0.0:
                    self.m.tendon_stiffness[tid] = 0.0
                    self.m.tendon_damping[tid] = 0.0
                else:
                    self.m.tendon_stiffness[tid] = 600.0 * (f_nom / 250.0)
                    self.m.tendon_damping[tid] = 12.0

    def _build_terrain_grid(self, half_extent: float = 38.0, res: float = 0.05) -> None:
        import hashlib, os
        self.grid_min = -float(half_extent)
        self.grid_res = float(res)
        n_pts = int(round(2.0 * half_extent / res)) + 1
        self.grid_n = n_pts
        # A single horizontal world plane needs neither raycasts nor a disk LUT.
        world = np.flatnonzero(self.m.geom_bodyid == 0)
        if (len(world) == 1 and self.m.geom_type[world[0]] == mj.mjtGeom.mjGEOM_PLANE
                and not self.m.geom_pos[world[0], 2] and not self.m.geom_quat[world[0], 1:].any()):
            self.terrain_grid = np.zeros((n_pts, n_pts), dtype=np.float32)
            return
        xml_sha = hashlib.sha256(self.scene.read_bytes()).hexdigest()[:12]
        cache_path = self.scene.with_name(f"{self.scene.stem}_static_lut_{n_pts}_{xml_sha}.npy")
        if cache_path.is_file():
            try:
                loaded = np.load(cache_path)
                if loaded.shape == (n_pts, n_pts):
                    self.terrain_grid = loaded
                    return
            except Exception:
                pass
        grid = np.zeros((n_pts, n_pts), dtype=np.float32)
        d_ray = mj.MjData(self.m)
        d_ray.qpos[self.rootq + 2] = -100.0
        mj.mj_forward(self.m, d_ray)
        pnt = np.array([0.0, 0.0, 4.0], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        gg = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        xs = self.grid_min + np.arange(n_pts) * self.grid_res
        for ix, x in enumerate(xs):
            pnt[0] = x
            for iy, y in enumerate(xs):
                pnt[1] = y
                dist = mj.mj_ray(self.m, d_ray, pnt, vec, gg, 1, -1, geomid)
                if dist >= 0.0 and geomid[0] >= 0 and self.m.geom_bodyid[geomid[0]] == 0:
                    grid[ix, iy] = max(0.0, 4.0 - dist)
                else:
                    grid[ix, iy] = 0.0
        try:
            tmp = cache_path.with_name(f".tmp_{os.getpid()}_{cache_path.name}")
            np.save(tmp, grid)
            os.replace(tmp, cache_path)
        except Exception:
            pass
        self.terrain_grid = grid

    def _terrain_height_approx(self, xy: np.ndarray, zone_ids: np.ndarray | None = None) -> np.ndarray:
        fx = np.clip((xy[:, 0] - self.grid_min) / self.grid_res, 0.0, self.grid_n - 1.001)
        fy = np.clip((xy[:, 1] - self.grid_min) / self.grid_res, 0.0, self.grid_n - 1.001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        tx = fx - ix
        ty = fy - iy
        g = self.terrain_grid
        z00 = g[ix, iy]
        z10 = g[ix + 1, iy]
        z01 = g[ix, iy + 1]
        z11 = g[ix + 1, iy + 1]
        return ((1.0 - tx) * ((1.0 - ty) * z00 + ty * z01) + tx * ((1.0 - ty) * z10 + ty * z11)).astype(np.float64)

    def _support_terrain_heights(self, q_slice: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rq = self.rootq
        xy_c = q_slice[:, rq : rq + 2]
        yaw_c = quat_yaw(q_slice[:, rq + 3 : rq + 7])
        sx = -np.sin(yaw_c) * 0.20
        sy = np.cos(yaw_c) * 0.20
        xy_l = np.stack((xy_c[:, 0] + sx, xy_c[:, 1] + sy), axis=1)
        xy_r = np.stack((xy_c[:, 0] - sx, xy_c[:, 1] - sy), axis=1)
        zc = self._terrain_height_approx(xy_c)
        zl = self._terrain_height_approx(xy_l)
        zr = self._terrain_height_approx(xy_r)
        return 0.40 * zc + 0.30 * zl + 0.30 * zr, zl, zr

    def _support_terrain_height(self, q_slice: np.ndarray) -> np.ndarray:
        return self._support_terrain_heights(q_slice)[0]

    def _update_corridor_steering(self, ids: np.ndarray | None = None) -> None:
        if ids is None:
            if not self.has_corridor.any():
                return
            idx = np.flatnonzero(self.has_corridor)
        else:
            sub = self.has_corridor[ids]
            if not sub.any():
                return
            idx = ids[sub]
        rq = self.rootq
        dx = self.q[idx, rq] - self.corridor_origin[idx, 0]
        dy = self.q[idx, rq + 1] - self.corridor_origin[idx, 1]
        ny = self.corridor_yaw[idx]
        e_lat = -dx * np.sin(ny) + dy * np.cos(ny)
        cur_yaw = quat_yaw(self.q[idx, rq + 3 : rq + 7])
        e_yaw = wrap_pi(ny - cur_yaw)
        self.cmd[idx, 1] = np.clip(
            1.35 * e_yaw + 0.75 * np.arctan2(-e_lat, 1.15) + self.corridor_dither[idx],
            -0.65,
            0.65,
        )

    @property
    def q(self) -> np.ndarray:
        return self.state[:, 1 : 1 + self.m.nq]

    @property
    def v(self) -> np.ndarray:
        return self.state[:, 1 + self.m.nq : 1 + self.m.nq + self.m.nv]

    def set_curriculum_level(self, level: int) -> None:
        self.curriculum_level = int(np.clip(level, 0, 4))

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.0))

    def set_ctbc_ff_scale(self, scale: float) -> None:
        self.ctbc_ff_scale = float(np.clip(scale, 0.0, 1.0))

    def _sample_zones(self, count: int) -> np.ndarray:
        if not self.params.curriculum:
            choices = [ALL_ZONES.index(z) for z in self.enabled_zones]
            return self.rng.choice(choices, size=count)
        lvl = self.curriculum_level
        if lvl <= 1:
            weights_map = {"flat": 1.0}
        elif lvl == 2:
            weights_map = {"flat": 0.45, "slopes": 0.55}
        elif lvl == 3:
            weights_map = {"flat": 0.18, "slopes": 0.34, "steps": 0.48}
        else:
            weights_map = {"flat": 0.10, "slopes": 0.20, "steps": 0.42, "rough": 0.08, "mixed": 0.20}
        avail = [ALL_ZONES.index(z) for z in weights_map if z in self.enabled_zones]
        if not avail:
            avail = [ALL_ZONES.index(z) for z in self.enabled_zones]
            return self.rng.choice(avail, size=count)
        probs = np.array(
            [weights_map[ALL_ZONES[idx]] * (1.35 - 0.70 * self.zone_success_ema[idx]) for idx in avail],
            dtype=np.float64,
        )
        probs /= probs.sum()
        if lvl >= 2 and 0 in avail and len(avail) > 1:
            fi = avail.index(0)
            min_flat = 0.20 if lvl == 2 else (0.16 if lvl == 3 else 0.12)
            if probs[fi] < min_flat:
                other_sum = probs.sum() - probs[fi]
                if other_sum > 1e-12:
                    probs *= (1.0 - min_flat) / other_sum
                    probs[fi] = min_flat
        return self.rng.choice(avail, size=count, p=probs)

    def _sample_commands(self, ids: np.ndarray) -> None:
        n = len(ids)
        lvl = self.curriculum_level if self.params.curriculum else 4
        vx_s = 0.35 if lvl == 0 else (0.80 if lvl == 1 else 1.0)
        wz_s = 0.40 if lvl == 0 else (0.90 if lvl == 1 else 1.0)
        h_s = 0.0 if lvl == 0 else (0.75 if lvl == 1 else 1.0)

        vx = self.rng.uniform(-self.params.cmd_vx_max * vx_s, self.params.cmd_vx_max * vx_s, size=n)
        wz = self.rng.uniform(-self.params.cmd_wz_max * wz_s, self.params.cmd_wz_max * wz_s, size=n)
        dh = self.rng.uniform(-self.params.cmd_height_span * h_s, self.params.cmd_height_span * h_s, size=n)

        z_sub = self.zone_idx[ids]
        is_flat = z_sub == 0
        zero_mask = is_flat & (self.rng.random(n) < self.params.zero_cmd_prob)
        vx[zero_mask] = 0.0
        wz[zero_mask] = 0.0

        is_slopes = z_sub == 1
        if is_slopes.any():
            vx[is_slopes] = self.rng.uniform(0.35, min(0.88, self.params.cmd_vx_max * vx_s), size=int(is_slopes.sum()))
            dh[is_slopes] *= 0.50

        is_steps = z_sub == 2
        if is_steps.any():
            vx[is_steps] = self.rng.uniform(0.32, min(0.80, self.params.cmd_vx_max * vx_s), size=int(is_steps.sum()))
            dh[is_steps] = self.rng.uniform(-0.02, 0.04, size=int(is_steps.sum()))

        is_rough = z_sub == 3
        if is_rough.any():
            vx[is_rough] = self.rng.uniform(0.30, min(1.00, self.params.cmd_vx_max * vx_s), size=int(is_rough.sum()))
            wz[is_rough] *= 0.55

        is_mixed = z_sub == 4
        if is_mixed.any():
            vx[is_mixed] = self.rng.uniform(0.34, min(0.85, self.params.cmd_vx_max * vx_s), size=int(is_mixed.sum()))
            wz[is_mixed] *= 0.45
            dh[is_mixed] *= 0.60
        self.cmd[ids] = np.stack((vx, wz, dh), axis=1)

    def _sample_gimbal_targets(self, ids: np.ndarray) -> None:
        n = len(ids)
        if not n:
            return
        lvl = self.curriculum_level if self.params.curriculum else 4
        base_yaw = quat_yaw(self.q[ids, self.rootq + 3 : self.rootq + 7])
        if not self.params.gimbal_active:
            self.gimbal_target[ids, 0] = base_yaw
            self.gimbal_target[ids, 1] = 0.0
            return
        yaw_span = 0.45 if lvl == 0 else math.pi
        pitch_span = 0.14 if lvl == 0 else 0.32
        self.gimbal_target[ids, 0] = wrap_pi(base_yaw + self.rng.uniform(-yaw_span, yaw_span, size=n))
        self.gimbal_target[ids, 1] = self.rng.uniform(-0.26 * (pitch_span / 0.32), pitch_span, size=n)
        self.next_retarget[ids] = self.age[ids] + self.rng.integers(max(10, self.retarget_steps // 2), self.retarget_steps + 1, size=n)

    def _reset_wheel_dynamics(self, ids: np.ndarray) -> None:
        s, p = self.dr_scale, self.params
        if s == 0.0:
            for i in ids:
                self._models[i] = self.m
            return

        n = len(ids)
        lo, hi = p.sliding_friction_min, p.sliding_friction_max
        base = self.rng.uniform(lo, hi, n)
        # Equal and opposite offsets keep the axle mean at the ground value.
        span = np.minimum(base * p.wheel_friction_imbalance, np.minimum(base - lo, hi - base))
        offset = self.rng.uniform(-span, span)
        targets = np.broadcast_to(base[:, None], (n, len(self._friction_geoms))).copy()
        start = len(self._ground_geoms)
        for sign, geoms in zip((1, -1), self._wheel_geoms):
            targets[:, start:start + len(geoms)] += sign * offset[:, None]
            start += len(geoms)
        friction = (1 - s) * self._nom_friction + s * targets
        ranges = np.array(p.wheel_dof_ranges())
        factors = self.rng.uniform(ranges[:, :1], ranges[:, 1:], (n, 3, 2))
        dofs = self._nom_wheel_dof * (1 + s * (factors - 1))
        wheel = self.hv[4:]
        for row, i in enumerate(ids):
            m = self._models[i]
            if m is self.m:
                m = self._models[i] = copy(self.m)
                # At equal priority MuJoCo takes max(floor, tire), masking the
                # lower-friction side. Use the tire coefficient at each contact.
                for geoms in self._wheel_geoms:
                    m.geom_priority[geoms] = self.m.geom_priority.max() + 1
            m.geom_friction[self._friction_geoms, 0] = friction[row]
            m.dof_damping[wheel], m.dof_frictionloss[wheel], m.dof_armature[wheel] = dofs[row]
            mj.mj_setConst(m, self.d[0])  # refresh derived inertia after armature changes

    def reset(self, ids: np.ndarray) -> None:
        n = len(ids)
        if not n:
            return
        self._reset_wheel_dynamics(ids)
        self.state[ids] = self.initial
        self.age[ids] = 0
        self.ret[ids] = 0.0
        self.last[ids] = 0.0
        self.prev_last[ids] = 0.0
        self.prev_c_tau[ids] = self.chassis_ff
        self.obstruct_streak[ids] = 0
        self.spawn_pt_idx[ids] = -1
        self.stall_steps[ids] = 0
        self.ctbc_pulse_step[ids] = 0
        self.ctbc_pulse_cd[ids] = 0

        z_ids = self._sample_zones(n)
        self.zone_idx[ids] = z_ids

        rq, rv = self.rootq, self.rootv
        spawn_xy = np.zeros((n, 2), dtype=np.float64)
        yaw = self.rng.uniform(-math.pi, math.pi, size=n)
        has_cor = np.zeros(n, dtype=bool)
        cor_orig = np.zeros((n, 2), dtype=np.float64)
        cor_yaw = np.zeros(n, dtype=np.float64)
        for i, zid in enumerate(z_ids):
            zname = ALL_ZONES[zid]
            zinfo = self.zones.get(zname, self.zones["flat"])
            if "spawn_points" in zinfo and len(zinfo["spawn_points"]) > 0:
                pts = zinfo["spawn_points"]
                if self.params.curriculum and zname in self.spawn_ema:
                    ema = self.spawn_ema[zname]
                    w = 0.20 + 0.80 * (4.0 * ema * (1.0 - ema)) + 0.60 * (1.0 - ema)
                    sp_idx = int(self.rng.choice(len(pts), p=w / w.sum()))
                else:
                    sp_idx = int(self.rng.integers(0, len(pts)))
                self.spawn_pt_idx[ids[i]] = sp_idx
                pt = pts[sp_idx]
                spawn_xy[i, 0] = pt[0] + self.rng.uniform(-0.18, 0.18)
                spawn_xy[i, 1] = pt[1] + self.rng.uniform(-0.18, 0.18)
                nom_yaw = float(pt[3]) if len(pt) >= 4 else 0.0
                has_cor[i] = True
                cor_orig[i, 0] = float(pt[0])
                cor_orig[i, 1] = float(pt[1])
                cor_yaw[i] = nom_yaw
                if zname in ("slopes", "steps"):
                    yaw[i] = wrap_pi(np.array([nom_yaw + self.rng.uniform(-0.15, 0.15)]))[0]
                elif zname == "mixed":
                    yaw[i] = wrap_pi(np.array([nom_yaw + self.rng.uniform(-0.20, 0.20)]))[0]
            else:
                cx, cy = zinfo.get("center", [0.0, 0.0])
                rad = zinfo.get("spawn_radius", 1.6)
                spawn_xy[i, 0] = cx + self.rng.uniform(-rad, rad)
                spawn_xy[i, 1] = cy + self.rng.uniform(-rad, rad)
        self.has_corridor[ids] = has_cor
        self.corridor_origin[ids] = cor_orig
        self.corridor_yaw[ids] = cor_yaw
        self.corridor_dither[ids] = self.rng.uniform(-0.08, 0.08, size=n)

        cy_w, sy_w = np.cos(yaw), np.sin(yaw)
        footprint_z = self._terrain_height_approx(spawn_xy)
        for bx, by in ((-0.07, -0.21), (-0.07, 0.21), (0.07, -0.21), (0.07, 0.21)):
            wx = spawn_xy[:, 0] + cy_w * bx - sy_w * by
            wy = spawn_xy[:, 1] + sy_w * bx + cy_w * by
            footprint_z = np.maximum(footprint_z, self._terrain_height_approx(np.stack((wx, wy), axis=1)))

        self.q[ids, rq : rq + 2] = spawn_xy
        self.q[ids, rq + 2] = self.z0 + footprint_z + 0.004

        pitch, roll = self.rng.uniform(-self.params.tilt_noise, self.params.tilt_noise, size=(2, n))
        cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
        cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
        cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
        q_yaw = np.stack((cy, np.zeros(n), np.zeros(n), sy), axis=1)
        q_tilt = np.stack((cp * cr, cp * sr, sp * cr, -sp * sr), axis=1)
        self.q[ids, rq + 3 : rq + 7] = multiply_quat(q_yaw, multiply_quat(q_tilt, self.q[ids, rq + 3 : rq + 7]))

        lvl = self.curriculum_level if self.params.curriculum else 4
        if self.params.gimbal_active:
            y_init_span = 0.25 if lvl == 0 else math.pi
            self.q[ids, self.gq[0]] = self.rng.uniform(-y_init_span, y_init_span, size=n)
            self.q[ids, self.gq[1]] = self.rng.uniform(-0.15, 0.20, size=n)

        self.v[ids, rv : rv + 2] += self.rng.uniform(-0.05, 0.05, size=(n, 2))
        self.v[ids, rv + 3 : rv + 5] += self.rng.uniform(-0.06, 0.06, size=(n, 2))

        ms = self.params.motor_strength_rand
        self.motor_scale[ids] = self.rng.uniform(1.0 - ms, 1.0 + ms, size=(n, 6))
        pr = self.params.pd_rand
        self.kp_scale[ids] = self.rng.uniform(1.0 - pr, 1.0 + pr, size=(n, 4))
        self.kd_scale[ids] = self.rng.uniform(1.0 - pr, 1.0 + pr, size=(n, 4))
        self.payload_fz[ids] = self.rng.uniform(-self.params.payload_mass_rand, self.params.payload_mass_rand, size=n) * (-9.81)
        if self.params.curriculum and self.dr_scale > 0.0:
            com_lim = self.params.com_offset_rand * self.dr_scale
            hip_lim = self.params.hip_zero_rand * self.dr_scale
            dx = self.rng.uniform(-com_lim, com_lim, size=n)
            dy = self.rng.uniform(-com_lim, com_lim, size=n)
            self.com_torque[ids] = np.stack((self.mass * 9.81 * dy, -self.mass * 9.81 * dx), axis=1)
            self.hip_zero_off[ids] = self.rng.uniform(-hip_lim, hip_lim, size=(n, 4))
        else:
            self.com_torque[ids] = 0.0
            self.hip_zero_off[ids] = 0.0

        if self.params.delay_jitter:
            self.obs_delay[ids] = self.rng.integers(0, self.max_obs_delay + 1, size=n)
            self.act_delay[ids] = self.rng.integers(0, self.max_act_delay + 1, size=n)
        else:
            self.obs_delay[ids] = self.max_obs_delay
            self.act_delay[ids] = self.max_act_delay

        self.next_push[ids] = self.rng.integers(max(4, self.push_interval_steps // 2), self.push_interval_steps + 1, size=n)
        self._sample_commands(ids)
        self._update_corridor_steering(ids)
        self._sample_gimbal_targets(ids)

        if self.params.crouch_start_prob > 0:
            self._reset_crouch(ids, q_yaw, spawn_xy, footprint_z)

        raw_frame = self._compute_raw_frame(ids)
        self.obs_hist[ids] = raw_frame[:, None, :]
        self.act_hist[ids] = 0.0

    def _compute_raw_frame(self, ids: np.ndarray | None = None) -> np.ndarray:
        sl = slice(None) if ids is None else ids
        rq, rv = self.rootq, self.rootv
        q = self.q[sl]
        v = self.v[sl]
        n = len(q)
        p = self.params

        up = up_in_body(q[:, rq + 3 : rq + 7]) + self.rng.normal(0.0, p.obs_noise_up, size=(n, 3))
        ang = world_to_body(q[:, rq + 3 : rq + 7], v[:, rv + 3 : rv + 6]) + self.rng.normal(0.0, p.obs_noise_gyro, size=(n, 3))
        hq_n = (q[:, self.hq[:4]] - self.nom_hips - self.hip_zero_off[sl]) + self.rng.normal(0.0, p.obs_noise_joint, size=(n, 4))
        hv_n = v[:, self.hv[:4]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 4))
        wv_n = v[:, self.hv[4:]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 2))

        q_yaw = q[:, self.gq[0]] + self.rng.normal(0.0, 0.01, size=n)
        q_pit = q[:, self.gq[1]] + self.rng.normal(0.0, 0.01, size=n)
        dq_yaw = v[:, self.gv[0]] + self.rng.normal(0.0, 0.05, size=n)
        gimbal_obs = np.stack((np.sin(q_yaw), np.cos(q_yaw), q_pit * 2.0, dq_yaw * 0.20), axis=1)

        cmd_scaled = np.stack((self.cmd[sl, 0], self.cmd[sl, 1] * 0.5, self.cmd[sl, 2] * 10.0), axis=1)
        frame = np.concatenate(
            (ang * 0.25, up, cmd_scaled, hq_n, hv_n * 0.12, wv_n * 0.05, gimbal_obs, self.last[sl]),
            axis=1,
        )
        return np.clip(np.nan_to_num(frame), -20.0, 20.0).astype(np.float32)

    def observe(self) -> np.ndarray:
        k = max(1, self.params.frame_stack)
        if k == 1 and self.max_obs_delay == 0:
            return self.obs_hist[:, -1, :]
        idx = np.arange(self.n)[:, None]
        end = self.obs_hist.shape[1] - self.obs_delay[:, None]
        offsets = np.arange(-k, 0)[None, :]
        return self.obs_hist[idx, end + offsets].reshape(self.n, k * self.frame_dim)

    def observe_privileged(self) -> np.ndarray:
        rq, rv = self.rootq, self.rootv
        q, v = self.q, self.v
        lin_vel_b = world_to_body(q[:, rq + 3 : rq + 7], v[:, rv : rv + 3])
        z_terr = self._support_terrain_height(q)
        z_err = (q[:, rq + 2] - (self.z0 + self.cmd[:, 2] + z_terr))[:, None]
        yaw_world = quat_yaw(q[:, rq + 3 : rq + 7]) + q[:, self.gq[0]]
        g_err = np.stack((wrap_pi(self.gimbal_target[:, 0] - yaw_world), v[:, self.gv[1]] * 0.2), axis=1)
        zone_oh = np.eye(len(ALL_ZONES), dtype=np.float32)[self.zone_idx]
        return np.concatenate((self.observe(), lin_vel_b.astype(np.float32), z_err.astype(np.float32), g_err.astype(np.float32), zone_oh), axis=1)

    def _chassis_motor_torques(self, a: np.ndarray) -> np.ndarray:
        q, v = self.q, self.v
        p = self.params
        q_ref = self.nom_hips
        if p.crouch_start_prob > 0:
            s = self._crouch_progress()[:, None]
            q_ref = (1. - s) * self.crouch_hip_start + s * self.nom_hips
        target = q_ref + self.hip_zero_off + p.hip_span * a[:, :4]
        pair_mid = 0.5 * (target[:, 0::2] + target[:, 1::2])
        pair_diff = np.clip(target[:, 0::2] - target[:, 1::2], p.hip_diff_min, p.hip_diff_max)
        target = np.stack((pair_mid + 0.5 * pair_diff, pair_mid - 0.5 * pair_diff), axis=2).reshape(-1, 4)

        hip_kp = p.hip_kp * self.kp_scale
        hip_kd = p.hip_kd * self.kd_scale
        if p.gas_spring_force <= 0.0:
            ff_scale = np.clip(1.0 - 2.4 * self.cmd[:, 2], 0.70, 1.30)[:, None]
            hip_ff = self.chassis_ff[:4] * ff_scale
            if p.crouch_start_prob > 0:
                hip_ff *= .35 + .65 * s
        else:
            hip_ff = self.chassis_ff[:4]
        if p.crouch_start_prob > 0:
            # Reflected inertia falls with the leg folded. At 50 Hz the full
            # standing derivative gain excites alternating torque saturation.
            hip_kd *= .24 + .76 * s**3
        hip_tau = hip_ff + hip_kp * (target - q[:, self.hq[:4]]) - hip_kd * v[:, self.hv[:4]]
        hip_motor_w = np.abs(v[:, self.hv[:4]]) / self.hip_ratio
        hip_cap = p.hip_limit * self.hip_ratio * p.hip_efficiency * self.motor_scale[:, :4] * np.clip(1.0 - hip_motor_w / p.hip_speed_limit, 0.0, 1.0)
        if p.crouch_start_prob > 0:
            # A large residual from the walking policy could otherwise undo
            # the smooth reference on the very first frame. Limit the lift
            # to 5 -> 19 Nm, returning to the speed-dependent cap at stand.
            time_frac = self.age[:, None] * self.dt / max(.001, p.crouch_ramp_s)
            lift_cap = 5. + 14. * np.minimum(time_frac / .18, 1.)
            release = np.maximum(10. * s - 9., 0.)
            hip_cap -= (1. - release) * np.maximum(hip_cap - lift_cap, 0.)
        self._last_hip_cap = np.maximum(hip_cap, 1e-3)
        hip_tau = np.clip(hip_tau, -hip_cap, hip_cap)

        wheel_cmd = p.wheel_output_limit * self.motor_scale[:, 4:] * a[:, 4:]
        if p.crouch_start_prob > 0:
            # Balance the inverted pendulum as the support point moves. Use
            # only IMU and encoders, fading out over the final 200 ms of grace.
            fade = self.is_crouch_ep * np.clip((p.crouch_grace_s - self.age * self.dt) / .2, 0., 1.)
            pitch_sin = -up_in_body(q[:, self.rootq+3:self.rootq+7])[:, 0]
            pitch_err = pitch_sin - .06 * (1. - s[:, 0])
            assist = 18. * pitch_err + .55 * v[:, self.rootv+4] + .06 * v[:, self.hv[4:]].mean(1)
            wheel_cmd += (fade * assist)[:, None] * self.motor_scale[:, 4:]
        wheel_cap = np.minimum(p.wheel_output_limit, p.wheel_rotor_limit * p.wheel_ratio * p.wheel_efficiency) * np.clip(
            1.0 - np.abs(v[:, self.hv[4:]]) / p.wheel_no_load_speed, 0.0, 1.0
        )
        wheel_tau = np.clip(wheel_cmd, -wheel_cap, wheel_cap)
        return np.concatenate((hip_tau, wheel_tau), axis=1)

    def _gimbal_motor_torques(self) -> np.ndarray:
        q, v = self.q, self.v
        p = self.params
        base_yaw = quat_yaw(q[:, self.rootq + 3 : self.rootq + 7])
        base_wz = v[:, self.rootv + 5]
        yaw_world = base_yaw + q[:, self.gq[0]]
        yaw_err = wrap_pi(self.gimbal_target[:, 0] - yaw_world)
        yaw_tau = self.gimbal_ff[0] + p.yaw_kp * yaw_err - p.yaw_kd * (v[:, self.gv[0]] + 0.7 * base_wz)
        yaw_tau = np.clip(yaw_tau, -p.yaw_limit, p.yaw_limit)

        pit_err = self.gimbal_target[:, 1] - q[:, self.gq[1]]
        pit_tau = self.gimbal_ff[1] + p.pitch_kp * pit_err - p.pitch_kd * v[:, self.gv[1]]
        pit_tau = np.clip(pit_tau, -p.pitch_limit, p.pitch_limit)
        return np.stack((yaw_tau, pit_tau), axis=1)

    def _wheel_stagger(self, ids: np.ndarray) -> np.ndarray:
        # Rollout reuses data per thread, so recompute final kinematics for
        # each selected state. The first rotation column is chassis +X in world.
        d = self.d[0]
        left, right = self._wheel_bodies
        dx = np.empty(len(ids))
        q = self.q
        for row, i in enumerate(ids):
            d.qpos[:] = q[i]
            mj.mj_kinematics(self.m, d)
            dx[row] = (d.xpos[left] - d.xpos[right]) @ d.xmat[self.base_body, ::3]
        return dx

    def _straight_penalty(self, climbing, cambered, wz, wheel_tau):
        p = self.params
        turn = np.abs(self.cmd[:, 1])
        straight = turn < p.zero_yaw_threshold
        relaxed = climbing | cambered | (self.zone_idx == 2)
        flat = (self.zone_idx == 0) & ~relaxed
        # Smoothstep from full alignment at the straight threshold to zero
        # at the turn threshold, preserving the weak complex-terrain term.
        t = np.clip((p.turn_yaw_threshold - turn) / (p.turn_yaw_threshold - p.zero_yaw_threshold), 0, 1)
        align = flat * t**2 * (3 - 2 * t)
        asym_w = np.where(self.zone_idx == 0, p.hip_asym_flat_weight * align,
                          np.where(relaxed, 0.0, p.hip_asym_complex_weight))
        hip_asym = ((self.q[:, self.hq[:2]] - self.q[:, self.hq[2:4]]) ** 2).mean(1)
        penalty = asym_w * hip_asym
        ids = np.flatnonzero(align)
        penalty[ids] += p.wheel_x_asym_weight * align[ids] * self._wheel_stagger(ids)**2
        penalty += p.zero_yaw_weight * straight * wz**2
        penalty += p.wheel_couple_weight * (flat & straight) * (wheel_tau[:, 0] - wheel_tau[:, 1])**2
        return penalty

    def step(self, action: np.ndarray):
        a_raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.act_hist[:, :-1] = self.act_hist[:, 1:]
        self.act_hist[:, -1] = a_raw
        idx = np.arange(self.n)
        a_exec = self.act_hist[idx, self.act_hist.shape[1] - 1 - self.act_delay]

        retarget = self.age >= self.next_retarget
        if retarget.any():
            self._sample_gimbal_targets(np.flatnonzero(retarget))

        if self.params.curriculum and self.ctbc_ff_scale > 1e-4:
            self.ctbc_pulse_cd = np.maximum(0, self.ctbc_pulse_cd - 1)
            is_step_or_mix_pre = (self.zone_idx == 2) | (self.zone_idx == 4)
            trig = is_step_or_mix_pre & (self.obstruct_streak >= 3) & (self.ctbc_pulse_step == 0) & (self.ctbc_pulse_cd == 0)
            self.ctbc_pulse_step = np.where(trig, 1, self.ctbc_pulse_step)
            act_m = self.ctbc_pulse_step > 0
            if act_m.any():
                a_exec = a_exec.copy()
                k = self.ctbc_pulse_step.astype(np.float64)
                d_sgn = np.where(self.cmd[:, 0] < -0.1, -1.0, 1.0)
                p1 = (self.ctbc_pulse_step >= 1) & (self.ctbc_pulse_step <= 6)
                p2 = (self.ctbc_pulse_step >= 7) & (self.ctbc_pulse_step <= 11)
                p3 = (self.ctbc_pulse_step >= 12) & (self.ctbc_pulse_step <= 21)
                s1 = np.sin(math.pi * k / 7.0)
                s2 = np.sin(math.pi * (k - 6.0) / 6.0)
                s3 = np.sin(math.pi * (k - 11.0) / 11.0)
                ff_f = np.where(p1, -0.45 * s1, np.where(p2, 0.55 * s2, np.where(p3, (-0.75 - 0.12 * d_sgn) * s3, 0.0)))
                ff_r = np.where(p1, 0.45 * s1, np.where(p2, -0.55 * s2, np.where(p3, (0.75 - 0.12 * d_sgn) * s3, 0.0)))
                ff_hips = np.stack((ff_f, ff_r, ff_f, ff_r), axis=1) * self.ctbc_ff_scale
                a_exec[:, :4] = np.clip(a_exec[:, :4] + ff_hips, -1.0, 1.0)
                done_pulse = self.ctbc_pulse_step >= 21
                self.ctbc_pulse_step = np.where(done_pulse, 0, np.where(act_m, self.ctbc_pulse_step + 1, 0))
                self.ctbc_pulse_cd = np.where(done_pulse, 35, self.ctbc_pulse_cd)

        c_tau = self._chassis_motor_torques(a_exec)
        g_tau = self._gimbal_motor_torques()
        c_ctrl = np.clip(c_tau / self.chassis_gain, self.chassis_lo, self.chassis_hi)
        g_ctrl = np.clip(g_tau / self.gimbal_gain, self.gimbal_lo, self.gimbal_hi)

        self.controls.fill(0.0)
        self.controls[:, :, self.chassis_act] = c_ctrl[:, None, :]
        self.controls[:, :, self.gimbal_act] = g_ctrl[:, None, :]

        off = self.m.nu + 6 * self.base_body
        self.controls[:, :, off + 2] = self.payload_fz[:, None]
        self.controls[:, :, off + 3 : off + 5] = self.com_torque[:, None, :]

        push = self.age == self.next_push
        self.push_force.fill(0.0)
        if push.any():
            ang = self.rng.uniform(0.0, 2.0 * math.pi, size=int(push.sum()))
            if self.params.curriculum:
                lvl_s = 0.4 + 3.1 * float(self.dr_scale)
            else:
                lvl_s = 1.0
            f_mag = self.params.push_impulse * lvl_s * self.mass / self.dt
            self.push_force[push] = np.stack((np.cos(ang) * f_mag, np.sin(ang) * f_mag), axis=1)
            self.controls[push, :, off : off + 2] = self.push_force[push, None, :]
            self.next_push[push] = self.age[push] + self.rng.integers(max(5, self.push_interval_steps // 2), self.push_interval_steps + 1, size=int(push.sum()))

        old_time = self.state[:, 0].copy()
        states, _ = self.pool.rollout(self._models, self.d, self.state, self.controls, control_spec=self.control_spec)
        self.state = np.ascontiguousarray(states[:, -1])

        actual_diff = states[:, :, 1 + self.hq[:4:2]] - states[:, :, 1 + self.hq[1:4:2]]
        guard_exc = np.maximum(actual_diff - self.params.hip_diff_max, self.params.hip_diff_min - actual_diff)
        max_exc = np.maximum(guard_exc.max(axis=(1, 2)), 0.0)
        crossed_guard = max_exc >= self.params.hip_diff_abort_margin
        soft_margin = 0.15
        soft_exc = np.maximum(
            actual_diff - (self.params.hip_diff_max - soft_margin),
            (self.params.hip_diff_min + soft_margin) - actual_diff,
        )
        max_soft_exc = np.maximum(soft_exc.max(axis=(1, 2)), 0.0)
        soft_guard_pen = 0.08 * ((max_soft_exc / soft_margin) ** 2)

        self.age += 1
        self._update_corridor_steering()
        p = self.params
        if p.crouch_start_prob > 0:
            held = self.is_crouch_ep & (self.age * self.dt < p.crouch_hold_cmd_s)
            release = self.is_crouch_ep & ~held & ((self.age - 1) * self.dt < p.crouch_hold_cmd_s)
            self.cmd[held] = 0.
            self.cmd[release] = self.crouch_saved_cmd[release]
            self.crouch_saved_cmd[release] = 0.
        rq, rv = self.rootq, self.rootv
        quat = self.q[:, rq + 3 : rq + 7]
        upright = np.clip((up_in_body(quat) * self.up0).sum(1), -1.0, 1.0)
        lin_vel_b = world_to_body(quat, self.v[:, rv : rv + 3])
        # MuJoCo free-joint angular velocity is already in the body frame.
        ang_vel_b = self.v[:, rv + 3 : rv + 6]

        z = self.q[:, rq + 2]
        z_terr, zl, zr = self._support_terrain_heights(self.q)
        z_rel = z - z_terr
        z_target_raw = self.z0 + self.cmd[:, 2] + z_terr

        yaw_c = quat_yaw(quat)
        fwd_xy = np.stack((np.cos(yaw_c), np.sin(yaw_c)), axis=1)
        dir_sgn = np.where(self.cmd[:, 0] < -0.1, -1.0, 1.0)[:, None]
        xy_c = self.q[:, rq : rq + 2]
        z_ahead = np.maximum(
            self._terrain_height_approx(xy_c + 0.10 * dir_sgn * fwd_xy),
            self._terrain_height_approx(xy_c + 0.18 * dir_sgn * fwd_xy),
        )
        step_ahead = np.maximum(0.0, z_ahead - z_terr)
        slope_grad_x = np.clip(
            (self._terrain_height_approx(xy_c + 0.15 * fwd_xy) - self._terrain_height_approx(xy_c - 0.15 * fwd_xy)) / 0.30,
            -0.40,
            0.40,
        )

        is_complex = self.zone_idx > 0
        is_step_or_mix = (self.zone_idx == 2) | (self.zone_idx == 4)
        is_slope_or_mix = (self.zone_idx == 1) | (self.zone_idx == 4)
        v_slope = (lin_vel_b[:, 0] + lin_vel_b[:, 2] * slope_grad_x) / np.sqrt(1.0 + slope_grad_x ** 2)
        vx_eff = np.where(is_slope_or_mix, v_slope, lin_vel_b[:, 0])

        vx_err2 = (vx_eff - self.cmd[:, 0]) ** 2
        vy_err2 = lin_vel_b[:, 1] ** 2
        wz = ang_vel_b[:, 2]
        wz_err2 = (wz - self.cmd[:, 1]) ** 2
        z_terr_ref = np.where(is_step_or_mix, np.maximum(z_terr, 0.5 * (z_terr + z_ahead)), z_terr)
        z_target_rew = self.z0 + self.cmd[:, 2] + z_terr_ref
        if p.crouch_start_prob > 0:
            s = self._crouch_progress()
            z_target_rew = (1. - s) * (self.crouch_z_start + z_terr_ref) + s * z_target_rew
        h_tol = np.where(is_step_or_mix, 0.024, np.where(self.zone_idx == 1, 0.016, 0.0))
        h_err2 = np.maximum(0.0, np.abs(z - z_target_rew) - h_tol) ** 2

        blocked_now = (
            is_step_or_mix
            & (np.abs(self.cmd[:, 0]) > 0.20)
            & (step_ahead > 0.018)
            & (np.sign(self.cmd[:, 0]) * lin_vel_b[:, 0] < 0.45 * np.abs(self.cmd[:, 0]))
        )
        self.obstruct_streak = np.where(blocked_now, self.obstruct_streak + 1, 0)
        climbing = (blocked_now | (self.obstruct_streak >= 2)) & (self.obstruct_streak <= 25)

        is_stalled_step = is_step_or_mix & (np.abs(self.cmd[:, 0]) > 0.25) & (np.sign(self.cmd[:, 0]) * lin_vel_b[:, 0] < 0.12)
        self.stall_steps = np.where(is_stalled_step, self.stall_steps + 1, np.maximum(0, self.stall_steps - 2))
        stand_gate = np.where(self.stall_steps >= 25, 0.25, 1.0)

        rp_rate2 = (ang_vel_b[:, :2] ** 2).sum(1)
        h_stiff = np.where(self.zone_idx == 2, 14.0, np.where(is_complex, 22.0, 75.0))
        rp_w = np.where(climbing, 0.010, np.where(is_step_or_mix, 0.018, 0.035))
        cambered = np.abs(zl - zr) > 0.015
        straight_pen = self._straight_penalty(climbing, cambered, wz, c_ctrl[:, 4:] * self.chassis_gain[4:])
        vz_normal = lin_vel_b[:, 2] - lin_vel_b[:, 0] * slope_grad_x
        vz_w = np.where(climbing, 0.002, np.where(is_step_or_mix, 0.006, 0.020))

        pop_window = (
            climbing
            & (self.obstruct_streak >= 1)
            & (self.obstruct_streak <= 15)
            & (z_rel < self.z0 + self.cmd[:, 2] + 0.05)
            & (np.sign(self.cmd[:, 0]) * lin_vel_b[:, 0] > -0.05)
        )
        climb_lift_bonus = np.where(pop_window, 0.06 * np.clip(lin_vel_b[:, 2], 0.0, 0.45), 0.0)
        stall_pen = np.where(self.stall_steps >= 20, 0.35 * np.minimum(1.0, (self.stall_steps - 20) / 40.0), 0.0)

        v_exp_l = lin_vel_b[:, 0] - 0.20 * ang_vel_b[:, 2]
        v_exp_r = lin_vel_b[:, 0] + 0.20 * ang_vel_b[:, 2]
        v_rim = 0.075 * self.v[:, self.hv[4:]]
        slip_l = np.maximum(0.0, np.abs(v_rim[:, 0] - v_exp_l) - 0.18)
        slip_r = np.maximum(0.0, np.abs(v_rim[:, 1] - v_exp_r) - 0.18)
        wheel_slip_pen = 0.045 * np.minimum(slip_l + slip_r, 4.0)
        cmd_moving = np.abs(self.cmd[:, 0]) > 0.15
        opp_vel = np.where(cmd_moving, np.maximum(0.0, -np.sign(self.cmd[:, 0]) * lin_vel_b[:, 0]), 0.0)
        kickback_pen = 0.09 * np.minimum(opp_vel, 1.5)

        prog_bonus = np.where(
            is_complex,
            0.14 * np.clip(lin_vel_b[:, 0] / np.maximum(0.25, np.abs(self.cmd[:, 0])), -0.4, 1.1),
            0.0,
        )

        # Springless motor regularization: hip-only mech power + >75% saturation margin + torque-rate + 2nd-order jerk
        hip_abs = np.abs(c_tau[:, :4])
        hip_sat_pen = 0.040 * (np.maximum(0.0, hip_abs / self._last_hip_cap - 0.75) ** 2).mean(1)
        base_tau_pen = (
            0.005 * (((c_tau[:, :4] - self.prev_c_tau[:, :4]) / self.torque_cap[:4]) ** 2).mean(1)
            + 0.001 * ((c_tau[:, 4:] / self.torque_cap[4:]) ** 2).mean(1)
        )
        mech_power_pen = 0.0005 * np.abs(c_tau[:, :4] * self.v[:, self.hv[:4]]).mean(1)
        jerk = a_raw - 2.0 * self.last + self.prev_last
        jerk_pen = 0.010 * (jerk[:, :4] ** 2).mean(1) + 0.002 * (jerk[:, 4:] ** 2).mean(1)

        vy_r = 0.10 * np.exp(-4.0 * vy_err2)
        wz_r = 0.22 * np.exp(-self.params.yaw_tracking_sharpness * wz_err2)
        up_r = 0.32 * np.exp(-10.0 * (1.0 - upright))
        h_r = 0.18 * np.exp(-h_stiff * h_err2)
        rew = (
            0.34 * np.exp(-3.2 * vx_err2)
            + stand_gate * (vy_r + wz_r + up_r + h_r)
            + 0.08 * (np.exp(-0.6 * vx_err2) - 1.0)
            + prog_bonus
            + climb_lift_bonus
            - rp_w * rp_rate2
            - vz_w * (vz_normal ** 2)
            - straight_pen
            - wheel_slip_pen
            - kickback_pen
            - stall_pen
            - hip_sat_pen
            - base_tau_pen
            - mech_power_pen
            - 0.012 * ((a_raw - self.last) ** 2).mean(1)
            - jerk_pen
            - soft_guard_pen
            - 0.15 * np.minimum(1.0, max_exc / self.params.hip_diff_abort_margin)
        )

        stall_fail = self.stall_steps >= 150
        evolved = np.isclose(self.state[:, 0] - old_time, self.dt, atol=1e-7, rtol=1e-6)
        low = z_rel < .50 * self.z0
        if p.crouch_start_prob > 0:
            low &= ~(self.is_crouch_ep & (self.age * self.dt < p.crouch_grace_s))
        fail = (
            crossed_guard
            | stall_fail
            | (upright < math.cos(0.75))
            | low
            | (z_rel > 1.85 * self.z0 + 0.18)
            | ~evolved
            | ~np.isfinite(self.state).all(1)
        )
        trunc = (self.age >= self.max_steps) & ~fail
        rew = np.where(fail, -4.0, rew).astype(np.float32)

        self.prev_last[:] = self.last
        self.last[:] = a_raw
        self.prev_c_tau[:] = c_tau
        self.ret += rew
        done = fail | trunc

        if done.any():
            for i in np.flatnonzero(done):
                zid = int(self.zone_idx[i])
                self.zone_success_ema[zid] = 0.95 * self.zone_success_ema[zid] + 0.05 * float(trunc[i])
                if self.params.curriculum:
                    sp_idx = int(self.spawn_pt_idx[i])
                    zname_i = ALL_ZONES[zid]
                    if sp_idx >= 0 and zname_i in self.spawn_ema:
                        old_e = float(self.spawn_ema[zname_i][sp_idx])
                        self.spawn_ema[zname_i][sp_idx] = 0.92 * old_e + 0.08 * float(trunc[i])

        self.obs_hist[:, :-1] = self.obs_hist[:, 1:]
        self.obs_hist[:, -1] = self._compute_raw_frame()

        info = {
            "return": self.ret[done].copy(),
            "duration": self.age[done].copy() * self.dt,
            "timeout": trunc[done].copy(),
            "zone_id": self.zone_idx[done].copy(),
            "vx_err": np.abs(lin_vel_b[:, 0] - self.cmd[:, 0]).copy(),
            "wz_err": np.abs(wz - self.cmd[:, 1]).copy(),
            "h_err": np.abs(z - z_target_raw).copy(),
            "motor_torque": (c_ctrl * self.chassis_gain).copy(),
            "gimbal_torque": (g_ctrl * self.gimbal_gain).copy(),
            "hip_torque_mean_nm": float(hip_abs.mean()),
            "hip_torque_max_nm": float(hip_abs.max()),
            "differential_stop": crossed_guard.copy(),
            "stall_stop": stall_fail.copy(),
            "solver_error": (~evolved | ~np.isfinite(self.state).all(1)).copy(),
        }

        if p.crouch_start_prob > 0:
            standing = (np.abs(z_rel - self.z0) <= .2 * self.z0) & (upright > math.cos(.35))
            info.update(crouch_ep_mask=self.is_crouch_ep.copy(),
                        crouch_done=self.is_crouch_ep & done,
                        crouch_success=self.is_crouch_ep & trunc & standing,
                        crouch_height=z_rel.copy())

        terminal_obs = self.observe()
        terminal_priv = self.observe_privileged()
        self.reset(np.flatnonzero(done))
        next_obs = self.observe() if done.any() else terminal_obs
        next_priv = self.observe_privileged() if done.any() else terminal_priv
        return next_obs, next_priv, rew, fail, trunc, terminal_obs, terminal_priv, info

    def close(self) -> None:
        self.pool.close()
