"""Vectorized MuJoCo RL environment for the complete 17-link Balance Infantry Full Vehicle.

Features:
- Complete CAD dynamics: chassis + ammo compartment + bottom agitator + 2-DOF articulated Gimbal (minus NUC)
- 4x Xiaomi Tiedan 1st-gen hip drives (32 N m peak, 26 N m working cap, 220 rpm = 23.0383 rad/s, 1:1 20T chain)
- 2x DJI M3508 + 15.8:1 HKUST 26 wheel drives (4.2 N m cap, 61.35 rad/s) + 6-inch pneumatic tires (R=0.075 m)
- 2x CAD-calibrated 15-6-250 250N spatial gas spring tendons
- Active 2-DOF Gimbal (GM6020 Yaw + Pitch shooter head) world-space target slewing & disturbance coupling
- Precomputed mj_ray static terrain elevation grid across 5 zones (flat, slopes, steps, rough, mixed)
- 29D x 5 = 145D blind proprioceptive actor observation (including CAN-bus gimbal relative encoders)
- 156D asymmetric privileged critic observation + Sim2Real 0-20 ms delay randomization
"""
from __future__ import annotations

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


@dataclass
class FullVehicleDynamics:
    # Xiaomi Tiedan 1st-gen hip motors & CAD differential guard
    hip_limit: float = 26.0
    hip_front_ratio: float = 1.0
    hip_rear_ratio: float = 1.0
    hip_efficiency: float = 0.96
    hip_speed_limit: float = 23.0383
    hip_kp: float = 52.0
    hip_kd: float = 1.6
    hip_diff_min: float = -1.20
    hip_diff_max: float = 1.10
    hip_diff_abort_margin: float = 0.04
    hip_span: float = 0.45

    # DJI M3508 + 15.8:1 HKUST 26 gearbox wheel drives
    wheel_output_limit: float = 4.2
    wheel_rotor_limit: float = 0.31
    wheel_no_load_speed: float = 61.35
    wheel_ratio: float = 15.8
    wheel_efficiency: float = 0.85

    # 2-DOF Gimbal tracking PD (GM6020 yaw + pitch shooter head)
    gimbal_active: int = 1
    yaw_limit: float = 3.0
    yaw_kp: float = 5.5
    yaw_kd: float = 0.45
    pitch_limit: float = 6.0
    pitch_kp: float = 14.0
    pitch_kd: float = 0.70
    gimbal_retarget_s: float = 2.2

    # 15-6-250 250N gas springs
    gas_spring_force: float = 250.0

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
    tilt_noise: float = 0.045
    push_impulse: float = 0.06
    push_interval_s: float = 3.5
    obs_noise_gyro: float = 0.05
    obs_noise_up: float = 0.02
    obs_noise_joint: float = 0.02
    obs_noise_vel: float = 0.15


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


class FullVehicleBalanceBatch:
    """Headless vectorized MuJoCo environment for full 17-link Balance Infantry RL."""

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
        self.m = mj.MjModel.from_xml_path(str(self.scene))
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

        # 6 chassis actuators + 2 gimbal actuators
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

        # Load stand keyframe and settle feedforward
        self.key = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "stand")
        if self.key < 0:
            raise ValueError("Missing 'stand' keyframe in full-vehicle MJCF")
        ref = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, ref, self.key)
        mj.mj_forward(m, ref)

        self.chassis_ff = np.array(m.key_ctrl[self.key, self.chassis_act], copy=True) * self.chassis_gain
        self.gimbal_ff = np.array(m.key_ctrl[self.key, self.gimbal_act], copy=True) * self.gimbal_gain
        self.initial = np.empty(mj.mj_stateSize(m, self.state_type), dtype=np.float64)
        mj.mj_getState(m, ref, self.initial, self.state_type)
        self.nom_hips = ref.qpos[self.hq[:4]].copy()
        self.z0 = float(ref.qpos[self.rootq + 2])
        self.up0 = up_in_body(ref.qpos[None, self.rootq + 3 : self.rootq + 7])[0]
        self.mass = float(m.body_mass.sum())

        # Precompute static 2D terrain elevation LUT via mj_ray(flg_static=1)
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
        self.cmd = np.zeros((self.n, 3), dtype=np.float64)
        self.has_corridor = np.zeros(self.n, dtype=bool)
        self.corridor_origin = np.zeros((self.n, 2), dtype=np.float64)
        self.corridor_yaw = np.zeros(self.n, dtype=np.float64)
        self.corridor_dither = np.zeros(self.n, dtype=np.float64)

        # Gimbal world target schedule [yaw_world_target, pitch_target]
        self.gimbal_target = np.zeros((self.n, 2), dtype=np.float64)
        self.retarget_steps = max(15, int(round(p.gimbal_retarget_s / self.dt)))
        self.next_retarget = np.zeros(self.n, dtype=np.int32)

        # Delay & history buffers (29D per frame)
        self.max_obs_delay = max(0, int(p.obs_delay_steps))
        self.max_act_delay = max(0, int(p.action_delay_steps))
        self.obs_delay = np.zeros(self.n, dtype=np.int32)
        self.act_delay = np.zeros(self.n, dtype=np.int32)
        self.frame_dim = 29
        self.obs_hist = np.zeros((self.n, max(1, p.frame_stack) + self.max_obs_delay, self.frame_dim), dtype=np.float32)
        self.act_hist = np.zeros((self.n, self.max_act_delay + 1, 6), dtype=np.float64)

        # Per-env randomization & pushes
        self.motor_scale = np.ones((self.n, 6), dtype=np.float64)
        self.kp_scale = np.ones((self.n, 4), dtype=np.float64)
        self.kd_scale = np.ones((self.n, 4), dtype=np.float64)
        self.payload_fz = np.zeros(self.n, dtype=np.float64)
        self.push_interval_steps = max(10, int(round(p.push_interval_s / self.dt)))
        self.next_push = np.zeros(self.n, dtype=np.int32)
        self.push_force = np.zeros((self.n, 2), dtype=np.float64)

        self.control_spec = int(mj.mjtState.mjSTATE_CTRL) | int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        self.controls = np.zeros((self.n, self.nsub, m.nu + 6 * m.nbody), dtype=np.float64)

        self.reset(np.arange(self.n))
        self.obs_dim = self.observe().shape[1]
        self.priv_dim = self.observe_privileged().shape[1]

    @staticmethod
    def _validate_params(p: FullVehicleDynamics, num_envs: int, threads: int) -> None:
        if num_envs <= 0 or threads <= 0:
            raise ValueError("num_envs and threads must be positive")
        if p.hip_limit > 32.0 + 1e-6 or p.hip_speed_limit > 220.0 * 2 * math.pi / 60.0 + 1e-6:
            raise ValueError("Hip caps exceed Xiaomi Tiedan physical maxima (32 N m, 220 rpm)")
        if not p.hip_diff_min < 0 < p.hip_diff_max:
            raise ValueError("Invalid hip differential guard interval")

    def _configure_gas_springs(self, force_n: float) -> None:
        f_nom = max(0.0, float(force_n))
        for side in ("left", "right"):
            tid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_TENDON, f"{side}_gas_spring")
            if tid >= 0:
                self.m.tendon_stiffness[tid] = 600.0 * (f_nom / 250.0) if f_nom > 0.0 else 0.0
                self.m.tendon_damping[tid] = 12.0 if f_nom > 0.0 else 0.5

    def _build_terrain_grid(self, half_extent: float = 38.0, res: float = 0.05) -> None:
        import hashlib, os
        self.grid_min = -float(half_extent)
        self.grid_res = float(res)
        n_pts = int(round(2.0 * half_extent / res)) + 1
        self.grid_n = n_pts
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

    def _support_terrain_height(self, q_slice: np.ndarray) -> np.ndarray:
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
        return 0.40 * zc + 0.30 * zl + 0.30 * zr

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

    def _sample_zones(self, count: int) -> np.ndarray:
        if not self.params.curriculum:
            choices = [ALL_ZONES.index(z) for z in self.enabled_zones]
            return self.rng.choice(choices, size=count)
        lvl = self.curriculum_level
        if lvl <= 1:
            weights_map = {"flat": 1.0}
        elif lvl == 2:
            weights_map = {"flat": 0.25, "slopes": 0.75}
        elif lvl == 3:
            weights_map = {"flat": 0.12, "slopes": 0.48, "steps": 0.40}
        else:
            weights_map = {"flat": 0.07, "slopes": 0.36, "steps": 0.34, "rough": 0.07, "mixed": 0.16}
        avail = [ALL_ZONES.index(z) for z in weights_map if z in self.enabled_zones]
        if not avail:
            avail = [ALL_ZONES.index(z) for z in self.enabled_zones]
            return self.rng.choice(avail, size=count)
        probs = np.array(
            [weights_map[ALL_ZONES[idx]] * (1.35 - 0.70 * self.zone_success_ema[idx]) for idx in avail],
            dtype=np.float64,
        )
        probs /= probs.sum()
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

    def reset(self, ids: np.ndarray) -> None:
        n = len(ids)
        if not n:
            return
        self.state[ids] = self.initial
        self.age[ids] = 0
        self.ret[ids] = 0.0
        self.last[ids] = 0.0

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
            if "spawn_points" in zinfo:
                pts = zinfo["spawn_points"]
                pt = pts[int(self.rng.integers(0, len(pts)))]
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

        # Query max ground height across yaw-oriented wheel contact footprint so tires spawn flush with slopes and curbs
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

        # Initial gimbal joint pose randomization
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
        hq_n = (q[:, self.hq[:4]] - self.nom_hips) + self.rng.normal(0.0, p.obs_noise_joint, size=(n, 4))
        hv_n = v[:, self.hv[:4]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 4))
        wv_n = v[:, self.hv[4:]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 2))

        # CAN-bus gimbal relative encoders: [sin(q_yaw), cos(q_yaw), q_pitch, dq_yaw * 0.2]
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
        target = self.nom_hips + p.hip_span * a[:, :4]
        pair_mid = 0.5 * (target[:, 0::2] + target[:, 1::2])
        pair_diff = np.clip(target[:, 0::2] - target[:, 1::2], p.hip_diff_min, p.hip_diff_max)
        target = np.stack((pair_mid + 0.5 * pair_diff, pair_mid - 0.5 * pair_diff), axis=2).reshape(-1, 4)

        hip_kp = p.hip_kp * self.kp_scale
        hip_kd = p.hip_kd * self.kd_scale
        hip_tau = self.chassis_ff[:4] + hip_kp * (target - q[:, self.hq[:4]]) - hip_kd * v[:, self.hv[:4]]
        hip_motor_w = np.abs(v[:, self.hv[:4]]) / self.hip_ratio
        hip_cap = p.hip_limit * self.hip_ratio * p.hip_efficiency * self.motor_scale[:, :4] * np.clip(1.0 - hip_motor_w / p.hip_speed_limit, 0.0, 1.0)
        hip_tau = np.clip(hip_tau, -hip_cap, hip_cap)

        wheel_cmd = p.wheel_output_limit * self.motor_scale[:, 4:] * a[:, 4:]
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

    def step(self, action: np.ndarray):
        a_raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.act_hist[:, :-1] = self.act_hist[:, 1:]
        self.act_hist[:, -1] = a_raw
        idx = np.arange(self.n)
        a_exec = self.act_hist[idx, self.act_hist.shape[1] - 1 - self.act_delay]

        retarget = self.age >= self.next_retarget
        if retarget.any():
            self._sample_gimbal_targets(np.flatnonzero(retarget))

        c_tau = self._chassis_motor_torques(a_exec)
        g_tau = self._gimbal_motor_torques()
        c_ctrl = np.clip(c_tau / self.chassis_gain, self.chassis_lo, self.chassis_hi)
        g_ctrl = np.clip(g_tau / self.gimbal_gain, self.gimbal_lo, self.gimbal_hi)

        self.controls.fill(0.0)
        self.controls[:, :, self.chassis_act] = c_ctrl[:, None, :]
        self.controls[:, :, self.gimbal_act] = g_ctrl[:, None, :]

        off = self.m.nu + 6 * self.base_body
        self.controls[:, :, off + 2] = self.payload_fz[:, None]

        push = self.age == self.next_push
        self.push_force.fill(0.0)
        if push.any():
            ang = self.rng.uniform(0.0, 2.0 * math.pi, size=int(push.sum()))
            lvl_s = 0.4 if (self.params.curriculum and self.curriculum_level == 0) else 1.0
            f_mag = self.params.push_impulse * lvl_s * self.mass / self.dt
            self.push_force[push] = np.stack((np.cos(ang) * f_mag, np.sin(ang) * f_mag), axis=1)
            self.controls[push, :, off : off + 2] = self.push_force[push, None, :]
            self.next_push[push] = self.age[push] + self.rng.integers(max(5, self.push_interval_steps // 2), self.push_interval_steps + 1, size=int(push.sum()))

        old_time = self.state[:, 0].copy()
        states, _ = self.pool.rollout(self.m, self.d, self.state, self.controls, control_spec=self.control_spec)
        self.state = np.ascontiguousarray(states[:, -1])

        actual_diff = states[:, :, 1 + self.hq[:4:2]] - states[:, :, 1 + self.hq[1:4:2]]
        guard_exc = np.maximum(actual_diff - self.params.hip_diff_max, self.params.hip_diff_min - actual_diff)
        max_exc = np.maximum(guard_exc.max(axis=(1, 2)), 0.0)
        crossed_guard = max_exc >= self.params.hip_diff_abort_margin

        self.age += 1
        self._update_corridor_steering()
        rq, rv = self.rootq, self.rootv
        quat = self.q[:, rq + 3 : rq + 7]
        upright = np.clip((up_in_body(quat) * self.up0).sum(1), -1.0, 1.0)
        lin_vel_b = world_to_body(quat, self.v[:, rv : rv + 3])
        ang_vel_b = world_to_body(quat, self.v[:, rv + 3 : rv + 6])

        z = self.q[:, rq + 2]
        z_terr = self._support_terrain_height(self.q)
        z_rel = z - z_terr
        z_target = self.z0 + self.cmd[:, 2] + z_terr

        vx_err2 = (lin_vel_b[:, 0] - self.cmd[:, 0]) ** 2
        vy_err2 = lin_vel_b[:, 1] ** 2
        wz_err2 = (ang_vel_b[:, 2] - self.cmd[:, 1]) ** 2
        h_err2 = (z - z_target) ** 2
        rp_rate2 = (ang_vel_b[:, :2] ** 2).sum(1)
        hip_asym = ((self.q[:, self.hq[:2]] - self.q[:, self.hq[2:4]]) ** 2).mean(1)
        is_complex = self.zone_idx > 0
        h_stiff = np.where(is_complex, 22.0, 75.0)
        asym_w = np.where(is_complex, 0.003, 0.020)
        vz_w = np.where(self.zone_idx == 2, 0.006, 0.020)
        prog_bonus = np.where(
            is_complex,
            0.08 * np.clip(lin_vel_b[:, 0] / np.maximum(0.25, np.abs(self.cmd[:, 0])), -0.4, 1.1),
            0.0,
        )

        rew = (
            0.34 * np.exp(-3.2 * vx_err2)
            + 0.10 * np.exp(-4.0 * vy_err2)
            + 0.22 * np.exp(-1.5 * wz_err2)
            + 0.32 * np.exp(-10.0 * (1.0 - upright))
            + 0.18 * np.exp(-h_stiff * h_err2)
            + prog_bonus
            - 0.035 * rp_rate2
            - vz_w * (lin_vel_b[:, 2] ** 2)
            - asym_w * hip_asym
            - 0.014 * ((c_tau / self.torque_cap) ** 2).mean(1)
            - 0.015 * ((a_raw - self.last) ** 2).mean(1)
            - 0.15 * np.minimum(1.0, max_exc / self.params.hip_diff_abort_margin)
        )

        evolved = np.isclose(self.state[:, 0] - old_time, self.dt, atol=1e-7, rtol=1e-6)
        fail = (
            crossed_guard
            | (upright < math.cos(0.75))
            | (z_rel < 0.50 * self.z0)
            | (z_rel > 1.85 * self.z0 + 0.18)
            | ~evolved
            | ~np.isfinite(self.state).all(1)
        )
        trunc = (self.age >= self.max_steps) & ~fail
        rew = np.where(fail, -4.0, rew).astype(np.float32)

        self.last[:] = a_raw
        self.ret += rew
        done = fail | trunc

        if done.any():
            for i in np.flatnonzero(done):
                zid = self.zone_idx[i]
                self.zone_success_ema[zid] = 0.95 * self.zone_success_ema[zid] + 0.05 * float(trunc[i])

        self.obs_hist[:, :-1] = self.obs_hist[:, 1:]
        self.obs_hist[:, -1] = self._compute_raw_frame()

        info = {
            "return": self.ret[done].copy(),
            "duration": self.age[done].copy() * self.dt,
            "timeout": trunc[done].copy(),
            "zone_id": self.zone_idx[done].copy(),
            "vx_err": np.abs(lin_vel_b[:, 0] - self.cmd[:, 0]).copy(),
            "wz_err": np.abs(ang_vel_b[:, 2] - self.cmd[:, 1]).copy(),
            "h_err": np.abs(z - z_target).copy(),
            "motor_torque": (c_ctrl * self.chassis_gain).copy(),
            "gimbal_torque": (g_ctrl * self.gimbal_gain).copy(),
            "differential_stop": crossed_guard.copy(),
            "solver_error": (~evolved | ~np.isfinite(self.state).all(1)).copy(),
        }

        terminal_obs = self.observe()
        terminal_priv = self.observe_privileged()
        self.reset(np.flatnonzero(done))
        next_obs = self.observe() if done.any() else terminal_obs
        next_priv = self.observe_privileged() if done.any() else terminal_priv
        return next_obs, next_priv, rew, fail, trunc, terminal_obs, terminal_priv, info

    def close(self) -> None:
        self.pool.close()
