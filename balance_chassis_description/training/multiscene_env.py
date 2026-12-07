"""Headless, vectorized multi-scene wheel-leg RL environment in MuJoCo.

Standalone module (never modifies balance_env.py). Designed for:
- Closed-loop 5-bar wheel-leg chassis (Xiaomi Iron Egg hip motors + DJI M3508 15.8:1 wheels)
- Toggleable/calibratable 15-6-250 250N gas springs via MuJoCo spatial tendons
- Multi-zone terrain (flat, slopes, steps/curbs, rough heightfield, mixed)
- Curriculum learning, 4D commands (vx, wz, height), Sim2Real delays & domain randomization
- Blind 25D actor observation (with frame stacking) + asymmetric privileged critic observation
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import numpy as np
import mujoco as mj
from mujoco import rollout


ACTUATOR_NAMES = (
    "left_front_hip",
    "left_rear_hip",
    "right_front_hip",
    "right_rear_hip",
    "left_wheel",
    "right_wheel",
)

ALL_ZONES = ("flat", "slopes", "steps", "rough", "mixed")


@dataclass
class MultiSceneDynamics:
    # Actuators & CAD limits
    hip_limit: float = 26.0             # Full-suite working torque cap (N m); Tiedan 1st-gen physical peak is 32.0 N m.
    hip_front_ratio: float = 1.0        # CAD verified 20T:20T = 1:1 external chain.
    hip_rear_ratio: float = 1.0
    hip_efficiency: float = 0.96
    hip_speed_limit: float = 23.0383    # Xiaomi Tiedan max output speed: 220 rpm = 23.0383 rad/s (internal 9:1).
    hip_kp: float = 45.0
    hip_kd: float = 1.4
    hip_diff_min: float = -1.20         # Guard band inside CAD contact around -1.3535 rad.
    hip_diff_max: float = 1.10          # Guard band inside CAD contact at +1.1826 rad.
    hip_diff_abort_margin: float = 0.04
    hip_span: float = 0.45              # +/- rad around stand keyframe.

    wheel_output_limit: float = 4.2     # DJI M3508 + 15.8:1 HKUST 26 gearbox output cap (N m).
    wheel_rotor_limit: float = 0.31     # M3508 C620 rotor-side cap (N m).
    wheel_no_load_speed: float = 61.35  # rad/s at 24 V with 15.8:1 gearbox.
    wheel_ratio: float = 15.8
    wheel_efficiency: float = 0.85

    # 15-6-250 250N gas spring (0.0 disables; 250.0 enables real CAD 250N preload)
    gas_spring_force: float = 250.0

    # Timing & episode
    control_dt: float = 0.020           # 50 Hz policy (10 substeps at 500 Hz physics)
    episode_seconds: float = 10.0

    # Commands & curriculum
    scenes: str = "flat,slopes,steps,rough,mixed"
    curriculum: int = 1                 # 1 = auto-advance, 0 = uniform over enabled scenes
    initial_level: int = 0              # 0..4
    cmd_vx_max: float = 1.2             # m/s
    cmd_wz_max: float = 2.2             # rad/s
    cmd_height_span: float = 0.06       # +/- m around stand height z0
    zero_cmd_prob: float = 0.20         # Fraction of flat episodes with zero velocity command

    # Sim2Real delays, noise, and domain randomization
    frame_stack: int = 5
    obs_delay_steps: int = 1            # 1 step = 20 ms at 50 Hz
    action_delay_steps: int = 1
    delay_jitter: int = 1               # Randomize delay in [0, delay_steps] per episode
    motor_strength_rand: float = 0.12   # +/- 12% per-env torque scale
    pd_rand: float = 0.12               # +/- 12% per-env kp/kd scale
    payload_mass_rand: float = 1.2      # +/- kg vertical gravity load perturbation
    tilt_noise: float = 0.05            # rad initial pitch/roll perturbation
    push_impulse: float = 0.06          # N s / kg horizontal push
    push_interval_s: float = 3.5        # Seconds between random pushes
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


def rotate_vec_by_quat(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors v from body frame to world frame using unit quaternions q (w,x,y,z)."""
    w = q[:, :1]
    u = q[:, 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def world_to_body(q: np.ndarray, v_world: np.ndarray) -> np.ndarray:
    """Transform world-frame 3D vectors into body frame."""
    q_conj = np.concatenate((q[:, :1], -q[:, 1:]), axis=1)
    return rotate_vec_by_quat(q_conj, v_world)


def up_in_body(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=1)


def yaw_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _obj_id(m: mj.MjModel, kind: mj.mjtObj, name: str) -> int:
    idx = mj.mj_name2id(m, kind, name)
    if idx < 0:
        raise ValueError(f"Scene has no {kind.name} named {name!r}")
    return idx


class MultiSceneBalanceBatch:
    """Vectorized multi-scene MuJoCo rollout environment for wheel-leg locomotion."""

    def __init__(self, scene: Path | str, num_envs: int = 64, threads: int = 8, seed: int = 17, tuning: MultiSceneDynamics | None = None):
        self.scene = Path(scene).resolve()
        self.m = m = mj.MjModel.from_xml_path(str(self.scene))
        self.params = p = tuning or MultiSceneDynamics()
        self._validate_params(p, num_envs, threads)

        # Apply calibrated 15-6-250 nitrogen gas spring stiffness (exact F_nom at L_stand=0.20664m)
        f_nom = max(0.0, float(p.gas_spring_force))
        k_gas = 600.0 * (f_nom / 250.0) if f_nom > 0.0 else 0.0
        for side in ("left", "right"):
            tid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_TENDON, f"{side}_gas_spring")
            if tid >= 0:
                m.tendon_stiffness[tid] = k_gas
                m.tendon_lengthspring[tid, :] = 0.20664 + (250.0 / 600.0)
                m.tendon_damping[tid] = 12.0 if f_nom > 0.0 else 0.5

        self.n = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.body = _obj_id(m, mj.mjtObj.mjOBJ_BODY, "base_link")
        free = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
        if len(free) != 1 or int(m.jnt_bodyid[free[0]]) != self.body:
            raise ValueError("Expected one free root joint on base_link")
        self.rootq = int(m.jnt_qposadr[free[0]])
        self.rootv = int(m.jnt_dofadr[free[0]])
        self.key = _obj_id(m, mj.mjtObj.mjOBJ_KEY, "stand")
        self.act = np.array([_obj_id(m, mj.mjtObj.mjOBJ_ACTUATOR, a) for a in ACTUATOR_NAMES])

        ids = m.actuator_trnid[self.act, 0]
        self.hq = m.jnt_qposadr[ids].copy()
        self.hv = m.jnt_dofadr[ids].copy()
        self.gain = m.actuator_gainprm[self.act, 0] * m.actuator_gear[self.act, 0]
        self.ctrl_lo = np.where(m.actuator_ctrllimited[self.act], m.actuator_ctrlrange[self.act, 0], -np.inf)
        self.ctrl_hi = np.where(m.actuator_ctrllimited[self.act], m.actuator_ctrlrange[self.act, 1], np.inf)
        self.hip_low = np.where(m.jnt_limited[ids[:4]], m.jnt_range[ids[:4], 0], -np.inf)
        self.hip_high = np.where(m.jnt_limited[ids[:4]], m.jnt_range[ids[:4], 1], np.inf)

        self.nsub = max(1, int(round(p.control_dt / m.opt.timestep)))
        self.dt = self.nsub * m.opt.timestep
        self.max_steps = max(2, int(round(p.episode_seconds / self.dt)))

        wheel_cap = min(p.wheel_output_limit, p.wheel_rotor_limit * p.wheel_ratio * p.wheel_efficiency)
        self.chain_ratio = np.array([p.hip_front_ratio, p.hip_rear_ratio] * 2)
        self.torque_cap = np.r_[p.hip_limit * self.chain_ratio * p.hip_efficiency, [wheel_cap] * 2]

        self.d = [mj.MjData(m) for _ in range(min(self.n, int(threads)))]
        self.pool = rollout.Rollout(nthread=len(self.d))
        ref = self.d[0]
        mj.mj_resetDataKeyframe(m, ref, self.key)
        mj.mj_forward(m, ref)

        self.state_type = mj.mjtState.mjSTATE_FULLPHYSICS
        # Closed-loop static equilibrium feedforward accounting for active 250N gas springs
        d_eq = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d_eq, self.key)
        mj.mj_forward(m, d_eq)
        nom_hips = d_eq.qpos[self.hq[:4]].copy()
        root_q0 = d_eq.qpos[self.rootq : self.rootq + 7].copy()
        ff_hips = np.array(m.key_ctrl[self.key, self.act[:4]], copy=True) * self.gain[:4]
        for _ in range(180):
            d_eq.qpos[self.rootq : self.rootq + 7] = root_q0
            d_eq.qvel[self.rootv : self.rootv + 6] = 0.0
            d_eq.qvel[self.hv[4:]] = 0.0
            err_h = nom_hips - d_eq.qpos[self.hq[:4]]
            tau_eq = ff_hips + 120.0 * err_h - 8.0 * d_eq.qvel[self.hv[:4]]
            d_eq.ctrl[self.act[:4]] = np.clip(tau_eq / self.gain[:4], self.ctrl_lo[:4], self.ctrl_hi[:4])
            d_eq.ctrl[self.act[4:]] = 0.0
            mj.mj_step(m, d_eq)
            ff_hips += 4.5 * err_h
        self.feedforward = np.r_[np.clip(ff_hips, -self.torque_cap[:4], self.torque_cap[:4]), 0.0, 0.0]
        self.initial = np.empty(mj.mj_stateSize(m, self.state_type))
        mj.mj_getState(m, ref, self.initial, self.state_type)
        self.nom = ref.qpos[self.hq[:4]].copy()
        self.z0 = float(ref.qpos[self.rootq + 2])
        self.up0 = up_in_body(ref.qpos[None, self.rootq + 3 : self.rootq + 7])[0]
        self.mass = float(m.body_mass.sum())

        # Load zone metadata if present
        zones_file = self.scene.with_name(self.scene.stem + "_zones.json")
        if zones_file.exists():
            self.zones = json.loads(zones_file.read_text(encoding="utf-8"))
        else:
            self.zones = {"flat": {"center": [0.0, 0.0], "spawn_radius": 1.5, "z_offset": 0.0}}
        requested = [z.strip() for z in p.scenes.split(",") if z.strip()]
        self.enabled_zones = [z for z in requested if z in self.zones] or ["flat"]

        # Precompute static terrain elevation grid [-24.0, 24.0] at 0.05 m resolution via mj_ray
        self.terrain_origin = -24.0
        self.terrain_res = 0.05
        self.terrain_size = 961
        self.terrain_grid = self._build_terrain_grid(m, ref)

        # Curriculum state
        self.curriculum_level = int(np.clip(p.initial_level, 0, 4))
        self.zone_idx = np.zeros(self.n, dtype=np.int32)
        self.zone_success_ema = np.zeros(len(ALL_ZONES), dtype=np.float64)

        # Per-env buffers
        self.state = np.tile(self.initial, (self.n, 1))
        self.age = np.zeros(self.n, dtype=np.int32)
        self.ret = np.zeros(self.n, dtype=np.float64)
        self.last = np.zeros((self.n, 6), dtype=np.float64)
        self.cmd = np.zeros((self.n, 3), dtype=np.float64)  # [vx, wz, height_offset]

        # Delay buffers
        self.max_obs_delay = max(0, int(p.obs_delay_steps))
        self.max_act_delay = max(0, int(p.action_delay_steps))
        self.obs_delay = np.zeros(self.n, dtype=np.int32)
        self.act_delay = np.zeros(self.n, dtype=np.int32)
        self.frame_dim = 25
        self.obs_hist = np.zeros((self.n, max(1, p.frame_stack) + self.max_obs_delay, self.frame_dim), dtype=np.float32)
        self.act_hist = np.zeros((self.n, self.max_act_delay + 1, 6), dtype=np.float64)

        # Domain randomization per-env
        self.motor_scale = np.ones((self.n, 6), dtype=np.float64)
        self.kp_scale = np.ones((self.n, 4), dtype=np.float64)
        self.kd_scale = np.ones((self.n, 4), dtype=np.float64)
        self.payload_fz = np.zeros(self.n, dtype=np.float64)

        # External push schedule
        self.push_interval_steps = max(10, int(round(p.push_interval_s / self.dt)))
        self.next_push = np.zeros(self.n, dtype=np.int32)
        self.push_force = np.zeros((self.n, 2), dtype=np.float64)

        self.control_spec = int(mj.mjtState.mjSTATE_CTRL) | int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        self.controls = np.zeros((self.n, self.nsub, m.nu + 6 * m.nbody), dtype=np.float64)

        self.reset(np.arange(self.n))
        self.obs_dim = self.observe().shape[1]
        self.priv_dim = self.observe_privileged().shape[1]

    @staticmethod
    def _validate_params(p: MultiSceneDynamics, num_envs: int, threads: int) -> None:
        if num_envs <= 0 or threads <= 0:
            raise ValueError("num_envs and threads must be positive")
        if p.hip_limit > 32.0 + 1e-6 or p.hip_speed_limit > 220.0 * 2 * math.pi / 60.0 + 1e-6:
            raise ValueError("Hip caps exceed Iron Egg physical maxima (32 N m, 220 rpm)")
        if not p.hip_diff_min < 0 < p.hip_diff_max or p.hip_diff_max + p.hip_diff_abort_margin >= 1.1825 or p.hip_diff_min - p.hip_diff_abort_margin <= -1.3535:
            raise ValueError("Hip differential guard exceeds CAD noninterference interval")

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
        if lvl == 0:
            pool = ["flat"]
        elif lvl == 1:
            pool = ["flat"]
        elif lvl == 2:
            pool = ["flat", "slopes"]
        elif lvl == 3:
            pool = ["flat", "slopes", "steps"]
        else:
            pool = list(ALL_ZONES)
        avail = [ALL_ZONES.index(z) for z in pool if z in self.enabled_zones]
        if not avail:
            avail = [ALL_ZONES.index(z) for z in self.enabled_zones]
        return self.rng.choice(avail, size=count)

    def _sample_commands(self, ids: np.ndarray) -> None:
        n = len(ids)
        lvl = self.curriculum_level if self.params.curriculum else 4
        vx_scale = 0.35 if lvl == 0 else (0.75 if lvl == 1 else 1.0)
        wz_scale = 0.40 if lvl == 0 else (0.80 if lvl == 1 else 1.0)
        h_scale = 0.0 if lvl == 0 else (0.7 if lvl == 1 else 1.0)

        vx = self.rng.uniform(-self.params.cmd_vx_max * vx_scale, self.params.cmd_vx_max * vx_scale, size=n)
        wz = self.rng.uniform(-self.params.cmd_wz_max * wz_scale, self.params.cmd_wz_max * wz_scale, size=n)
        dh = self.rng.uniform(-self.params.cmd_height_span * h_scale, self.params.cmd_height_span * h_scale, size=n)

        # On flat ground, keep a fraction of zero-velocity commands for crisp station-keeping
        is_flat = self.zone_idx[ids] == 0
        zero_mask = is_flat & (self.rng.random(n) < self.params.zero_cmd_prob)
        vx[zero_mask] = 0.0
        wz[zero_mask] = 0.0

        # On obstacle zones, bias toward non-trivial forward motion
        is_obs = ~is_flat
        vx[is_obs] = self.rng.uniform(0.25, self.params.cmd_vx_max * vx_scale, size=int(is_obs.sum()))
        self.cmd[ids] = np.stack((vx, wz, dh), axis=1)

    def _build_terrain_grid(self, m: mj.MjModel, ref: mj.MjData) -> np.ndarray:
        """Precompute static terrain heightfield over [-24, 24] x [-24, 24] at 0.05 m resolution."""
        grid = np.zeros((self.terrain_size, self.terrain_size), dtype=np.float32)
        geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        geomid = np.array([-1], dtype=np.int32)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        pnt = np.array([0.0, 0.0, 5.0], dtype=np.float64)

        mask = np.zeros((self.terrain_size, self.terrain_size), dtype=bool)
        for gid in range(m.ngeom):
            if int(m.geom_bodyid[gid]) != 0:
                continue
            gname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid)
            if gname == "ground" or int(m.geom_type[gid]) == int(mj.mjtGeom.mjGEOM_PLANE):
                continue
            gx, gy = float(ref.geom_xpos[gid, 0]), float(ref.geom_xpos[gid, 1])
            rb = float(m.geom_rbound[gid]) + 0.15
            ix0 = max(0, int(math.floor((gx - rb - self.terrain_origin) / self.terrain_res)))
            ix1 = min(self.terrain_size - 1, int(math.ceil((gx + rb - self.terrain_origin) / self.terrain_res)))
            iy0 = max(0, int(math.floor((gy - rb - self.terrain_origin) / self.terrain_res)))
            iy1 = min(self.terrain_size - 1, int(math.ceil((gy + rb - self.terrain_origin) / self.terrain_res)))
            if ix1 >= ix0 and iy1 >= iy0:
                mask[ix0 : ix1 + 1, iy0 : iy1 + 1] = True

        ixs, iys = np.nonzero(mask)
        for ix, iy in zip(ixs.tolist(), iys.tolist()):
            pnt[0] = self.terrain_origin + ix * self.terrain_res
            pnt[1] = self.terrain_origin + iy * self.terrain_res
            dist = mj.mj_ray(m, ref, pnt, vec, geomgroup, 1, -1, geomid)
            if dist >= 0.0:
                grid[ix, iy] = float(5.0 - dist)
        return grid

    def _terrain_height_approx(self, xy: np.ndarray, zone_ids: np.ndarray | None = None) -> np.ndarray:
        """Fast vectorized bilinear terrain height lookup from the precomputed static terrain grid."""
        fx = np.clip((xy[:, 0] - self.terrain_origin) / self.terrain_res, 0.0, self.terrain_size - 1.000001)
        fy = np.clip((xy[:, 1] - self.terrain_origin) / self.terrain_res, 0.0, self.terrain_size - 1.000001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        wx = fx - ix
        wy = fy - iy
        g = self.terrain_grid
        h = (
            (1.0 - wx) * (1.0 - wy) * g[ix, iy]
            + wx * (1.0 - wy) * g[ix + 1, iy]
            + (1.0 - wx) * wy * g[ix, iy + 1]
            + wx * wy * g[ix + 1, iy + 1]
        )
        return h.astype(np.float64)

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
        # Spawn positions in respective zones
        spawn_xyz = np.zeros((n, 3), dtype=np.float64)
        for i, zid in enumerate(z_ids):
            zname = ALL_ZONES[zid]
            zinfo = self.zones.get(zname, self.zones["flat"])
            if "spawn_points" in zinfo:
                pts = zinfo["spawn_points"]
                pt = pts[int(self.rng.integers(0, len(pts)))]
                spawn_xyz[i, 0] = pt[0] + self.rng.uniform(-0.25, 0.25)
                spawn_xyz[i, 1] = pt[1] + self.rng.uniform(-0.25, 0.25)
                spawn_xyz[i, 2] = pt[2]
            else:
                cx, cy = zinfo.get("center", [0.0, 0.0])
                rad = zinfo.get("spawn_radius", 1.5)
                spawn_xyz[i, 0] = cx + self.rng.uniform(-rad, rad)
                spawn_xyz[i, 1] = cy + self.rng.uniform(-rad, rad)
                spawn_xyz[i, 2] = zinfo.get("z_offset", 0.0)

        offsets = np.array([[0.0, 0.0], [0.22, 0.22], [0.22, -0.22], [-0.22, 0.22], [-0.22, -0.22]], dtype=np.float64)
        probe_xy = (spawn_xyz[:, None, :2] + offsets[None, :, :]).reshape(-1, 2)
        probe_z = self._terrain_height_approx(probe_xy).reshape(n, 5)
        ground_z = np.max(probe_z, axis=1) + 0.004

        self.q[ids, rq : rq + 2] = spawn_xyz[:, :2]
        self.q[ids, rq + 2] = self.z0 + ground_z

        # Random yaw + small pitch/roll tilt noise
        yaw = self.rng.uniform(-math.pi, math.pi, size=n)
        pitch, roll = self.rng.uniform(-self.params.tilt_noise, self.params.tilt_noise, size=(2, n))
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        q_yaw = np.stack((cy, np.zeros(n), np.zeros(n), sy), axis=1)
        q_tilt = np.stack((cp * cr, cp * sr, sp * cr, -sp * sr), axis=1)
        self.q[ids, rq + 3 : rq + 7] = multiply_quat(q_yaw, multiply_quat(q_tilt, self.q[ids, rq + 3 : rq + 7]))

        self.v[ids, rv : rv + 2] += self.rng.uniform(-0.05, 0.05, size=(n, 2))
        self.v[ids, rv + 3 : rv + 5] += self.rng.uniform(-0.06, 0.06, size=(n, 2))

        # Domain randomization per episode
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

        self.next_push[ids] = self.rng.integers(max(2, self.push_interval_steps // 2), self.push_interval_steps + 1, size=n)
        self._sample_commands(ids)

        # Fill observation & action history with initial frame
        raw_frame = self._compute_raw_frame(ids)
        self.obs_hist[ids] = raw_frame[:, None, :]
        self.act_hist[ids] = 0.0

    def _compute_raw_frame(self, ids: np.ndarray | None = None) -> np.ndarray:
        sl = slice(None) if ids is None else ids
        rq, rv = self.rootq, self.rootv
        q = self.q[sl]
        v = self.v[sl]
        up = up_in_body(q[:, rq + 3 : rq + 7])
        ang_vel_b = world_to_body(q[:, rq + 3 : rq + 7], v[:, rv + 3 : rv + 6])

        # Add realistic IMU & encoder noise
        n = len(q)
        p = self.params
        up_n = up + self.rng.normal(0.0, p.obs_noise_up, size=(n, 3))
        ang_n = ang_vel_b + self.rng.normal(0.0, p.obs_noise_gyro, size=(n, 3))
        hq_n = (q[:, self.hq[:4]] - self.nom) + self.rng.normal(0.0, p.obs_noise_joint, size=(n, 4))
        hv_n = v[:, self.hv[:4]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 4))
        wv_n = v[:, self.hv[4:]] + self.rng.normal(0.0, p.obs_noise_vel, size=(n, 2))

        cmd_scaled = np.stack(
            (self.cmd[sl, 0], self.cmd[sl, 1] * 0.5, self.cmd[sl, 2] * 10.0),
            axis=1,
        )
        # 25D blind actor frame: ang_vel(3) + up(3) + cmd(3) + hip_pos(4) + hip_vel(4) + wheel_vel(2) + last_act(6)
        frame = np.concatenate(
            (ang_n * 0.25, up_n, cmd_scaled, hq_n, hv_n * 0.12, wv_n * 0.05, self.last[sl]),
            axis=1,
        )
        return np.clip(np.nan_to_num(frame), -20.0, 20.0).astype(np.float32)

    def observe(self) -> np.ndarray:
        k = max(1, self.params.frame_stack)
        if k == 1 and self.max_obs_delay == 0:
            return self.obs_hist[:, -1, :]
        # Gather delayed frames per env
        idx = np.arange(self.n)[:, None]
        end = self.obs_hist.shape[1] - self.obs_delay[:, None]
        offsets = np.arange(-k, 0)[None, :]
        frames = self.obs_hist[idx, end + offsets]
        return frames.reshape(self.n, k * self.frame_dim)

    def observe_privileged(self) -> np.ndarray:
        """Asymmetric critic observation with true body velocity, height error, and terrain zone."""
        rq, rv = self.rootq, self.rootv
        q = self.q
        v = self.v
        lin_vel_b = world_to_body(q[:, rq + 3 : rq + 7], v[:, rv : rv + 3])
        z_ref = self.z0 + self.cmd[:, 2] + self._terrain_height_approx(q[:, rq : rq + 2], self.zone_idx)
        z_err = ((q[:, rq + 2] - z_ref) * 5.0)[:, None]
        zone_oh = np.eye(len(ALL_ZONES), dtype=np.float32)[self.zone_idx]
        priv = np.concatenate((self.observe(), lin_vel_b.astype(np.float32), z_err.astype(np.float32), zone_oh), axis=1)
        return np.clip(np.nan_to_num(priv), -20.0, 20.0).astype(np.float32)

    def step(self, action: np.ndarray):
        a_raw = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if a_raw.shape != (self.n, 6) or not np.isfinite(a_raw).all():
            raise ValueError("Expected finite (num_envs, 6) actions")

        # Push action into delay buffer and read delayed action
        self.act_hist[:, :-1] = self.act_hist[:, 1:]
        self.act_hist[:, -1] = a_raw
        a = self.act_hist[np.arange(self.n), -1 - self.act_delay]

        target = np.clip(self.nom + self.params.hip_span * a[:, :4], self.hip_low, self.hip_high)
        fronts, rears = target[:, ::2], target[:, 1::2]
        differential = fronts - rears
        excess = np.maximum(differential - self.params.hip_diff_max, 0.0)
        f_down = np.minimum(excess * 0.5, fronts - self.hip_low[::2])
        r_up = np.minimum(excess - f_down, self.hip_high[1::2] - rears)
        fronts -= np.minimum(excess - r_up, fronts - self.hip_low[::2])
        rears += r_up
        excess = np.maximum(self.params.hip_diff_min - (fronts - rears), 0.0)
        f_up = np.minimum(excess * 0.5, self.hip_high[::2] - fronts)
        r_down = np.minimum(excess - f_up, rears - self.hip_low[1::2])
        fronts += np.minimum(excess - r_down, self.hip_high[::2] - fronts)
        rears -= r_down

        tau = np.empty_like(a)
        kp = self.params.hip_kp * self.kp_scale
        kd = self.params.hip_kd * self.kd_scale
        tau[:, :4] = self.feedforward[:4] + kp * (target - self.q[:, self.hq[:4]]) - kd * self.v[:, self.hv[:4]]
        hip_directed_speed = np.maximum(0.0, np.sign(tau[:, :4]) * self.v[:, self.hv[:4]] * self.chain_ratio)
        hip_cap = self.torque_cap[:4] * np.clip((1.0 - hip_directed_speed / self.params.hip_speed_limit) / 0.15, 0.0, 1.0)
        tau[:, :4] = np.clip(tau[:, :4], -hip_cap, hip_cap)

        forward_speed = np.maximum(0.0, np.sign(a[:, 4:]) * self.v[:, self.hv[4:]])
        motoring_scale = np.clip((1.0 - forward_speed / self.params.wheel_no_load_speed) / 0.15, 0.0, 1.0)
        tau[:, 4:] = self.feedforward[4:] + self.torque_cap[4:] * motoring_scale * a[:, 4:]
        tau = np.clip(tau * self.motor_scale, -self.torque_cap, self.torque_cap)

        ctrl = np.clip(tau / self.gain, self.ctrl_lo, self.ctrl_hi)
        self.controls.fill(0.0)
        self.controls[:, :, : self.m.nu][:, :, self.act] = ctrl[:, None, :]

        # Payload mass randomization & periodic external pushes
        off = self.m.nu + 6 * self.body
        self.controls[:, :, off + 2] = self.payload_fz[:, None]
        push = (self.age == self.next_push) & (self.params.push_impulse > 0.0)
        if push.any():
            ang = self.rng.uniform(0.0, 2.0 * math.pi, size=int(push.sum()))
            lvl_scale = 0.4 if (self.params.curriculum and self.curriculum_level == 0) else 1.0
            f_mag = self.params.push_impulse * lvl_scale * self.mass / self.dt
            self.push_force[push] = np.stack((np.cos(ang) * f_mag, np.sin(ang) * f_mag), axis=1)
            self.controls[push, :, off : off + 2] = self.push_force[push, None, :]
            self.next_push[push] = self.age[push] + self.rng.integers(
                max(5, self.push_interval_steps // 2), self.push_interval_steps + 1, size=int(push.sum())
            )

        old_time = self.state[:, 0].copy()
        states, _ = self.pool.rollout(self.m, self.d, self.state, self.controls, control_spec=self.control_spec)
        self.state = np.ascontiguousarray(states[:, -1])

        actual_diff = states[:, :, 1 + self.hq[:4:2]] - states[:, :, 1 + self.hq[1:4:2]]
        guard_excursion = np.maximum(actual_diff - self.params.hip_diff_max, self.params.hip_diff_min - actual_diff)
        max_excursion = np.maximum(guard_excursion.max(axis=(1, 2)), 0.0)
        crossed_guard = max_excursion >= self.params.hip_diff_abort_margin

        self.age += 1
        rq, rv = self.rootq, self.rootv
        quat = self.q[:, rq + 3 : rq + 7]
        upright = np.clip((up_in_body(quat) * self.up0).sum(1), -1.0, 1.0)
        lin_vel_b = world_to_body(quat, self.v[:, rv : rv + 3])
        ang_vel_b = world_to_body(quat, self.v[:, rv + 3 : rv + 6])

        z = self.q[:, rq + 2]
        z_terrain = self._terrain_height_approx(self.q[:, rq : rq + 2], self.zone_idx)
        z_target = self.z0 + self.cmd[:, 2] + z_terrain

        vx_err2 = (lin_vel_b[:, 0] - self.cmd[:, 0]) ** 2
        vy_err2 = lin_vel_b[:, 1] ** 2
        wz_err2 = (ang_vel_b[:, 2] - self.cmd[:, 1]) ** 2
        h_err2 = (z - z_target) ** 2
        roll_pitch_rate2 = (ang_vel_b[:, :2] ** 2).sum(1)
        hip_asym = ((self.q[:, self.hq[:2]] - self.q[:, self.hq[2:4]]) ** 2).mean(1)

        rew = (
            0.35 * np.exp(-3.5 * vx_err2)
            + 0.10 * np.exp(-4.0 * vy_err2)
            + 0.25 * np.exp(-1.5 * wz_err2)
            + 0.25 * np.exp(-8.0 * (1.0 - upright))
            + 0.20 * np.exp(-90.0 * h_err2)
            - 0.03 * roll_pitch_rate2
            - 0.02 * hip_asym
            - 0.015 * ((tau / self.torque_cap) ** 2).mean(1)
            - 0.015 * ((a_raw - self.last) ** 2).mean(1)
            - 0.15 * np.minimum(1.0, max_excursion / self.params.hip_diff_abort_margin)
        )

        evolved = np.isclose(self.state[:, 0] - old_time, self.dt, atol=1e-7, rtol=1e-6)
        z_rel = z - z_terrain
        fail = (
            crossed_guard
            | (upright < math.cos(0.75))
            | (z_rel < 0.50 * self.z0)
            | (z_rel > 1.85 * self.z0 + 0.15)
            | ~evolved
            | ~np.isfinite(self.state).all(1)
        )
        trunc = (self.age >= self.max_steps) & ~fail
        rew = np.where(fail, -2.0, rew).astype(np.float32)

        self.last[:] = a_raw
        self.ret += rew
        done = fail | trunc

        # Update per-zone success EMA
        if done.any():
            for i in np.flatnonzero(done):
                zid = self.zone_idx[i]
                self.zone_success_ema[zid] = 0.95 * self.zone_success_ema[zid] + 0.05 * float(trunc[i])

        # Append new observation frame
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
            "motor_torque": (ctrl * self.gain).copy(),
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
