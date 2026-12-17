"""Eight-channel closed-chain recovery. Hip phase is continuous in MuJoCo."""
import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
import sys
import math

import mujoco as mj
from mujoco import rollout
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'balance_full_vehicle_description' / 'training'))
from full_vehicle_env import FullVehicleDynamics, multiply_quat, up_in_body, world_to_body

POSES = ('near_upright', 'front', 'back', 'left', 'right', 'inverted')
JOINTS = (
    ('left_front_hip', 'J05'), ('left_rear_hip', 'J00'),
    ('right_front_hip', 'J12'), ('right_rear_hip', 'J07'),
    ('left_wheel', 'J02'), ('right_wheel', 'J09'),
    ('gimbal_yaw', 'J14', 'head_yaw', 'yaw', 'yaw_joint'),
    ('gimbal_pitch', 'J15', 'head_pitch', 'pitch', 'pitch_joint'),
)
ACT_SYM_IDX = (2, 3, 0, 1, 5, 4, 6, 7)
ACT_SYM_SIGN = (1, 1, 1, 1, 1, 1, -1, 1)
# Base gyro/up, hip phases and differentials, hip rates, wheels,
# yaw sin/cos, pitch, yaw/pitch rates, head gravity/gyro, command history.
OBS_FRAME_SYM_IDX = (*range(6), 9, 10, 11, 6, 7, 8, 14, 15, 12, 13, 17, 16,
                     *range(18, 29), *(29 + k for k in ACT_SYM_IDX))
OBS_FRAME_SYM_SIGN = (-1, 1, -1, 1, -1, 1, *([1] * 12),
                      -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, -1, *ACT_SYM_SIGN)
# Local translational velocity, height error, time, wheel support, motor factors.
PRIV_EXTRA_SYM_IDX = (*range(6), *(6 + k for k in ACT_SYM_IDX))
PRIV_EXTRA_SYM_SIGN = (1, -1, 1, *([1] * 11))
FRAME_DIM = len(OBS_FRAME_SYM_IDX)
ACT_DIM = len(ACT_SYM_IDX)


def build_obs_sym_mapping(frame_stack=5):
    return (tuple(k * FRAME_DIM + i for k in range(frame_stack) for i in OBS_FRAME_SYM_IDX),
            OBS_FRAME_SYM_SIGN * frame_stack)


def load_model(path):
    """Drop only display meshes in explicit-inertia exports before allocating batch copies."""
    if isinstance(path, mj.MjModel):
        return path
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    compiler = root.find('compiler')
    if compiler is None or compiler.get('inertiafromgeom') != 'false' or root.findall('.//include'):
        return mj.MjModel.from_xml_path(str(path))
    for body in root.iter('body'):
        for geom in body.findall('geom'):
            if geom.get('mesh') and geom.get('contype') == geom.get('conaffinity') == '0':
                body.remove(geom)
    used = {elem.get('mesh') for elem in root.iter()}
    for asset in root.findall('asset'):
        for mesh in asset.findall('mesh'):
            if mesh.get('name') not in used:
                asset.remove(mesh)
    compiler.set('meshdir', str(path.parent / compiler.get('meshdir', '.')))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def resolve(m, obj, names):
    for name in names:
        idx = mj.mj_name2id(m, obj, name)
        if idx >= 0:
            return idx
    raise ValueError(f'Missing {obj}: expected one of {names}')


ORIENTATIONS = ((1, 0.18), (1, 1.50), (1, -1.50), (0, 1.50), (0, -1.50), (1, math.pi))
# Tilt bins of the adaptive curriculum, by commanded start angle (rad). Bin 0 is the partial-tilt start
# (25 deg), the last bin is exactly the original start pose. The settled tilt is stored in bank_tilt_deg.
SIDE_ANGLES = (0.44, 0.75, 1.12, 1.50)
INVERTED_ANGLES = (0.79, 1.50, 2.30, math.pi)
NB = 4


@dataclass
class RecoveryDynamics(FullVehicleDynamics):
    scenes: str = 'flat'
    gimbal_active: int = 1
    gimbal_hold_pd: int = 1
    gimbal_yaw_kp: float = 8.0
    gimbal_yaw_kd: float = 0.52
    gimbal_pitch_kp: float = 9.0
    gimbal_pitch_kd: float = 0.46
    gimbal_rand_yaw: float = 0.0
    gimbal_rand_pitch: float = 0.0
    episode_seconds: float = 12.0
    recovery_hold_s: float = 1.0
    recovery_pose: int = -1
    recovery_eval: int = 0
    push_impulse: float = 0.0
    hip_mid_delta_max: float = 0.45
    # Sampled at 50 Hz. The old 2.6 gain oscillates on the unloaded leg.
    hip_kd: float = 0.8
    hip_diff_kp: float = 50.
    hip_diff_kd: float = 1.2
    hip_diff_min: float = -1.10
    hip_diff_max: float = 1.00
    hip_diff_guard_margin: float = 0.26
    substep_feedback: int = 0
    head_pitch_linkage: float = 1.0
    train_ang_tol: float = 0.8
    train_hold_s: float = 0.0
    train_hold_decay: int = 0
    ff_prior: int = 0
    track_w: float = 0.0
    timeout_bootstrap: int = 1
    pose_probs_0n_r2: int = 0
    pb_gamma: float = 0.99
    pb_w_up: float = 3.0
    pb_w_h: float = 1.0
    pb_w_c: float = 1.0
    pb_progress_w: float = 2.0
    pb_posture_w: float = 0.15
    pb_height_cost_w: float = 0.10
    pb_stable_bonus: float = 0.10
    pb_success_bonus: float = 80.0
    pb_unsafe_penalty: float = 15.0
    pb_time_cost: float = 0.10
    pb_fail_penalty: float = 5.0
    stall_pen: float = 0.6
    stall_pen_max_mult: float = 5.0
    stall_ramp_s: float = 1.0
    stall_fail_s: float = 0.0
    stagger_init_age: int = 1
    cur_adaptive: int = 0
    cur_ema_alpha: float = 0.05
    cur_frontier_lo: float = 0.10
    cur_frontier_hi: float = 0.60
    cur_mastered_frac: float = 0.20
    cur_frontier_boost: float = 4.0
    cur_unlock_ema: float = 0.30
    cur_leak: float = 0.03
    cur_full_leak: float = 0.0
    cur_pose_min_prob: float = 0.0
    cur_min_n: int = 10
    cur_pose_prior: str = '1,1,1,3,3,1'
    dr_gate: int = 0
    dr_min_eval_rec: float = 0.0
    dr_full_bin_gate: int = 0
    # ---- stage sampling (protect -> transfer -> full), advanced by the trainer from held-out evaluations
    stage_sampling: int = 0
    stage_protect: str = '0.5,0.1,0.1,0.1,0.1,0.1'
    stage_transfer: str = '0.3,0.14,0.14,0.14,0.14,0.14'
    stage_full: str = '0.2,0.16,0.16,0.16,0.16,0.16'
    stage_inter_share: str = '0.5,0.5,0.0'
    stage_up_near: float = 0.8
    stage_down_near: float = 0.6
    stage_evals: int = 2
    stage_min_fallen_success: int = 2
    stand_blend_alpha: float = 0.0
    pose_reset_probs: str = ''
    pose5_stage_gate: int = 0
    tilt_ladder_deg: str = ''
    ladder_init_rung: int = 0
    ladder_init_angles: str = ''
    ladder_rehearsal: str = ''
    ladder_frozen: int = 0
    guard_forensics: int = 0
    eval_tilt_deg: float = 0.0
    eval_legacy_bin: int = -1


class RecoveryBatch:
    environment_version = 'v6.3_360_head'

    def __init__(self, xml_path, num_envs, threads, seed=0, tuning=None):
        self.params = p = tuning or RecoveryDynamics()
        if p.ff_prior or p.track_w:
            raise ValueError('Six-channel reference sequences are incompatible with mid/diff actions')
        if not (-1.1 <= p.hip_diff_min < p.hip_diff_max <= 1.0 and
                0 < p.hip_diff_guard_margin <= .26 and p.head_pitch_linkage > 0 and
                0 <= p.pb_unsafe_penalty <= 15 and p.frame_stack > 0):
            raise ValueError('Invalid differential limits, linkage, penalty or history length')
        self.m = m = load_model(xml_path)
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.dt = self.params.control_dt
        self.nsub = round(self.dt / self.m.opt.timestep)
        if not np.isclose(self.nsub * self.m.opt.timestep, self.dt):
            raise ValueError('Control period must be a multiple of the physics step')
        self.max_steps = round(self.params.episode_seconds / self.dt)
        obj = mj.mjtObj
        self.base_body = resolve(m, obj.mjOBJ_BODY, ('base_link', 'chassis', 'L00'))
        if m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or m.jnt_bodyid[0] != self.base_body:
            raise ValueError('Expected a floating base as the first joint')
        joints = np.array([resolve(m, obj.mjOBJ_JOINT, names) for names in JOINTS])
        motors = []
        for j in joints:
            match = np.flatnonzero((m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT) &
                                   (m.actuator_trnid[:, 0] == j))
            if len(match) != 1:
                raise ValueError(f'Expected one motor on {m.joint(j).name}')
            motors.append(match[0])
        self.act = np.array(motors)
        self.chassis_act, self.gimbal_act = self.act[:6], self.act[6:]
        m.jnt_limited[joints[:4]] = False
        m.jnt_limited[joints[6]] = False
        m.jnt_limited[joints[7]] = True
        m.jnt_range[joints[7]] = [-.38, .48]
        self.hq, self.hv = m.jnt_qposadr[joints[:6]], m.jnt_dofadr[joints[:6]]
        self.gq, self.gv = m.jnt_qposadr[joints[6:]], m.jnt_dofadr[joints[6:]]
        self.gimbal_kp = np.array([p.gimbal_yaw_kp, p.gimbal_pitch_kp])
        self.gimbal_kd = np.array([p.gimbal_yaw_kd, p.gimbal_pitch_kd])
        self.head_body = int(m.jnt_bodyid[joints[7]]) or self.base_body
        self.head_bodies = set(m.jnt_bodyid[joints[6:]])
        self.head_bodies.update(i for i in range(m.nbody) if m.body(i).name in ('L15', 'L16', 'L17', 'speed_monitor_17mm'))
        changed = True
        while changed:
            changed = False
            for i in range(m.nbody):
                if i not in self.head_bodies and int(m.body_parentid[i]) in self.head_bodies:
                    self.head_bodies.add(i)
                    changed = True
        self.imu_slices = []
        for suffix, size in (('quat', 4), ('gyro', 3), ('accel', 3)):
            idx = mj.mj_name2id(m, obj.mjOBJ_SENSOR, 'head_imu_' + suffix)
            if idx >= 0:
                if m.sensor_dim[idx] != size:
                    raise ValueError('Unexpected head IMU sensor dimension')
                start = int(m.sensor_adr[idx])
                self.imu_slices.append(slice(start, start + size))
        self.imu_mode = 'sensor' if len(self.imu_slices) == 3 else 'fallback'
        self.key = m.key('stand').id
        self.spring_act = np.flatnonzero(m.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
        force = p.gas_spring_force
        self.force = force
        if force not in (0., 50., 100., 150., 200., 250.) or (force and len(self.spring_act) != 2):
            raise ValueError('Expected matching spring actuators and force')
        for i in self.spring_act:
            lo, hi = m.actuator_ctrlrange[i]
            # In-memory fixed tendon controls are selected once, before the first reset.
            if lo == hi and lo in (0, 50, 100, 150, 200, 250):
                m.actuator_ctrlrange[i] = force
                m.key_ctrl[self.key, i] = force
                continue
            if (m.actuator_ctrllimited[i] or (lo != 0.0 or hi != 0.0)) and not lo <= force <= hi:
                raise ValueError('Spring actuator cannot supply requested force')
        self.floor = np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_PLANE).item()
        # MuJoCo otherwise takes the larger friction of the two equal-priority geoms.
        m.geom_priority[self.floor] = max(m.geom_priority) + 1
        m.geom_friction[self.floor, 0] = .85
        self.wheel_geoms = []
        for body in m.jnt_bodyid[joints[4:6]]:
            self.wheel_geoms.append(np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype > 0)).item())
        self.models = [m] * num_envs
        self.mass = float(m.body_mass.sum())
        self.frame_dim, self.act_dim = FRAME_DIM, ACT_DIM
        self.obs_dim = FRAME_DIM * p.frame_stack
        self.priv_dim = self.obs_dim + len(PRIV_EXTRA_SYM_IDX)
        self.curriculum_level = p.initial_level
        self.dr_scale, self.ctbc_ff_scale = 0.0, 0.0
        self.chassis_ff = np.array([8.21, -9.10, 8.34, -9.25, 0., 0.]) if not force else np.zeros(6)
        self.nom_hips = self.m.key_qpos[self.key, self.hq[:4]].copy()
        self.nom_mid = float(self.nom_hips.reshape(2, 2).mean())
        self.nom_diff = float((self.nom_hips[0::2] - self.nom_hips[1::2]).mean())
        self.z0 = float(self.m.key_qpos[self.key, 2])
        self.state_type = mj.mjtState.mjSTATE_FULLPHYSICS
        self.state = np.zeros((num_envs, mj.mj_stateSize(self.m, self.state_type)))
        self.pool = rollout.Rollout(nthread=threads)
        self.data = [mj.MjData(self.m) for _ in range(threads)]
        self.controls = np.zeros((num_envs, self.nsub, self.m.nu))
        self.age = np.zeros(num_envs, int)
        self.ep_steps = np.zeros(num_envs, int)
        self.ret = np.zeros(num_envs)
        self.ret_unshaped = np.zeros(num_envs)
        self.ret_progress = np.zeros(num_envs)
        self.ret_disc = np.zeros(num_envs)
        self.ret_override = np.zeros(num_envs)
        self.ret_rate = np.zeros(num_envs)
        self.ret_rate_applied = np.zeros(num_envs)
        self.ret_latent_rate = np.zeros(num_envs)
        self.ret_cast_err = np.zeros(num_envs)
        self.ret_stall = np.zeros(num_envs)
        self.disc_pow = np.ones(num_envs)
        self.last = np.zeros((num_envs, ACT_DIM))
        self.prev_last = np.zeros_like(self.last)
        self.last_raw = np.zeros((num_envs, ACT_DIM))
        self.prev_raw = np.zeros_like(self.last_raw)
        self.has_prev = np.zeros(num_envs, bool)
        self.rate_cost = np.zeros(num_envs)
        self.latent_rate_cost = np.zeros(num_envs)
        self.stand_ref_xy = np.zeros((num_envs, 2))
        self.stand_ref_hist = np.zeros((num_envs, 1 + p.obs_delay_steps, 2))
        self.last_progress = np.zeros(num_envs)
        self.last_unshaped = np.zeros(num_envs)
        self.stable_steps = np.zeros(num_envs, int)
        self.pose_id = np.zeros(num_envs, int)
        self.motor_scale = np.ones((num_envs, ACT_DIM))
        self.hist = np.zeros((num_envs, p.frame_stack + p.obs_delay_steps, FRAME_DIM), np.float32)
        self.action_hist = np.zeros((num_envs, 1 + p.action_delay_steps, ACT_DIM))
        self.support = np.zeros(num_envs)
        self.head_contact = np.zeros(num_envs, bool)
        self.head_imu_accel = np.zeros((num_envs, 3))
        p = self.params
        self.seed = int(seed)
        self.reset_probs = None
        if p.pose_reset_probs:
            w = np.array(list(map(float, p.pose_reset_probs.split(','))))
            if w.shape != (6,) or (w < 0).any() or not np.isfinite(w.sum()) or w.sum() <= 0:
                raise ValueError('Expected six finite nonnegative pose weights with positive sum')
            self.reset_probs = w / w.sum()
        if p.pose5_stage_gate and (self.reset_probs is None or self.reset_probs[5] != 0):
            raise ValueError('Staging requires an initial zero weight on pose 5')
        self.pose5_stage = self.pose5_streak = 0
        self.panel_seeds = set()
        self.panel_alpha = p.stand_blend_alpha
        self.ladder = ()
        if p.tilt_ladder_deg and not p.recovery_eval:
            deg = tuple(dict.fromkeys(map(float, p.tilt_ladder_deg.split(','))))
            if (len(deg) < 2 or deg[-1] != 90 or not all(0 < a < b for a,b in zip(deg, deg[1:]))
                    or not 0 <= p.ladder_init_rung < len(deg)):
                raise ValueError('Expected increasing positive tilt ladder ending at 90 and valid initial rung')
            self.ladder = deg
        self.nb = 1 if p.recovery_eval else len(self.ladder) or NB
        self.width = self.nb if self.ladder else NB
        self.pose_rung = np.zeros(6, int)
        self.pose_rung[1:5] = p.ladder_init_rung
        if self.ladder and p.ladder_init_angles:
            angs = tuple(map(float, p.ladder_init_angles.split(',')))
            if len(angs) != 4 or any(a not in self.ladder for a in angs):
                raise ValueError('Expected 4 ladder_init_angles present in tilt_ladder_deg')
            for pid, a in enumerate(angs, 1):
                self.pose_rung[pid] = self.ladder.index(a)
        self.cleared = set(map(int, filter(None, p.ladder_rehearsal.split(','))))
        if not self.cleared <= {1, 2, 3, 4}:
            raise ValueError('Rehearsal directions must be poses 1..4')
        for pid in self.cleared:
            self.pose_rung[pid] = self.nb - 1
        self.passed = [-1] * 6
        self.qualifying = [0] * 6
        self.blocked = [0] * 6
        self.review = set()
        self.bisected = set()
        self.routes = [list(self.ladder) for _ in POSES]
        self.pose_starts = np.zeros(6, int)
        self.pose_completed = np.zeros(6, int)
        self.pose_steps = np.zeros(6, int)
        self.diagnostics = {}
        self.diag = {key: np.zeros(self.n) for key in (
            'initial_h', 'max_h', 'peak_up_z', 'lift_onset', 'first_capture', 'first_positive_g',
            'first_wheel_contact', 'first_head_contact', 'support_loss', 'hold_interruptions',
            'max_hold', 'start_g', 'entered_from_zero', 'strict_success')}
        self.episode_deg = np.zeros(self.n)
        self.adverse = False
        self.ring = {}
        self.ring_index = 0
        self.reset_index = np.zeros(self.n, int)
        self.contacts = np.zeros((self.n, 3), bool)
        self.bin_id = np.zeros(num_envs, int)
        self.still_steps = np.zeros(num_envs, int)
        self.phi = np.zeros(num_envs)
        self.cell_ema = np.zeros((6, self.width))
        self.cell_n = np.zeros((6, self.width), int)
        self.cell_valid = np.zeros((6, self.width), bool)
        self.cell_valid[0, 0] = True
        self.cell_valid[1:, :self.nb] = True
        prior = np.array([float(x) for x in p.cur_pose_prior.split(',')])
        if prior.shape != (6,):
            raise ValueError('cur_pose_prior needs 6 comma separated numbers')
        self.pose_prior = prior
        self.fallen_success_total = 0
        self.fallen_full_success_total = 0
        self.last_eval_rec = 0.0
        self.stage = 0
        self._stage_up = self._stage_down = 0
        self.pose_bank, self.bank_tilt_deg = self._make_pose_bank()
        self.reset(np.arange(num_envs))
        if not p.recovery_eval and p.stagger_init_age:
            self.age[:] = self.rng.integers(0, self.max_steps, size=self.n)

    @property
    def q(self):
        return self.state[:, 1:1 + self.m.nq]

    @property
    def v(self):
        return self.state[:, 1 + self.m.nq:1 + self.m.nq + self.m.nv]

    def set_curriculum_level(self, level):
        self.curriculum_level = int(np.clip(level, 0, 4))

    def set_dr_scale(self, scale):
        if self.params.dr_gate:  # the gate (update_dr_gate) owns dr_scale
            return
        self.dr_scale = float(np.clip(scale, 0., 1.))

    def set_ctbc_ff_scale(self, scale):
        self.ctbc_ff_scale = 0.0

    # ------------------------------------------------------------------ start poses

    def _head_pd(self, q, v, action, up):
        yaw, pitch = q[..., self.gq].T
        active = np.clip((.95 - up) / .10, 0., 1.)
        yaw_err = active * action[..., 0] - (1 - active) * np.arctan2(np.sin(yaw), np.cos(yaw))
        pitch_err = active * np.clip(.48 * action[..., 1], -.38, .48) - pitch
        error = np.stack((yaw_err, pitch_err), axis=-1)
        tau = self.gimbal_kp * error - self.gimbal_kd * v[..., self.gv]
        tau[..., 1] *= self.params.head_pitch_linkage
        if self.params.guard_forensics:
            self.requested_head = tau
        return np.clip(tau, [-6.65, -3.91], [6.65, 3.91])

    def _bin_angles(self, pid):
        axis, ang = ORIENTATIONS[pid]
        if pid == 0:
            return axis, (ang,)
        mags = INVERTED_ANGLES if pid == 5 else SIDE_ANGLES
        if pid != 5:
            if self.ladder:
                mags = tuple(map(math.radians, self.ladder[:-1])) + (SIDE_ANGLES[-1],)
            elif self.params.recovery_eval and self.params.eval_tilt_deg:
                mags = (math.radians(self.params.eval_tilt_deg),)
            elif self.params.recovery_eval and self.params.eval_legacy_bin >= 0:
                mags = (SIDE_ANGLES[self.params.eval_legacy_bin],)
        sign = 1.0 if ang > 0 else -1.0
        angles = tuple(sign * m for m in mags)
        return axis, (angles[-1:] if self.params.recovery_eval else angles)

    def _lift_above_ground(self, d, clearance=0.002):
        mj.mj_fwdPosition(self.m, d)
        lowest = 1.0
        for i in range(self.m.ngeom):
            if i == self.floor or not self.m.geom_contype[i]:
                continue
            R = d.geom_xmat[i].reshape(3, 3)
            size = self.m.geom_size[i]
            if self.m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                radius = np.abs(R[2]) @ size
            elif self.m.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
                radius = size[0]
            elif self.m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
                radius = size[0] + size[1] * abs(R[2, 2])
            else:
                radius = size[1] * abs(R[2, 2]) + size[0] * np.sqrt(max(0, 1 - R[2, 2] ** 2))
            lowest = min(lowest, d.geom_xpos[i, 2] - radius)
        d.qpos[2] -= lowest - clearance

    def _make_pose_bank(self):
        banks, tilts = [], []
        d = self.data[0]
        for pid in range(6):
            axis, angles = self._bin_angles(pid)
            bins, bin_tilt = [], []
            for b in range(self.nb):
                angle = angles[min(b, len(angles) - 1)]
                if self.ladder and pid == 5:
                    angle = INVERTED_ANGLES[-1]
                full_bin = pid == 0 or angle == ORIENTATIONS[pid][1]
                partial = 1 <= pid <= 4 and not full_bin and bool(self.ladder or self.params.eval_tilt_deg)
                poses, tl = [], []
                offsets = (-.08, .05, .16) if self.params.recovery_eval else (-.12, 0.0, .12)
                if partial:
                    offsets = (-.01, 0., .01)
                for offset in offsets:
                    mj.mj_resetDataKeyframe(self.m, d, self.key)
                    d.qpos[3:7] = 0
                    d.qpos[3] = math.cos((angle + offset) / 2)
                    d.qpos[4 + axis] = math.sin((angle + offset) / 2)
                    d.qpos[2] = 1.0
                    self._lift_above_ground(d, .002)
                    # Fallen starts are gravity-settled states, with no base teleport in an episode.
                    if pid and (full_bin or partial):
                        # Intermediate tilts are unstable equilibria. Restrain orientation only
                        # during initialization, letting gravity load the linkage and contacts.
                        orientation = d.qpos[3:7].copy()
                        for sub in range(250 if full_bin else 80):
                            if partial:
                                d.qpos[3:7] = orientation
                                d.qvel[3:6] = 0
                            if sub % self.nsub == 0:
                                d.ctrl[self.gimbal_act] = self._head_pd(d.qpos, d.qvel, np.zeros(2), 1.)
                            d.ctrl[self.chassis_act[:4]] = np.clip(60.0 * (self.nom_hips - d.qpos[self.hq[:4]]) - 2.6 * d.qvel[self.hv[:4]], -24.96, 24.96)
                            if len(self.spring_act):
                                d.ctrl[self.spring_act] = +float(self.params.gas_spring_force)
                            mj.mj_step(self.m, d)
                        if partial:
                            d.qpos[3:7] = orientation
                    if self.gimbal_act.size:
                        d.qpos[self.gq] = 0
                        # Preserve floor support after neutralizing a settled head.
                        self._lift_above_ground(d, 0.0 if pid and (full_bin or partial) else .002)
                    d.time = 0
                    d.qvel[:] = 0
                    mj.mj_forward(self.m, d)
                    if not np.isfinite(d.qpos).all() or np.max(np.abs(d.efc_pos[:12])) > .005:
                        if full_bin:
                            raise ValueError(f'Unstable recovery start {POSES[pid]}')
                        continue  # partial-tilt start that does not settle cleanly: drop it
                    state = np.empty(self.state.shape[1])
                    mj.mj_getState(self.m, d, state, self.state_type)
                    if not np.isfinite(state).all():
                        raise ValueError('Invalid settled state')
                    if (self.ladder or partial) and 1 <= pid <= 4 and d.qpos[3]*d.qpos[4 + axis]*angle <= 0:
                        raise ValueError(f'Wrong tilt direction {pid=} {b=}')
                    poses.append(state)
                    upz = float(up_in_body(d.qpos[3:7][None])[0, 2])
                    tl.append(math.degrees(math.acos(max(-1.0, min(1.0, upz)))))
                if not poses:
                    raise ValueError(f'No stable start for {POSES[pid]} bin {b}')
                while len(poses) < 3:  # keep the bank rectangular
                    poses.append(poses[len(poses) % max(1, len(poses))])
                    tl.append(tl[len(tl) % max(1, len(tl))])
                bins.append(poses[:3])
                bin_tilt.append(tl[:3])
            banks.append(bins)
            tilts.append(bin_tilt)
        return np.asarray(banks), np.asarray(tilts)


    def _insert_angle(self, pid, deg):
        # Extend only this direction's route. Reindex live rows and counters by
        # physical angle so that earlier episodes cannot qualify the new rung.
        if deg not in self.ladder:
            j = int(np.searchsorted(self.ladder, deg))
            self.ladder = tuple(sorted((*self.ladder, deg)))
            self.width = self.nb = len(self.ladder)
            self.pose_rung[self.pose_rung >= j] += 1
            self.bin_id[self.bin_id >= j] += 1
            self.passed = [x + int(x >= j) for x in self.passed]
            for key in ('cell_n', 'cell_ema', 'cell_valid'):
                setattr(self, key, np.insert(getattr(self, key), j, 0, axis=1))
            self.pose_bank, self.bank_tilt_deg = self._make_pose_bank()
        if deg not in self.routes[pid]:
            self.routes[pid].append(deg)
            self.routes[pid].sort()
        self.pose_rung[pid] = self.ladder.index(deg)
        self.cell_valid[pid, self.pose_rung[pid]] = True

    def advance_panel(self, ev):
        seed = ev.get('panel_seed')
        if seed is None or seed in self.panel_seeds or ev.get('episodes') != 60:
            return
        poses = ev.get('per_pose', {})
        if (ev.get('mode') != 'mean' or not ev.get('full_difficulty') or
                any(poses.get(k, {}).get('episodes') != 10 for k in POSES)):
            return
        if ev.get('alpha') != self.params.stand_blend_alpha:
            return
        self.panel_seeds.add(seed)
        if self.panel_alpha != ev['alpha']:
            self.panel_alpha = ev['alpha']
            self.pose5_streak = self.pose5_stage = 0
            self.qualifying = [0] * 6
        if self.params.pose5_stage_gate:
            if all(poses[k]['success_rate'] >= .8 for k in POSES[1:5]):
                self.pose5_streak += 1
                if self.pose5_streak >= 2:
                    self.pose5_stage = min(2, self.pose5_stage + 1)
                    self.pose5_streak = 0
            else:
                self.pose5_streak = self.pose5_stage = 0
        if not self.ladder:
            return
        for pid in range(1, 5):
            if pid in self.cleared or pid in self.review:
                continue
            row = ev.get('candidates', {}).get(POSES[pid], {})
            j = self.pose_rung[pid]
            angle = self.ladder[j]
            if row.get('angle') != angle or row.get('episodes_per_mode') != 10:
                self.qualifying[pid] = self.blocked[pid] = 0
                continue
            ok = row['mean'] >= 8 and row['sampled'] >= 5
            self.qualifying[pid] = self.qualifying[pid] + 1 if ok else 0
            self.blocked[pid] = self.blocked[pid] + 1 if row['mean'] <= 2 else 0
            if self.qualifying[pid] >= 2 and self.cell_n[pid, j] >= 20:
                self.passed[pid] = int(j)
                self.qualifying[pid] = 0
                if angle == 90:
                    self.cleared.add(pid)
                else:
                    self.pose_rung[pid] = self._next(pid)
            elif self.blocked[pid] >= 2:
                self.blocked[pid] = 0
                if self.passed[pid] == -1 and angle in (25, 22):
                    self._insert_angle(pid, angle - 3)
                elif self.passed[pid] >= 0 and pid not in self.bisected:
                    self.bisected.add(pid)
                    self._insert_angle(pid, (self.ladder[self.passed[pid]] + angle) / 2)
                else:
                    self.review.add(pid)

    def _next(self, pid):
        here = self.ladder[self.pose_rung[pid]]
        return self.ladder.index(next((a for a in self.routes[pid] if a > here), 90))

    def curriculum_state(self):
        keys = ('pose5_stage', 'pose5_streak', 'panel_seeds', 'panel_alpha', 'ladder', 'routes',
                'pose_rung', 'passed', 'cleared', 'qualifying', 'blocked', 'review', 'bisected',
                'cell_n', 'cell_ema', 'cell_valid', 'pose_starts', 'pose_steps', 'pose_completed',
                'fallen_success_total', 'fallen_full_success_total', 'last_eval_rec', 'stage',
                '_stage_up', '_stage_down', 'diagnostics')
        return dict(values={k: getattr(self, k) for k in keys}, rng=self.rng.bit_generator.state,
                    initial=self.params.tilt_ladder_deg, init_angles=self.params.ladder_init_angles,
                    force=self.force)

    def restore_curriculum(self, state):
        if state and state['initial'] == self.params.tilt_ladder_deg and state.get('init_angles', '') == self.params.ladder_init_angles:
            old = self.ladder
            for k, v in state['values'].items():
                setattr(self, k, v)
            if old != self.ladder:
                self.width = self.nb = len(self.ladder)
                self.pose_bank, self.bank_tilt_deg = self._make_pose_bank()
            self.rng.bit_generator.state = state['rng']
            if self.panel_alpha != self.params.stand_blend_alpha or state['force'] != self.force:
                self.qualifying = [0] * 6
                self.blocked = [0] * 6
                self.pose5_streak = 0
                self.panel_alpha = self.params.stand_blend_alpha
                if not self.params.ladder_frozen:
                    self.pose5_stage = 0
        else:
            self.pose_starts.fill(0)
        self.reset(np.arange(self.n))

    def _stage_probs(self):
        p = self.params
        return np.array([float(x) for x in (p.stage_protect, p.stage_transfer, p.stage_full)[self.stage].split(',')])

    def on_eval(self, ev):
        """Record strict eval recovery rate for DR gating and advance stage gates when stage_sampling is active."""
        self.last_eval_rec = float(ev.get('recovery_success_rate', 0.0))
        p = self.params
        if not p.ladder_frozen and not self.adverse and not ev.get('adverse'):
            self.advance_panel(ev)
        if not p.stage_sampling:
            return None
        rates = {k: v['success_rate'] for k, v in ev['per_pose'].items()}
        near = rates['near_upright']
        fallen_ok = sum(rates[k] > 0 for k in POSES[1:])
        up_ok = near >= p.stage_up_near and (self.stage != 1 or fallen_ok >= p.stage_min_fallen_success)
        if self.stage == 2 and near < p.stage_down_near or self.stage == 1 and near < p.stage_down_near:
            self._stage_down += 1; self._stage_up = 0
        elif up_ok and self.stage < 2:
            self._stage_up += 1; self._stage_down = 0
        else:
            self._stage_up = self._stage_down = 0
        if self._stage_up >= p.stage_evals:
            self.stage += 1; self._stage_up = self._stage_down = 0
        elif self._stage_down >= p.stage_evals and self.stage > 0:
            self.stage -= 1; self._stage_up = self._stage_down = 0
        return ('protect', 'transfer', 'full')[self.stage]

    # ------------------------------------------------------------------ curriculum
    def _cell_probs(self):
        p = self.params
        ema, n, valid = self.cell_ema, self.cell_n, self.cell_valid
        mastered = valid & (n >= p.cur_min_n) & (ema > p.cur_frontier_hi)
        unlocked = np.zeros((6, self.width), bool)
        unlocked[:, 0] = True
        for b in range(1, self.width):
            unlocked[:, b] = (n[:, b - 1] >= p.cur_min_n) & (ema[:, b - 1] >= p.cur_unlock_ema)
        unlocked &= valid
        frontier = (ema >= p.cur_frontier_lo) & (ema <= p.cur_frontier_hi)
        leak_mat = np.full((6, self.width), p.cur_leak, dtype=float)
        if p.cur_full_leak > 0:
            leak_mat[:, self.nb - 1] = max(p.cur_leak, p.cur_full_leak)
        weights = np.where(unlocked & ~mastered, np.where(frontier, p.cur_frontier_boost, 1.0),
                           np.where(valid & ~mastered, leak_mat, 0.0)) * self.pose_prior[:, None]
        keep = mastered.astype(float)
        if keep.sum() == 0:
            keep[0, 0] = 1.0  # retention anchor: near-upright start
        keep /= keep.sum()
        if weights.sum() <= 0:
            weights = np.zeros((6, self.width))
            weights[1:, self.nb - 1] = 1.0
        weights /= weights.sum()
        probs = p.cur_mastered_frac * keep + (1.0 - p.cur_mastered_frac) * weights
        if p.cur_pose_min_prob > 0:
            floor_p = min(float(p.cur_pose_min_prob), 1.0 / 6.0)
            p2 = probs.copy()
            row_sums = p2.sum(axis=1, keepdims=True)
            fallback = np.where(valid, 1.0, 0.0)
            fallback /= np.maximum(fallback.sum(axis=1, keepdims=True), 1.0)
            pose_dist = np.where(row_sums > 0, p2 / np.maximum(row_sums, 1e-12), fallback)
            probs = (1.0 - 6.0 * floor_p) * p2 + floor_p * pose_dist
            probs /= probs.sum()
        if self.reset_probs is not None and not self.ladder and not p.cur_adaptive:
            probs.fill(0)
            probs[0, 0] = 1.
            probs[1:, -1] = 1.
        if self.ladder:
            weights = probs.sum(1)
            probs.fill(0)
            probs[0, 0], probs[5, -1] = weights[0], weights[5]
            for pid in range(1, 5):
                b = self.pose_rung[pid]
                slots = ((-1, .6), (self.ladder.index(self.routes[pid][-2]), .3), (self.ladder.index(self.routes[pid][0]), .1)) if pid in self.cleared else (
                    (self.passed[pid] if self.passed[pid] >= 0 else self.ladder.index(self.routes[pid][0]), .2), (b, .55), (self._next(pid), .15), (-1, .1))
                for j, share in slots:
                    probs[pid, j] += share
                if not weights[pid] and self.reset_probs is None:
                    probs[pid] = 0
                elif self.reset_probs is None:
                    probs[pid] *= weights[pid]
        if self.reset_probs is not None and not p.recovery_eval:
            # Last operation on pose mass. Preserve only conditional difficulty weights.
            mass = self.reset_probs.copy()
            if p.pose5_stage_gate:
                mass[5] = self.pose5_stage * .05
                mass[:5] *= 1 - mass[5]
            for i in range(6):
                if probs[i].sum() == 0:
                    probs[i, -1 if i else 0] = 1
                probs[i] *= mass[i] / probs[i].sum()
        return probs.reshape(-1), unlocked

    def _record_outcomes(self, terminal, success):
        ids = np.flatnonzero(terminal)
        if not len(ids):
            return
        p = self.params
        for i in ids:
            pid, b = self.pose_id[i], self.bin_id[i]
            a = max(p.cur_ema_alpha, 1.0 / (self.cell_n[pid, b] + 1))
            self.cell_ema[pid, b] += a * (float(success[i]) - self.cell_ema[pid, b])
            self.cell_n[pid, b] += 1
        self.fallen_success_total += int((success[ids] & (self.pose_id[ids] > 0)).sum())
        self.fallen_full_success_total += int((success[ids] & (self.pose_id[ids] > 0) & (self.bin_id[ids] == self.nb - 1)).sum())

    def update_dr_gate(self, recent_succ):
        if not self.params.dr_gate:
            return
        p = self.params
        succ_count = self.fallen_full_success_total if p.dr_full_bin_gate else self.fallen_success_total
        eval_ok = (p.dr_min_eval_rec <= 0.0) or (self.last_eval_rec >= p.dr_min_eval_rec)
        if succ_count <= 0:
            self.dr_scale = 0.0
        elif self.dr_scale <= 0.0:
            self.dr_scale = 0.15 if eval_ok else 0.0
        elif recent_succ >= 0.72 and eval_ok:
            self.dr_scale = min(0.75, self.dr_scale + 0.025)

    def on_update(self, iteration, recent_succ):
        """Called once per PPO update by the trainer. Returns a JSON-able status dict."""
        p = self.params
        self.update_dr_gate(recent_succ)
        probs, unlocked = self._cell_probs()
        if p.stage_sampling and self.reset_probs is None and not self.ladder:
            sp = self._stage_probs()
            pose_probs = np.round(sp / sp.sum(), 3).tolist()
        else:
            pose_probs = np.round(probs.reshape(6, self.width).sum(1), 3).tolist()
        return {'stage': self.stage, 'dr_scale': round(self.dr_scale, 4),
                'fallen_success_total': int(self.fallen_success_total),
                'fallen_full_success_total': int(self.fallen_full_success_total),
                'last_eval_rec': round(self.last_eval_rec, 4),
                'cell_ema': np.round(self.cell_ema, 3).tolist(), 'cell_n': self.cell_n.tolist(),
                'pose_probs': pose_probs, 'pose_starts': self.pose_starts.tolist(),
                'pose_steps': self.pose_steps.tolist(), 'pose_completed': self.pose_completed.tolist(),
                'pose5_stage': self.pose5_stage, 'pose_rung': self.pose_rung.tolist(),
                'rung_degrees': list(self.ladder), 'cleared': sorted(self.cleared),
                'passed': self.passed.copy(), 'qualifying': self.qualifying.copy(),
                'rung_diagnostics': self.diagnostics, 'review': sorted(self.review),
                'unlocked_bins': unlocked.sum(1).tolist()}

    # ------------------------------------------------------------------ reset / observation
    def reset(self, ids):
        ids = np.asarray(ids)
        count = len(ids)
        if not count:
            return
        p = self.params
        if not p.recovery_eval and (self.reset_probs is not None or self.ladder):
            probs, _ = self._cell_probs()
            cell = self.rng.choice(probs.size, count, p=probs)
            pid, bid = divmod(cell, self.width)
        elif p.stage_sampling and not p.recovery_eval and p.recovery_pose < 0:
            pid = self.rng.choice(6, count, p=self._stage_probs() / self._stage_probs().sum())
            share = float(p.stage_inter_share.split(',')[self.stage])
            inter = (self.rng.random(count) < share) & (pid > 0) & (self.nb > 1)
            bid = np.where(pid > 0, np.where(inter, 1, self.nb - 1), 0)
        elif p.cur_adaptive and not p.recovery_eval and p.recovery_pose < 0:
            probs, _ = self._cell_probs()
            cell = self.rng.choice(6 * self.width, count, p=probs)
            pid, bid = cell // self.width, cell % self.width
        else:
            # Keep all fall directions represented throughout the curriculum.
            level0 = [.10, .22, .22, .16, .16, .14] if p.pose_probs_0n_r2 else [.70, .12, .12, .02, .02, .02]
            probs = (level0, [.30, .25, .25, .07, .07, .06],
                     [.15, .25, .25, .12, .12, .11], [.10, .22, .22, .16, .16, .14], [1/6] * 6)[self.curriculum_level]
            pid = self.rng.choice(6, count, p=probs)
            if p.recovery_eval:
                pid = ids % 6
            if p.recovery_pose >= 0:
                pid[:] = p.recovery_pose
            bid = np.where(pid > 0, self.nb - 1, 0)
        self.reset_index[ids] += 1
        self.pose_starts += np.bincount(pid, minlength=6)
        self.pose_id[ids] = pid
        self.bin_id[ids] = bid
        if self.ladder:
            self.episode_deg[ids] = np.asarray(self.ladder)[bid]
        else:
            if p.recovery_eval:
                angle = math.degrees(SIDE_ANGLES[p.eval_legacy_bin]) if p.eval_legacy_bin >= 0 else 90.
                self.episode_deg[ids] = p.eval_tilt_deg or angle
            else:
                self.episode_deg[ids] = np.degrees(np.asarray(SIDE_ANGLES)[bid])
        self.episode_deg[ids[pid == 0]] = 0
        self.episode_deg[ids[pid == 5]] = 180
        self.state[ids] = self.pose_bank[pid, bid, self.rng.integers(0, 3, count)]
        self.q[ids, :2] = self.rng.uniform(-1, 1, (count, 2))
        self.age[ids] = self.ret[ids] = self.stable_steps[ids] = 0
        self.still_steps[ids] = self.ep_steps[ids] = 0
        self.ret_unshaped[ids] = self.ret_progress[ids] = self.ret_disc[ids] = 0.0
        self.ret_override[ids] = self.ret_rate[ids] = self.ret_stall[ids] = 0.0
        self.ret_rate_applied[ids] = self.ret_latent_rate[ids] = self.ret_cast_err[ids] = 0.0
        self.disc_pow[ids] = 1.0
        if self.gimbal_act.size:
            self.v[np.ix_(ids, self.gv)] = 0
            self.q[np.ix_(ids, self.gq)] = 0
            if not p.recovery_eval and (p.gimbal_rand_yaw > 0 or p.gimbal_rand_pitch > 0):
                yaw, pitch = max(0., p.gimbal_rand_yaw), max(0., p.gimbal_rand_pitch)
                self.q[np.ix_(ids, self.gq)] = self.rng.uniform(
                    [-yaw, max(-pitch, -.38)], [yaw, min(pitch, .48)], (count, 2))
                # Near-upright is lifted below after its roll perturbation.
                d = self.data[0]
                for i in ids[pid != 0]:
                    d.qpos[:] = self.q[i]
                    self._lift_above_ground(d, 0.0 if self.bin_id[i] == self.nb - 1 else .002)
                    self.q[i, 2] = d.qpos[2]
        if not p.recovery_eval:
            near_mask = pid == 0
            if near_mask.any():
                near_ids = ids[near_mask]
                nk = len(near_ids)
                flip = np.where(self.rng.random(nk) < 0.5, -1.0, 1.0)
                self.q[near_ids, 5] *= flip
                roll = self.rng.uniform(-0.15, 0.15, nk)
                q_roll = np.stack((np.cos(0.5 * roll), np.sin(0.5 * roll), np.zeros(nk), np.zeros(nk)), axis=1)
                self.q[near_ids, 3:7] = multiply_quat(q_roll, self.q[near_ids, 3:7])
                d = self.data[0]
                for i in near_ids:
                    d.qpos[:] = self.q[i]
                    self._lift_above_ground(d, 0.002)
                    self.q[i, 2] = d.qpos[2]
                self.v[near_ids, :2] += self.rng.uniform(-0.15, 0.15, (nk, 2))
                self.v[near_ids, 3:5] += self.rng.uniform(-0.35, 0.35, (nk, 2))
        self.last[ids] = self.prev_last[ids] = 0
        self.last_raw[ids] = self.prev_raw[ids] = 0.0
        self.stand_ref_xy[ids] = self.q[ids, :2].copy()
        self.stand_ref_hist[ids] = 0.0
        self.has_prev[ids] = False
        self.action_hist[ids] = 0
        self._randomize(ids)
        self.controls[ids] = 0.
        self.controls[np.ix_(ids, np.arange(self.nsub), self.spring_act)] = self.force
        self.hist[ids] = self._frame(ids)[:, None]
        if self.ladder or p.recovery_eval or p.guard_forensics:
            for arr in self.diag.values():
                arr[ids] = 0
            self.diag['initial_h'][ids] = self.diag['max_h'][ids] = self.q[ids, 2]
            self.diag['peak_up_z'][ids] = up_in_body(self.q[ids, 3:7])[:, 2]
        self.phi[ids] = self._phi(up_in_body(self.q[ids, 3:7])[:, 2], self.q[ids, 2], self.support[ids])

    def _randomize(self, ids):
        """Changes are episode-local even when a subset of rows auto-reset."""
        s = float(np.clip(self.dr_scale, 0, 1))
        self.motor_scale[ids] = 1.
        if s:
            self.motor_scale[ids] += self.rng.uniform(-.12, .12, (len(ids), ACT_DIM)) * s
        wheels = self.hv[4:]
        for i in ids:
            if not s:
                self.models[i] = self.m
                continue
            if self.models[i] is self.m:
                self.models[i] = copy.copy(self.m)
            model = self.models[i]
            model.geom_friction[self.floor, 0] = .85 + s * self.rng.uniform(-.4, .3)
            for field, lo, hi in (('dof_damping', .5, 2.), ('dof_frictionloss', .4, 1.8),
                                  ('dof_armature', .7, 1.4)):
                factor = 1 + s * (self.rng.uniform(lo, hi, 2) - 1)
                getattr(model, field)[wheels] = getattr(self.m, field)[wheels] * factor

    def _sensors(self, ids):
        """Refresh at the actual observation time. Rollout sensordata lags by one physics step."""
        d = self.data[0]
        imu = np.empty((len(ids), 6))
        motion = np.empty(6)
        for k, i in enumerate(ids):
            m = self.models[i]
            mj.mj_setState(m, d, self.state[i], self.state_type)
            d.qacc_warmstart[:] = 0.
            d.ctrl[:] = self.controls[i, -1]
            mj.mj_forward(m, d)
            if self.imu_mode == 'sensor':
                quat, gyro, accel = (d.sensordata[sl] for sl in self.imu_slices)
                imu[k, :3] = -up_in_body(quat[None])[0]
                imu[k, 3:] = gyro
                self.head_imu_accel[i] = accel
            else:
                # XBODY refers to the regular body frame, not the rotated inertial frame.
                args = (m, d, mj.mjtObj.mjOBJ_XBODY, self.head_body, motion, 1)
                imu[k, :3] = -d.xmat[self.head_body, 6:9]
                mj.mj_objectVelocity(*args)
                imu[k, 3:] = motion[:3]
                mj.mj_rnePostConstraint(m, d)
                mj.mj_objectAcceleration(*args)
                self.head_imu_accel[i] = motion[3:]
            touch = set()
            for c in d.contact:
                if self.floor in (c.geom1, c.geom2) and c.dist <= .003:
                    touch.add(c.geom2 if c.geom1 == self.floor else c.geom1)
            self.contacts[i, :2] = [g in touch for g in self.wheel_geoms]
            self.support[i] = .5 * sum(g in touch for g in self.wheel_geoms)
            self.head_contact[i] = any(m.geom_bodyid[g] in self.head_bodies for g in touch)
            self.contacts[i, 2] = self.head_contact[i]
        return imu

    def _frame(self, ids=None):
        ids = np.arange(self.n) if ids is None else np.asarray(ids)
        q, v = self.q[ids], self.v[ids]
        hips = q[:, self.hq[:4]].reshape(-1, 2, 2)
        rates = v[:, self.hv[:4]].reshape(-1, 2, 2)
        mid = hips.mean(2)
        phases = np.stack((np.sin(mid), np.cos(mid), hips[:, :, 0] - hips[:, :, 1]), 2)
        speed = np.stack((rates.mean(2), rates[:, :, 0] - rates[:, :, 1]), 2)
        yaw, pitch = q[:, self.gq].T
        imu = self._sensors(ids)
        # Free-joint rotational qvel is already in the base frame.
        frame = np.column_stack((.25 * v[:, 3:6], up_in_body(q[:, 3:7]), phases.reshape(-1, 6),
                                 .12 * speed.reshape(-1, 4), .05 * v[:, self.hv[4:]],
                                 np.sin(yaw), np.cos(yaw), pitch, .2 * v[:, self.gv],
                                 imu[:, :3], .25 * imu[:, 3:], self.last[ids]))
        return np.clip(np.nan_to_num(frame), -20, 20).astype(np.float32)

    def observe(self):
        return self.hist[:, :self.params.frame_stack].reshape(self.n, self.obs_dim).copy()

    def observe_privileged(self):
        vel = world_to_body(self.q[:, 3:7], self.v[:, :3])
        return np.column_stack((self.observe(), vel, self.q[:, 2] - self.z0, self.age / self.max_steps,
                                self.support, self.motor_scale)).astype(np.float32)

    def _phi(self, up, height, contact):
        p = self.params
        return (p.pb_w_up * (1.0 + np.clip(up, -1.0, 1.0)) / 2.0
                + p.pb_w_h * np.clip(height / self.z0, 0.0, 1.1)
                + p.pb_w_c * contact)

    def _diff_hip_torques(self, mid_tau, target, ff_term):
        p = self.params
        hips = self.q[:, self.hq[:4]].reshape(-1, 2, 2)
        diff = hips[:, :, 0] - hips[:, :, 1]
        speed = self.v[:, self.hv[:4]]
        rate = speed[:, 0::2] - speed[:, 1::2]
        diff_tau = .5 * (p.hip_diff_kp * (target - diff) - p.hip_diff_kd * rate)
        # Start braking before an outward-moving linkage reaches the soft limit.
        predicted = diff + 1.5 * self.dt * rate
        diff_tau += p.hip_kp * (np.clip(predicted, p.hip_diff_min, p.hip_diff_max) - predicted)
        tau = np.stack((mid_tau + diff_tau, mid_tau - diff_tau), 2).reshape(-1, 4)
        tau += ff_term
        # Back EMF derates driving torque. Braking retains the current-limited torque.
        cap = p.hip_limit * p.hip_efficiency * self.motor_scale[:, :4] * np.clip(
            1 - np.sign(tau) * speed / p.hip_speed_limit, 0, 1)
        return tau, np.clip(tau, -cap, cap)

    def torques(self, action):
        p = self.params
        action = np.clip(action, -1., 1.)
        up = up_in_body(self.q[:, 3:7])[:, 2]
        hips = self.q[:, self.hq[:4]].reshape(-1, 2, 2)
        q_mid = hips.mean(2)
        speed = self.v[:, self.hv]
        v_mid = 0.5 * (speed[:, :4:2] + speed[:, 1:4:2])
        # Periodic restoring torque around nominal standing mid without blocking 360-deg turns.
        bias = 0.225 * np.tanh(np.sin(q_mid - self.nom_mid) / 0.225)
        mid_tau = p.hip_kp * (p.hip_mid_delta_max * action[:, :4:2] - bias) - p.hip_kd * v_mid
        d_act = action[:, 1:4:2]
        target = np.clip(0.65 + 0.35 * d_act - 1.40 * np.minimum(d_act, 0.0) ** 2,
                         p.hip_diff_min, p.hip_diff_max)
        gate = np.clip((up - .65) / .25, 0., 1.)
        ff_term = gate[:, None] * self.chassis_ff[:4]
        self._last_mid_tau = mid_tau
        self._last_diff_target = target
        self._last_ff_term = ff_term
        tau, hip_applied = self._diff_hip_torques(mid_tau, target, ff_term)
        wheel_cap = min(4.2, p.wheel_output_limit, p.wheel_rotor_limit * p.wheel_ratio * p.wheel_efficiency)
        wheel_cap *= np.clip(1 - np.abs(speed[:, 4:]) / p.wheel_no_load_speed, 0., 1.)
        wheels = np.clip(p.wheel_output_limit * action[:, 4:6] * self.motor_scale[:, 4:6], -wheel_cap, wheel_cap)
        head = self._head_pd(self.q, self.v, action[:, 6:] * self.motor_scale[:, 6:], up)
        if p.guard_forensics:
            self.requested = np.column_stack((tau, p.wheel_output_limit * action[:, 4:6] *
                                               self.motor_scale[:, 4:6], self.requested_head))
            self.diff_target = target
        return np.column_stack((hip_applied, wheels, head))

    def _reward(self, up, height, lin_speed, angular_speed, stable, raw, torques, overflow,
                prev_action=None, had_prev=None, terminal_zero_phi=None):
        p = self.params
        low = (up < .90) | (height < .34)
        self.still_steps = np.where(low, self.still_steps + 1, 0)
        elapsed = self.ep_steps * self.dt
        self.fallen_still = low & (elapsed >= p.stall_ramp_s)
        self.stall_cost = p.stall_pen * low * np.minimum(
            elapsed / max(self.dt, p.stall_ramp_s), p.stall_pen_max_mult)
        if prev_action is None:
            prev_action = self.prev_last
        if had_prev is None:
            had_prev = self.has_prev
        delta = np.where(had_prev[:, None], raw - prev_action, 0.0)
        self.rate_cost = 0.010 * (delta ** 2).mean(axis=-1)
        phi = self._phi(up, height, self.support)
        phi_next = np.where(terminal_zero_phi, 0.0, phi) if terminal_zero_phi is not None else phi
        progress = p.pb_progress_w * (p.pb_gamma * phi_next - self.phi)
        power = np.abs(torques * self.v[:, np.r_[self.hv, self.gv]]).mean(1)
        unshaped = (np.where(stable, p.pb_stable_bonus, -p.pb_time_cost)
                    - p.pb_posture_w * (1. - np.clip(up, -1., 1.)) / 2
                    - p.pb_height_cost_w * np.clip(np.abs(height - self.z0) / self.z0, 0., 1.)
                    - .0001 * power - self.rate_cost
                    - .001 * np.minimum(angular_speed ** 2, 50.) - self.stall_cost
                    - p.pb_unsafe_penalty * np.clip(overflow / p.hip_diff_guard_margin, 0, 1) ** 2)
        reward = progress + unshaped
        self.last_progress = progress
        self.last_unshaped = unshaped
        self.phi = phi
        return reward

    def _stand_blend(self, raw):
        ub = up_in_body(self.q[:, 3:7])
        up_z = ub[:, 2]
        height_m = self.q[:, 2]
        h_lo = 0.85 * self.z0
        t_h = np.clip((height_m - 0.34) / max(1e-6, h_lo - 0.34), 0.0, 1.0)
        t_u = np.clip((up_z - 0.85) / 0.05, 0.0, 1.0)
        g = (t_h * t_h * (3.0 - 2.0 * t_h)) * (t_u * t_u * (3.0 - 2.0 * t_u))
        if self.params.stand_blend_alpha == 0:
            return raw.copy(), g
        self.stand_ref_xy = np.where((g <= 0.0)[:, None], self.q[:, :2], self.stand_ref_xy)
        hips = self.q[:, self.hq[:4]].reshape(-1, 2, 2)
        q_mid = hips.mean((1, 2))
        v_mid = self.v[:, self.hv[:4]].reshape(-1, 2, 2).mean((1, 2))
        pitch = np.arctan2(-ub[:, 0], np.clip(ub[:, 2], 1e-6, 1.0))
        dmid = np.arctan2(np.sin(q_mid - self.nom_mid), np.cos(q_mid - self.nom_mid))
        theta = pitch + 0.5 * dmid
        dtheta = self.v[:, 4] + 0.5 * v_mid
        v_body = world_to_body(self.q[:, 3:7], self.v[:, :3])[:, 0]
        dx_body = world_to_body(
            self.q[:, 3:7],
            np.column_stack((self.q[:, :2] - self.stand_ref_xy, np.zeros(self.n))),
        )[:, 0]
        w = np.clip((10.0 * theta + 1.5 * dtheta + 1.5 * v_body + 0.6 * dx_body) / 4.2, -1.0, 1.0)
        self.stand_ref_hist[:, :-1] = self.stand_ref_hist[:, 1:]
        self.stand_ref_hist[:, -1, 0] = w
        self.stand_ref_hist[:, -1, 1] = w
        delayed_w = self.stand_ref_hist[:, 0]
        alpha = float(np.clip(self.params.stand_blend_alpha, 0.0, 1.0))
        cmd = raw.copy()
        if alpha > 0.0:
            ref6 = np.zeros((self.n, 6))
            ref6[:, 4:6] = delayed_w
            wb = (alpha * g)[:, None]
            cmd[:, :6] = (1.0 - wb) * raw[:, :6] + wb * ref6
        return cmd, g

    def _diagnose(self, info, terminal, success, up, height, g, prev_support, prev_hold):
        d = self.diag
        d['start_g'][self.ep_steps == 1] = g[self.ep_steps == 1]
        np.maximum(d['max_h'], height, out=d['max_h'])
        np.maximum(d['peak_up_z'], up, out=d['peak_up_z'])
        np.maximum(d['max_hold'], self.stable_steps, out=d['max_hold'])
        for key, condition in (
                ('lift_onset', height > d['initial_h'] + .01),
                ('first_capture', (height > .34) & (up > .85)),
                ('first_positive_g', g > 0), ('first_wheel_contact', self.support > 0),
                ('first_head_contact', self.head_contact)):
            mask = (d[key] == 0) & condition
            d[key][mask] = self.ep_steps[mask]
        d['support_loss'] += self.support < prev_support
        d['hold_interruptions'] += (prev_hold > 0) & (self.stable_steps == 0)
        d['entered_from_zero'][:] = (d['start_g'] == 0) & (d['first_positive_g'] > 0)
        d['strict_success'][:] = success & (self.stable_steps >= 50)
        records = []
        for i in np.flatnonzero(terminal):
            row = {k: float(v[i]) for k, v in d.items()}
            key = f'{self.pose_id[i]}/{self.episode_deg[i]:g}'
            records.append(dict(row, pose_angle=key))
            totals = self.diagnostics.setdefault(key, {'episodes': 0})
            totals['episodes'] += 1
            for k, v in row.items():
                totals[k] = totals.get(k, 0.) + v
                if k.startswith('first_') or k == 'lift_onset':
                    totals[k + '_count'] = totals.get(k + '_count', 0) + int(v > 0)
        info['episode_diagnostics'] = records

    def _history(self, i, count):
        return [{k: v[j % 32, i].tolist() for k, v in self.ring.items()}
                for j in range(self.ring_index - min(32, count), self.ring_index)]

    def trace(self, i, **extra):
        m = self.models[i]
        return dict(env_index=int(i), seed=self.seed, rng=self.rng.bit_generator.state,
                    pose_id=int(self.pose_id[i]), bin_id=int(self.bin_id[i]),
                    angle_deg=float(self.episode_deg[i]), reset_index=int(self.reset_index[i]),
                    age=int(self.age[i]), hold=int(self.stable_steps[i]), alpha=self.params.stand_blend_alpha,
                    pre_reset_state=self.state[i].tolist(),
                    motor_scale=self.motor_scale[i].tolist(), force=self.force,
                    friction=float(m.geom_friction[self.floor, 0]),
                    wheel_params={k: getattr(m, k)[self.hv[4:]].tolist()
                                  for k in ('dof_damping', 'dof_frictionloss', 'dof_armature')},
                    **extra)

    def _forensics(self, info, before, states, raw, cmd, success, failed, timeout):
        p = self.params
        guard, solver = info['differential_stop'], info['solver_error']
        lo = p.hip_diff_min - p.hip_diff_guard_margin
        hi = p.hip_diff_max + p.hip_diff_guard_margin
        a, b = 1 + self.hq[:4:2], 1 + self.hq[1:4:2]
        frames = dict(step_i=self.ep_steps, pose_id=self.pose_id, bin_id=self.bin_id,
                      hip_diff=self.state[:, a] - self.state[:, b], raw_action=raw,
                      blended_command=cmd, applied_command=info['applied_command'],
                      requested_torques=self.requested, applied_torques=info['torques'],
                      clipped=self.requested != info['torques'], contacts=self.contacts,
                      stand_blend_g=info['stand_blend_g'], h=self.q[:, 2],
                      up_z=up_in_body(self.q[:, 3:7])[:, 2], diff_target=self.diff_target,
                      termination_flags=np.column_stack((guard, solver, success, failed, timeout)),
                      initial_state=before, delay=self.action_hist)
        traces = []
        for i in np.flatnonzero(guard | solver):
            seq = np.vstack((before[i], states[i]))
            diff = seq[:, a] - seq[:, b]
            vel = seq[:, 1+self.m.nq:]
            rate = vel[:, self.hv[:4:2]] - vel[:, self.hv[1:4:2]]
            margins = np.stack((diff-lo, hi-diff), axis=-1)
            hits = np.flatnonzero((margins <= 1e-12).any((1, 2)))
            traces.append(self.trace(i, history=self._history(i, self.ep_steps[i]-1),
                trigger={k: v[i].tolist() for k, v in frames.items()},
                differential_stop=bool(guard[i]), solver_error=bool(solver[i]),
                flag_order=['differential_stop','solver_error','success','failed','timeout'],
                contact_order=['left_wheel','right_wheel','head'], limits=[lo, hi],
                tolerance=1e-12, wrapped=False, overflow_limit=p.hip_diff_guard_margin,
                soft_limits=[p.hip_diff_min, p.hip_diff_max], control_dt=self.dt,
                elapsed=float(seq[-1, 0]-seq[0, 0]), finite=bool(np.isfinite(seq).all()),
                time_atol=1e-7, time_rtol=1e-5, first_guard_substep=int(hits[0]) if hits.size else None,
                substep_diff=diff.tolist(), substep_rate=rate.tolist(), substep_states=seq.tolist(),
                signed_margins=margins.tolist(), min_margin=margins.min(0).tolist(),
                max_margin=margins.max(0).tolist(), obs_history=self.hist[i].tolist(),
                ref_delay=self.stand_ref_hist[i].tolist(), ref_xy=self.stand_ref_xy[i].tolist()))
        if traces:
            info['guard_forensic_traces'] = traces
        if not self.ring:
            self.ring = {k: np.empty((32,) + v.shape, v.dtype) for k, v in frames.items()}
        for key, values in frames.items():
            self.ring[key][self.ring_index % 32] = values
        self.ring_index += 1

    def step(self, actions):
        p = self.params
        raw = np.asarray(actions, float)
        if raw.shape != (self.n, self.act_dim) or not np.isfinite(raw).all():
            raise ValueError('Expected finite [num_envs, 8] commands')
        raw = np.clip(raw, -1, 1)
        before = self.state
        prev_support = self.support.copy()
        prev_hold = self.stable_steps
        cmd, g = self._stand_blend(raw)
        self.action_hist[:, :-1] = self.action_hist[:, 1:]
        self.action_hist[:, -1] = cmd
        torques = self.torques(self.action_hist[:, 0])
        if not p.substep_feedback:
            self.controls.fill(0)
            self.controls[:, :, self.act] = torques[:, None]
            self.controls[:, :, self.spring_act] = self.force
            old_time = self.state[:, 0].copy()
            states, _ = self.pool.rollout(self.models, self.data, self.state, self.controls)
        else:
            saved_state = self.state.copy()
            old_time = saved_state[:, 0].copy()
            sub_ctrl = np.zeros((self.n, 1, self.m.nu))
            sub_ctrl[:, 0, self.act] = torques
            sub_ctrl[:, 0, self.spring_act] = self.force
            states = np.empty((self.n, self.nsub, self.state.shape[1]), dtype=self.state.dtype)
            for sub in range(self.nsub):
                if sub:
                    _, hip_applied = self._diff_hip_torques(
                        self._last_mid_tau, self._last_diff_target, self._last_ff_term)
                    sub_ctrl[:, 0, self.act[:4]] = hip_applied
                sub_out, _ = self.pool.rollout(self.models, self.data, self.state, sub_ctrl)
                states[:, sub] = sub_out[:, 0]
                self.state = np.ascontiguousarray(sub_out[:, 0])
            self.state = saved_state
        # Inspect the whole control interval, including the initial condition.
        def excess(q):
            diff = q[..., self.hq[:4:2]] - q[..., self.hq[1:4:2]]
            return np.abs(diff - np.clip(diff, p.hip_diff_min, p.hip_diff_max)).max(-1)

        overflow = np.maximum(excess(self.q), excess(states[:, :, 1:1 + self.m.nq]).max(1))
        guard = overflow >= p.hip_diff_guard_margin - 1e-12
        lo_g = p.hip_diff_min - p.hip_diff_guard_margin
        hi_g = p.hip_diff_max + p.hip_diff_guard_margin
        all_q = np.concatenate((self.q[:, None, :], states[:, :, 1:1 + self.m.nq]), axis=1)
        all_d = all_q[..., self.hq[:4:2]] - all_q[..., self.hq[1:4:2]]
        self.last_substep_min_clr = np.minimum(all_d - lo_g, hi_g - all_d).min(axis=(0, 1))
        self.state = np.ascontiguousarray(states[:, -1])
        self.age += 1
        self.ep_steps += 1
        up = up_in_body(self.q[:, 3:7])[:, 2]
        height = self.q[:, 2]
        lin_speed = np.linalg.norm(self.v[:, :2], axis=1)
        angular_speed = np.linalg.norm(self.v[:, 3:6], axis=1)
        solver_error = ~np.isfinite(states).all((1, 2)) | ~np.isclose(self.state[:, 0] - old_time, self.dt, atol=1e-7)
        self.hist[:, :-1] = self.hist[:, 1:]
        prev_action = self.last.copy()
        had_prev = self.has_prev.copy()
        self.prev_last[:] = prev_action
        self.last[:] = cmd
        prev_raw = self.last_raw.copy()
        self.prev_raw[:] = prev_raw
        self.last_raw[:] = raw
        self.hist[:, -1] = self._frame()
        ang_tol = 0.8 if p.recovery_eval else float(p.train_ang_tol)
        candidate = (up > math.cos(math.radians(15))) & (height > .85 * self.z0) & (height < 1.15 * self.z0) & (angular_speed < ang_tol) & (lin_speed < .25)
        stable = candidate & (self.support == 1.)
        if p.recovery_eval or p.train_hold_decay <= 0:
            self.stable_steps = np.where(stable, self.stable_steps + 1, 0)
        else:
            self.stable_steps = np.where(stable, self.stable_steps + 1, np.maximum(0, self.stable_steps - int(p.train_hold_decay)))
        hold_s = p.recovery_hold_s if (p.recovery_eval or p.train_hold_s <= 0) else float(p.train_hold_s)
        success = self.stable_steps >= round(hold_s / self.dt)
        unsafe = solver_error | guard | (height > 1.3) | (np.linalg.norm(self.q[:, :2], axis=1) > 8)
        stall_fail = np.zeros(self.n, bool)
        if p.stall_fail_s > 0 and not p.recovery_eval:
            stall_fail = (self.still_steps >= round(p.stall_fail_s / self.dt)) & ~success
        failed = unsafe | stall_fail
        success &= ~failed
        timeout = (self.age >= self.max_steps) & ~success & ~failed
        terminal = success | failed | timeout
        # Genuine non-bootstrapped terminals zero out successor potential once; truncations preserve pre-reset phi.
        trunc = timeout if (p.timeout_bootstrap and not p.recovery_eval) else np.zeros(self.n, bool)
        base_reward = self._reward(
            up, height, lin_speed, angular_speed, stable, cmd, torques, overflow,
            prev_action=prev_action, had_prev=had_prev, terminal_zero_phi=(terminal & ~trunc),
        )
        self.latent_rate_cost = 0.010 * (np.where(had_prev[:, None], raw - prev_raw, 0.0) ** 2).mean(axis=-1)
        self.has_prev[:] = True
        unsafe_replace = solver_error | (unsafe & ~guard)
        timeout_replace = timeout if (p.recovery_eval or not p.timeout_bootstrap) else np.zeros(self.n, bool)
        reward_f64 = base_reward.copy()
        reward_f64 = np.where(success, p.pb_success_bonus, reward_f64)
        reward_f64 = np.where(unsafe_replace, -p.pb_unsafe_penalty, reward_f64)
        reward_f64 = np.where(timeout_replace, -p.pb_fail_penalty, reward_f64)
        full_replace = success | unsafe_replace | timeout_replace
        override_delta = reward_f64 - base_reward
        rate_applied = np.where(full_replace, 0.0, self.rate_cost)
        reward = reward_f64.astype(np.float32)
        reward_cast_err = reward.astype(np.float64) - reward_f64
        self.ret += reward
        self.ret_unshaped += self.last_unshaped
        self.ret_progress += self.last_progress
        self.ret_override += override_delta
        self.ret_cast_err += reward_cast_err
        self.ret_rate += (-self.rate_cost)
        self.ret_rate_applied += (-rate_applied)
        self.ret_latent_rate += (-self.latent_rate_cost)
        self.ret_stall += (-self.stall_cost)
        self.ret_disc += self.disc_pow * reward.astype(np.float64)
        self.disc_pow *= p.pb_gamma
        obs, priv = self.observe(), self.observe_privileged()
        info = {'return': self.ret[terminal].copy(), 'duration': self.age[terminal] * self.dt,
                'unshaped_return': self.ret_unshaped[terminal].copy(),
                'progress_return': self.ret_progress[terminal].copy(),
                'discounted_return': self.ret_disc[terminal].copy(),
                'terminal_override_return': self.ret_override[terminal].copy(),
                'cast_err_return': self.ret_cast_err[terminal].copy(),
                'rate_return': self.ret_rate[terminal].copy(),
                'rate_applied_return': self.ret_rate_applied[terminal].copy(),
                'latent_rate_return': self.ret_latent_rate[terminal].copy(),
                'stall_return': self.ret_stall[terminal].copy(),
                'timeout': timeout[terminal].copy(), 'zone_id': np.zeros(terminal.sum(), int),
                'pose_id': self.pose_id[terminal].copy(), 'success': success[terminal].copy(),
                'vx_err': lin_speed, 'wz_err': angular_speed, 'h_err': np.abs(height - self.z0),
                'fallen_still': self.fallen_still.copy(), 'stall_penalty': self.stall_cost.copy(),
                'rate_cost_pre': self.rate_cost.copy(), 'rate_cost_applied': rate_applied,
                'latent_rate_cost': self.latent_rate_cost.copy(), 'reward_cast_err': reward_cast_err,
                'stand_blend_g': g,
                'head_push_contact': self.head_contact & (up < .8), 'torques': torques,
                'solver_error': solver_error, 'differential_stop': guard, 'stall_stop': stall_fail,
                'hip_torque_mean_nm': float(np.abs(torques[:, :4]).mean()), 'hip_torque_max_nm': float(np.abs(torques[:, :4]).max()),
                'min_diff_clearance': self.last_substep_min_clr.tolist()}
        info['applied_command'] = self.action_hist[:, 0].copy()
        self.pose_steps += np.bincount(self.pose_id, minlength=6)
        self.pose_completed += np.bincount(self.pose_id[terminal], minlength=6)
        self.adverse |= bool((guard | solver_error).any())
        if p.guard_forensics:
            # Preserve nonfinite observations or rewards on the same pre-reset path.
            nonfinite = ~(np.isfinite(obs).all(1) & np.isfinite(priv).all(1) &
                          np.isfinite(torques).all(1) & np.isfinite(g) & np.isfinite(reward))
            if nonfinite.any():
                info['solver_error'] = solver_error | nonfinite
                self.adverse = True
            self._forensics(info, before, states, raw, cmd, success, failed, timeout)
        if self.ladder or p.recovery_eval or p.guard_forensics:
            self._diagnose(info, terminal, success, up, height, g, prev_support, prev_hold)
        self._record_outcomes(terminal, success)
        self.reset(np.flatnonzero(terminal))
        # Recovery completion and deadline are true task terminals, without value bootstrapping.
        # timeout_bootstrap=1 reports the task timeout as a truncation (trainer then bootstraps from the last valid state)
        return self.observe(), self.observe_privileged(), reward, terminal & ~trunc, trunc, obs, priv, info

    def close(self):
        self.pool.close()
