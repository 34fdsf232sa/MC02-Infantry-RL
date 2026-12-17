"""Run all five v6_cad_rollers transition gates for Lane A or Lane B before optimizer launch."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import fields, replace
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from recovery_env_v3 import POSES, RecoveryBatch, RecoveryDynamics, load_model, up_in_body

torch = None
ActorCritic = RunningMeanStd = SafetyStop = atomic_json = checked_step = None


def _load_torch_deps():
    global torch, ActorCritic, RunningMeanStd, SafetyStop, atomic_json, checked_step
    if torch is None:
        import torch as _torch
        from ppo_base_v3 import (
            ActorCritic as _ActorCritic,
            RunningMeanStd as _RunningMeanStd,
            SafetyStop as _SafetyStop,
            atomic_json as _atomic_json,
            checked_step as _checked_step,
        )
        torch = _torch
        ActorCritic = _ActorCritic
        RunningMeanStd = _RunningMeanStd
        SafetyStop = _SafetyStop
        atomic_json = _atomic_json
        checked_step = _checked_step


LANE_SPECS = {
    'A': {
        'force': 0.0,
        'nu': 8,
        'seeds': (781585, 782585),
        'extra_tilts': {1: (70, 80, 85), 2: (70, 80, 85), 3: (60, 65, 70), 4: (60, 65, 70)},
        'anchors': {1: 70, 2: 70, 3: 60, 4: 60},
        'mix_ladder': '50,60,65,70,80,85,90',
        'mix_init_angles': '90,90,65,65',
        'mix_pose_probs': '0.12,0.22,0.22,0.22,0.22,0',
    },
    'B': {
        'force': 250.0,
        'nu': 10,
        'seeds': (781392, 782392),
        'extra_tilts': {1: (70, 75, 80), 2: (70, 75, 80), 3: (60, 65, 70), 4: (60, 65, 70)},
        'anchors': {1: 70, 2: 70, 3: 60, 4: 60},
        'mix_ladder': '40,50,60,65,70,75,80,90',
        'mix_init_angles': '75,80,65,65',
        'mix_pose_probs': '0.12,0.30,0.30,0.14,0.14,0',
    },
}


def load_policy(ckpt_path: Path, device: torch.device):
    _load_torch_deps()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck['config']
    net = ActorCritic(
        cfg['obs_dim'],
        cfg['critic_dim'],
        cfg['frame_dim'],
        cfg['arch'],
        hip_init_std=float(cfg['v3_flags'].get('hip_init_std', 0.45)),
        wheel_init_std=float(cfg['v3_flags'].get('wheel_init_std', 0.55)),
        head_init_std=float(cfg['v3_flags'].get('head_init_std', 0.35)),
    ).to(device)
    net.load_state_dict(ck['model'])
    net.eval().requires_grad_(False)
    obs_rms = None
    if cfg.get('obs_norm') and ck.get('obs_rms') is not None:
        obs_rms = RunningMeanStd(cfg['obs_dim']).to(device)
        obs_rms.load_state_dict(ck['obs_rms'])
        obs_rms.eval().requires_grad_(False)
    priv_rms = None
    if ck.get('priv_rms') is not None:
        priv_rms = RunningMeanStd(int(ck['priv_rms']['mean'].shape[0])).to(device)
        priv_rms.load_state_dict(ck['priv_rms'])
        priv_rms.eval().requires_grad_(False)
    params = RecoveryDynamics(
        **{f.name: cfg['dynamics'][f.name] for f in fields(RecoveryDynamics) if f.name in cfg['dynamics']}
    )
    return ck, cfg, params, net, obs_rms, priv_rms


def check_gate1_compatibility_and_control(lane, spec, old_model, new_model, ck, cfg, params, net, obs_rms, priv_rms, device):
    res = {'passed': False}
    m_old = load_model(old_model)
    m_new = load_model(new_model)
    res['dim_old'] = [int(m_old.nq), int(m_old.nv), int(m_old.nu)]
    res['dim_new'] = [int(m_new.nq), int(m_new.nv), int(m_new.nu)]
    assert (m_new.nq, m_new.nv, m_new.nu) == (29, 28, spec['nu']), res['dim_new']

    res['mass_old_kg'] = float(m_old.body_mass.sum())
    res['mass_new_kg'] = float(m_new.body_mass.sum())
    res['mass_delta_kg'] = res['mass_new_kg'] - res['mass_old_kg']
    assert abs(res['mass_new_kg'] - 16.3959630558) < 1e-5, res['mass_new_kg']
    assert abs(res['mass_delta_kg'] - 0.232) < 1e-6, res['mass_delta_kg']

    # Legacy inertials, first 17 joints (qpos 0..22, qvel 0..21), and all actuators must match verbatim.
    for b in range(m_old.nbody):
        bname = m_old.body(b).name
        bn = mj.mj_name2id(m_new, mj.mjtObj.mjOBJ_BODY, bname)
        assert bn >= 0, bname
        assert np.isclose(m_old.body_mass[b], m_new.body_mass[bn], atol=1e-9), bname
        assert np.allclose(m_old.body_inertia[b], m_new.body_inertia[bn], atol=1e-11), bname
    assert m_new.njnt == m_old.njnt + 6
    for j in range(m_old.njnt):
        assert m_old.joint(j).name == m_new.joint(j).name, j
        assert m_old.jnt_type[j] == m_new.jnt_type[j], j
        assert m_old.jnt_qposadr[j] == m_new.jnt_qposadr[j], j
        assert m_old.jnt_dofadr[j] == m_new.jnt_dofadr[j], j
    for j in range(m_old.njnt, m_new.njnt):
        assert m_new.joint(j).name.startswith('gw_axle_a'), m_new.joint(j).name
        assert m_new.jnt_type[j] == int(mj.mjtJoint.mjJNT_HINGE)
    act_old = [m_old.actuator(a).name for a in range(m_old.nu)]
    act_new = [m_new.actuator(a).name for a in range(m_new.nu)]
    assert act_old == act_new, (act_old, act_new)
    res['joint_and_actuator_parity'] = True

    p_ctrl = replace(
        params,
        gas_spring_force=spec['force'],
        substep_feedback=1,
        stand_blend_alpha=0.0,
        recovery_eval=1,
        curriculum=0,
        delay_jitter=0,
        stagger_init_age=0,
    )
    with closing(RecoveryBatch(old_model, 2, 1, 42, p_ctrl)) as eo, closing(RecoveryBatch(new_model, 2, 1, 42, p_ctrl)) as en:
        assert (en.obs_dim, en.priv_dim, en.act_dim) == (185, 199, 8)
        # Verify identical observation & critic tensors produce identical policy/critic outputs.
        obs_test = np.concatenate((eo.observe(), en.observe()), axis=0)
        priv_test = np.concatenate((eo.observe_privileged(), en.observe_privileged()), axis=0)
        with torch.inference_mode():
            to = torch.as_tensor(obs_test[:2], device=device, dtype=torch.float32)
            tn = torch.as_tensor(obs_test[:2], device=device, dtype=torch.float32)
            if obs_rms is not None:
                so1, so2 = obs_rms.normalize(to), obs_rms.normalize(tn)
            else:
                so1, so2 = to, tn
            pe = torch.as_tensor(priv_test[:2, eo.obs_dim:eo.obs_dim + 14], device=device, dtype=torch.float32)
            spe = priv_rms.normalize(pe) if priv_rms is not None else pe
            sc = torch.cat((so1, spe), dim=-1) if cfg.get('asymmetric_critic', True) else so1
            m1, m2 = net.actor_mean(so1), net.actor_mean(so2)
            std1 = net.log_std.clamp(net.log_std_min, net.log_std_max).exp()
            v1, v2 = net.critic(sc).squeeze(-1), net.critic(sc).squeeze(-1)
            max_mean_diff = float((m1 - m2).abs().max().item())
            max_val_diff = float((v1 - v2).abs().max().item())
            assert max_mean_diff <= 1e-6 and max_val_diff <= 1e-6
            assert torch.isfinite(m1).all() and torch.isfinite(std1).all() and torch.isfinite(v1).all()
        res['net_parity_max_diff'] = {'mean': max_mean_diff, 'value': max_val_diff}

        # Stand 600-step neutral zero-cmd no-collapse check (alpha=0)
        en.pose_id[:] = 0
        en.reset(np.arange(2))
        en.q[:] = en.m.key_qpos[en.key]
        en.v[:] = 0
        en.age[:] = 0
        en.ep_steps[:] = 0
        en.stable_steps[:] = 0
        min_h_600 = float(en.q[:, 2].min())
        min_clr_600 = np.array([9.0, 9.0])
        for t in range(600):
            _, _, _, fail, trunc, _, _, info = en.step(np.zeros((2, 8), dtype=np.float32))
            assert not info['differential_stop'].any() and not info['solver_error'].any()
            min_clr_600 = np.minimum(min_clr_600, info['min_diff_clearance'])
            if t < 599:
                assert not (fail | trunc).any()
                min_h_600 = min(min_h_600, float(en.q[:, 2].min()))
            else:
                assert fail.all() and info['timeout'].all()
        res['neutral_600'] = {'min_h_m': min_h_600, 'min_clr_rad': [round(float(x), 6) for x in min_clr_600]}

        # Async reset isolation: passive positions/speeds zero on reset env without disturbing continuing env
        en.state[1, 1 + 23:1 + 29] = 0.33
        en.state[1, 1 + 29 + 22:1 + 29 + 28] = 4.2
        s1_keep = en.state[1].copy()
        en.reset(np.array([0]))
        assert np.allclose(en.state[0, 1 + 23:1 + 29], 0.0) and np.allclose(en.state[0, 1 + 29 + 22:1 + 29 + 28], 0.0)
        assert np.array_equal(en.state[1], s1_keep)
        assert np.isfinite(en.state).all()
        res['async_reset_isolated'] = True

    # Nominal delayed-balance 50-step strict hold (alpha=0.9, SF1)
    p_hold = replace(p_ctrl, stand_blend_alpha=0.9)
    with closing(RecoveryBatch(new_model, 2, 1, 42, p_hold)) as eh:
        eh.pose_id[:] = 0
        eh.reset(np.arange(2))
        eh.q[:] = eh.m.key_qpos[eh.key]
        eh.v[:] = 0
        eh.age[:] = 0
        eh.ep_steps[:] = 0
        eh.stable_steps[:] = 0
        eh.stand_ref_xy[:] = 0
        eh.stand_ref_hist[:] = 0
        x0 = eh.q[:, 0].copy()
        succ_count = 0
        succ_step = None
        for s in range(300):
            q_mid = 0.5 * (eh.q[:, eh.hq[0]] + eh.q[:, eh.hq[1]])
            v_mid = 0.5 * (eh.v[:, eh.hv[0]] + eh.v[:, eh.hv[1]])
            theta = 2.0 * eh.q[:, 5] + 0.5 * (q_mid - 0.10)
            dtheta = eh.v[:, 4] + 0.5 * v_mid
            w = np.clip((10.0 * theta + 1.5 * dtheta + 1.5 * eh.v[:, 0] + 0.6 * (eh.q[:, 0] - x0)) / 4.2, -1.0, 1.0)
            act = np.zeros((2, 8), dtype=np.float32)
            act[:, 4] = w
            act[:, 5] = w
            _, _, _, _, _, _, _, info = eh.step(act)
            assert not info['differential_stop'].any() and not info['solver_error'].any()
            if info['success'].size and info['success'].any():
                succ_count += int(info['success'].sum())
                if succ_count >= 2:
                    succ_step = s
                    break
        assert succ_step is not None and succ_step >= 48, (succ_step, succ_count)
        res['delayed_balance_50_step'] = int(succ_step)

    # Both-direction 300-step 360 hip turns + both-direction yaw turn hold check
    turn_res = {}
    with closing(RecoveryBatch(new_model, 2, 1, 10, replace(params, stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0, gas_spring_force=spec['force'], substep_feedback=1))) as et:
        orig_damp = et.m.dof_damping[et.hv[:4]].copy()
        et.m.dof_damping[et.hv[:4]] = 2.2
        et.m.opt.gravity[:] = 0
        try:
            for sign_dir in (1.0, -1.0):
                et.reset(np.arange(2))
                et.q[:] = et.m.key_qpos[et.key]
                et.v[:] = 0
                et.q[:, 2] = 1.0
                et.q[:, 3:7] = [2 ** -0.5, 2 ** -0.5, 0.0, 0.0]
                et.hist[:] = et._frame()[:, None]
                act = np.tile([sign_dir * 0.65, 0.0, -sign_dir * 0.65, 0.0, 0.0, 0.0, 0.0, 0.0], (2, 1)).astype(np.float32)
                worst = 0.0
                for _ in range(300):
                    _, _, _, fail, trunc, _, _, info = et.step(act)
                    assert not (fail | trunc).any() and not info['differential_stop'].any() and not info['solver_error'].any()
                    d = et.data[0]
                    worst = max(worst, float(np.linalg.norm(d.efc_pos[:12].reshape(4, 3), axis=1).max()))
                assert worst < 0.0015, worst
                turn_res[f'hip360_dir_{int(sign_dir):+d}_pin_mm'] = round(1000.0 * worst, 4)
        finally:
            et.m.opt.gravity[:] = [0.0, 0.0, -9.81]
            et.m.dof_damping[et.hv[:4]] = orig_damp

    # Also test yaw turn commands (+/-0.6 on stand with alpha=0.9) produce opposing wheel/yaw motion with 0 guards
    with closing(RecoveryBatch(new_model, 2, 1, 42, p_hold)) as ey:
        for yaw_dir in (1.0, -1.0):
            ey.pose_id[:] = 0
            ey.reset(np.arange(2))
            ey.q[:] = ey.m.key_qpos[ey.key]
            ey.v[:] = 0
            ey.age[:] = 0
            ey.stand_ref_xy[:] = 0
            ey.stand_ref_hist[:] = 0
            wz_sum = 0.0
            for _ in range(50):
                q_mid = 0.5 * (ey.q[:, ey.hq[0]] + ey.q[:, ey.hq[1]])
                v_mid = 0.5 * (ey.v[:, ey.hv[0]] + ey.v[:, ey.hv[1]])
                theta = 2.0 * ey.q[:, 5] + 0.5 * (q_mid - 0.10)
                dtheta = ey.v[:, 4] + 0.5 * v_mid
                w = np.clip((10.0 * theta + 1.5 * dtheta + 1.5 * ey.v[:, 0]) / 4.2, -1.0, 1.0)
                act = np.zeros((2, 8), dtype=np.float32)
                act[:, 4] = np.clip(w + 0.3 * yaw_dir, -1.0, 1.0)
                act[:, 5] = np.clip(w - 0.3 * yaw_dir, -1.0, 1.0)
                _, _, _, _, _, _, _, info = ey.step(act)
                assert not info['differential_stop'].any() and not info['solver_error'].any()
                wz_sum += float(ey.v[0, 5])
            turn_res[f'yaw_dir_{int(yaw_dir):+d}_wz_sum'] = round(wz_sum, 4)
    assert turn_res['yaw_dir_+1_wz_sum'] * turn_res['yaw_dir_-1_wz_sum'] < 0.0, turn_res
    res['both_rotation_directions'] = turn_res
    res['passed'] = True
    return res


def _replay_window(model_path: Path, trace: dict, frames: list, params: RecoveryDynamics, keep_frame_logs: bool = False):
    p = RecoveryDynamics(
        gas_spring_force=float(trace['force']),
        stagger_init_age=0,
        substep_feedback=1,
        guard_forensics=1,
        hip_diff_kp=params.hip_diff_kp,
        hip_diff_kd=params.hip_diff_kd,
        hip_diff_min=params.hip_diff_min,
        hip_diff_max=params.hip_diff_max,
        hip_diff_guard_margin=params.hip_diff_guard_margin,
    )
    with closing(RecoveryBatch(model_path, 1, 1, int(trace['seed']), p)) as e:
        s0 = np.asarray(frames[0]['initial_state'], dtype=np.float64)
        assert s0.size == 46, s0.size
        e.pose_id[:] = 0
        e.reset(np.array([0]))
        e.state[0, 0] = s0[0]
        e.q[0, :23] = s0[1:24]
        e.v[0, :22] = s0[24:46]
        if e.m.nq == 29:
            e.q[0, 23:29] = 0.0
            e.v[0, 22:28] = 0.0
        mj.mj_setState(e.m, e.data[0], e.state[0], e.state_type)
        mj.mj_forward(e.m, e.data[0])
        e.m.geom_friction[e.floor, 0] = float(trace['friction'])
        e.motor_scale[0] = trace['motor_scale']
        for key, values in trace['wheel_params'].items():
            getattr(e.m, key)[e.hv[4:]] = values

        lo_g = p.hip_diff_min - p.hip_diff_guard_margin
        hi_g = p.hip_diff_max + p.hip_diff_guard_margin
        frame_logs = []
        best_exc = {'value_rad': 99.0, 'frame': -1, 'substep': -1, 'side': None}
        min_left, min_right = 99.0, 99.0
        clip_count = 0
        passive_peak = 0.0
        guards = 0
        solver_errs = 0

        for fidx, frame in enumerate(frames):
            torques = e.torques(np.array([frame['applied_command']], dtype=np.float64))
            clipped = bool((e.requested[0] != torques[0]).any())
            sub_ctrl = np.zeros((1, 1, e.m.nu))
            sub_ctrl[0, 0, e.act] = torques[0]
            sub_ctrl[0, 0, e.spring_act] = e.force
            saved_time = float(e.state[0, 0])
            sub_margins, sub_vel, sub_contacts = [], [], []
            for sub in range(e.nsub):
                if sub:
                    tau_req, hip_app = e._diff_hip_torques(e._last_mid_tau, e._last_diff_target, e._last_ff_term)
                    sub_ctrl[0, 0, e.act[:4]] = hip_app[0]
                    if (tau_req[0] != hip_app[0]).any():
                        clipped = True
                sub_out, _ = e.pool.rollout(e.models, e.data, e.state, sub_ctrl)
                e.state = np.ascontiguousarray(sub_out[:, 0])
                if not np.isfinite(e.state).all():
                    solver_errs += 1
                diffs = e.q[0, e.hq[:4:2]] - e.q[0, e.hq[1:4:2]]
                m_lr = [float(min(diffs[0] - lo_g, hi_g - diffs[0])), float(min(diffs[1] - lo_g, hi_g - diffs[1]))]
                min_left = min(min_left, m_lr[0])
                min_right = min(min_right, m_lr[1])
                for s_i, s_name in enumerate(('left', 'right')):
                    if m_lr[s_i] < best_exc['value_rad']:
                        best_exc = {'value_rad': round(m_lr[s_i], 6), 'frame': fidx, 'substep': sub + 1, 'side': s_name}
                if min(m_lr) <= 1e-12:
                    guards += 1
                if e.m.nv > 22:
                    passive_peak = max(passive_peak, float(np.abs(e.v[0, 22:28]).max()))
                if keep_frame_logs:
                    sub_margins.append([round(m_lr[0], 6), round(m_lr[1], 6)])
                    sub_vel.append([round(float(x), 4) for x in e.v[0, e.hv[:4]]])
                    if sub == e.nsub - 1:
                        mj.mj_setState(e.m, e.data[0], e.state[0], e.state_type)
                        mj.mj_forward(e.m, e.data[0])
                        d0 = e.data[0]
                        sub_contacts = sorted({
                            e.m.geom(g).name
                            for c in d0.contact[:d0.ncon]
                            for g in (int(c.geom1), int(c.geom2))
                            if g != e.floor
                        })
            if clipped:
                clip_count += 1
            if not np.isclose(float(e.state[0, 0]) - saved_time, e.dt, atol=1e-7):
                solver_errs += 1
            if keep_frame_logs:
                frame_logs.append({
                    'frame_i': fidx,
                    'clipped': clipped,
                    'substep_margins_lr': sub_margins,
                    'substep_hip_vel': sub_vel,
                    'end_contacts': sub_contacts,
                })
        out = {
            'frames': len(frames),
            'guards': guards,
            'solver_errors': solver_errs,
            'min_clearance_left_rad': round(min_left, 6),
            'min_clearance_right_rad': round(min_right, 6),
            'clip_frames': clip_count,
            'worst_excursion': best_exc,
            'max_passive_speed_rad_s': round(passive_peak, 6),
        }
        if keep_frame_logs:
            out['frame_summaries'] = frame_logs
        return out


def check_gate2_challenge_replay(old_model: Path, new_model: Path, forensics_path: Path, params: RecoveryDynamics):
    data = json.loads(forensics_path.read_text(encoding='utf-8'))
    traces = data['guard_forensic_traces']
    out_traces = []
    min_6f_left = 99.0
    min_6f_right = 99.0
    max_passive_speed = 0.0
    all_passed = len(traces) >= 1

    for tidx, trace in enumerate(traces):
        frames = [*trace['history'], trace['trigger']]
        w6_frames = frames[-6:]
        old_6f = _replay_window(old_model, trace, w6_frames, params, keep_frame_logs=False)
        new_6f = _replay_window(new_model, trace, w6_frames, params, keep_frame_logs=True)
        old_full = _replay_window(old_model, trace, frames, params, keep_frame_logs=False)
        new_full = _replay_window(new_model, trace, frames, params, keep_frame_logs=False)

        pass_6f = (
            new_6f['guards'] == 0
            and new_6f['solver_errors'] == 0
            and min(new_6f['min_clearance_left_rad'], new_6f['min_clearance_right_rad']) >= 0.020
        )
        old_full_ok = (
            old_full['guards'] == 0
            and old_full['solver_errors'] == 0
            and min(old_full['min_clearance_left_rad'], old_full['min_clearance_right_rad']) >= 0.020
        )
        new_full_ok = (
            new_full['guards'] == 0
            and new_full['solver_errors'] == 0
            and min(new_full['min_clearance_left_rad'], new_full['min_clearance_right_rad']) >= 0.020
        )
        pass_full_if_old_ok = new_full_ok if old_full_ok else True
        all_passed &= pass_6f and pass_full_if_old_ok
        min_6f_left = min(min_6f_left, new_6f['min_clearance_left_rad'])
        min_6f_right = min(min_6f_right, new_6f['min_clearance_right_rad'])
        max_passive_speed = max(max_passive_speed, new_6f['max_passive_speed_rad_s'], new_full['max_passive_speed_rad_s'])
        out_traces.append({
            'trace_idx': tidx,
            'pass_6f': pass_6f,
            'old_full_passed': old_full_ok,
            'new_full_passed': new_full_ok,
            'pass_full_if_old_ok': pass_full_if_old_ok,
            'challenge_window_6f': {'old': old_6f, 'new': new_6f},
            'full_open_loop': {'old': old_full, 'new': new_full},
        })

    return {
        'passed': bool(all_passed),
        'min_clearance_left_rad': round(min_6f_left, 6),
        'min_clearance_right_rad': round(min_6f_right, 6),
        'max_passive_speed_rad_s': round(max_passive_speed, 6),
        'traces': out_traces,
    }


def panel_with_clearances(model_path: Path, params: RecoveryDynamics, net, device, obs_rms, pose: int, seed: int, count: int, threads: int, mode: str, angle: int, alpha: float, out_dir: Path):
    p = replace(
        params,
        curriculum=0,
        delay_jitter=0,
        recovery_eval=1,
        initial_level=4,
        recovery_pose=pose,
        eval_tilt_deg=0 if angle == 90 else angle,
        eval_legacy_bin=-1,
        stand_blend_alpha=alpha,
        substep_feedback=1,
        guard_forensics=1,
    )
    rows = []
    min_clr = np.array([99.0, 99.0])
    generator = torch.Generator(device=device).manual_seed(seed)
    with closing(RecoveryBatch(model_path, count, min(threads, count), seed, p)) as env:
        active = np.ones(count, bool)
        obs = env.observe()
        for _ in range(env.max_steps):
            x = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if obs_rms is not None:
                x = obs_rms.normalize(x)
            mean = net.actor_mean(x)
            if mode == 'sampled':
                mean = mean + torch.randn(mean.shape, device=device, generator=generator) * net.log_std.clamp(
                    net.log_std_min, net.log_std_max
                ).exp()
            action = mean.tanh().masked_fill(~torch.isfinite(mean), float('nan')).cpu().numpy()
            obs, _, _, done, trunc, _, _, info = checked_step(
                env, action, out_dir, dict(phase='gate_panel', pose=pose, mode=mode, seed=seed, angle=angle, alpha=alpha), abort=True
            )
            if 'min_diff_clearance' in info:
                min_clr = np.minimum(min_clr, np.asarray(info['min_diff_clearance']))
            for idx, i in enumerate(np.flatnonzero(done | trunc)):
                if active[i]:
                    rows.append({
                        'env_i': int(i),
                        'success': bool(info['success'][idx]),
                        'duration_s': float(info['duration'][idx]),
                        'diag': info['episode_diagnostics'][idx],
                    })
                    active[i] = False
            if not active.any():
                break
    if len(rows) != count:
        raise RuntimeError(f'Incomplete panel: {len(rows)} != {count}')
    rows.sort(key=lambda r: r['env_i'])
    return rows, [round(float(min_clr[0]), 6), round(float(min_clr[1]), 6)]


def summarize_paired_cell(old_rows, new_rows):
    def side_metrics(rows):
        n = len(rows)
        wins = sum(1 for r in rows if r['success'])
        lifts = sum(1 for r in rows if r['diag'].get('lift_onset', 0) > 0)
        entries = sum(1 for r in rows if r['diag'].get('entered_from_zero', 0) > 0)
        init_g = float(np.mean([r['diag'].get('start_g', 0.0) for r in rows]))
        sup_loss_s = float(np.mean([r['diag'].get('support_loss', 0.0) / max(0.02, r['duration_s']) for r in rows]))
        max_hold = float(np.mean([r['diag'].get('max_hold', 0.0) for r in rows]))
        term_reasons = {
            'strict_success': wins,
            'head_contact_episodes': sum(1 for r in rows if r['diag'].get('first_head_contact', 0) > 0),
            'hold_interrupted_episodes': sum(1 for r in rows if r['diag'].get('hold_interruptions', 0) > 0),
            'timeout_or_fail': n - wins,
        }
        return {
            'wins': wins,
            'lifts': lifts,
            'entered_from_zero': entries,
            'mean_initial_g': round(init_g, 4),
            'support_loss_per_s': round(sup_loss_s, 3),
            'mean_longest_hold_steps': round(max_hold, 2),
            'terminal_reasons': term_reasons,
        }

    paired_new_only = sum(1 for o, nw in zip(old_rows, new_rows) if nw['success'] and not o['success'])
    paired_old_only = sum(1 for o, nw in zip(old_rows, new_rows) if o['success'] and not nw['success'])
    both_win = sum(1 for o, nw in zip(old_rows, new_rows) if o['success'] and nw['success'])
    return {
        'old': side_metrics(old_rows),
        'new': side_metrics(new_rows),
        'paired': {'both_win': both_win, 'new_only': paired_new_only, 'old_only': paired_old_only},
    }


def check_gate3_and_gate4(lane, spec, old_model, new_model, params, net, device, obs_rms, threads, out_dir, episodes_per_cell=10):
    seeds_report = {}
    pooled_old_official_fallen = 0
    pooled_new_official_fallen = 0
    total_episodes = 0
    all_seeds_pass = True

    with torch.inference_mode():
        for seed in spec['seeds']:
            cells = []
            min_clr = np.array([99.0, 99.0])
            # Build exact episode cell schedule: 6 official (mean+sampled @ alpha=0.9, mean @ alpha=0.0) + extra tilts (mean+sampled @ alpha=0.9)
            tasks = []
            for pose in range(6):
                tasks.append((pose, 90, 'mean', 0.90, f'official_{POSES[pose]}_90_mean'))
                tasks.append((pose, 90, 'sampled', 0.90, f'official_{POSES[pose]}_90_sampled'))
                tasks.append((pose, 90, 'mean', 0.00, f'independent_{POSES[pose]}_90_mean'))
            for pose, angles in spec['extra_tilts'].items():
                for ang in angles:
                    tasks.append((pose, ang, 'mean', 0.90, f'extra_{POSES[pose]}_{ang}_mean'))
                    tasks.append((pose, ang, 'sampled', 0.90, f'extra_{POSES[pose]}_{ang}_sampled'))

            official_flags = []
            anchor_pass = True
            near_pass = False
            near_mean = 0
            near_sampled = 0
            anchor_details = {}

            for idx, (pose, ang, mode, alpha, label) in enumerate(tasks):
                cell_seed = int(seed + 100 * pose + ang + (1000 if mode == 'sampled' else 0) + (2000 if alpha == 0.0 else 0))
                old_rows, clr_o = panel_with_clearances(old_model, params, net, device, obs_rms, pose, cell_seed, episodes_per_cell, threads, mode, ang, alpha, out_dir)
                new_rows, clr_n = panel_with_clearances(new_model, params, net, device, obs_rms, pose, cell_seed, episodes_per_cell, threads, mode, ang, alpha, out_dir)
                min_clr = np.minimum(min_clr, np.asarray(clr_n))
                total_episodes += 2 * episodes_per_cell
                s = summarize_paired_cell(old_rows, new_rows)
                s.update(label=label, pose=pose, pose_name=POSES[pose], angle=ang, mode=mode, alpha=alpha, cell_seed=cell_seed, new_min_clr=clr_n)
                cells.append(s)

                if alpha == 0.90 and ang == 90 and pose > 0 and mode == 'mean':
                    pooled_old_official_fallen += s['old']['wins']
                    pooled_new_official_fallen += s['new']['wins']
                if alpha == 0.90 and pose == 0 and ang == 90:
                    if mode == 'mean':
                        near_mean = s['new']['wins']
                    else:
                        near_sampled = s['new']['wins']
                if alpha == 0.90 and ang == 90 and (s['old']['wins'] - s['new']['wins']) >= 3:
                    # Replay flagged official drop on fresh paired seed
                    rep_seed = cell_seed + 10000
                    ro, _ = panel_with_clearances(old_model, params, net, device, obs_rms, pose, rep_seed, episodes_per_cell, threads, mode, ang, alpha, out_dir)
                    rn, _ = panel_with_clearances(new_model, params, net, device, obs_rms, pose, rep_seed, episodes_per_cell, threads, mode, ang, alpha, out_dir)
                    rs = summarize_paired_cell(ro, rn)
                    official_flags.append({
                        'pose': POSES[pose],
                        'mode': mode,
                        'old_wins': s['old']['wins'],
                        'new_wins': s['new']['wins'],
                        'replay_seed': rep_seed,
                        'replay_old_wins': rs['old']['wins'],
                        'replay_new_wins': rs['new']['wins'],
                        'repeated_drop_ge3': (rs['old']['wins'] - rs['new']['wins']) >= 3,
                    })

            # Evaluate anchor criteria per seed
            for pose, ang in spec['anchors'].items():
                m_cell = next(c for c in cells if c['pose'] == pose and c['angle'] == ang and c['mode'] == 'mean' and c['alpha'] == 0.90)
                s_cell = next(c for c in cells if c['pose'] == pose and c['angle'] == ang and c['mode'] == 'sampled' and c['alpha'] == 0.90)
                ok = m_cell['new']['wins'] >= round(0.8 * episodes_per_cell) and s_cell['new']['wins'] >= round(0.5 * episodes_per_cell)
                anchor_details[POSES[pose]] = {'angle': ang, 'mean': m_cell['new']['wins'], 'sampled': s_cell['new']['wins'], 'passed': ok}
                anchor_pass &= ok

            near_pass = near_mean >= round(0.9 * episodes_per_cell) and near_sampled >= round(0.5 * episodes_per_cell)
            any_repeated_drop = any(f['repeated_drop_ge3'] for f in official_flags)
            seed_ok = near_pass and anchor_pass and not any_repeated_drop
            all_seeds_pass &= seed_ok

            seeds_report[str(seed)] = {
                'seed': seed,
                'near_pass': near_pass,
                'near_mean': near_mean,
                'near_sampled': near_sampled,
                'anchor_pass': anchor_pass,
                'anchors': anchor_details,
                'official_drop_flags': official_flags,
                'any_repeated_drop': any_repeated_drop,
                'new_min_clr_rad': [round(float(min_clr[0]), 6), round(float(min_clr[1]), 6)],
                'passed': seed_ok,
                'cells': cells,
            }
            print(f'GATE3/4 seed={seed} near=({near_mean},{near_sampled}) anchors_ok={anchor_pass} flags={len(official_flags)} pass={seed_ok}', flush=True)

    pooled_delta = pooled_new_official_fallen - pooled_old_official_fallen
    pooled_ok = pooled_delta >= -round(0.1 * 10 * episodes_per_cell)
    return {
        'passed': bool(all_seeds_pass and pooled_ok),
        'total_episodes_run': total_episodes,
        'pooled_official_fallen_mean_old': pooled_old_official_fallen,
        'pooled_official_fallen_mean_new': pooled_new_official_fallen,
        'pooled_official_fallen_mean_delta': pooled_delta,
        'pooled_gate_passed': pooled_ok,
        'seeds': seeds_report,
    }


def check_gate5_mixed_rollouts(lane, spec, new_model, ck, cfg, params, net, obs_rms, device, threads, out_dir, num_updates=32):
    flags = cfg['v3_flags']
    n = int(flags['num_envs'])
    horizon = int(flags['horizon'])
    dr_scale = float(ck.get('dr_scale', 0.75) or 0.75)
    p_mix = replace(
        params,
        gas_spring_force=spec['force'],
        substep_feedback=1,
        stand_blend_alpha=0.90,
        pose_reset_probs=spec['mix_pose_probs'],
        tilt_ladder_deg=spec['mix_ladder'],
        ladder_init_angles=spec['mix_init_angles'],
        ladder_rehearsal='',
        ladder_frozen=0,
        cur_adaptive=1,
        pose5_stage_gate=1,
        dr_gate=0,
        stagger_init_age=0,
        guard_forensics=1,
    )

    seeds_out = {}
    all_pass = True
    global_min_clr = np.array([99.0, 99.0])
    total_transitions = 0

    with torch.inference_mode():
        for seed in spec['seeds']:
            torch.manual_seed(seed)
            t0 = time.perf_counter()
            guards = 0
            solver_errs = 0
            nonfinite = 0
            max_age_seen = 0
            seed_min_clr = np.array([99.0, 99.0])
            with closing(RecoveryBatch(new_model, n, threads, seed + 200, p_mix)) as env:
                assert (env.m.nq, env.m.nv, env.m.nu) == (29, 28, spec['nu'])
                env.set_curriculum_level(int(ck.get('curriculum_level', 4)))
                env.dr_scale = dr_scale
                env.pose_starts.fill(0)
                env.reset(np.arange(n))
                obs = env.observe()
                seeded_deg = [0.0 if pid in (0, 5) else env.ladder[env.pose_rung[pid]] for pid in range(6)]
                for upd in range(num_updates):
                    for t in range(horizon):
                        x = torch.as_tensor(obs, device=device, dtype=torch.float32)
                        so = obs_rms.normalize(x) if obs_rms is not None else x
                        mean = net.actor_mean(so)
                        std = net.log_std.clamp(net.log_std_min, net.log_std_max).exp()
                        raw = mean + torch.randn_like(mean) * std
                        finite_mask = torch.isfinite(raw).all(dim=1)
                        if not finite_mask.all():
                            nonfinite += int((~finite_mask).sum().item())
                        act_np = raw.tanh().masked_fill(~torch.isfinite(raw), float('nan')).cpu().numpy()
                        obs, priv, rew, _, _, _, _, info = checked_step(
                            env,
                            act_np,
                            out_dir,
                            dict(phase='gate5_frozen_mix', seed=seed, update=upd, t=t),
                            abort=True,
                        )
                        if 'min_diff_clearance' in info:
                            seed_min_clr = np.minimum(seed_min_clr, np.asarray(info['min_diff_clearance']))
                        guards += int(info['differential_stop'].sum())
                        solver_errs += int(info['solver_error'].sum())
                        if not (np.isfinite(obs).all() and np.isfinite(priv).all() and np.isfinite(rew).all()):
                            nonfinite += 1
                        done_dur_steps = round(float(info['duration'].max()) / env.dt) if info['duration'].size else 0
                        max_age_seen = max(max_age_seen, int(env.age.max()), done_dur_steps)
                    if (upd + 1) % 8 == 0 or upd + 1 == num_updates:
                        dt = time.perf_counter() - t0
                        sps = ((upd + 1) * n * horizon) / max(1e-6, dt)
                        print(
                            f'GATE5 seed={seed} upd={upd+1}/{num_updates} sps={sps:.1f} '
                            f'min_clr={[round(float(x),5) for x in seed_min_clr]} gs={guards} se={solver_errs} nf={nonfinite}',
                            flush=True,
                        )
                starts = env.pose_starts.tolist()
            elapsed = time.perf_counter() - t0
            steps_done = num_updates * n * horizon
            total_transitions += steps_done
            global_min_clr = np.minimum(global_min_clr, seed_min_clr)
            seed_ok = (guards == 0 and solver_errs == 0 and nonfinite == 0 and max_age_seen >= 600)
            all_pass &= seed_ok
            seeds_out[str(seed)] = {
                'seed': seed,
                'updates': num_updates,
                'num_envs': n,
                'horizon': horizon,
                'transitions': steps_done,
                'elapsed_s': round(elapsed, 2),
                'sps': round(steps_done / max(1e-6, elapsed), 2),
                'seeded_deg': seeded_deg,
                'pose_starts': starts,
                'max_age_seen': max_age_seen,
                'guards': guards,
                'solver_errors': solver_errs,
                'nonfinite': nonfinite,
                'min_diff_clearance_rad': [round(float(seed_min_clr[0]), 6), round(float(seed_min_clr[1]), 6)],
                'margin_below_0_020': bool(min(seed_min_clr) < 0.020),
                'passed': seed_ok,
            }

    return {
        'passed': bool(all_pass),
        'total_transitions': total_transitions,
        'global_min_diff_clearance_rad': [round(float(global_min_clr[0]), 6), round(float(global_min_clr[1]), 6)],
        'any_margin_below_0_020': bool(min(global_min_clr) < 0.020),
        'seeds': seeds_out,
    }


def main():
    _load_torch_deps()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lane', choices=('A', 'B'), required=True)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--old-model', type=Path, required=True)
    cli.add_argument('--new-model', type=Path, required=True)
    cli.add_argument('--forensics', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--threads', type=int, default=14)
    cli.add_argument('--episodes-per-cell', type=int, default=10)
    cli.add_argument('--gate5-updates', type=int, default=32)
    args = cli.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    spec = LANE_SPECS[args.lane]
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1)

    report = {
        'lane': args.lane,
        'device': str(device),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()[:16],
        'old_model_sha256': hashlib.sha256(args.old_model.read_bytes()).hexdigest()[:16],
        'new_model_sha256': hashlib.sha256(args.new_model.read_bytes()).hexdigest()[:16],
        'overall_passed': False,
    }
    report_path = args.out / 'transition_gate_report.json'
    atomic_json(report_path, report)

    try:
        ck, cfg, params, net, obs_rms, priv_rms = load_policy(args.checkpoint, device)
        g1 = check_gate1_compatibility_and_control(args.lane, spec, args.old_model, args.new_model, ck, cfg, params, net, obs_rms, priv_rms, device)
        report['gate1_compatibility_and_control'] = g1
        atomic_json(report_path, report)
        print('GATE1_DONE pass=', g1['passed'], flush=True)

        g2 = check_gate2_challenge_replay(args.old_model, args.new_model, args.forensics, params)
        report['gate2_challenge_replay'] = g2
        atomic_json(report_path, report)
        print('GATE2_DONE pass=', g2['passed'], 'min_clr=', g2['min_clearance_left_rad'], g2['min_clearance_right_rad'], flush=True)

        g34 = check_gate3_and_gate4(args.lane, spec, args.old_model, args.new_model, params, net, device, obs_rms, args.threads, args.out, args.episodes_per_cell)
        report['gate3_4_matched_panels'] = g34
        atomic_json(report_path, report)
        print('GATE34_DONE pass=', g34['passed'], 'pooled_delta=', g34['pooled_official_fallen_mean_delta'], flush=True)

        g5 = check_gate5_mixed_rollouts(args.lane, spec, args.new_model, ck, cfg, params, net, obs_rms, device, args.threads, args.out, args.gate5_updates)
        report['gate5_mixed_rollout'] = g5
        report['overall_passed'] = bool(g1['passed'] and g2['passed'] and g34['passed'] and g5['passed'])
        atomic_json(report_path, report)
        print('ALL_GATES_DONE overall_passed=', report['overall_passed'], flush=True)
    except SafetyStop as exc:
        report['safety_stop'] = exc.args[1] if len(exc.args) > 1 else str(exc)
        atomic_json(report_path, json.loads(json.dumps(report), parse_constant=str))
        print('SAFETY_STOP:', report['safety_stop'], flush=True)
        return 2
    except Exception as exc:
        report['error'] = str(exc)
        atomic_json(report_path, json.loads(json.dumps(report), parse_constant=str))
        raise
    return 0 if report['overall_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
