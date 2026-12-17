"""CPU-only checks for continuous hip and active head recovery. No training or writes to models."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import ast
from contextlib import closing
from dataclasses import asdict
import hashlib
from pathlib import Path
import py_compile
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
import mujoco as mj
import numpy as np
import recovery_env_v3 as r
from train_recovery_v3 import arguments, CONFIG

HERE = Path(__file__).resolve().parent
XML = HERE.parent / 'urdf_reexport'
LEGACY = XML / 'recovery_0N_springless_v3.xml'
HASHES = {
    'launch_config_signed.json': '7517faeffe29243d215cc070d4a1987576be87e88774660d3d47656966b59245',
    'recovery_env_v2.py': '0adf06bcb0592a485abe4e0e9d60b14a6e2e51419bdc5b72e4e2a52d98a4fc1c',
    'ppo_base_v2.py': '8758cb23f80d7620906ba58b69b841e6c42c8d8ccdcbbddcdad520f29a487e10',
    'train_recovery_v2.py': 'cea0ed2c0d8b3608a276cb845c59aa81928e4ac82f57f31651cc2a050e566476',
}


def integrity():
    for name, expected in HASHES.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name


def checks():
    integrity()
    with tempfile.TemporaryDirectory() as td:
        for name in ('recovery_env_v3.py', 'ppo_base_v3.py', 'train_recovery_v3.py', Path(__file__).name):
            py_compile.compile(str(HERE / name), cfile=str(Path(td) / (name + 'c')), doraise=True)
    assert CONFIG['signed_off'] is False
    for lane in 'AB':
        args = arguments(['--profile', 'v6_360_head', '--lane', lane, '--dry-run'])
        assert args.relative_steps == 1 and args.ff_prior == args.track_w == 0
        assert args.pb_unsafe_penalty <= 15
        assert (args.hip_init_std, args.wheel_init_std, args.head_init_std) == (.45, .55, .35)
        assert (args.hip_std_floor, args.wheel_std_floor, args.head_std_floor) == (.14, .20, .12)
        tree = ast.parse((HERE / 'ppo_base_v3.py').read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'args':
                assert hasattr(args, node.attr), node.attr
    print('Compiled four modules, checked hashes and both CLI lanes')


def fixture(fine=False, reflect=False):
    root = ET.parse(LEGACY).getroot()
    root.remove(root.find('asset'))
    for body in root.iter('body'):
        for geom in body.findall('geom'):
            if geom.get('mesh'):
                assert geom.get('contype') == geom.get('conaffinity') == '0'
                body.remove(geom)
    for names in r.JOINTS[:4]:
        root.find(f".//joint[@name='{names[0]}']").set('limited', 'false')
    ET.SubElement(root.find(".//body[@name='gimbal_pitch_link']"), 'site', name='head_imu')
    sensors = ET.SubElement(root, 'sensor')
    ET.SubElement(sensors, 'framequat', name='head_imu_quat', objtype='site', objname='head_imu')
    ET.SubElement(sensors, 'gyro', name='head_imu_gyro', site='head_imu')
    ET.SubElement(sensors, 'accelerometer', name='head_imu_accel', site='head_imu')
    if fine:
        for names in r.JOINTS:
            root.find(f".//joint[@name='{names[0]}']").set('name', names[1])
            motor = root.find(f".//motor[@joint='{names[0]}']")
            motor.set('joint', names[1])
            motor.set('name', 'drive_' + names[1])
        for old, new in zip(('base_link', 'gimbal_yaw_link', 'gimbal_pitch_link', 'left_wheel', 'right_wheel'),
                            ('L00', 'L15', 'L16', 'L03', 'L10')):
            root.find(f".//body[@name='{old}']").set('name', new)
    if reflect:
        # Reflect the measured offsets, inertia cross terms and collision shapes too.
        # Joint y axes are axial vectors. Yaw stays +z with a negated coordinate.
        for child in root.find('worldbody').iter():
            for key, signs in (('pos', [1, -1, 1]), ('quat', [1, -1, 1, -1]),
                               ('fullinertia', [1, 1, 1, -1, 1, -1])):
                if child.get(key):
                    values = np.fromstring(child.get(key), sep=' ') * signs
                    child.set(key, ' '.join(map(str, values)))
        xml = ET.tostring(root, encoding='unicode')
        return mj.MjModel.from_xml_string(xml.replace('left_', 'TEMP_').replace('right_', 'left_')
                                           .replace('TEMP_', 'right_'))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def batch(model, force=0., n=8):
    params = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0,
                                gas_spring_force=force)
    return r.RecoveryBatch(model, n, 1, 10, params)


def stand(e):
    e.reset(np.arange(e.n))
    e.q[:] = e.m.key_qpos[e.key]
    e.v[:] = 0


def close(a, b):
    np.testing.assert_allclose(a, b, atol=9e-6, rtol=0)


def imu(e):
    stand(e)
    e.q[:, 2] = .85
    before = e._sensors(np.arange(e.n))
    e.q[:, e.gq] = [.37, -.26]
    e.v[:, e.gv] = [1.5, -.6]
    e.v[:, 3:6] = [.4, .2, -.1]
    reading = e._sensors(np.arange(e.n))
    assert np.isfinite(reading).all() and np.isfinite(e.head_imu_accel).all()
    close(np.linalg.norm(reading[:, :3], axis=1), 1)
    for sl in (slice(3), slice(3, 6)):
        assert np.linalg.norm(reading[:, sl] - before[:, sl]) > .1
    return np.column_stack((reading, e.head_imu_accel))


def mirror(e):
    """Mirror physical inputs to the observation, control and reward maps.
    The measured CAD and upright offsets themselves are asymmetric.
    """
    stand(e)
    assert (e.frame_dim, e.obs_dim, e.priv_dim, e.act_dim) == (37, 185, 199, 8)
    idx, sign = r.build_obs_sym_mapping()
    for perm, signs in ((idx, sign), (r.ACT_SYM_IDX, r.ACT_SYM_SIGN),
                        (r.PRIV_EXTRA_SYM_IDX, r.PRIV_EXTRA_SYM_SIGN)):
        close(np.array(perm)[list(perm)], np.arange(len(perm)))
        close(np.array(signs)[list(perm)] * signs, 1)
    rng = np.random.default_rng(5)
    e.q[:, 2] = .9
    e.q[::2, 3:7] = [.68, .52, .47, .2]
    e.q[::2, 3:7] /= np.linalg.norm(e.q[::2, 3:7], axis=1)[:, None]
    e.q[1::2, 3:7] = e.q[::2, 3:7] * [1, -1, 1, -1]
    e.q[::2, e.gq] = [.43, -.25]
    e.q[1::2, e.gq] = [-.43, -.25]
    e.q[::2, e.hq[:4]] += [.4, .4, -.95, -.95]
    e.q[1::2, e.hq[:4]] += [-.95, -.95, .4, .4]
    act = rng.uniform(-1, 1, (e.n, 8))
    act[1::2] = act[::2, r.ACT_SYM_IDX] * r.ACT_SYM_SIGN
    e.motor_scale[::2] = rng.uniform(.9, 1.1, (e.n // 2, 8))
    e.motor_scale[1::2] = e.motor_scale[::2, r.ACT_SYM_IDX]
    for k in range(5):
        e.v[::2] = rng.normal(size=(e.n // 2, e.m.nv))
        e.v[1::2, :6] = e.v[::2, :6] * [1, -1, 1, -1, 1, -1]
        e.v[1::2, e.hv] = e.v[::2, e.hv[[2, 3, 0, 1, 5, 4]]]
        e.v[1::2, e.gv] = e.v[::2, e.gv] * [-1, 1]
        e.last[:] = act * (k + 1) / 6
        e.hist[:, k] = e._frame()
    obs, priv = e.observe(), e.observe_privileged()
    close(obs[::2, idx] * sign, obs[1::2])
    close(priv[1::2, :185], obs[1::2])
    close(priv[::2, 185:][:, r.PRIV_EXTRA_SYM_IDX] * r.PRIV_EXTRA_SYM_SIGN, priv[1::2, 185:])
    tau = e.torques(act)
    close(tau[::2, r.ACT_SYM_IDX] * r.ACT_SYM_SIGN, tau[1::2])
    e.phi[:] = 1.
    rew = e._reward(r.up_in_body(e.q[:, 3:7])[:, 2], e.q[:, 2], np.linalg.norm(e.v[:, :2], axis=1),
                    np.linalg.norm(e.v[:, 3:6], axis=1), e.support == 1, act, tau, np.full(e.n, .1))
    close(rew[::2], rew[1::2])
    print('Mirrored state, stacked observations, critic inputs, actions, fallen torques and rewards passed')


def reflected_rollout(e):
    """Compare actual step() output against the reflected CAD in a contact rollout."""
    with closing(batch(fixture(reflect=True))) as other:
        stand(e)
        stand(other)
        e.q[:, 3:7] = [np.cos(.9), 0, np.sin(.9), 0]
        e.q[:, e.gq] = [.17, .12]
        d = e.data[0]
        d.qpos[:] = e.q[0]
        e._lift_above_ground(d, 0.)
        e.q[:, 2] = d.qpos[2]
        other.q[:] = e.q
        other.q[:, other.gq[0]] *= -1
        other.chassis_ff[:] = e.chassis_ff[[2, 3, 0, 1, 5, 4]]
        for env in (e, other):
            env.hist[:] = env._frame()[:, None]
            env.phi[:] = env._phi(r.up_in_body(env.q[:, 3:7])[:, 2], env.q[:, 2], env.support)
        idx, sign = r.build_obs_sym_mapping()
        rng = np.random.default_rng(715)
        for _ in range(5):
            a = rng.uniform(-.25, .25, size=(e.n, 8))
            a[:, 1:4:2] += .55
            o, p, rew, done, *_ = e.step(a)
            om, pm, rm, dm, *_ = other.step(a[:, r.ACT_SYM_IDX] * r.ACT_SYM_SIGN)
            assert not (done | dm).any()
            close(o[:, idx] * sign, om)
            close(p[:, 185:][:, r.PRIV_EXTRA_SYM_IDX] * r.PRIV_EXTRA_SYM_SIGN, pm[:, 185:])
            close(rew, rm)
    print('Five mirrored CAD contact steps passed for actions, observations, critic inputs and rewards')


def rotation(e):
    orig_damp = e.m.dof_damping[e.hv[:4]].copy()
    seam_jump = 0.0
    try:
        # Infinitesimal seam continuity and exact 2*pi periodicity around +-pi and +-3*pi.
        stand(e)
        e.q[:, 2] = 1.
        e.v[:] = 0
        a_probe = np.tile([.4, 0., -.4, 0., 0, 0, 0, 0], (e.n, 1))
        for s_ang in (-3 * np.pi, -np.pi, np.pi, 3 * np.pi):
            e.q[0, e.hq[:4]] = [s_ang + 0.325 - 1e-6, s_ang - 0.325 - 1e-6, -(s_ang - 0.325 - 1e-6), -(s_ang + 0.325 - 1e-6)]
            e.q[1, e.hq[:4]] = [s_ang + 0.325 + 1e-6, s_ang - 0.325 + 1e-6, -(s_ang - 0.325 + 1e-6), -(s_ang + 0.325 + 1e-6)]
            e.q[2, e.hq[:4]] = e.q[0, e.hq[:4]] + 2 * np.pi
            tq = e.torques(a_probe)
            seam_jump = max(seam_jump, float(np.abs(tq[0] - tq[1]).max()))
            assert seam_jump < 1e-3, seam_jump
            assert np.abs(tq[0] - tq[2]).max() < 1e-12

        e.m.dof_damping[e.hv[:4]] = 2.2  # Viscous cruise damping (~3-4 rad/s) keeps centrifugal pin residual below 0.5 mm.
        for sign_dir in (1.0, -1.0):
            stand(e)
            e.q[:, 2] = 1.
            e.q[:, 3:7] = [2**-.5, 2**-.5, 0., 0.]
            e.m.opt.gravity[:] = 0  # Isolate the four-bar from floor impacts for repeated full turns.
            e.q[1::2, e.hq[:4]] += 2 * np.pi
            e.hist[:] = e._frame()[:, None]
            a = np.tile([sign_dir * .65, 0., -sign_dir * .65, 0., 0, 0, 0, 0], (e.n, 1))
            close(e.observe()[::2], e.observe()[1::2])
            close(e.torques(a)[::2], e.torques(a)[1::2])
            mids, worst, total_crosses = [], 0., 0
            for k in range(300):
                obs, _, _, done, trunc, _, _, info = e.step(a)
                assert not (done | trunc).any(), f'Unexpected stop at step {k}, dir={sign_dir}'
                # The two trajectories must stay identical including on either side of every crossing.
                close(e.controls[::2], e.controls[1::2])
                close(obs[::2], obs[1::2])
                mids.append(e.q[0, e.hq[:4]].reshape(2, 2).mean(1))
                d = e.data[0]
                assert d.ne == 12
                worst = max(worst, np.linalg.norm(d.efc_pos[:12].reshape(4, 3), axis=1).max())
            mids_arr = np.array(mids)
            assert worst < .0015 and sign_dir * mids_arr[-1, 0] > 3 * np.pi and -sign_dir * mids_arr[-1, 1] > 3 * np.pi, (worst, mids_arr[-1])
            turns = np.floor((mids_arr + np.pi) / (2 * np.pi))
            crosses = np.any(np.diff(turns, axis=0) != 0, axis=1)
            total_crosses += int(crosses.sum())
            assert crosses.sum() >= 2
    finally:
        e.m.opt.gravity[2] = -9.81
        e.m.dof_damping[e.hv[:4]] = orig_damp
    print(f'Both-direction 300-step 360 turns passed, pin residual {1000*worst:.4f} mm, seam delta {seam_jump:.6f} Nm')


def push(e):
    stand(e)
    d = e.data[0]
    for i in range(e.n):
        axis, ang, yaw = ((1, 1.8, 0.), (0, 1.91, -np.pi/2))[i % 2]
        d.qpos[:] = e.q[i]
        d.qpos[3] = np.cos(.5 * ang)
        d.qpos[4 + axis] = np.sin(.5 * ang)
        d.qpos[e.gq[0]] = yaw
        e._lift_above_ground(d, 0.)
        e.q[i] = d.qpos
    assert np.all(r.up_in_body(e.q[:, 3:7])[:, 2] < .7)
    action = np.tile([0, 0, 0, 0, 0, 0, .8, 1.], (e.n, 1))
    action[2:, 6:] = 0
    contact = np.zeros(2, bool)
    for k in range(5):
        _, _, _, done, _, _, _, info = e.step(action)
        if k == 0:
            assert (np.abs(e.controls[:2, 0, e.gimbal_act]) > .1).all()
        assert not done.any()
        contact |= info['head_push_contact'][:2]
    lift = e.q[:2, 2] - e.q[2:4, 2]
    assert contact.all() and np.all(lift > 1e-5), (contact, lift)
    stand(e)
    e.q[:, e.gq] = [.25, .15]
    active, half, hold = [e._head_pd(e.q, e.v, action[:, 6:], z) for z in (.85, .90, .95)]
    close(half, (active + hold) / 2)
    assert (hold < 0).all()
    close(hold, e.torques(-action)[:, 6:])
    close(e.torques(action)[0, :4], e.chassis_ff[:4])
    for _ in range(12):
        _, _, _, done, *_ = e.step(action)
        assert not done.any() and np.all(r.up_in_body(e.q[:, 3:7])[:, 2] >= .95)
    assert (np.abs(e.q[:, e.gq]) < [.01, .075]).all()
    print('Head contact and upright hold passed, added prone/side lift mm', (lift * 1000).round(3))


def stall_and_guard(e):
    stand(e)
    up = np.resize([.839, .89, .96, 1.], e.n)
    e.q[:, 3] = np.sqrt((1 + up) / 2)
    e.q[:, 5] = np.sqrt((1 - up) / 2)
    e.q[:, 2] = np.resize([.28, .4, .28, .43], e.n)
    e.ep_steps[:] = 65
    x, z = np.zeros(e.n), np.zeros_like(e.last)
    rew = e._reward(r.up_in_body(e.q[:, 3:7])[:, 2], e.q[:, 2], x, x, x.astype(bool), z, z, x)
    assert e.fallen_still.tolist() == [True, True, True, False] * 2
    assert e.stall_cost[0] > 0 and rew[0] < 0
    stand(e)
    e.q[0, e.hq[0]] += .61
    e.q[1, e.hq[0]] -= 2.01
    done, _, _, _, info = e.step(z)[3:]
    assert done[:2].all() and info['differential_stop'][:2].all()
    print('Nose-park, height-only and orientation-only stalls and both differential stops passed')


def v61_gates():
    dyn_keys = set(r.RecoveryDynamics.__dataclass_fields__.keys())
    for lane in ('A', 'B'):
        args = arguments(['--lane', lane, '--dry-run'])
        if not args.model.is_file():
            continue
        params = r.RecoveryDynamics(**{k: getattr(args, k) for k in dyn_keys})
        params.curriculum = 0
        params.delay_jitter = 0
        params.recovery_eval = 1
        params.initial_level = 4
        params.recovery_pose = 0
        # 1a. Pure action=0 600-step check: no guards/solver errors, legs do not retract or flatten q_mid
        with closing(r.RecoveryBatch(args.model, 1, 1, 1026, params)) as e:
            e.q[:] = e.m.key_qpos[e.key]; e.v[:] = 0; e.age[:] = 0; e.ep_steps[:] = 0; e.stable_steps[:] = 0
            req = np.zeros((600, 4)); clp = np.zeros((600, 4))
            last_h = float(e.q[0, 2]); last_mid = e.nom_mid; last_diff = e.nom_diff; last_sup = 1.0
            for s in range(600):
                req[s] = e.torques(np.zeros((1, 8)))[0, :4]
                _, _, _, fail, trunc, _, _, info = e.step(np.zeros((1, 8)))
                assert not info['differential_stop'].any() and not info['solver_error'].any()
                clp[s] = info['torques'][0, :4]
                if s < 599:
                    assert not (fail | trunc).any()
                    hips = e.q[0, e.hq[:4]].reshape(2, 2)
                    diffs = hips[:, 0] - hips[:, 1]
                    mids = hips.mean(1)
                    assert abs(float(diffs.mean()) - 0.65) < 0.45
                    assert abs(float(mids.mean()) - 0.10) < 0.35
                    last_h, last_mid, last_diff, last_sup = float(e.q[0, 2]), float(mids.mean()), float(diffs.mean()), float(e.support[0])
                else:
                    assert fail.all() and info['timeout'].all()
            print(f'v6.1 zero-cmd {lane}: 600 steps clean timeout, pre-reset h={last_h:.3f} mid={last_mid:+.3f} diff={last_diff:+.3f} sup={last_sup:.1f} clip_max={np.abs(req-clp).max():.3f}')
        # 1b. Neutral hips=0 + delayed wheel pitch LQR holds strict 50 steps -> success=True
        with closing(r.RecoveryBatch(args.model, 1, 1, 1026, params)) as e:
            e.q[:] = e.m.key_qpos[e.key]; e.v[:] = 0; e.age[:] = 0; e.ep_steps[:] = 0; e.stable_steps[:] = 0
            x0 = float(e.q[0, 0])
            succeeded = False
            for s in range(300):
                q_mid = 0.5 * (e.q[0, e.hq[0]] + e.q[0, e.hq[1]])
                v_mid = 0.5 * (e.v[0, e.hv[0]] + e.v[0, e.hv[1]])
                theta = 2.0 * e.q[0, 5] + 0.5 * (q_mid - 0.10)
                dtheta = e.v[0, 4] + 0.5 * v_mid
                w = float(np.clip((10.0 * theta + 1.5 * dtheta + 1.5 * e.v[0, 0] + 0.6 * (e.q[0, 0] - x0)) / 4.2, -1.0, 1.0))
                act = np.array([[0., 0., 0., 0., w, w, 0., 0.]])
                _, _, _, _, _, _, _, info = e.step(act)
                assert not info['differential_stop'].any() and not info['solver_error'].any()
                if info['success'].any():
                    succeeded = True
                    print(f'v6.1 neutral-hip stand hold {lane}: SUCCESS at step {s}')
                    break
            assert succeeded, f'Lane {lane} failed 50-step neutral-hip stand hold'

    # 2. Rate buffer unit checks (first step, repeat, 1-ch jump, async reset preservation)
    with closing(batch(fixture(), n=4)) as e:
        stand(e)
        _, _, _, _, _, _, _, i0 = e.step(np.ones((4, 8)) * 0.5)
        close(i0['rate_cost_pre'], 0.0)
        _, _, _, _, _, _, _, i1 = e.step(np.ones((4, 8)) * 0.5)
        close(i1['rate_cost_pre'], 0.0)
        a_jump = np.ones((4, 8)) * 0.5
        a_jump[0, 0] -= 1.0  # diff 1.0 on 1 of 8 channels -> 0.010 / 8 = 0.00125
        a_jump[1, :] = -0.5  # diff 1.0 on all 8 channels -> 0.010
        _, _, _, _, _, _, _, i2 = e.step(a_jump)
        assert abs(float(i2['rate_cost_pre'][0]) - 0.00125) < 1e-12
        assert abs(float(i2['rate_cost_pre'][1]) - 0.010) < 1e-12
        # Trigger guard reset only on env 0
        e.q[0, e.hq[0]] += 1.0
        _, _, _, done, _, _, _, _ = e.step(a_jump)
        assert done[0] and not done[1]
        assert e.has_prev[0] == False and e.has_prev[1] == True and e.ep_steps[0] == 0 and e.ep_steps[1] == 4
        # Step after async reset: env 0 pays 0.0, env 1 pays delta vs a_jump[1]
        a_after = a_jump.copy()
        a_after[0, :] = 0.9
        a_after[1, :] = 0.5  # diff 1.0 from -0.5 -> 0.010
        _, _, _, _, _, _, _, i3 = e.step(a_after)
        assert float(i3['rate_cost_pre'][0]) == 0.0
        assert abs(float(i3['rate_cost_pre'][1]) - 0.010) < 1e-12
    print('v6.1 action-rate buffer & async reset preservation passed')

    # 3. Speed-independent elapsed-time stall check + stagger_init_age isolation
    p_stag = r.RecoveryDynamics(stagger_init_age=1, obs_delay_steps=0, action_delay_steps=0,
                                stall_pen=0.12, stall_ramp_s=1.0, stall_pen_max_mult=1.5)
    with closing(r.RecoveryBatch(fixture(), 2, 1, 7, p_stag)) as e:
        assert (e.ep_steps == 0).all()
        stand(e)
        e.q[:, 3:7] = [np.cos(0.75), 0, np.sin(0.75), 0]
        e.q[:, 2] = 0.25
        e.ep_steps[:] = 10
        e.v[1, 3:6] = [0.0, 2.0, 0.0]  # high angular jitter in env 1 vs stationary env 0
        z = np.zeros((2, 8))
        e._reward(r.up_in_body(e.q[:, 3:7])[:, 2], e.q[:, 2], np.zeros(2), np.linalg.norm(e.v[:, 3:6], axis=1), np.zeros(2, bool), z, z, np.zeros(2))
        assert abs(float(e.stall_cost[0]) - float(e.stall_cost[1])) < 1e-12
        assert abs(float(e.stall_cost[0]) - 0.12 * (10 * e.dt / 1.0)) < 1e-12
        # Recovery (low=False) pays 0 immediately
        e.q[:, 3:7] = [1, 0, 0, 0]; e.q[:, 2] = e.z0
        e._reward(r.up_in_body(e.q[:, 3:7])[:, 2], e.q[:, 2], np.zeros(2), np.zeros(2), np.ones(2, bool), z, z, np.zeros(2))
        assert (e.stall_cost == 0.0).all()
    print('v6.1 speed-independent elapsed stall & stagger isolation passed')

    # 4. Double-precision shaping telescoping + no early-exit incentive
    rets = {}
    for use_bootstrap, trig_guard in ((1, False), (1, True)):
        p_sh = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0,
                                  episode_seconds=0.4, timeout_bootstrap=use_bootstrap)
        with closing(r.RecoveryBatch(fixture(), 1, 1, 11, p_sh)) as e:
            stand(e)
            phi_0 = float(e.phi[0])
            disc_shape = 0.0
            prog_acc = 0.0
            gam = p_sh.pb_gamma
            T = 0
            for s in range(25):
                if trig_guard and s == 8:
                    e.q[0, e.hq[0]] += 1.0
                phi_before = float(e.phi[0])
                _, _, rew, fail, trunc, _, _, info = e.step(np.zeros((1, 8)))
                T += 1
                if trig_guard and s == 8:
                    assert fail[0] and not trunc[0]
                    step_prog = float(info['progress_return'][0]) - prog_acc
                    expected_step = p_sh.pb_progress_w * (gam * 0.0 - phi_before)
                    assert abs(step_prog - expected_step) < 1e-12, (step_prog, expected_step)
                    disc_shape += (gam ** s) * step_prog
                    expected = -p_sh.pb_progress_w * phi_0
                    assert abs(disc_shape - expected) < 1e-11, (disc_shape, expected)
                    rets['guard'] = float(info['discounted_return'][0])
                    break
                elif trunc[0]:
                    step_prog = float(info['progress_return'][0]) - prog_acc
                    disc_shape += (gam ** s) * step_prog
                    phi_T = (step_prog / p_sh.pb_progress_w + phi_before) / gam
                    expected = p_sh.pb_progress_w * ((gam ** T) * phi_T - phi_0)
                    assert abs(disc_shape - expected) < 1e-11, (disc_shape, expected)
                    rets['timeout'] = float(info['discounted_return'][0])
                    break
                else:
                    phi_after = float(e.phi[0])
                    step_prog = p_sh.pb_progress_w * (gam * phi_after - phi_before)
                    disc_shape += (gam ** s) * step_prog
                    prog_acc += step_prog
            assert abs(float(info['unshaped_return'][0] + info['progress_return'][0] + info['terminal_override_return'][0]) - float(info['return'][0])) < 1e-5
    assert rets['guard'] < rets['timeout'], rets
    print('v6.1 double-precision telescoping & terminal boundary audit passed')


def dr(e):
    ids = np.arange(e.n)
    def values(model):
        return np.r_[model.geom_friction[e.floor, 0], model.dof_damping[e.hv[4:]],
                     model.dof_frictionloss[e.hv[4:]], model.dof_armature[e.hv[4:]]]
    nom = values(e.m)
    close(nom[0], .85)
    e.set_dr_scale(1)
    e.reset(ids)
    samples = np.array([values(m) for m in e.models])
    assert (np.ptp(samples, axis=0) > 0).all()
    samples[:, 1:] /= nom[1:]
    assert np.all(samples >= [.45, .5, .5, .4, .4, .7, .7])
    assert np.all(samples <= [1.15, 2., 2., 1.8, 1.8, 1.4, 1.4])
    e.step(np.zeros((e.n, 8)))
    old = values(e.models[1])
    e.set_dr_scale(0)
    e.reset([0])
    close(values(e.models[1]), old)
    for _ in range(2):
        e.reset(ids)
        for m in e.models:
            close(values(m), nom)
        close(e.motor_scale, 1)
    print('Per-episode wheel and floor randomization and nominal restoration passed')


def fresh_start():
    args = arguments(['--preflight'])
    params = r.RecoveryDynamics(**{k: getattr(args, k) for k in asdict(r.RecoveryDynamics())})
    with closing(r.RecoveryBatch(LEGACY, 8, 1, 17, params)) as e:
        rng = np.random.default_rng(22)
        stops = 0
        for _ in range(100):
            a = np.tanh(.45 * rng.normal(size=(8, 8)))
            obs, priv, reward, _, _, _, _, info = e.step(a)
            assert all(np.isfinite(x).all() for x in (obs, priv, reward))
            assert not info['solver_error'].any()
            stops += int(info['differential_stop'].sum())
        print('Fresh profile, 800 random transitions, differential stops', stops)
        assert stops < 8


def peak_mib():
    if os.name == 'nt':
        import ctypes as c
        counters = (c.c_size_t * 12)()
        size = c.sizeof(counters)
        c.windll.kernel32.GetCurrentProcess.restype = c.c_void_p
        handle = c.c_void_p(c.windll.kernel32.GetCurrentProcess())
        if not c.windll.psapi.GetProcessMemoryInfo(handle, c.byref(counters), size):
            raise c.WinError()
        return c.c_size_t.from_buffer(counters, 8).value / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == 'darwin' else 1024)


def v62_gates():
    # 1. Retained transitions + retained timeout (timeout_bootstrap=1, recovery_eval=0) & return reconciliation
    p_ret = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0,
                               episode_seconds=0.10, recovery_eval=0, timeout_bootstrap=1, stand_blend_alpha=0.0)
    with closing(r.RecoveryBatch(fixture(), 4, 1, 7, p_ret)) as e:
        stand(e)
        a1 = np.ones((4, 8)) * 0.5
        a2 = a1.copy()
        a2[0, 0] -= 1.0  # 1-ch unit delta -> 0.010 / 8 = 0.00125
        a2[2, :] = -0.5  # 8-ch unit delta -> 0.010
        rate_sum = np.zeros(4)
        _, _, r0, _, _, _, _, i0 = e.step(a1)
        assert float(i0['rate_cost_pre'][0]) == 0.0 and float(i0['rate_cost_applied'][0]) == 0.0
        rate_sum += i0['rate_cost_applied']
        _, _, r1, _, _, _, _, i1 = e.step(a2)
        assert abs(float(i1['rate_cost_pre'][0]) - 0.00125) < 1e-12
        assert abs(float(i1['rate_cost_applied'][0]) - 0.00125) < 1e-12
        assert abs(float(i1['rate_cost_applied'][2]) - 0.010) < 1e-12
        rate_sum += i1['rate_cost_applied']
        for k_s in range(3):
            act_s = np.full((4, 8), -0.5 if k_s % 2 == 0 else 0.5)
            _, _, rk, _, trk, _, _, ik = e.step(act_s)
            assert rk.dtype == np.float32
            assert (rk.astype(np.float64) - ik['reward_cast_err']).astype(np.float32).tobytes() == rk.tobytes()
            rate_sum += ik['rate_cost_applied']
            if k_s == 2:
                assert trk.all()
                assert np.allclose(ik['rate_cost_applied'], ik['rate_cost_pre'], atol=1e-12)
                assert np.allclose(ik['rate_applied_return'], -rate_sum, atol=1e-12)
                assert np.allclose(ik['terminal_override_return'], 0.0, atol=1e-12)
                assert np.allclose(
                    ik['unshaped_return'] + ik['progress_return'] + ik['terminal_override_return'] + ik['cast_err_return'],
                    ik['return'],
                    atol=1e-12,
                )

    # 2. Full replacement branches (success, unsafe height>1.3, recovery_eval=1 timeout) & async reset
    p_mix = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0,
                               episode_seconds=0.06, recovery_eval=1, stand_blend_alpha=0.0)
    with closing(r.RecoveryBatch(fixture(), 4, 1, 9, p_mix)) as e:
        stand(e)
        _, _, _, fail1, _, _, _, i1 = e.step(np.full((4, 8), 0.2))
        assert not fail1.any()
        env2_rate_sum = float(i1['rate_cost_applied'][2])
        # Force env 0 unsafe (height>1.3), env 1 success (exact stand pose + 49 held steps + action=0)
        e.q[0, 2] = 1.45
        e.q[1] = e.m.key_qpos[e.key]; e.v[1] = 0; e.stable_steps[1] = 49
        a_step2 = np.full((4, 8), -0.8)
        a_step2[1] = 0.0
        _, _, rew2, fail2, trunc2, _, _, i2 = e.step(a_step2)
        assert rew2.dtype == np.float32 and np.isfinite(rew2).all()
        term2 = np.flatnonzero(fail2 | trunc2).tolist()
        assert 0 in term2 and 1 in term2 and 2 not in term2
        assert i2['rate_cost_pre'][0] > 0.009 and i2['rate_cost_applied'][0] == 0.0
        assert i2['success'][term2.index(1)] and i2['rate_cost_pre'][1] > 0.0 and i2['rate_cost_applied'][1] == 0.0
        assert i2['rate_cost_applied'][2] > 0.009
        env2_rate_sum += float(i2['rate_cost_applied'][2])
        # Async reset at step 2 cleared has_prev on env 0 & 1; env 2 hits recovery_eval=1 timeout at step 3
        _, _, _, fail3, trunc3, _, _, i3 = e.step(np.full((4, 8), 0.2))
        assert i3['rate_cost_pre'][0] == 0.0 and i3['rate_cost_applied'][0] == 0.0
        assert i3['rate_cost_pre'][1] == 0.0 and i3['rate_cost_applied'][1] == 0.0
        assert fail3[2] and not trunc3[2] and i3['rate_cost_pre'][2] > 0.009 and i3['rate_cost_applied'][2] == 0.0
        term3 = np.flatnonzero(fail3 | trunc3).tolist()
        idx2 = term3.index(2)
        assert abs(float(i3['rate_applied_return'][idx2]) - (-env2_rate_sum)) < 1e-12
        assert abs(float(i3['unshaped_return'][idx2] + i3['progress_return'][idx2] +
                         i3['terminal_override_return'][idx2] + i3['cast_err_return'][idx2]) - float(i3['return'][idx2])) < 1e-12

    # 3. Blend gate boundaries, reflected CAD symmetry (alpha=0.90), zero angular stall drift & ref_only 10/10
    with closing(batch(fixture(), n=4)) as e:
        stand(e)
        e.params.stand_blend_alpha = 0.90
        h_lo = 0.85 * e.z0
        e.q[0, 2] = 0.339; e.q[0, 3:7] = [1, 0, 0, 0]
        e.q[1, 2] = 0.43;  e.q[1, 3:7] = [np.cos(0.5 * np.arccos(0.84)), 0, np.sin(0.5 * np.arccos(0.84)), 0]
        e.q[2, 2] = h_lo + 0.01; e.q[2, 3:7] = [1, 0, 0, 0]
        raw_t = np.full((4, 8), 0.4)
        cmd_t, g_t = e._stand_blend(raw_t)
        assert g_t[0] == 0.0 and g_t[1] == 0.0 and g_t[2] == 1.0
        np.testing.assert_allclose(cmd_t[0], raw_t[0], atol=1e-12)
        np.testing.assert_allclose(cmd_t[1], raw_t[1], atol=1e-12)
        np.testing.assert_allclose(cmd_t[2, :4], 0.10 * raw_t[2, :4], atol=1e-12)
        np.testing.assert_allclose(cmd_t[2, 6:], raw_t[2, 6:], atol=1e-12)

    p_sym = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=0, action_delay_steps=0, stand_blend_alpha=0.90)
    with closing(r.RecoveryBatch(fixture(False, False), 8, 1, 10, p_sym)) as e, \
         closing(r.RecoveryBatch(fixture(False, True), 8, 1, 10, p_sym)) as other:
        stand(e); stand(other)
        e.q[:, 3:7] = [np.cos(.15), 0, np.sin(.15), 0]
        e.q[:, e.gq] = [.17, .12]
        d = e.data[0]; d.qpos[:] = e.q[0]; e._lift_above_ground(d, 0.002); e.q[:, 2] = d.qpos[2]
        e.stand_ref_xy[:] = e.q[:, :2]
        other.q[:] = e.q; other.q[:, 1] *= -1; other.q[:, other.gq[0]] *= -1
        other.stand_ref_xy[:] = e.stand_ref_xy * [1, -1]
        other.chassis_ff[:] = e.chassis_ff[[2, 3, 0, 1, 5, 4]]
        for env in (e, other):
            env.hist[:] = env._frame()[:, None]
            env.phi[:] = env._phi(r.up_in_body(env.q[:, 3:7])[:, 2], env.q[:, 2], env.support)
        idx, sign = r.build_obs_sym_mapping()
        rng = np.random.default_rng(716)
        for _ in range(5):
            a = rng.uniform(-.25, .25, size=(e.n, 8))
            o, p_, rew, done, *_ = e.step(a)
            om, pm, rm, dm, *_ = other.step(a[:, r.ACT_SYM_IDX] * r.ACT_SYM_SIGN)
            assert not (done | dm).any()
            close(o[:, idx] * sign, om)
            close(p_[:, 185:][:, r.PRIV_EXTRA_SYM_IDX] * r.PRIV_EXTRA_SYM_SIGN, pm[:, 185:])
            close(rew, rm)

    p_st = r.RecoveryDynamics(stagger_init_age=0, obs_delay_steps=1, action_delay_steps=1,
                              stall_pen=0.12, stall_ramp_s=1.0, stall_pen_max_mult=1.5, stand_blend_alpha=0.90)
    with closing(r.RecoveryBatch(fixture(), 2, 1, 7, p_st)) as e:
        stand(e); e.q[:, 3:7] = [np.cos(0.75), 0, np.sin(0.75), 0]; e.q[:, 2] = 0.25; e.ep_steps[:] = 10
        e.v[1, 3:6] = [0.0, 2.0, 0.0]
        e._reward(r.up_in_body(e.q[:, 3:7])[:, 2], e.q[:, 2], np.zeros(2), np.linalg.norm(e.v[:, 3:6], axis=1), np.zeros(2, bool), np.zeros((2, 8)), np.zeros((2, 8)), np.zeros(2))
        assert abs(float(e.stall_cost[0]) - float(e.stall_cost[1])) < 1e-12

    dyn_keys = set(r.RecoveryDynamics.__dataclass_fields__.keys())
    for lane in ('A', 'B'):
        args = arguments(['--lane', lane, '--dry-run'])
        if not args.model.is_file():
            continue
        params = r.RecoveryDynamics(**{k: getattr(args, k) for k in dyn_keys})
        params.curriculum = 0; params.delay_jitter = 0; params.recovery_eval = 1; params.initial_level = 4
        params.recovery_pose = 0; params.stand_blend_alpha = 0.90
        with closing(r.RecoveryBatch(args.model, 10, 1, 1026, params)) as e:
            succ = np.zeros(10, bool); done_m = np.zeros(10, bool); guards = 0; errs = 0
            raw_const = np.zeros((10, 8))
            for step_i in range(600):
                _, _, _, fail, _, _, _, info = e.step(raw_const)
                guards += int(info['differential_stop'].sum())
                errs += int(info['solver_error'].sum())
                for k_idx, eid in enumerate(np.flatnonzero(fail)):
                    if not done_m[eid]:
                        done_m[eid] = True
                        succ[eid] = bool(info['success'][k_idx])
                if done_m.all():
                    break
            assert guards == 0 and errs == 0 and int(succ.sum()) == 10, (lane, succ, guards, errs)
            print(f'v6.2 ref_only {lane}: 10/10 near_upright strict stand holds passed (guards=0, solver_errors=0)')
    print('v6.2 telemetry branch mask, bit-identity, blend boundary, symmetry & ref_only gates passed')


def main():
    checks()
    with closing(batch(LEGACY)) as e:
        assert e.imu_mode == 'fallback'
        reference = imu(e)
    with closing(batch(fixture())) as e:
        assert e.imu_mode == 'sensor'
        close(imu(e), reference)
        print('Named sensors and fallback agree on gravity, gyro and acceleration')
        mirror(e)
        reflected_rollout(e)
        rotation(e)
        push(e)
        stall_and_guard(e)
        dr(e)
    with closing(batch(fixture(True))) as e:
        close(imu(e), reference)
        mirror(e)
    fresh_start()
    with closing(batch(XML / 'recovery_250N_v3.xml', 250.)) as e:
        e.step(np.zeros((e.n, 8)))
        assert len(e.spring_act) == 2
        close(e.controls[:, :, e.spring_act], 250.)
        close(e.chassis_ff, 0)
    for lane in 'AB':
        args = arguments(['--preflight', '--lane', lane])
        if not args.model.exists():
            print('SKIP absent', args.model.name)
            continue
        with closing(batch(args.model, args.gas_spring_force)) as e:
            imu(e)
            assert e.imu_mode == 'sensor'
            obs, priv, rew, *_ = e.step(np.zeros((e.n, 8)))
            assert all(np.isfinite(x).all() for x in (obs, priv, rew))
            print('Checked', args.model.name)
    integrity()
    v61_gates()
    v62_gates()
    peak = peak_mib()
    print(f'Peak RSS {peak:.1f} MiB')
    assert peak < 500
    print('PASS')


if __name__ == '__main__':
    main()
