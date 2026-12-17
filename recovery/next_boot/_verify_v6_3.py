"""Bounded MuJoCo CPU regression, curriculum, trace and replay checks."""
import os
import sys
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True

from contextlib import closing
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import py_compile
import tempfile
from unittest.mock import patch

import numpy as np
import mujoco as mj
import recovery_env_v3 as r
import _verify_v4_360_head as legacy
from train_recovery_v3 import (arguments, resume_dynamics, summarize_panel,
                               withdrawal_probe, withdrawal_review)
from screen_b192_guards import replay

HERE = Path(__file__).resolve().parent
HASHES = """0ADF06BCB0592A485ABE4E0E9D60B14A6E2E51419BDC5B72E4E2A52D98A4FC1C ./recovery_env_v2.py
8758CB23F80D7620906BA58B69B841E6C42C8D8CCDCBBDDCDAD520F29A487E10 ./ppo_base_v2.py
CEA0ED2C0D8B3608A276CB845C59AA81928E4AC82F57F31651CC2A050E566476 ./train_recovery_v2.py
7517FAEFFE29243D215CC070D4A1987576BE87E88774660D3D47656966B59245 ./launch_config_signed.json
B02A3EC583A93618C41B4BF25E7F5CC0C1C9C752FCF30FB80E7DFC52C0CCFE86 ../urdf_reexport/balance_4310_4438_full_v3.urdf
FBFA7F2899A016330DD878B572525BAEE948B4D78638BF502D6C521606AACDF0 ../urdf_reexport/balance_4310_4438_full_v4_fine_head.urdf
B7A68690AA88EA8C1075878DC466DF8DCAE5F11B6415FE4E1309F2A0AC79EEC5 ../urdf_reexport/recovery_0N_springless_v3.xml
F1BCCBF7E903110E1C79981C55AB10727C856D23F57C76FAC525C1AEFAD8D565 ../urdf_reexport/recovery_0N_v3.xml
39E7FFE92B85034DFC5D14553731F067C2859DE1FA8CFF90529510BCC816D013 ../urdf_reexport/recovery_0N_v4_360_head.xml
EDB38190CF2A2DD5B944E2E79F49381B647819A8C90D058ADFDE3978FADAACE6 ../urdf_reexport/recovery_250N_v3.xml
DC057A26ADE20C3C97B765578F5D087A98F3CD0E6B7338304BCBA8AB685188C3 ../urdf_reexport/recovery_250N_v4_360_head.xml
B383417164A17388549E866E573A850CBFFD15FB99117B199CE3C58FBCAEB285 ../urdf_reexport/fragments/chassis_and_gimbal.urdf.xml
65A1E1614128E37A883F93B1FF3A1FF6A0D0FC8C18FD4126F3586A19EBB6873C ../urdf_reexport/fragments/left_leg.urdf.xml
B571B350B523D5A78514C3ED1A39A056C0028AF120AEA5589741A67D9C447D9B ../urdf_reexport/fragments/right_leg.urdf.xml
56DAD97BCDC1958C27AAE49D63F040923EE563E4C0A21C128B2C103F0CA4024B ../urdf_reexport/fragments/transmissions_and_limits.urdf.xml"""


def integrity():
    expected = {name: digest for digest, name in (line.split() for line in HASHES.splitlines())}
    assert {p.resolve() for p in (HERE.parent / 'urdf_reexport').rglob('*')
            if p.suffix.lower() in ('.xml', '.urdf')} == {
                (HERE / name).resolve() for name in expected if name.startswith('../')}
    for name, digest in expected.items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest().upper() == digest, name
    print('Immutable SHA256 matched 15/15')


def regression():
    # The legacy reference-only test requests ten parallel rows. Split that
    # single call into two independent batches while preserving all assertions.
    original = r.RecoveryBatch

    class Split:
        def __init__(self, model, seed, params):
            self.parts = [original(model, 5, 1, seed + i, params) for i in range(2)]

        def step(self, actions):
            results = [e.step(a) for e, a in zip(self.parts, np.split(actions, 2))]
            info = {k: np.concatenate([v[-1][k] for v in results])
                    for k in ('solver_error', 'differential_stop', 'success')}
            return (*[np.concatenate([v[k] for v in results]) for k in range(7)], info)

        def close(self):
            for e in self.parts:
                e.close()

    def bounded(model, n, threads, seed, params):
        if n == 10:
            return Split(model, seed, params)
        assert n <= 8 and threads <= 2
        return original(model, n, threads, seed, params)

    with patch.object(r, 'RecoveryBatch', bounded):
        legacy.main()


def gate(e):
    rates = {k: dict(episodes=10, success_rate=.8) for k in r.POSES}
    ev = dict(episodes=60, per_pose=rates, mode='mean', full_difficulty=True,
              alpha=.9, candidates={})
    for pid in (1, 2):
        ev['candidates'][r.POSES[pid]] = dict(angle=25, episodes_per_mode=10, mean=8, sampled=5)
    e.cell_n[1, e.pose_rung[1]] = 20
    for seed, mass in [(1, 0), (1, 0), (2, .05), (3, .05), (4, .1), (5, 0)]:
        ev['panel_seed'] = seed
        if seed == 5:
            rates['back']['success_rate'] = .7
        e.on_eval(ev)
        actual = e._cell_probs()[0].reshape(6, -1).sum(1)
        np.testing.assert_allclose(actual, np.r_[e.reset_probs[:5]*(1-mass), mass])
    assert e.pose_rung[1] == e.params.ladder_init_rung + 1 and e.pose_rung[2] == e.params.ladder_init_rung


def solver_check(e):
    pool = e.pool

    class LateClock:
        def rollout(self, *args):
            states, sensors = pool.rollout(*args)
            states[0, -1, 0] -= .001
            return states, sensors

    with patch.object(e, 'pool', LateClock()):
        info = e.step(np.zeros((e.n, 8)))[-1]
    trace = info['guard_forensic_traces'][0]
    assert trace['solver_error'] and not trace['differential_stop']
    assert not trace['history'] and trace['trigger']['step_i'] == 1 and e.ep_steps[0] == 0
    assert np.isclose(trace['elapsed'], e.dt-.001)


def lane_check(lane):
    cli = ['--profile', 'v6.3_360_head', '--lane', lane, '--preflight', '--num-envs', '4', '--threads', '1']
    a = arguments(cli)
    p = r.RecoveryDynamics(**{key: getattr(a, key) for key in asdict(r.RecoveryDynamics())})
    cfg = dict(dynamics=dict(stand_blend_alpha=.6, gas_spring_force=200))
    resume_dynamics(a, cfg)
    assert (a.stand_blend_alpha, a.gas_spring_force) == (.6, 200)
    override = arguments(cli + ['--stand-blend-alpha=0', '--gas-spring-force', '50'])
    resume_dynamics(override, cfg)
    assert override.stand_blend_alpha == 0 and override.gas_spring_force == 50
    with closing(r.RecoveryBatch(a.model, 4, 1, 6317, p)) as e:
        assert (e.obs_dim, e.frame_dim, p.frame_stack, e.priv_dim, e.act_dim) == (185, 37, 5, 199, 8)
        for idx, sign in (r.build_obs_sym_mapping(), (r.ACT_SYM_IDX, r.ACT_SYM_SIGN),
                          (r.PRIV_EXTRA_SYM_IDX, r.PRIV_EXTRA_SYM_SIGN)):
            x = np.arange(len(idx)) + .5
            assert np.array_equal((x[list(idx)] * sign)[list(idx)] * sign, x)
        probs = e._cell_probs()[0].reshape(6, -1)
        np.testing.assert_allclose(probs.sum(1), e.reset_probs)
        if lane == 'B':
            np.testing.assert_allclose(probs[3, [0,-2,-1]] / probs[3].sum(), [.1,.3,.6])
        else:
            np.testing.assert_allclose(probs[1, [0,2,3,-1]] / probs[1].sum(), [.2,.55,.15,.1])
        for _ in range(124):
            e.reset(np.arange(4))
        assert e.pose_starts.sum() == 500 and not e.pose_starts[5] and min(e.pose_starts[:5]) > 0
        assert np.isfinite(e.pose_bank).all()
        for pid in range(1, 5):
            axis, angle = r.ORIENTATIONS[pid]
            q = e.pose_bank[pid, :, :, 1:1+e.m.nq]
            assert (q[..., 3]*q[..., 4+axis]*angle > 0).all()
            np.testing.assert_allclose(e.bank_tilt_deg[pid, :-1, 1], e.ladder[:-1], atol=1e-8)
            for state in e.pose_bank[pid].reshape(-1, e.state.shape[1]):
                d = e.data[0]
                mj.mj_setState(e.m, d, state, e.state_type)
                mj.mj_forward(e.m, d)
                assert np.max(np.abs(d.efc_pos[:12])) <= .005
        print(lane, '185=37x5/199/8 symmetry PASS starts', e.pose_starts.tolist(),
              'valid rung states', 12*len(e.ladder))
        gate(e)
        import copy
        saved = copy.deepcopy(e.curriculum_state())
        with closing(r.RecoveryBatch(a.model, 2, 1, 9, p)) as resumed:
            resumed.restore_curriculum(saved)
            assert resumed.panel_seeds == set(range(1, 6))
            assert resumed.pose_rung.tolist() == e.pose_rung.tolist()
            assert not resumed.age.any() and not resumed.pose_starts[5]
            assert np.isclose(resumed._cell_probs()[0].sum(), 1)
        legacy.stand(e)
        e.stand_ref_xy[:] = e.q[:, :2]
        for _ in range(34):
            info = e.step(np.zeros((4, 8)))[-1]
            assert 'guard_forensic_traces' not in info and not info['solver_error'].any()
        # Inject an out-of-range differential at the control boundary. The
        # extreme raw command alone is bounded by the unchanged controller.
        e.q[0, e.hq[0]] += 1
        e.q[1, e.hq[0]] -= 2.2
        actions = np.zeros((4, 8))
        actions[:2, 1] = [1, -1]
        info = e.step(actions)[-1]
        assert info['differential_stop'].tolist() == [True, True, False, False]
        assert e.ep_steps.tolist() == [0,0,35,35]
        traces = info['guard_forensic_traces']
        assert len(traces) == 2
        for i, event in enumerate(traces):
            assert [f['step_i'] for f in event['history']] == list(range(3, 35))
            assert event['trigger']['step_i'] == 35 and event['first_guard_substep'] == 0
            assert event['pre_reset_state'] == event['substep_states'][-1]
            assert event['pre_reset_state'] != e.state[i].tolist()
            seq = np.asarray(event['substep_states'])
            diff = seq[:, 1+e.hq[:4:2]] - seq[:, 1+e.hq[1:4:2]]
            expected = np.stack((diff - (p.hip_diff_min-p.hip_diff_guard_margin),
                                 p.hip_diff_max+p.hip_diff_guard_margin-diff), -1)
            np.testing.assert_array_equal(event['signed_margins'], expected)
            np.testing.assert_array_equal(event['min_margin'], expected.min(0))
            np.testing.assert_array_equal(event['max_margin'], expected.max(0))
            assert replay(a.model, json.loads(json.dumps(event)))['matched']
        solver_check(e)
        print(lane, 'pre-reset +/- guard replay PASS 32+1 frames', len(seq)-1, 'substeps, solver PASS')
    with closing(r.RecoveryBatch(a.model, 1, 1, 47, replace(p, recovery_eval=1, recovery_pose=5))) as e:
        assert e.pose_id[0] == 5 and e.nb == 1
        for _ in range(e.max_steps):
            obs, priv, rew, done, _, _, _, info = e.step(np.zeros((1, 8)))
            assert all(np.isfinite(v).all() for v in (obs, priv, rew))
            assert not (info['solver_error'] | info['differential_stop']).any()
            if done[0]:
                break
        assert done[0] and info['pose_id'][0] == 5
        print(lane, 'pose 5 evaluation complete', info['duration'][0], 's')
        legacy.stand(e)
        e.params.stand_blend_alpha = 0.
        e.stand_ref_hist[:] = .123
        raw = np.linspace(-.5, .5, 8)[None]
        with patch.object(r, 'world_to_body', side_effect=AssertionError('reference velocity called')):
            cmd, g = e._stand_blend(raw)
        assert g[0] == 1 and (e.stand_ref_hist == .123).all()
        assert np.array_equal(cmd, raw) and np.array_equal(e.torques(raw), e.torques(cmd))
        print(lane, 'alpha=0 command and torque delta 0.0')
    if lane == 'B':
        for force in (200, 150, 100, 50, 0):
            with closing(r.RecoveryBatch(a.model, 2, 1, 42, r.RecoveryDynamics(
                    gas_spring_force=force, stagger_init_age=0))) as e:
                obs, priv, reward, *_, info = e.step(np.zeros((2, 8)))
                assert all(np.isfinite(x).all() for x in (obs, priv, reward))
                assert not (info['solver_error'] | info['differential_stop']).any()
                assert (e.controls[:, :, e.spring_act] == force).all()
                assert (e.m.actuator_ctrlrange[e.spring_act] == force).all()
                assert (e.data[0].actuator_force[e.spring_act] == force).all()
        print('B force stages 200/150/100/50/0 PASS')


def main():
    integrity()
    try:
        with tempfile.TemporaryDirectory() as td:
            for name in ('recovery_env_v3', 'ppo_base_v3', 'train_recovery_v3',
                         'screen_b192_guards', '_verify_v6_3'):
                py_compile.compile(str(HERE / (name+'.py')), str(Path(td)/(name+'.pyc')), doraise=True)
        print('py_compile 5/5')
        rows = [(pid, pid != 5, *([0.] * 8), {}, k) for pid in range(6) for k in range(10)]
        panel = summarize_panel(rows, 123, .9)
        assert panel['fallen_episodes'] == 50 and panel['episodes'] == 60
        assert panel['recovery_success_rate'] == .8
        print('Official panel denominator 40/50 including pose 5 PASS')
        rates = dict.fromkeys(r.POSES, 9)
        assert not withdrawal_probe(rates, dict(rates, left=6), r.POSES[1:5])['passed']
        assert not withdrawal_probe(rates, dict(rates, near_upright=4), r.POSES[1:5])['passed']
        state = dict(seeds=[], alpha=.8, retained=r.POSES[1:5], streak=0)
        for seed in (1, 1, 2):
            withdrawal_review(state, dict(panel, alpha=.8, panel_seed=seed, sampled=rates))
            assert state['accepted'] == (seed == 2)
        print('Withdrawal probe and disjoint acceptance PASS')
        regression()
        for lane in 'AB':
            lane_check(lane)
    finally:
        integrity()
        rss = legacy.peak_mib()
        print(f'Peak RSS {rss:.1f} MiB')
        assert rss < 500
    print('v6.3 PASS')


if __name__ == '__main__':
    main()
