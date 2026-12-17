"""Frozen B192 stress screen. Use --replay guard_forensics.json for physics replay."""
import argparse
from contextlib import closing
from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np

from recovery_env_v3 import RecoveryBatch, RecoveryDynamics, POSES, SIDE_ANGLES
from train_recovery_v3 import panel

HERE = Path(__file__).resolve().parent


def replay(model, trace):
    """Replay recorded applied commands with the recorded perturbations, without torch."""
    p = RecoveryDynamics(gas_spring_force=trace['force'], stagger_init_age=0)
    with closing(RecoveryBatch(model, 1, 1, trace['seed'], p)) as e:
        e.m.geom_friction[e.floor, 0] = trace['friction']
        e.motor_scale[0] = trace['motor_scale']
        for key, values in trace['wheel_params'].items():
            getattr(e.m, key)[e.hv[4:]] = values
        errors = []
        for frame in [*trace['history'], trace['trigger']]:
            e.state[0] = frame['initial_state']
            torques = e.torques(np.array([frame['applied_command']]))
            np.testing.assert_allclose(torques[0], frame['applied_torques'], atol=1e-10, rtol=0)
            e.controls[:, :, e.act] = torques[:, None]
            states, _ = e.pool.rollout(e.models, e.data, e.state, e.controls)
            actual = states[0, -1, 1 + e.hq[:4:2]] - states[0, -1, 1 + e.hq[1:4:2]]
            errors.append(float(np.max(np.abs(actual - frame['hip_diff']))))
        np.testing.assert_allclose(states[0], trace['substep_states'][1:], atol=1e-9, rtol=0)
        return dict(frames=len(errors), max_diff_error=max(errors), matched=max(errors) < 1e-9)


def load_mix(path, iteration):
    # v6.2 did not serialize the adaptive table. Recover the last logged table
    # (rounded EMA) and use only actually sampled intermediate bins.
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    row = next(r for r in reversed(rows) if r['update'] == iteration)
    counts = np.asarray(row['env_cell_n'])
    bins = {pid: int(np.flatnonzero(counts[pid, :-1])[-1]) for pid in range(1, 5)}
    return row, bins


def screen(args, report):
    import torch
    from ppo_base_v3 import ActorCritic, RunningMeanStd, checked_step
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck['config']
    if ck['iteration'] != 192 or cfg['gas_spring_force'] != 250 or cfg['scene_sha256'] != hashlib.sha256(
            args.model.read_bytes()).hexdigest()[:16]:
        raise ValueError('Expected B192 and the original 250 N model')
    net = ActorCritic(cfg['obs_dim'], cfg['critic_dim'], cfg['frame_dim'], cfg['arch']).to(device)
    net.load_state_dict(ck['model'])
    net.eval().requires_grad_(False)
    rms = None
    if cfg['obs_norm']:
        rms = RunningMeanStd(cfg['obs_dim']).to(device)
        rms.load_state_dict(ck['obs_rms'])
    params = RecoveryDynamics(**{f.name: cfg['dynamics'][f.name] for f in fields(RecoveryDynamics)
                                 if f.name in cfg['dynamics']})
    if params.stand_blend_alpha != .9 or params.tilt_ladder_deg or params.pose_reset_probs:
        raise ValueError('Expected original assisted reset settings')
    params.guard_forensics = 1
    params.substep_feedback = args.substep_feedback
    row, bins = load_mix(args.metrics or args.checkpoint.with_name('metrics.jsonl'), ck['iteration'])
    report.update(collector=ck['iteration'], obs_norm=cfg['obs_norm'], hardest_bins=bins,
                  mix_source='Logged B192 cell counts and rounded EMA', stress=[], lateral={},
                  frozen_updates=0, original_cause='unknown', optimizer_steps=0,
                  substep_feedback=args.substep_feedback)
    with torch.inference_mode():
        for mode in ('mean', 'sampled'):
            for pid in range(1, 5):
                for b in (-1, bins[pid]):
                    seed = args.seed + 10 * pid + b + 100 * int(mode == 'sampled')
                    trials = panel(args.model, params, net, device, rms, pid, seed, 50, args.threads,
                                   mode, legacy_bin=b, out=args.out, collector=ck['iteration'])
                    report['stress'].append(dict(mode=mode, pose=pid, seed=seed, bin_id=b,
                        radians=SIDE_ANGLES[b], starts=len(trials), successes=sum(t[1] for t in trials)))
        flags = cfg['v3_flags']
        n, horizon = int(flags['num_envs']), int(flags['horizon'])
        with closing(RecoveryBatch(args.model, n, args.threads, args.seed + 200, params)) as env:
            env.set_curriculum_level(ck['curriculum_level'])
            env.dr_scale = ck.get('dr_scale', 0.)
            env.cell_n[:] = row['env_cell_n']
            env.cell_ema[:] = row['env_cell_ema']
            env.pose_starts.fill(0)
            env.reset(np.arange(n))
            obs = env.observe()
            for update in range(32):
                for t in range(horizon):
                    x = torch.as_tensor(obs, device=device, dtype=torch.float32)
                    mean = net.actor_mean(rms.normalize(x) if rms is not None else x)
                    raw = mean + torch.randn_like(mean) * net.log_std.clamp(net.log_std_min, net.log_std_max).exp()
                    action = raw.tanh().masked_fill(~torch.isfinite(raw), float('nan')).cpu().numpy()
                    obs = checked_step(env, action, args.out, dict(phase='frozen_mix',
                        collector=ck['iteration'], update=update, t=t))[0]
                report['frozen_updates'] += 1
            report.update(mix_starts=env.pose_starts.tolist(), transitions=32*n*horizon)
        for pid in (3, 4):
            trials = panel(args.model, params, net, device, rms, pid, args.seed + 300 + pid,
                           10, args.threads, out=args.out, collector=ck['iteration'])
            report['lateral'][POSES[pid]] = sum(t[1] for t in trials)
    report['passed'] = min(report['lateral'].values()) >= 8


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, default=HERE / '../results/getup_250N_v6_2_ext/checkpoint.pt')
    cli.add_argument('--metrics', type=Path)
    cli.add_argument('--model', type=Path, default=HERE / '../urdf_reexport/recovery_250N_v4_360_head.xml')
    cli.add_argument('--out', type=Path, default=HERE / '../results/B192_screen')
    cli.add_argument('--replay', type=Path)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--threads', type=int, default=14)
    cli.add_argument('--seed', type=int, default=631901)
    cli.add_argument('--substep-feedback', type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    if args.replay:
        records = json.loads(args.replay.read_text())['guard_forensic_traces']
        results = [replay(args.model, trace) for trace in records]
        print(json.dumps(results))
        return 0 if results and all(x['matched'] for x in results) else 1
    from ppo_base_v3 import SafetyStop, atomic_json
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(passed=False, seed=args.seed, guard_stops=0, solver_errors=0, nonfinite=0)
    path = args.out / 'guard_screen_report.json'
    atomic_json(path, report)
    try:
        report['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        screen(args, report)
    except SafetyStop as event:
        report.update(event.args[1])
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        atomic_json(path, json.loads(json.dumps(report), parse_constant=str))
    print(path, 'PASS' if report['passed'] else 'HOLD')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
