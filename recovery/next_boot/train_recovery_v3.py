"""Continuous hip and active head recovery trainer. Use --preflight for a CPU-only model check."""
import argparse
import sys
from dataclasses import replace
from contextlib import closing
import os
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from recovery_env_v3 import RecoveryBatch, RecoveryDynamics, POSES

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'launch_config_v6_360_head.json').read_text(encoding='utf8'))


def arguments(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--lane', choices=('A', 'B'), default='A')
    pre.add_argument('--profile', choices=(CONFIG['profile'], 'v6.3_360_head'), default=CONFIG['profile'])
    known, _ = pre.parse_known_args(argv)
    if known.profile == CONFIG['profile']:
        defaults = dict(CONFIG[known.lane])
    else:
        profile = json.loads((HERE / 'launch_config_v6_3.json').read_text())
        defaults = dict(profile['A_native' if known.lane == 'A' else 'B_screen_and_front_back'])
        for key in ('resume', 'guard_screen_report'):
            if key in defaults:
                defaults[key] = (HERE / defaults[key]).resolve()
    model = defaults.pop('model', CONFIG['model'])
    cli = argparse.ArgumentParser(description=__doc__, parents=[pre])
    cli.add_argument("--model", type=Path, default=(HERE / model).resolve())
    cli.add_argument("--out", type=Path, help="Output run directory")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--num-envs", type=int, default=512)
    cli.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    cli.add_argument("--steps", type=int, default=32000000)
    cli.add_argument("--horizon", type=int, default=32)
    cli.add_argument("--lr", type=float, default=3e-4)
    cli.add_argument("--desired-kl", type=float, default=0.008, help="RSL-RL KL-adaptive LR target (0 disables)")
    cli.add_argument("--ent-coef", type=float, default=0.0015, help="Entropy bonus coefficient")
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--minibatch", type=int, default=4096)
    cli.add_argument("--value-clip-eps", type=float, default=0.2)
    cli.add_argument("--clip-value-loss", action="store_true", default=True)
    cli.add_argument("--no-clip-value-loss", dest="clip_value_loss", action="store_false")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--arch", choices=("mlp", "history_encoder"), default="history_encoder")
    cli.add_argument("--asymmetric-critic", action="store_true", default=True)
    cli.add_argument("--no-asymmetric-critic", dest="asymmetric_critic", action="store_false")
    cli.add_argument("--symmetry-aug", action="store_true", default=True, help="Mirror PPO rollout batches across sagittal plane")
    cli.add_argument("--no-symmetry-aug", dest="symmetry_aug", action="store_false")
    cli.add_argument("--amp", action="store_true", default=True, help="Enable FP16 mixed-precision on CUDA")
    cli.add_argument("--no-amp", dest="amp", action="store_false")
    cli.add_argument("--obs-norm", action="store_true", default=True, help="Running observation normalization on GPU")
    cli.add_argument("--no-obs-norm", dest="obs_norm", action="store_false")
    cli.add_argument("--initial-policy-std", type=float, default=0.40)
    cli.add_argument("--hip-init-std", type=float, default=0.45)
    cli.add_argument("--wheel-init-std", type=float, default=0.55)
    cli.add_argument("--eval-episodes", type=int, default=40)
    cli.add_argument("--eval-every", type=int, default=15)
    cli.add_argument("--curriculum-advance-frac", type=float, default=0.78)
    cli.add_argument("--resume", type=lambda path: Path(path) if path else None)
    cli.add_argument("--preflight", "--dry-run", action="store_true")
    cli.add_argument("--export-torchscript", type=Path)
    cli.add_argument("--head-init-std", type=float, default=.35)
    cli.add_argument("--head-std-floor", type=float, default=.12)
    cli.add_argument("--eval-only", action="store_true")
    cli.add_argument("--export-onnx", type=Path)
    cli.add_argument("--gpu-vram-target-mib", type=int, default=0, help="Target CUDA VRAM budget in MiB for on-GPU HIMLoco replay buffer")
    cli.add_argument("--gpu-replay-capacity", type=int, default=0, help="Explicit on-GPU trajectory replay capacity (transitions)")
    cli.add_argument("--aux-world-model", action="store_true", help="Co-train 2048-wide HIMLoco privileged estimator and dynamics world model")
    cli.add_argument("--aux-updates", type=int, default=48, help="GPU replay world-model gradient steps per PPO rollout")
    cli.add_argument("--aux-batch", type=int, default=16384, help="GPU replay minibatch size for world-model co-training")
    cli.add_argument("--wm-blocks", type=int, default=8, help="Residual blocks in HIMLocoWorldModel")

    # Profile values override parser defaults. Explicit CLI values take precedence.
    cli.add_argument('--distill-balance-epoch', type=int, choices=(0, 1), default=0)
    cli.add_argument('--distill-min-g', type=float, default=.8)
    cli.add_argument('--distill-max-kl', type=float, default=.025)
    cli.add_argument('--guard-screen-report', type=Path)
    cli.add_argument("--gamma", type=float, default=0.99, help="discount for GAE, value targets and truncation bootstrap")
    cli.add_argument("--gae-lambda", type=float, default=0.95)
    cli.add_argument("--ent-mode", choices=("legacy", "sched", "knots"), default="legacy",
                     help="legacy = level-hardcoded 0.004/0.003/0.0022; sched = linear start->end; knots = piecewise-linear in new-update index")
    cli.add_argument("--ent-start", type=float, default=0.002)
    cli.add_argument("--ent-end", type=float, default=0.0015)
    cli.add_argument("--ent-anneal-updates", type=int, default=300)
    cli.add_argument("--ent-knots", type=str, default="0:0.0005,100:0.0005,350:0.0001,500:0")
    cli.add_argument("--ent-hi", type=float, default=1.0, help="mean entropy above this halves the entropy multiplier")
    cli.add_argument("--ent-lo", type=float, default=-1.2, help="mean entropy below this multiplies the entropy multiplier by --ent-up")
    cli.add_argument("--ent-up", type=float, default=1.5)
    cli.add_argument("--ent-cap", type=float, default=0.006, help="upper bound of the effective entropy coefficient")
    cli.add_argument("--ent-raise-floor", type=float, default=1e-4, help="base value used when raising from a (near) zero schedule")
    cli.add_argument("--ent-mult-min", type=float, default=0.0625)
    cli.add_argument("--lr-mode", choices=("legacy", "klcap", "knots"), default="legacy",
                     help="klcap = KL-adaptive with cap min(lr-cap-abs, lr-cap-mult*lr); knots = schedule, KL may only scale it down unless --lr-auto-increase 1")
    cli.add_argument("--lr-knots", type=str, default="0:0.0001,100:0.0001,500:0.00003")
    cli.add_argument("--lr-cap-abs", type=float, default=3e-4)
    cli.add_argument("--lr-cap-mult", type=float, default=1.5)
    cli.add_argument("--lr-min", type=float, default=3e-5)
    cli.add_argument("--lr-auto-increase", type=int, default=1)
    cli.add_argument("--kl-stop", type=float, default=0.0, help="stop remaining epochs when mean KL exceeds this (0 = max(0.025, 4*desired_kl))")
    cli.add_argument("--max-minutes", type=float, default=0.0, help="hard wall-clock cap including setup, evaluation and saving (0 = off)")
    cli.add_argument("--deadline-unix", type=float, default=0.0, help="absolute stop time (unix seconds, 0 = off)")
    cli.add_argument("--save-margin-s", type=float, default=150.0, help="stop this long before the cap so the final eval+save fit")
    cli.add_argument("--max-updates", type=int, default=0, help="stop after this many new updates (0 = off)")
    cli.add_argument("--select-mode", choices=("legacy", "fallen_first"), default="legacy",
                     help="fallen_first = best.pt by equal-weight fallen-pose success, best_near.pt kept separately")
    cli.add_argument("--ent-mult-max", type=float, default=10.0, help="upper cap for adaptive entropy multiplier")
    cli.add_argument("--hip-std-floor", type=float, default=0.14, help="minimum hip policy action std")
    cli.add_argument("--wheel-std-floor", type=float, default=0.20, help="minimum wheel policy action std")
    cli.add_argument("--mean-reg", type=float, default=0.0, help="pre-tanh mean excess penalty weight against saturation")
    cli.add_argument("--mean-reg-thr", type=float, default=2.2, help="pre-tanh |mean| threshold before mean_reg applies")
    cli.add_argument("--resume-clamp-std", type=int, default=0, help="1 = clamp loaded log_std to std floors right after resume")
    cli.add_argument("--relative-steps", type=int, default=1, help="1 = treat --steps as additional steps from resumed checkpoint")
    cli.add_argument("--abort-on-guard-or-solver", type=int, default=0, help="1 = stop immediately if any rollout update records guard_stops > 0 or solver_errors > 0")

    for name, value in asdict(RecoveryDynamics()).items():
        cli.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    unknown = defaults.keys() - {a.dest for a in cli._actions}
    if unknown:
        cli.error(f"Unknown profile options: {unknown}")
    cli.set_defaults(**defaults)
    args = cli.parse_args(argv)
    args.explicit = {v.split('=')[0][2:].replace('-', '_') for v in
                     (sys.argv[1:] if argv is None else argv) if v.startswith('--')}
    if not 0 <= args.distill_min_g <= 1 or not 0 < args.distill_max_kl <= .025:
        cli.error('Invalid distillation thresholds')
    if not 0 <= args.stand_blend_alpha <= 1:
        cli.error('Expected blend alpha in [0,1]')
    if args.profile == 'v6.3_360_head' and not args.preflight:
        if not args.resume or args.eval_episodes != 60 or not args.guard_forensics or not args.abort_on_guard_or_solver:
            cli.error('The guarded profile requires a parent, 60 episodes, traces and abort enabled')
    if not args.preflight and not args.out:
        cli.error("--out is required to train or evaluate")
    for group in ('hip', 'wheel', 'head'):
        if not 0 < getattr(args, group + '_std_floor') <= getattr(args, group + '_init_std'):
            cli.error(f"Invalid {group} exploration settings")
    return args


def resume_dynamics(args, config):
    saved = config.get('dynamics', {})
    for key in ('stand_blend_alpha', 'gas_spring_force'):
        if key not in args.explicit and (key in saved or key in config):
            setattr(args, key, saved.get(key, config.get(key)))


def panel(model_path, params, net, device, rms, pose, seed, count, threads, mode='mean',
          angle=90, legacy_bin=-1, out=None, collector=None):
    import torch
    from ppo_base_v3 import checked_step
    p = replace(params, curriculum=0, delay_jitter=0, recovery_eval=1, initial_level=4,
                recovery_pose=pose, eval_tilt_deg=0 if angle == 90 else angle,
                eval_legacy_bin=legacy_bin)
    rows = []
    generator = torch.Generator(device=device).manual_seed(seed)
    with closing(RecoveryBatch(model_path, count, min(threads, count), seed, p)) as env:
        active = np.ones(count, bool)
        obs = env.observe()
        for _ in range(env.max_steps):
            x = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if rms is not None:
                x = rms.normalize(x)
            mean = net.actor_mean(x)
            if mode == 'sampled':
                mean = mean + torch.randn(mean.shape, device=device, generator=generator) * net.log_std.clamp(
                    net.log_std_min, net.log_std_max).exp()
            action = mean.tanh().masked_fill(~torch.isfinite(mean), float('nan')).cpu().numpy()
            obs, _, _, done, trunc, _, _, info = checked_step(
                env, action, out, dict(phase='panel', pose=pose, mode=mode, seed=seed,
                                       angle=angle, legacy_bin=legacy_bin, collector=collector),
                abort=bool(params.guard_forensics))
            for idx, i in enumerate(np.flatnonzero(done | trunc)):
                if active[i]:
                    rows.append((pose, bool(info['success'][idx]), *(float(info[k][idx]) for k in (
                        'duration', 'return', 'unshaped_return', 'progress_return', 'discounted_return',
                        'terminal_override_return', 'rate_return', 'stall_return')),
                        info['episode_diagnostics'][idx], int(i)))
                    active[i] = False
            if not active.any():
                break
    if len(rows) != count:
        raise RuntimeError('Incomplete evaluation cohort')
    return sorted(rows, key=lambda row: row[-1])


def summarize_panel(results, seed, alpha):
    rates = {name: {'episodes': sum(r[0] == i for r in results),
                    'success_rate': float(np.mean([r[1] for r in results if r[0] == i]))}
             for i, name in enumerate(POSES)}
    stats = {'task': 'get_up_and_hold', 'episodes': len(results), 'per_pose': rates,
             'full_episode_fraction': float(np.mean([r[1] for r in results])),
             'recovery_success_rate': float(np.mean([r[1] for r in results if r[0] > 0])),
             'duration_mean': float(np.mean([r[2] for r in results])),
             'return_mean': float(np.mean([r[3] for r in results])),
             'unshaped_return_mean': float(np.mean([r[4] for r in results])),
             'progress_return_mean': float(np.mean([r[5] for r in results])),
             'discounted_return_mean': float(np.mean([r[6] for r in results])),
             'terminal_override_mean': float(np.mean([r[7] for r in results])),
             'rate_return_mean': float(np.mean([r[8] for r in results])),
             'stall_return_mean': float(np.mean([r[9] for r in results])),
             'vx_err_mean': 0., 'wz_err_mean': 0., 'h_err_mean': 0., 'per_zone': {}}
    stats.update(panel_seed=seed, mode='mean', full_difficulty=True, alpha=alpha,
                 fallen_episodes=sum(r[0] > 0 for r in results),
                 diagnostics=[r[-2] for r in results], candidates={})
    return stats


def withdrawal_probe(parent, candidate, retained):
    losses = [name for name in retained if parent[name] - candidate[name] >= 3]
    return dict(parent=parent, candidate=candidate, losses=losses,
                passed=candidate[POSES[0]] >= 5 and not losses)


def withdrawal_review(state, stats):
    # The two panels are distinct even if a pilot is resumed between them.
    if stats['panel_seed'] in state['seeds']:
        return
    if stats['episodes'] != 60 or stats['alpha'] != state['alpha']:
        raise ValueError('Invalid withdrawal panel')
    state['seeds'].append(stats['panel_seed'])
    rates = stats['per_pose']
    ok = (rates[POSES[0]]['success_rate'] >= .9 and stats['sampled'][POSES[0]] >= 5 and
          all(rates[name]['success_rate'] >= .8 for name in state['retained']))
    state['streak'] = state['streak'] + 1 if ok else 0
    state['accepted'] = state['streak'] >= 2


def evaluate(model_path, params, net, device, args, obs_rms=None, training_env=None, iteration=0):
    from ppo_base_v3 import atomic_json
    results = []
    per_pose = max(1, args.eval_episodes // len(POSES))
    enhanced = bool(params.tilt_ladder_deg or params.pose5_stage_gate)
    seed = args.seed + 1009 + (iteration * 100 if enhanced else 0)
    def run(pose, mode='mean', angle=90, alpha=None, offset=0):
        p = params if alpha is None else replace(params, stand_blend_alpha=alpha)
        return panel(model_path, p, net, device, obs_rms, pose,
                     seed + (pose if enhanced else 0) + offset, per_pose, args.threads,
                     mode, angle, out=args.out, collector=iteration)

    for pose in range(len(POSES)):
        results.extend(run(pose))
    stats = summarize_panel(results, seed, params.stand_blend_alpha)
    if enhanced:
        stats['sampled'] = {}
        stats['independent'] = {}
        for pid, name in enumerate(POSES):
            stats['sampled'][name] = sum(r[1] for r in run(pid, 'sampled'))
            zero = run(pid, alpha=0.)
            stats['independent'][name] = dict(successes=sum(r[1] for r in zero),
                                               diagnostics=[r[-2] for r in zero])
            if (training_env is None or not training_env.ladder or params.ladder_frozen
                    or pid not in range(1, 5) or pid in training_env.cleared):
                continue
            angle = training_env.ladder[training_env.pose_rung[pid]]
            row = dict(angle=angle, episodes_per_mode=per_pose)
            for mode in ('mean', 'sampled', 'independent'):
                trials = run(pid, 'sampled' if mode == 'sampled' else 'mean', angle,
                             0. if mode == 'independent' else None, 20)
                row[mode] = sum(r[1] for r in trials)
                row[mode + '_diagnostics'] = [r[-2] for r in trials]
            stats['candidates'][name] = row
            if (args.lane == 'B' and pid in (1, 2) and not training_env.panel_seeds
                    and angle != 43):
                stats.setdefault('benchmark_43', {})[name] = {
                    mode: sum(r[1] for r in run(pid, mode, 43, offset=40))
                    for mode in ('mean', 'sampled')}
    atomic_json(args.out / 'recovery_evaluation.json', stats)
    return stats



def main():
    args = arguments()
    if args.preflight:
        params = RecoveryDynamics(**{k: getattr(args, k) for k in asdict(RecoveryDynamics())})
        if not args.model.is_file():
            raise SystemExit(f"Model unavailable: {args.model}. Supply --model for a local check.")
        env = RecoveryBatch(args.model, min(8, args.num_envs), 1, args.seed, params)
        try:
            obs, priv, reward, *_ = env.step(np.zeros((env.n, env.act_dim)))
            if not all(np.isfinite(a).all() for a in (obs, priv, reward)):
                raise ValueError("Non-finite preflight result")
            print(json.dumps(dict(profile=args.profile, model=str(args.model), signed_off=CONFIG['signed_off'],
                                  obs_dim=env.obs_dim, priv_dim=env.priv_dim, act_dim=env.act_dim,
                                  imu=env.imu_mode, gas_spring_force=params.gas_spring_force)))
        finally:
            env.close()
        return
    import torch
    import ppo_base_v3
    ppo_base_v3.main(args, torch.no_grad()(evaluate))


if __name__ == '__main__':
    main()
