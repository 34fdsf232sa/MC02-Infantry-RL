"""Train or evaluate a multi-scene PPO locomotion policy for the wheel-leg chassis.

Standalone script (never modifies train_balance.py). Supports:
- Blind 25D x frame_stack actor with optional History-Encoder architecture
- Asymmetric privileged critic (true body velocity, terrain zone, height error)
- Automatic 5-stage terrain & command curriculum (flat -> yaw/height -> slopes -> steps -> rough/mixed)
- Per-zone evaluation breakdown and ONNX actor export for Sim2Real
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from multiscene_env import ALL_ZONES, MultiSceneBalanceBatch, MultiSceneDynamics, mj


def arguments() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True, help="Path to balance_multiscene.xml")
    cli.add_argument("--out", type=Path, required=True, help="Output run directory")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--num-envs", type=int, default=128)
    cli.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    cli.add_argument("--steps", type=int, default=4096000, help="Cumulative interaction steps target")
    cli.add_argument("--horizon", type=int, default=64)
    cli.add_argument("--lr", type=float, default=3e-4)
    cli.add_argument("--epochs", type=int, default=5)
    cli.add_argument("--minibatch", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--arch", choices=("mlp", "history_encoder"), default="history_encoder")
    cli.add_argument("--asymmetric-critic", action="store_true", default=True)
    cli.add_argument("--no-asymmetric-critic", dest="asymmetric_critic", action="store_false")
    cli.add_argument("--initial-policy-std", type=float, default=0.40)
    cli.add_argument("--eval-episodes", type=int, default=32)
    cli.add_argument("--eval-every", type=int, default=15)
    cli.add_argument("--curriculum-advance-frac", type=float, default=0.78, help="Full-episode fraction to advance level")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--eval-only", action="store_true")
    cli.add_argument("--export-onnx", type=Path, help="Optional path to export trained actor ONNX")

    for name, value in asdict(MultiSceneDynamics()).items():
        arg_type = type(value)
        cli.add_argument("--" + name.replace("_", "-"), type=arg_type, default=value)
    return cli.parse_args()


class ActorCritic(nn.Module):
    """Squashed-Gaussian Actor-Critic supporting History-Encoder & Asymmetric Critic."""

    def __init__(
        self,
        obs_dim: int,
        critic_dim: int,
        frame_dim: int = 25,
        arch: str = "history_encoder",
        policy_std: float = 0.40,
    ):
        super().__init__()
        self.arch = arch
        self.frame_dim = frame_dim
        self.obs_dim = obs_dim

        if arch == "history_encoder" and obs_dim >= frame_dim:
            latent_dim = 16
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, 128),
                nn.ELU(),
                nn.Linear(128, 64),
                nn.ELU(),
                nn.Linear(64, latent_dim),
            )
            actor_in = frame_dim + latent_dim
        else:
            self.encoder = None
            actor_in = obs_dim

        self.actor = nn.Sequential(
            nn.Linear(actor_in, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 6),
        )
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((6,), math.log(policy_std)))
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.encoder, self.actor, self.critic):
            if mod is None:
                continue
            for layer in mod:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.02)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        if self.encoder is not None:
            latent = self.encoder(obs)
            curr = obs[:, -self.frame_dim :]
            x = torch.cat((curr, latent), dim=-1)
        else:
            x = obs
        return self.actor(x)

    def forward(self, obs: torch.Tensor, critic_obs: torch.Tensor, raw: torch.Tensor | None = None):
        mu = self.actor_mean(obs)
        dist = Normal(mu, self.log_std.clamp(-3.0, 1.0).exp())
        raw = dist.sample() if raw is None else raw
        return raw, dist.log_prob(raw).sum(-1), dist.entropy().sum(-1), self.critic(critic_obs).squeeze(-1)


class ActorExportWrapper(nn.Module):
    """Deterministic actor wrapper for ONNX export (returns tanh-squashed 6D action)."""

    def __init__(self, net: ActorCritic):
        super().__init__()
        self.net = net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net.actor_mean(obs).tanh()


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_checkpoint(path: Path, net: ActorCritic, opt: torch.optim.Optimizer, step: int, iteration: int, config: dict, best: float, level: int) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "iteration": iteration,
            "config": config,
            "best": best,
            "curriculum_level": level,
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def evaluate(path: Path, params: MultiSceneDynamics, net: ActorCritic, device: torch.device, args: argparse.Namespace, level: int) -> dict:
    n = min(args.eval_episodes, 16)
    eval_params = MultiSceneDynamics(**asdict(params))
    eval_params.curriculum = 0
    eval_params.initial_level = level
    env = MultiSceneBalanceBatch(path, n, min(n, args.threads), seed=args.seed + 100003, tuning=eval_params)
    live = np.ones(n, dtype=bool)
    durations, returns, success, zone_ids = [], [], [], []
    vx_errs, wz_errs, h_errs = [], [], []
    try:
        obs = env.observe()
        while len(durations) < args.eval_episodes:
            with torch.no_grad():
                a = net.actor_mean(torch.as_tensor(obs, device=device, dtype=torch.float32)).tanh().cpu().numpy()
            obs, _, _, term, trunc, _, _, info = env.step(a)
            ended = term | trunc
            newly = live & ended
            vx_errs.append(float(info["vx_err"][live].mean()))
            wz_errs.append(float(info["wz_err"][live].mean()))
            h_errs.append(float(info["h_err"][live].mean()))
            if newly.any():
                pos = np.flatnonzero(live[np.flatnonzero(ended)])
                durations.extend(info["duration"][pos].tolist())
                returns.extend(info["return"][pos].tolist())
                success.extend(info["timeout"][pos].tolist())
                zone_ids.extend(info["zone_id"][pos].tolist())
                live[newly] = False
            if not live.any() and len(durations) < args.eval_episodes:
                count = min(n, args.eval_episodes - len(durations))
                env.reset(np.arange(n))
                obs = env.observe()
                live[:] = False
                live[:count] = True
        per_zone = {}
        z_arr = np.array(zone_ids)
        s_arr = np.array(success, dtype=float)
        for zid, zname in enumerate(ALL_ZONES):
            mask = z_arr == zid
            if mask.any():
                per_zone[zname] = {"episodes": int(mask.sum()), "success_rate": float(s_arr[mask].mean())}
        return {
            "episodes": len(durations),
            "duration_mean": float(np.mean(durations)),
            "full_episode_fraction": float(np.mean(success)),
            "return_mean": float(np.mean(returns)),
            "vx_err_mean": float(np.mean(vx_errs)),
            "wz_err_mean": float(np.mean(wz_errs)),
            "h_err_mean": float(np.mean(h_errs)),
            "per_zone": per_zone,
        }
    finally:
        env.close()


def main() -> None:
    args = arguments()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dyn_fields = {k: getattr(args, k) for k in asdict(MultiSceneDynamics()).keys()}
    params = MultiSceneDynamics(**dyn_fields)

    args.out.mkdir(parents=True, exist_ok=True)
    env = MultiSceneBalanceBatch(args.model, args.num_envs, args.threads, seed=args.seed, tuning=params)
    critic_dim = env.priv_dim if args.asymmetric_critic else env.obs_dim
    net = ActorCritic(env.obs_dim, critic_dim, env.frame_dim, args.arch, args.initial_policy_std).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    step, iteration, best = 0, 0, -1e9
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and not args.eval_only:
            opt.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))
        iteration = int(ckpt.get("iteration", 0))
        best = float(ckpt.get("best", -1e9))
        if "curriculum_level" in ckpt and params.curriculum:
            env.set_curriculum_level(int(ckpt["curriculum_level"]))

    if args.export_onnx is not None:
        wrapper = ActorExportWrapper(net).cpu().eval()
        dummy = torch.zeros((1, env.obs_dim), dtype=torch.float32)
        torch.onnx.export(wrapper, dummy, str(args.export_onnx), input_names=["obs"], output_names=["action"], opset_version=14)
        print(f"Exported ONNX actor to {args.export_onnx}")
        if args.eval_only:
            env.close()
            return

    scene_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()[:16]
    config = {
        "model": str(args.model),
        "scene_sha256": scene_hash,
        "obs_dim": env.obs_dim,
        "critic_dim": critic_dim,
        "arch": args.arch,
        "asymmetric_critic": args.asymmetric_critic,
        "dynamics": asdict(params),
    }

    try:
        if args.eval_only:
            stats = evaluate(args.model, params, net, device, args, env.curriculum_level)
            atomic_json(args.out / "evaluation.json", stats)
            print(json.dumps(stats, indent=2), flush=True)
            return

        atomic_json(args.out / "run.json", config)
        print(json.dumps({"startup": config}, ensure_ascii=False), flush=True)
        obs = env.observe()
        priv = env.observe_privileged()
        history = deque(maxlen=512)
        t0 = time.perf_counter()
        start_steps = step

        def to_t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        while step < args.steps:
            h = min(args.horizon, math.ceil((args.steps - step) / env.n))
            n = env.n
            obuf = torch.empty((h, n, env.obs_dim), device=device)
            cbuf = torch.empty((h, n, critic_dim), device=device)
            abuf = torch.empty((h, n, 6), device=device)
            oldlog = torch.empty((h, n), device=device)
            values = torch.empty_like(oldlog)
            reward = torch.empty_like(oldlog)
            done = torch.empty((h, n), device=device, dtype=torch.bool)
            failures, solver_errors, guard_stops = 0, 0, 0

            with torch.no_grad():
                for t in range(h):
                    so, sc = to_t(obs), to_t(priv if args.asymmetric_critic else obs)
                    raw, logp, _, v = net(so, sc)
                    obuf[t], cbuf[t], abuf[t], oldlog[t], values[t] = so, sc, raw, logp, v
                    obs, priv, r, fail, trunc, tobs, tpriv, info = env.step(raw.tanh().cpu().numpy())
                    reward[t] = to_t(r)
                    done[t] = torch.as_tensor(fail | trunc, device=device)
                    if trunc.any():
                        mask = torch.as_tensor(trunc, device=device)
                        t_c = to_t(tpriv[trunc] if args.asymmetric_critic else tobs[trunc])
                        reward[t, mask] += 0.99 * net.critic(t_c).flatten()
                    failures += int(fail.sum())
                    solver_errors += int(info["solver_error"].sum())
                    guard_stops += int(info["differential_stop"].sum())
                    history.extend(zip(info["duration"].tolist(), info["return"].tolist(), info["timeout"].tolist()))

                next_c = to_t(priv if args.asymmetric_critic else obs)
                nextv = net.critic(next_c).squeeze(-1)
                carry = torch.zeros(n, device=device)
                adv = torch.empty_like(oldlog)
                for t in reversed(range(h)):
                    cont = (~done[t]).float()
                    delta = reward[t] + 0.99 * cont * nextv - values[t]
                    carry = delta + 0.99 * 0.95 * cont * carry
                    adv[t] = carry
                    nextv = values[t]
                value_target = (adv + values).flatten()
                adv = adv.flatten()
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

            total = h * n
            x_obs = obuf.flatten(0, 1)
            x_crit = cbuf.flatten(0, 1)
            u = abuf.flatten(0, 1)
            lp0 = oldlog.flatten()
            losses, kls, entropies = [], [], []
            for _ in range(args.epochs):
                order = torch.randperm(total, device=device)
                for ix in order.split(args.minibatch):
                    _, logp, entropy, estimate = net(x_obs[ix], x_crit[ix], u[ix])
                    diff = logp - lp0[ix]
                    ratio = diff.exp()
                    pol = -torch.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                    val = 0.5 * (estimate - value_target[ix]).square().mean()
                    ent = entropy.mean()
                    loss = pol + 0.5 * val - 0.003 * ent
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    losses.append(float(loss.detach()))
                    kls.append(float(((ratio - 1.0) - diff).mean().detach()))
                    entropies.append(float(ent.detach()))
                if np.mean(kls[-math.ceil(total / args.minibatch) :]) > 0.035:
                    break

            step += total
            iteration += 1
            recent_succ = float(np.mean([e[2] for e in history])) if history else 0.0

            # Auto-advance curriculum when success rate clears threshold
            if params.curriculum and len(history) >= 128 and env.curriculum_level < 4:
                if recent_succ >= args.curriculum_advance_frac:
                    env.set_curriculum_level(env.curriculum_level + 1)
                    history.clear()

            stats = {
                "update": iteration,
                "steps": step,
                "curriculum_level": env.curriculum_level,
                "loss": float(np.mean(losses)),
                "approx_kl": float(np.mean(kls)),
                "entropy": float(np.mean(entropies)),
                "sps": (step - start_steps) / max(0.001, time.perf_counter() - t0),
                "failures": failures,
                "solver_errors": solver_errors,
                "guard_stops": guard_stops,
                "recent_success": recent_succ,
                "recent_return": float(np.mean([e[1] for e in history])) if history else 0.0,
            }
            if iteration == 1 or iteration % args.eval_every == 0 or step >= args.steps:
                ev = evaluate(args.model, params, net, device, args, env.curriculum_level)
                stats["evaluation"] = ev
                score = ev["full_episode_fraction"] * 10.0 + ev["return_mean"] * 0.01 + env.curriculum_level * 2.0
                if score > best:
                    best = score
                    write_checkpoint(args.out / "best.pt", net, opt, step, iteration, config, best, env.curriculum_level)
                    try:
                        wrap = ActorExportWrapper(net).cpu().eval()
                        traced = torch.jit.trace(wrap, torch.zeros((1, env.obs_dim), dtype=torch.float32))
                        traced.save(str(args.out / "actor_best.jit.pt"))
                        net.to(device)
                    except Exception:
                        net.to(device)
            write_checkpoint(args.out / "checkpoint.pt", net, opt, step, iteration, config, best, env.curriculum_level)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
