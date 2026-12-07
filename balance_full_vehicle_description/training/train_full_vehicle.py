"""PPO History-Encoder Trainer, Multi-Zone Evaluator, and ONNX Exporter for the 17-link Full-Vehicle Balance Infantry."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from full_vehicle_env import ALL_ZONES, FullVehicleBalanceBatch, FullVehicleDynamics


def arguments() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True, help="Path to balance_full_multiscene.xml")
    cli.add_argument("--out", type=Path, required=True, help="Output run directory")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--num-envs", type=int, default=128)
    cli.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    cli.add_argument("--steps", type=int, default=20480000)
    cli.add_argument("--horizon", type=int, default=64)
    cli.add_argument("--lr", type=float, default=3e-4)
    cli.add_argument("--epochs", type=int, default=5)
    cli.add_argument("--minibatch", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--arch", choices=("mlp", "history_encoder"), default="history_encoder")
    cli.add_argument("--asymmetric-critic", action="store_true", default=True)
    cli.add_argument("--no-asymmetric-critic", dest="asymmetric_critic", action="store_false")
    cli.add_argument("--initial-policy-std", type=float, default=0.40)
    cli.add_argument("--eval-episodes", type=int, default=80)
    cli.add_argument("--eval-every", type=int, default=15)
    cli.add_argument("--curriculum-advance-frac", type=float, default=0.78)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--warmstart-chassis", type=Path, help="Optional converged 25D-frame chassis best.pt to warm-start 29D-frame full-vehicle actor")
    cli.add_argument("--eval-only", action="store_true")
    cli.add_argument("--export-onnx", type=Path)
    cli.add_argument("--gpu-vram-target-mib", type=int, default=0, help="Target per-worker CUDA VRAM budget in MiB for on-GPU HIMLoco replay buffer")
    cli.add_argument("--gpu-replay-capacity", type=int, default=0, help="Explicit on-GPU trajectory replay capacity (transitions)")
    cli.add_argument("--aux-world-model", action="store_true", help="Co-train 2048-wide HIMLoco privileged estimator and dynamics world model on GPU replay")
    cli.add_argument("--aux-updates", type=int, default=24, help="GPU replay world-model gradient steps per PPO rollout")
    cli.add_argument("--aux-batch", type=int, default=16384, help="GPU replay minibatch size for world-model co-training")

    for name, value in asdict(FullVehicleDynamics()).items():
        cli.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    return cli.parse_args()


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, frame_dim: int = 29, arch: str = "history_encoder", policy_std: float = 0.40):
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
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def _actor_features(self, obs: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            return obs
        return torch.cat((obs[:, -self.frame_dim :], self.encoder(obs)), dim=-1)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self._actor_features(obs))

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(self._actor_features(obs)))

    def forward(self, obs: torch.Tensor, critic_obs: torch.Tensor | None = None, raw_action: torch.Tensor | None = None):
        mean = self.actor(self._actor_features(obs))
        std = self.log_std.clamp(-2.5, 0.5).exp()
        dist = Normal(mean, std)
        raw = dist.rsample() if raw_action is None else raw_action
        squashed = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log(1.0 - squashed.square() + 1e-6)).sum(-1)
        c_in = obs if critic_obs is None else critic_obs
        return raw, logp, dist.entropy().sum(-1), self.critic(c_in).squeeze(-1)


class _ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.norm(x))))
        return x + 0.5 * h


class HIMLocoWorldModel(nn.Module):
    """High-capacity GPU auxiliary privileged-state estimator & 1-step dynamics world model."""

    def __init__(self, obs_dim: int, frame_dim: int, act_dim: int, priv_extra_dim: int, hidden_dim: int = 2048, num_blocks: int = 6):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim + frame_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock(hidden_dim) for _ in range(num_blocks)])
        self.priv_head = nn.Linear(hidden_dim, priv_extra_dim)
        self.next_frame_head = nn.Linear(hidden_dim, frame_dim)

    def forward(self, latent: torch.Tensor, last_frame: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.blocks(self.in_proj(torch.cat((latent, last_frame, act), dim=-1)))
        return self.priv_head(z), self.next_frame_head(z)


class GPUReplayBuffer:
    """Contiguous on-GPU circular trajectory replay buffer residing in GDDR6X VRAM."""

    def __init__(self, capacity: int, obs_dim: int, frame_dim: int, priv_extra_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0
        self.obs = torch.zeros((self.capacity, obs_dim), device=device, dtype=torch.float32)
        self.next_frame = torch.zeros((self.capacity, frame_dim), device=device, dtype=torch.float32)
        self.priv_extra = torch.zeros((self.capacity, priv_extra_dim), device=device, dtype=torch.float32)
        self.act = torch.zeros((self.capacity, act_dim), device=device, dtype=torch.float32)
        self.not_done = torch.zeros((self.capacity,), device=device, dtype=torch.float32)

    @staticmethod
    def bytes_per_entry(obs_dim: int, frame_dim: int, priv_extra_dim: int, act_dim: int) -> int:
        return 4 * (obs_dim + frame_dim + priv_extra_dim + act_dim + 1)

    def add_batch(self, obs: torch.Tensor, next_frame: torch.Tensor, priv_extra: torch.Tensor, act: torch.Tensor, not_done: torch.Tensor) -> None:
        k = int(obs.shape[0])
        if k <= 0:
            return
        if k >= self.capacity:
            obs, next_frame, priv_extra, act, not_done = obs[-self.capacity :], next_frame[-self.capacity :], priv_extra[-self.capacity :], act[-self.capacity :], not_done[-self.capacity :]
            k = self.capacity
        end = self.ptr + k
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl].copy_(obs)
            self.next_frame[sl].copy_(next_frame)
            self.priv_extra[sl].copy_(priv_extra)
            self.act[sl].copy_(act)
            self.not_done[sl].copy_(not_done)
        else:
            first = self.capacity - self.ptr
            second = k - first
            self.obs[self.ptr :].copy_(obs[:first])
            self.next_frame[self.ptr :].copy_(next_frame[:first])
            self.priv_extra[self.ptr :].copy_(priv_extra[:first])
            self.act[self.ptr :].copy_(act[:first])
            self.not_done[self.ptr :].copy_(not_done[:first])
            self.obs[:second].copy_(obs[first:])
            self.next_frame[:second].copy_(next_frame[first:])
            self.priv_extra[:second].copy_(priv_extra[first:])
            self.act[:second].copy_(act[first:])
            self.not_done[:second].copy_(not_done[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + k)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.next_frame[idx], self.priv_extra[idx], self.act[idx], self.not_done[idx]


class ActorExportWrapper(nn.Module):
    def __init__(self, net: ActorCritic):
        super().__init__()
        self.encoder = net.encoder
        self.actor = net.actor
        self.frame_dim = net.frame_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            return torch.tanh(self.actor(obs))
        return torch.tanh(self.actor(torch.cat((obs[:, -self.frame_dim :], self.encoder(obs)), dim=-1)))


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_checkpoint(path: Path, net: ActorCritic, opt: torch.optim.Optimizer, step: int, iteration: int, config: dict, best: float, level: int) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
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
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model_path: Path, params: FullVehicleDynamics, net: ActorCritic, device: torch.device, args: argparse.Namespace) -> dict:
    eval_p = FullVehicleDynamics(**{**asdict(params), "curriculum": 0, "delay_jitter": 0})
    n_envs = min(args.eval_episodes, max(10, args.threads))
    env = FullVehicleBalanceBatch(model_path, n_envs, min(args.threads, n_envs), seed=args.seed + 1009, tuning=eval_p)
    try:
        obs = env.observe()
        episodes = []
        vx_errs, wz_errs, h_errs = [], [], []
        while len(episodes) < args.eval_episodes:
            act = net.act_deterministic(torch.as_tensor(obs, device=device, dtype=torch.float32)).cpu().numpy()
            obs, _, _, _, _, _, _, info = env.step(act)
            vx_errs.append(float(info["vx_err"].mean()))
            wz_errs.append(float(info["wz_err"].mean()))
            h_errs.append(float(info["h_err"].mean()))
            episodes.extend(zip(info["duration"].tolist(), info["return"].tolist(), info["timeout"].tolist(), info["zone_id"].tolist()))
        episodes = episodes[: args.eval_episodes]
        durs, rets, succs, zids = zip(*episodes)
        per_zone = {}
        for idx, zname in enumerate(ALL_ZONES):
            z_s = [s for s, z in zip(succs, zids) if z == idx]
            if z_s:
                per_zone[zname] = {"episodes": len(z_s), "success_rate": float(np.mean(z_s))}
        return {
            "episodes": len(episodes),
            "duration_mean": float(np.mean(durs)),
            "full_episode_fraction": float(np.mean(succs)),
            "return_mean": float(np.mean(rets)),
            "vx_err_mean": float(np.mean(vx_errs)),
            "wz_err_mean": float(np.mean(wz_errs)),
            "h_err_mean": float(np.mean(h_errs)),
            "per_zone": per_zone,
        }
    finally:
        env.close()


def warmstart_from_chassis_ckpt(net: ActorCritic, ckpt_path: Path, frame_stack: int = 5) -> None:
    """Transfer 25D-per-frame converged chassis policy weights into 29D-per-frame full-vehicle ActorCritic."""
    snap = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = snap.get("model", snap)
    with torch.no_grad():
        # Map encoder.0 (125 -> 145 input columns: per frame 0..19 -> 0..19, 19..25 -> 23..29; 19..23 gimbal zeroed)
        if net.encoder is not None and "encoder.0.weight" in sd:
            w_old = sd["encoder.0.weight"]
            if w_old.shape == (128, 25 * frame_stack) and net.encoder[0].weight.shape == (128, 29 * frame_stack):
                net.encoder[0].weight.zero_()
                for f in range(frame_stack):
                    o0, n0 = f * 25, f * 29
                    net.encoder[0].weight[:, n0 : n0 + 19].copy_(w_old[:, o0 : o0 + 19])
                    net.encoder[0].weight[:, n0 + 23 : n0 + 29].copy_(w_old[:, o0 + 19 : o0 + 25])
                net.encoder[0].bias.copy_(sd["encoder.0.bias"])
            for k in (2, 4):
                net.encoder[k].weight.copy_(sd[f"encoder.{k}.weight"])
                net.encoder[k].bias.copy_(sd[f"encoder.{k}.bias"])

        # Map actor.0 (25 + 16 = 41 -> 29 + 16 = 45 input columns)
        if "actor.0.weight" in sd:
            a0 = sd["actor.0.weight"]
            if a0.shape[1] == 41 and net.actor[0].weight.shape[1] == 45:
                net.actor[0].weight.zero_()
                net.actor[0].weight[:, 0:19].copy_(a0[:, 0:19])
                net.actor[0].weight[:, 23:29].copy_(a0[:, 19:25])
                net.actor[0].weight[:, 29:45].copy_(a0[:, 25:41])
                net.actor[0].bias.copy_(sd["actor.0.bias"])
            for k in (2, 4, 6):
                net.actor[k].weight.copy_(sd[f"actor.{k}.weight"])
                net.actor[k].bias.copy_(sd[f"actor.{k}.bias"])


def main() -> None:
    args = arguments()
    torch.set_num_threads(1)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    params = FullVehicleDynamics(**{k: getattr(args, k) for k in asdict(FullVehicleDynamics()).keys()})
    args.out.mkdir(parents=True, exist_ok=True)
    env = FullVehicleBalanceBatch(args.model, args.num_envs, args.threads, seed=args.seed, tuning=params)
    critic_dim = env.priv_dim if args.asymmetric_critic else env.obs_dim
    net = ActorCritic(env.obs_dim, critic_dim, env.frame_dim, args.arch, args.initial_policy_std).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    step, iteration, best = 0, 0, -1e9
    if args.warmstart_chassis is not None and args.resume is None:
        warmstart_from_chassis_ckpt(net, args.warmstart_chassis, params.frame_stack)
        net.to(device)
        print(f"Warm-started full-vehicle actor from chassis checkpoint {args.warmstart_chassis}", flush=True)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and not args.eval_only:
            opt.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))
        iteration = int(ckpt.get("iteration", 0))
        prev_ver = (ckpt.get("config") or {}).get("env_version")
        best = float(ckpt.get("best", -1e9)) if prev_ver == "v2_slope_step" else -1e9
        if "curriculum_level" in ckpt and params.curriculum:
            env.set_curriculum_level(int(ckpt["curriculum_level"]))
            env.reset(np.arange(env.n))

    if args.export_onnx is not None:
        wrap = ActorExportWrapper(net).cpu().eval()
        dummy = torch.zeros((1, env.obs_dim), dtype=torch.float32)
        torch.onnx.export(wrap, dummy, str(args.export_onnx), input_names=["obs"], output_names=["action"], opset_version=14)
        print(f"Exported full-vehicle ONNX actor to {args.export_onnx}", flush=True)
        if args.eval_only:
            env.close()
            return

    config = {
        "env_version": "v2_slope_step",
        "model": str(args.model),
        "scene_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest()[:16],
        "total_mass_kg": round(env.mass, 6),
        "obs_dim": env.obs_dim,
        "frame_dim": env.frame_dim,
        "critic_dim": critic_dim,
        "arch": args.arch,
        "asymmetric_critic": args.asymmetric_critic,
        "dynamics": asdict(params),
    }

    try:
        if args.eval_only:
            stats = evaluate(args.model, params, net, device, args)
            atomic_json(args.out / "evaluation.json", stats)
            print(json.dumps(stats, indent=2), flush=True)
            return

        use_gpu_aux = device.type == "cuda" and net.encoder is not None and (args.aux_world_model or args.gpu_vram_target_mib > 0 or args.gpu_replay_capacity > 0)
        priv_extra_dim = max(1, env.priv_dim - env.obs_dim)
        world_model: HIMLocoWorldModel | None = None
        wm_opt: torch.optim.Adam | None = None
        enc_aux_opt: torch.optim.Adam | None = None
        gpu_replay: GPUReplayBuffer | None = None
        enc_priv_head: nn.Linear | None = None
        enc_head_opt: torch.optim.Adam | None = None
        if net.encoder is not None and args.asymmetric_critic:
            enc_priv_head = nn.Linear(16, priv_extra_dim).to(device)
            enc_head_opt = torch.optim.Adam(enc_priv_head.parameters(), lr=1e-3)

        if use_gpu_aux:
            world_model = HIMLocoWorldModel(env.obs_dim, env.frame_dim, 6, priv_extra_dim, hidden_dim=2048, num_blocks=6).to(device)
            wm_opt = torch.optim.Adam(world_model.parameters(), lr=3e-4)
            enc_aux_opt = torch.optim.Adam(net.encoder.parameters(), lr=5e-5)
            # Pre-warm autograd & cuBLAS workspace at full aux_batch so PyTorch caches workspace before sizing replay buffer
            wb = min(args.aux_batch, 16384)
            d_obs = torch.zeros((wb, env.obs_dim), device=device)
            d_act = torch.zeros((wb, 6), device=device)
            p_pred, f_pred = world_model(d_obs, d_obs[:, -env.frame_dim :], d_act)
            (p_pred.square().mean() + f_pred.square().mean()).backward()
            wm_opt.step()
            wm_opt.zero_grad(set_to_none=True)
            net.zero_grad(set_to_none=True)
            del d_obs, d_act, p_pred, f_pred
            torch.cuda.synchronize()

            bpe = GPUReplayBuffer.bytes_per_entry(env.obs_dim, env.frame_dim, priv_extra_dim, 6)
            if args.gpu_replay_capacity > 0:
                cap = args.gpu_replay_capacity
            else:
                free_b, total_b = torch.cuda.mem_get_info(device)
                proc_res_mib = torch.cuda.memory_reserved(device) / (1024.0 * 1024.0)
                want_extra_mib = max(512.0, float(args.gpu_vram_target_mib) - proc_res_mib)
                # Leave at least 1,650 MiB global free VRAM across the entire 24GB card so OOM cannot occur
                safe_extra_mib = max(256.0, (free_b / (1024.0 * 1024.0)) - 1650.0)
                alloc_mib = min(want_extra_mib, safe_extra_mib)
                cap = max(131072, int((alloc_mib * 1024.0 * 1024.0) // bpe))
            gpu_replay = GPUReplayBuffer(cap, env.obs_dim, env.frame_dim, priv_extra_dim, 6, device)
            torch.cuda.synchronize()
            config["gpu_replay_capacity"] = cap
            config["gpu_vram_reserved_mib"] = round(torch.cuda.memory_reserved(device) / (1024.0 * 1024.0), 1)

        atomic_json(args.out / "run.json", config)
        print(json.dumps({"startup": config}, ensure_ascii=False), flush=True)
        obs = env.observe()
        priv = env.observe_privileged()
        history = deque(maxlen=512)
        t0 = time.perf_counter()
        start_steps = step
        start_iter = iteration
        to_t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)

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
            next_fbuf = torch.empty((h, n, env.frame_dim), device=device) if gpu_replay is not None else None
            pextra_buf = torch.empty((h, n, priv_extra_dim), device=device) if (gpu_replay is not None or enc_priv_head is not None) else None
            failures, solver_errors, guard_stops = 0, 0, 0

            with torch.no_grad():
                for t in range(h):
                    so, sc = to_t(obs), to_t(priv if args.asymmetric_critic else obs)
                    if pextra_buf is not None:
                        pextra_buf[t] = to_t(priv[:, env.obs_dim : env.obs_dim + priv_extra_dim])
                    raw, logp, _, v = net(so, sc)
                    obuf[t], cbuf[t], abuf[t], oldlog[t], values[t] = so, sc, raw, logp, v
                    act_np = raw.tanh().cpu().numpy()
                    obs, priv, r, fail, trunc, tobs, tpriv, info = env.step(act_np)
                    if next_fbuf is not None:
                        nf = obs[:, -env.frame_dim :].copy()
                        if trunc.any():
                            nf[trunc] = tobs[trunc, -env.frame_dim :]
                        next_fbuf[t] = to_t(nf)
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

                nextv = net.critic(to_t(priv if args.asymmetric_critic else obs)).squeeze(-1)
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
            x_obs, x_crit, u, lp0 = obuf.flatten(0, 1), cbuf.flatten(0, 1), abuf.flatten(0, 1), oldlog.flatten()
            x_pextra = pextra_buf.flatten(0, 1) if pextra_buf is not None else None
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
                    aux_p = torch.tensor(0.0, device=device)
                    if enc_priv_head is not None and net.encoder is not None and x_pextra is not None:
                        aux_p = nn.functional.smooth_l1_loss(enc_priv_head(net.encoder(x_obs[ix])), x_pextra[ix])
                    loss = pol + 0.5 * val - 0.003 * ent + 0.08 * aux_p
                    opt.zero_grad(set_to_none=True)
                    if enc_head_opt is not None:
                        enc_head_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    if enc_head_opt is not None:
                        enc_head_opt.step()
                    losses.append(float(loss.detach()))
                    kls.append(float(((ratio - 1.0) - diff).mean().detach()))
                    entropies.append(float(ent.detach()))
                if np.mean(kls[-math.ceil(total / args.minibatch) :]) > 0.035:
                    break

            aux_wm_loss = 0.0
            if gpu_replay is not None and world_model is not None and wm_opt is not None and enc_aux_opt is not None:
                with torch.no_grad():
                    gpu_replay.add_batch(
                        x_obs,
                        next_fbuf.flatten(0, 1),
                        pextra_buf.flatten(0, 1),
                        u.tanh(),
                        (~done).float().flatten(),
                    )
                if gpu_replay.size >= args.aux_batch:
                    wm_losses = []
                    for _ in range(args.aux_updates):
                        r_obs, r_nf, r_pe, r_act, r_nd = gpu_replay.sample(args.aux_batch)
                        pred_pe, pred_nf = world_model(r_obs, r_obs[:, -env.frame_dim :], r_act)
                        l_priv = nn.functional.smooth_l1_loss(pred_pe, r_pe)
                        l_dyn = ((pred_nf - r_nf).square().mean(dim=-1) * r_nd).mean()
                        l_wm = l_priv + 0.5 * l_dyn
                        wm_opt.zero_grad(set_to_none=True)
                        l_wm.backward()
                        nn.utils.clip_grad_norm_(world_model.parameters(), 1.0)
                        wm_opt.step()
                        wm_losses.append(float(l_wm.detach()))
                    aux_wm_loss = float(np.mean(wm_losses))

            step += total
            iteration += 1
            recent_succ = float(np.mean([e[2] for e in history])) if history else 0.0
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
                "aux_wm_loss": round(aux_wm_loss, 5),
                "replay_size": int(gpu_replay.size) if gpu_replay is not None else 0,
            }
            if iteration == 1 or iteration == start_iter + 1 or iteration % args.eval_every == 0 or step >= args.steps:
                ev = evaluate(args.model, params, net, device, args)
                stats["evaluation"] = ev
                pz = ev.get("per_zone", {})
                s_sl = float(pz.get("slopes", {}).get("success_rate", ev["full_episode_fraction"]))
                s_st = float(pz.get("steps", {}).get("success_rate", ev["full_episode_fraction"]))
                score = (
                    ev["full_episode_fraction"] * 6.0
                    + 2.5 * s_sl
                    + 2.5 * s_st
                    + ev["return_mean"] * 0.01
                    + env.curriculum_level * 2.5
                )
                if score > best:
                    best = score
                    write_checkpoint(args.out / "best.pt", net, opt, step, iteration, config, best, env.curriculum_level)
                    import copy
                    wrap = ActorExportWrapper(copy.deepcopy(net).cpu()).eval()
                    dummy = torch.zeros((1, env.obs_dim), dtype=torch.float32)
                    try:
                        tmp_jit = args.out / ".tmp_actor_best.jit.pt"
                        traced = torch.jit.trace(wrap, dummy)
                        traced.save(str(tmp_jit))
                        os.replace(tmp_jit, args.out / "actor_best.jit.pt")
                    except Exception:
                        pass
                    try:
                        tmp_onnx = args.out / ".tmp_actor_best.onnx"
                        torch.onnx.export(wrap, dummy, str(tmp_onnx), input_names=["obs"], output_names=["action"], opset_version=14)
                        os.replace(tmp_onnx, args.out / "actor_best.onnx")
                    except Exception:
                        pass
            write_checkpoint(args.out / "checkpoint.pt", net, opt, step, iteration, config, best, env.curriculum_level)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
