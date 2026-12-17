"""PPO History-Encoder + HIMLoco World-Model Trainer (v3 Springless, FP16 AMP, Symmetry Aug, KL-Adaptive LR)."""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from full_vehicle_env import (
    ACT_SYM_IDX,
    ACT_SYM_SIGN,
    ALL_ZONES,
    PRIV_EXTRA_SYM_IDX,
    PRIV_EXTRA_SYM_SIGN,
    FullVehicleBalanceBatch,
    FullVehicleDynamics,
    build_obs_sym_mapping,
)


def arguments() -> argparse.Namespace:
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", type=Path, help="JSON CLI defaults, paths relative to working directory")
    config = base.parse_known_args()[0].config
    defaults = json.loads(config.read_text(encoding="utf-8")) if config else {}
    cli = argparse.ArgumentParser(description=__doc__, parents=[base])
    cli.add_argument("--model", type=Path, required="model" not in defaults, help="Path to balance_full_multiscene.xml")
    cli.add_argument("--out", type=Path, required="out" not in defaults, help="Output run directory")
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
    cli.add_argument("--hip-init-std", type=float, default=0.22)
    cli.add_argument("--wheel-init-std", type=float, default=0.42)
    cli.add_argument("--eval-episodes", type=int, default=40)
    cli.add_argument("--eval-crouch-episodes", type=int, default=0)
    cli.add_argument("--eval-every", type=int, default=15)
    cli.add_argument("--curriculum-advance-frac", type=float, default=0.78)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--warmstart-chassis", type=Path)
    cli.add_argument("--eval-only", action="store_true")
    cli.add_argument("--export-onnx", type=Path)
    cli.add_argument("--deadline-unix", type=float, default=0.0, help="Optional Unix timestamp to stop cleanly with final eval/checkpoint")
    cli.add_argument("--gpu-vram-target-mib", type=int, default=13500, help="Target CUDA VRAM budget in MiB for on-GPU HIMLoco replay buffer")
    cli.add_argument("--gpu-replay-capacity", type=int, default=0, help="Explicit on-GPU trajectory replay capacity (transitions)")
    cli.add_argument("--aux-world-model", action="store_true", help="Co-train 2048-wide HIMLoco privileged estimator and dynamics world model")
    cli.add_argument("--aux-updates", type=int, default=48, help="GPU replay world-model gradient steps per PPO rollout")
    cli.add_argument("--aux-batch", type=int, default=16384, help="GPU replay minibatch size for world-model co-training")
    cli.add_argument("--wm-blocks", type=int, default=8, help="Residual blocks in HIMLocoWorldModel")

    for name, value in asdict(FullVehicleDynamics()).items():
        cli.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    unknown = defaults.keys() - {action.dest for action in cli._actions}
    if unknown:
        cli.error(f"Unknown config options: {sorted(unknown)}")
    cli.set_defaults(**defaults)
    return cli.parse_args()


class RunningMeanStd(nn.Module):
    """GPU running mean/variance normalizer with exact symmetry compatibility."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))
        self.eps = eps
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x_f = x.float()
        batch_mean = x_f.mean(dim=0)
        batch_var = x_f.var(dim=0, unbiased=False)
        batch_count = float(x_f.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.count.copy_(tot_count)

    def inv_std(self) -> torch.Tensor:
        return torch.rsqrt(self.var + self.eps)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x.float() - self.mean) * self.inv_std(), -self.clip, self.clip)

    def normalize_tail(self, x: torch.Tensor) -> torch.Tensor:
        k = x.shape[-1]
        inv = torch.rsqrt(self.var[-k:] + self.eps)
        return torch.clamp((x.float() - self.mean[-k:]) * inv, -self.clip, self.clip)


class SymmetryHelper:
    """GPU sagittal-plane reflection tensors for 145D obs, 11D priv_extra, and 6D action."""

    def __init__(self, frame_stack: int, obs_dim: int, priv_extra_dim: int, device: torch.device):
        obs_idx, obs_sign = build_obs_sym_mapping(frame_stack)
        self.enabled = len(obs_idx) == obs_dim and priv_extra_dim == len(PRIV_EXTRA_SYM_IDX)
        self.obs_idx = torch.tensor(obs_idx, device=device, dtype=torch.long)
        self.obs_sign = torch.tensor(obs_sign, device=device, dtype=torch.float32)
        self.pe_idx = torch.tensor(PRIV_EXTRA_SYM_IDX, device=device, dtype=torch.long)
        self.pe_sign = torch.tensor(PRIV_EXTRA_SYM_SIGN, device=device, dtype=torch.float32)
        self.act_idx = torch.tensor(ACT_SYM_IDX, device=device, dtype=torch.long)
        self.act_sign = torch.tensor(ACT_SYM_SIGN, device=device, dtype=torch.float32)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self.obs_idx] * self.obs_sign

    def mirror_priv_extra(self, pe: torch.Tensor) -> torch.Tensor:
        return pe[:, self.pe_idx] * self.pe_sign

    def mirror_act(self, act: torch.Tensor) -> torch.Tensor:
        return act[:, self.act_idx] * self.act_sign


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        critic_dim: int,
        frame_dim: int = 29,
        arch: str = "history_encoder",
        policy_std: float = 0.40,
        hip_init_std: float = 0.22,
        wheel_init_std: float = 0.42,
    ):
        super().__init__()
        self.arch = arch
        self.frame_dim = frame_dim
        self.obs_dim = obs_dim
        self.latent_dim = 32
        if arch == "history_encoder" and obs_dim >= frame_dim:
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, self.latent_dim),
            )
            actor_in = frame_dim + self.latent_dim
        else:
            self.encoder = None
            actor_in = obs_dim

        self.actor = nn.Sequential(
            nn.Linear(actor_in, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 6),
        )
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(
            torch.tensor([math.log(hip_init_std)] * 4 + [math.log(wheel_init_std)] * 2, dtype=torch.float32)
        )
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
        mean = self.actor(self._actor_features(obs)).float()
        std = self.log_std.clamp(-2.5, 0.5).exp().float()
        dist = Normal(mean, std)
        raw = dist.rsample() if raw_action is None else raw_action.float()
        squashed = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log(1.0 - squashed.square() + 1e-6)).sum(-1)
        c_in = obs if critic_obs is None else critic_obs
        val = self.critic(c_in).squeeze(-1).float()
        return raw, logp, dist.entropy().sum(-1), val

    def evaluate_actions(self, obs: torch.Tensor, critic_obs: torch.Tensor | None, raw_action: torch.Tensor):
        mean = self.actor(self._actor_features(obs)).float()
        std = self.log_std.clamp(-2.5, 0.5).exp().float()
        dist = Normal(mean, std)
        raw = raw_action.float()
        squashed = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log(1.0 - squashed.square() + 1e-6)).sum(-1)
        c_in = obs if critic_obs is None else critic_obs
        val = self.critic(c_in).squeeze(-1).float()
        return mean, logp, dist.entropy().sum(-1), val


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
    """High-capacity GPU auxiliary privileged-state estimator & 1-step dynamics world model fed by encoder latent."""

    def __init__(self, latent_dim: int, frame_dim: int, act_dim: int, priv_extra_dim: int, hidden_dim: int = 2048, num_blocks: int = 6):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + frame_dim + act_dim, hidden_dim),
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
    """Contiguous on-GPU circular trajectory replay buffer residing in VRAM."""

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
            obs, next_frame, priv_extra, act, not_done = (
                obs[-self.capacity :], next_frame[-self.capacity :], priv_extra[-self.capacity :], act[-self.capacity :], not_done[-self.capacity :]
            )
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
    """Self-contained inference wrapper baking obs RunningMeanStd normalization into exported models."""

    def __init__(self, net: ActorCritic, obs_rms: RunningMeanStd | None = None):
        super().__init__()
        self.encoder = net.encoder
        self.actor = net.actor
        self.frame_dim = net.frame_dim
        if obs_rms is not None:
            self.register_buffer("obs_mean", obs_rms.mean.detach().cpu().clone())
            self.register_buffer("obs_inv_std", obs_rms.inv_std().detach().cpu().clone())
            self.clip = float(obs_rms.clip)
        else:
            self.register_buffer("obs_mean", torch.zeros(net.obs_dim, dtype=torch.float32))
            self.register_buffer("obs_inv_std", torch.ones(net.obs_dim, dtype=torch.float32))
            self.clip = 10.0

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_n = torch.clamp((obs - self.obs_mean) * self.obs_inv_std, -self.clip, self.clip)
        if self.encoder is None:
            return torch.tanh(self.actor(obs_n))
        return torch.tanh(self.actor(torch.cat((obs_n[:, -self.frame_dim :], self.encoder(obs_n)), dim=-1)))


def export_onnx_safe(wrap: ActorExportWrapper, obs_dim: int, out_path: Path) -> None:
    dummy = torch.zeros((1, obs_dim), dtype=torch.float32)
    try:
        torch.onnx.export(wrap, dummy, str(out_path), input_names=["obs"], output_names=["action"], opset_version=14, dynamo=False)
    except TypeError:
        torch.onnx.export(wrap, dummy, str(out_path), input_names=["obs"], output_names=["action"], opset_version=14)


def query_gpu_telemetry(device: torch.device) -> tuple[float, int]:
    if device.type != "cuda":
        return 0.0, 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.0,
        ).strip().splitlines()[0]
        used_s, util_s = [p.strip() for p in out.split(",")[:2]]
        return round(float(used_s), 1), int(float(util_s))
    except Exception:
        return round(torch.cuda.memory_reserved(device) / (1024.0 * 1024.0), 1), 0


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_checkpoint(
    path: Path,
    net: ActorCritic,
    opt: torch.optim.Optimizer,
    step: int,
    iteration: int,
    config: dict,
    best: float,
    level: int,
    obs_rms: RunningMeanStd | None = None,
    priv_rms: RunningMeanStd | None = None,
    world_model: HIMLocoWorldModel | None = None,
    wm_opt: torch.optim.Optimizer | None = None,
    dr_scale: float | None = None,
    ctbc_ff_scale: float | None = None,
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "model": net.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "iteration": iteration,
        "config": config,
        "best": best,
        "curriculum_level": level,
    }
    if dr_scale is not None:
        payload["dr_scale"] = float(dr_scale)
    if ctbc_ff_scale is not None:
        payload["ctbc_ff_scale"] = float(ctbc_ff_scale)
    if obs_rms is not None:
        payload["obs_rms"] = obs_rms.state_dict()
    if priv_rms is not None:
        payload["priv_rms"] = priv_rms.state_dict()
    if world_model is not None:
        payload["world_model"] = world_model.state_dict()
    if wm_opt is not None:
        payload["wm_opt"] = wm_opt.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(
    model_path: Path,
    params: FullVehicleDynamics,
    net: ActorCritic,
    device: torch.device,
    args: argparse.Namespace,
    obs_rms: RunningMeanStd | None = None,
) -> dict:
    # Keep walking scores and checkpoint selection comparable across runs.
    eval_p = FullVehicleDynamics(**{**asdict(params), "curriculum": 0, "delay_jitter": 0,
                                   "crouch_start_prob": 0.})
    def policy(obs):
        obs_t = torch.as_tensor(obs, device=device, dtype=torch.float32)
        if obs_rms is not None:
            obs_t = obs_rms.normalize(obs_t)
        return net.act_deterministic(obs_t).cpu().numpy()

    crouch_stats = {}
    if args.eval_crouch_episodes > 0:
        crouch_p = FullVehicleDynamics(**{**asdict(eval_p), "scenes": "flat", "crouch_start_prob": 1.})
        count = args.eval_crouch_episodes
        env = FullVehicleBalanceBatch(model_path, count, min(args.threads, count),
                                      seed=args.seed + 1013, tuning=crouch_p)
        try:
            # Count each initial slot once so fast failures cannot crowd out timeouts.
            pending = np.ones(count, dtype=bool)
            successes = np.zeros(count, dtype=bool)
            heights = np.zeros(count)
            obs = env.observe()
            while pending.any():
                obs, _, _, _, _, _, _, info = env.step(policy(obs))
                finished = pending & info["crouch_done"]
                successes[finished] = info["crouch_success"][finished]
                heights[finished] = info["crouch_height"][finished]
                pending[finished] = False
            crouch_stats = {"eval_crouch_success_rate": float(successes.mean()),
                            "eval_crouch_end_h_mean": float(heights.mean())}
        finally:
            env.close()
    if args.eval_only and args.eval_episodes == 0 and crouch_stats:
        return crouch_stats
    n_envs = min(args.eval_episodes, max(10, args.threads))
    env = FullVehicleBalanceBatch(model_path, n_envs, min(args.threads, n_envs), seed=args.seed + 1009, tuning=eval_p)
    try:
        obs = env.observe()
        episodes = []
        vx_errs, wz_errs, h_errs = [], [], []
        while len(episodes) < args.eval_episodes:
            obs, _, _, _, _, _, _, info = env.step(policy(obs))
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
            **crouch_stats,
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


def main() -> None:
    args = arguments()
    torch.set_num_threads(1)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_amp = bool(args.amp and device.type == "cuda")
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
    priv_extra_dim = max(1, env.priv_dim - env.obs_dim)

    net = ActorCritic(
        env.obs_dim, critic_dim, env.frame_dim, args.arch, args.initial_policy_std, args.hip_init_std, args.wheel_init_std
    ).to(device)
    obs_rms = RunningMeanStd(env.obs_dim).to(device) if args.obs_norm else None
    priv_rms = RunningMeanStd(priv_extra_dim).to(device) if (args.obs_norm and args.asymmetric_critic) else None
    sym = SymmetryHelper(params.frame_stack, env.obs_dim, priv_extra_dim, device) if args.symmetry_aug else None
    sym_enabled = bool(sym is not None and sym.enabled)

    cur_lr = float(args.lr)
    opt = torch.optim.Adam(net.parameters(), lr=cur_lr)
    ppo_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, iteration, best = 0, 0, -1e9
    resume_wm_sd = None
    resume_wm_opt_sd = None
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and not args.eval_only:
            opt.load_state_dict(ckpt["optimizer"])
            cur_lr = float(opt.param_groups[0].get("lr", cur_lr))
        if obs_rms is not None and "obs_rms" in ckpt:
            obs_rms.load_state_dict(ckpt["obs_rms"])
        if priv_rms is not None and "priv_rms" in ckpt:
            priv_rms.load_state_dict(ckpt["priv_rms"])
        resume_wm_sd = ckpt.get("world_model")
        resume_wm_opt_sd = ckpt.get("wm_opt")
        step = int(ckpt.get("step", 0))
        iteration = int(ckpt.get("iteration", 0))
        prev_cfg = ckpt.get("config") or {}
        prev_ver = prev_cfg.get("env_version")
        prev_patch = prev_cfg.get("patch")
        cur_scene_sha = hashlib.sha256(args.model.read_bytes()).hexdigest()[:16]
        scene_changed = bool(prev_cfg.get("scene_sha256") and prev_cfg.get("scene_sha256") != cur_scene_sha)
        if "curriculum_level" in ckpt and params.curriculum:
            env.set_curriculum_level(int(ckpt["curriculum_level"]))
        if prev_patch == "v4_20guide_wheels_6dof":
            best = -1e9 if scene_changed else float(ckpt.get("best", -1e9))
            cur_lr = float(min(3e-4, max(3e-5, cur_lr)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if params.curriculum:
                if "dr_scale" in ckpt:
                    env.set_dr_scale(float(ckpt["dr_scale"]))
                else:
                    env.set_dr_scale(1.0 if env.curriculum_level >= 2 else (0.15 if env.curriculum_level == 1 else 0.0))
                env.set_ctbc_ff_scale(float(ckpt.get("ctbc_ff_scale", 0.0)))
        elif prev_patch == "v3.4_genuine_climb_anti_park":
            best = -1e9
            cur_lr = 1.0e-4
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if params.curriculum:
                if "dr_scale" in ckpt:
                    env.set_dr_scale(float(ckpt["dr_scale"]))
                else:
                    env.set_dr_scale(1.0 if env.curriculum_level >= 2 else (0.15 if env.curriculum_level == 1 else 0.0))
                env.set_ctbc_ff_scale(0.0)
            with torch.no_grad():
                net.log_std.data[:4].clamp_(min=math.log(0.16))
                net.log_std.data[4:].clamp_(min=math.log(0.25))
        elif prev_patch in ("v3.2_wm_safe_steps_sim2real", "v3.2.1_adaptive_ent_kl", "v3.3_paper_steps_slopes_dr"):
            best = -1e9
            cur_lr = float(min(3e-4, max(8e-5, cur_lr)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if params.curriculum:
                if env.curriculum_level >= 2:
                    env.set_dr_scale(0.70)
                elif "dr_scale" in ckpt:
                    env.set_dr_scale(float(ckpt["dr_scale"]))
                else:
                    env.set_dr_scale(0.15 if env.curriculum_level == 1 else 0.0)
                if env.curriculum_level >= 3:
                    env.set_ctbc_ff_scale(1.0)
            with torch.no_grad():
                net.log_std.data[:4].clamp_(min=math.log(0.20))
                net.log_std.data[4:].clamp_(min=math.log(0.30))
        elif prev_ver == "v3_1_springless":
            cur_lr = 1.2e-4
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            ckpt_best = float(ckpt.get("best", 11.0249))
            best = ckpt_best if ckpt_best >= 6.50 else 6.50
            if params.curriculum and env.curriculum_level <= 1:
                with torch.no_grad():
                    net.log_std.data[:4].clamp_(min=math.log(0.20))
                    net.log_std.data[4:].clamp_(min=math.log(0.30))
        else:
            best = -1e9
        if params.curriculum:
            env.reset(np.arange(env.n))
    level_enter_iter = iteration

    if args.export_onnx is not None:
        wrap = ActorExportWrapper(copy.deepcopy(net).cpu(), obs_rms).eval()
        export_onnx_safe(wrap, env.obs_dim, args.export_onnx)
        print(f"Exported full-vehicle ONNX actor to {args.export_onnx}", flush=True)
        if args.eval_only and not args.eval_crouch_episodes:
            env.close()
            return

    config = {
        "env_version": getattr(env, "environment_version", "v3_1_springless"),
        "patch": getattr(env, "environment_version", "v4_20guide_wheels_6dof"),
        "model": str(args.model),
        "scene_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest()[:16],
        "total_mass_kg": round(env.mass, 6),
        "gas_spring_force": float(params.gas_spring_force),
        "hip_span": float(params.hip_span),
        "chassis_ff": [round(float(x), 4) for x in env.chassis_ff[:4]],
        "obs_dim": env.obs_dim,
        "frame_dim": env.frame_dim,
        "critic_dim": critic_dim,
        "latent_dim": net.latent_dim,
        "arch": args.arch,
        "asymmetric_critic": args.asymmetric_critic,
        "obs_norm": args.obs_norm,
        "sym_aug": sym_enabled,
        "amp_fp16": use_amp,
        "desired_kl": args.desired_kl,
        "ent_coef": args.ent_coef,
        "dynamics": asdict(params),
    }

    try:
        if args.eval_only:
            stats = evaluate(args.model, params, net, device, args, obs_rms)
            atomic_json(args.out / "evaluation.json", stats)
            print(json.dumps(stats, indent=2), flush=True)
            return

        use_gpu_aux = device.type == "cuda" and net.encoder is not None and (args.aux_world_model or args.gpu_vram_target_mib > 0 or args.gpu_replay_capacity > 0)
        world_model: HIMLocoWorldModel | None = None
        wm_opt: torch.optim.Adam | None = None
        enc_aux_opt: torch.optim.Adam | None = None
        wm_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        gpu_replay: GPUReplayBuffer | None = None
        enc_priv_head: nn.Linear | None = None
        enc_head_opt: torch.optim.Adam | None = None
        if net.encoder is not None and args.asymmetric_critic:
            enc_priv_head = nn.Linear(net.latent_dim, priv_extra_dim).to(device)
            enc_head_opt = torch.optim.Adam(enc_priv_head.parameters(), lr=1e-3)

        wm_loaded = False
        wm_warmup_iters = 15
        if use_gpu_aux:
            world_model = HIMLocoWorldModel(
                net.latent_dim, env.frame_dim, 6, priv_extra_dim, hidden_dim=2048, num_blocks=args.wm_blocks
            ).to(device)
            wm_opt = torch.optim.Adam(world_model.parameters(), lr=3e-4)
            enc_aux_opt = torch.optim.Adam(net.encoder.parameters(), lr=min(3e-5, 0.25 * cur_lr))
            if resume_wm_sd is not None:
                try:
                    world_model.load_state_dict(resume_wm_sd)
                    if resume_wm_opt_sd is not None:
                        wm_opt.load_state_dict(resume_wm_opt_sd)
                    wm_loaded = True
                    wm_warmup_iters = 0
                except Exception:
                    wm_loaded = False
                    wm_warmup_iters = 15
            # Pre-warm autograd + FP16 cuBLAS workspace at full aux_batch before sizing GPUReplayBuffer
            wb = min(args.aux_batch, 16384)
            d_obs = torch.zeros((wb, env.obs_dim), device=device)
            d_act = torch.zeros((wb, 6), device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                d_lat = net.encoder(d_obs)
                p_pred, f_pred = world_model(d_lat, d_obs[:, -env.frame_dim :], d_act)
                (p_pred.float().square().mean() + f_pred.float().square().mean()).backward()
            wm_opt.zero_grad(set_to_none=True)
            enc_aux_opt.zero_grad(set_to_none=True)
            net.zero_grad(set_to_none=True)
            del d_obs, d_act, d_lat, p_pred, f_pred
            torch.cuda.synchronize()

            bpe = GPUReplayBuffer.bytes_per_entry(env.obs_dim, env.frame_dim, priv_extra_dim, 6)
            if args.gpu_replay_capacity > 0:
                cap = args.gpu_replay_capacity
            else:
                free_b, _ = torch.cuda.mem_get_info(device)
                proc_res_mib = torch.cuda.memory_reserved(device) / (1024.0 * 1024.0)
                want_extra_mib = max(512.0, float(args.gpu_vram_target_mib) - proc_res_mib)
                # Preserve >= 1,500 MiB headroom on 15,360 MiB T4 for PPO tensors, AMP grads & EGL preview
                safe_extra_mib = max(256.0, (free_b / (1024.0 * 1024.0)) - 1500.0)
                alloc_mib = min(want_extra_mib, safe_extra_mib)
                cap = max(131072, int((alloc_mib * 1024.0 * 1024.0) // bpe))
            gpu_replay = GPUReplayBuffer(cap, env.obs_dim, env.frame_dim, priv_extra_dim, 6, device)
            torch.cuda.synchronize()
            config["gpu_replay_capacity"] = cap
            config["gpu_vram_reserved_mib"] = round(torch.cuda.memory_reserved(device) / (1024.0 * 1024.0), 1)
            config["wm_loaded"] = wm_loaded
            config["wm_warmup_iters"] = wm_warmup_iters

        atomic_json(args.out / "run.json", config)
        print(json.dumps({"startup": config}, ensure_ascii=False), flush=True)
        obs = env.observe()
        priv = env.observe_privileged()
        history = deque(maxlen=512)
        vx_err_hist = deque(maxlen=512)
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
            next_fbuf_raw = torch.empty((h, n, env.frame_dim), device=device) if gpu_replay is not None else None
            raw_obuf = torch.empty((h, n, env.obs_dim), device=device) if gpu_replay is not None else None
            raw_pextra_buf = torch.empty((h, n, priv_extra_dim), device=device) if gpu_replay is not None else None
            pextra_buf = torch.empty((h, n, priv_extra_dim), device=device) if (enc_priv_head is not None or sym_enabled) else None
            failures, solver_errors, guard_stops, stall_stops = 0, 0, 0, 0
            hip_tq_means, hip_tq_maxs = [], []

            with torch.no_grad():
                for t in range(h):
                    raw_obs_t = to_t(obs)
                    raw_pextra_t = to_t(priv[:, env.obs_dim : env.obs_dim + priv_extra_dim])
                    if raw_obuf is not None:
                        raw_obuf[t] = raw_obs_t
                    if raw_pextra_buf is not None:
                        raw_pextra_buf[t] = raw_pextra_t
                    if obs_rms is not None:
                        obs_rms.update(torch.cat((raw_obs_t, sym.mirror_obs(raw_obs_t)), dim=0) if sym_enabled else raw_obs_t)
                        so = obs_rms.normalize(raw_obs_t)
                    else:
                        so = raw_obs_t
                    if priv_rms is not None:
                        priv_rms.update(torch.cat((raw_pextra_t, sym.mirror_priv_extra(raw_pextra_t)), dim=0) if sym_enabled else raw_pextra_t)
                        spe = priv_rms.normalize(raw_pextra_t)
                    else:
                        spe = raw_pextra_t
                    sc = torch.cat((so, spe), dim=-1) if args.asymmetric_critic else so

                    if pextra_buf is not None:
                        pextra_buf[t] = spe
                    raw, logp, _, v = net(so, sc)
                    obuf[t], cbuf[t], abuf[t], oldlog[t], values[t] = so, sc, raw, logp, v
                    act_np = raw.tanh().cpu().numpy()
                    obs, priv, r, fail, trunc, tobs, tpriv, info = env.step(act_np)
                    if next_fbuf_raw is not None:
                        nf_raw = obs[:, -env.frame_dim :].copy()
                        if trunc.any():
                            nf_raw[trunc] = tobs[trunc, -env.frame_dim :]
                        next_fbuf_raw[t] = to_t(nf_raw)
                    reward[t] = to_t(r)
                    done[t] = torch.as_tensor(fail | trunc, device=device)
                    if trunc.any():
                        mask = torch.as_tensor(trunc, device=device)
                        tobs_t = to_t(tobs[trunc])
                        tobs_n = obs_rms.normalize(tobs_t) if obs_rms is not None else tobs_t
                        if args.asymmetric_critic:
                            tpe_t = to_t(tpriv[trunc, env.obs_dim : env.obs_dim + priv_extra_dim])
                            tpe_n = priv_rms.normalize(tpe_t) if priv_rms is not None else tpe_t
                            t_c = torch.cat((tobs_n, tpe_n), dim=-1)
                        else:
                            t_c = tobs_n
                        reward[t, mask] += 0.99 * net.critic(t_c).flatten()
                    failures += int(fail.sum())
                    solver_errors += int(info["solver_error"].sum())
                    guard_stops += int(info["differential_stop"].sum())
                    stall_stops += int(info["stall_stop"].sum())
                    hip_tq_means.append(float(info["hip_torque_mean_nm"]))
                    hip_tq_maxs.append(float(info["hip_torque_max_nm"]))
                    vx_err_hist.append(float(info["vx_err"].mean()))
                    history.extend(zip(info["duration"].tolist(), info["return"].tolist(), info["timeout"].tolist()))

                last_obs_t = to_t(obs)
                last_obs_n = obs_rms.normalize(last_obs_t) if obs_rms is not None else last_obs_t
                if args.asymmetric_critic:
                    last_pe_t = to_t(priv[:, env.obs_dim : env.obs_dim + priv_extra_dim])
                    last_pe_n = priv_rms.normalize(last_pe_t) if priv_rms is not None else last_pe_t
                    last_c = torch.cat((last_obs_n, last_pe_n), dim=-1)
                else:
                    last_c = last_obs_n
                nextv = net.critic(last_c).squeeze(-1)
                carry = torch.zeros(n, device=device)
                adv = torch.empty_like(oldlog)
                for t in reversed(range(h)):
                    cont = (~done[t]).float()
                    delta = reward[t] + 0.99 * cont * nextv - values[t]
                    carry = delta + 0.99 * 0.95 * cont * carry
                    adv[t] = carry
                    nextv = values[t]
                value_target = (adv + values).flatten()
                old_values = values.flatten()
                adv_flat = adv.flatten()

            total = h * n
            x_obs = obuf.flatten(0, 1)
            x_crit = cbuf.flatten(0, 1)
            u = abuf.flatten(0, 1)
            lp0 = oldlog.flatten()
            x_pextra = pextra_buf.flatten(0, 1) if pextra_buf is not None else None

            # Store RAW rollout transitions into GPUReplayBuffer; normalize live when sampling
            if gpu_replay is not None and raw_obuf is not None and next_fbuf_raw is not None and raw_pextra_buf is not None:
                with torch.no_grad():
                    gpu_replay.add_batch(
                        raw_obuf.flatten(0, 1),
                        next_fbuf_raw.flatten(0, 1),
                        raw_pextra_buf.flatten(0, 1),
                        u.tanh(),
                        (~done).float().flatten(),
                    )

            adv_norm = (adv_flat - adv_flat.mean()) / (adv_flat.std(unbiased=False) + 1e-8)
            lvl = env.curriculum_level if params.curriculum else 4
            eff_ent_coef = 0.0040 if lvl <= 1 else (0.0030 if lvl == 2 else (0.0022 if lvl == 4 else args.ent_coef))
            eff_desired_kl = 0.010 if lvl <= 1 else (0.009 if lvl == 2 else args.desired_kl)
            half_mb = max(1, args.minibatch // 2) if sym_enabled else args.minibatch
            losses, kls, entropies = [], [], []
            for _ in range(args.epochs):
                order = torch.randperm(total, device=device)
                epoch_kls = []
                for ix in order.split(half_mb):
                    b = int(ix.shape[0])
                    if sym_enabled:
                        m_obs = sym.mirror_obs(x_obs[ix])
                        mb_obs = torch.cat((x_obs[ix], m_obs), dim=0)
                        if x_pextra is not None:
                            m_pe = sym.mirror_priv_extra(x_pextra[ix])
                            mb_pe = torch.cat((x_pextra[ix], m_pe), dim=0)
                        else:
                            m_pe = None
                            mb_pe = None
                        if args.asymmetric_critic and m_pe is not None:
                            mb_crit = torch.cat((x_crit[ix], torch.cat((m_obs, m_pe), dim=-1)), dim=0)
                        else:
                            mb_crit = torch.cat((x_crit[ix], m_obs), dim=0)
                        mb_u = torch.cat((u[ix], sym.mirror_act(u[ix])), dim=0)
                        mb_lp0 = torch.cat((lp0[ix], lp0[ix]), dim=0)
                        mb_vtarg = torch.cat((value_target[ix], value_target[ix]), dim=0)
                        mb_vold = torch.cat((old_values[ix], old_values[ix]), dim=0)
                        mb_adv = torch.cat((adv_norm[ix], adv_norm[ix]), dim=0)
                    else:
                        mb_obs = x_obs[ix]
                        mb_pe = x_pextra[ix] if x_pextra is not None else None
                        mb_crit = x_crit[ix]
                        mb_u = u[ix]
                        mb_lp0 = lp0[ix]
                        mb_vtarg = value_target[ix]
                        mb_vold = old_values[ix]
                        mb_adv = adv_norm[ix]

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        mean, logp, entropy, estimate = net.evaluate_actions(mb_obs, mb_crit, mb_u)
                        aux_p = torch.tensor(0.0, device=device)
                        if enc_priv_head is not None and net.encoder is not None and mb_pe is not None:
                            aux_p = nn.functional.smooth_l1_loss(enc_priv_head(net.encoder(mb_obs)).float(), mb_pe)
                    diff = logp - mb_lp0
                    ratio = diff.exp()
                    pol = -torch.minimum(ratio * mb_adv, ratio.clamp(0.8, 1.2) * mb_adv).mean()
                    if args.clip_value_loss:
                        v_clipped = mb_vold + (estimate - mb_vold).clamp(-args.value_clip_eps, args.value_clip_eps)
                        val = 0.5 * torch.maximum((estimate - mb_vtarg).square(), (v_clipped - mb_vtarg).square()).mean()
                    else:
                        val = 0.5 * (estimate - mb_vtarg).square().mean()
                    ent = entropy.mean()
                    sym_loss = torch.tensor(0.0, device=device)
                    if sym_enabled:
                        sym_loss = (
                            0.25 * nn.functional.mse_loss(mean[b:], sym.mirror_act(mean[:b]))
                            + 0.05 * (net.log_std - net.log_std[sym.act_idx]).square().mean()
                        )
                    loss = pol + 0.5 * val - eff_ent_coef * ent + 0.08 * aux_p + sym_loss

                    opt.zero_grad(set_to_none=True)
                    if enc_head_opt is not None:
                        enc_head_opt.zero_grad(set_to_none=True)
                    ppo_scaler.scale(loss).backward()
                    ppo_scaler.unscale_(opt)
                    if enc_head_opt is not None:
                        ppo_scaler.unscale_(enc_head_opt)
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    ppo_scaler.step(opt)
                    if enc_head_opt is not None:
                        ppo_scaler.step(enc_head_opt)
                    ppo_scaler.update()
                    if params.curriculum:
                        with torch.no_grad():
                            if env.curriculum_level <= 2:
                                net.log_std.data[:4].clamp_(min=math.log(0.15))
                                net.log_std.data[4:].clamp_(min=math.log(0.22))
                            else:
                                net.log_std.data[:4].clamp_(min=math.log(0.12))
                                net.log_std.data[4:].clamp_(min=math.log(0.18))

                    # Isolate KL measurement strictly to original [:b] transitions
                    kl_val = float(((ratio[:b] - 1.0) - diff[:b]).mean().detach())
                    losses.append(float(loss.detach()))
                    kls.append(kl_val)
                    epoch_kls.append(kl_val)
                    entropies.append(float(ent.detach()))

                mean_epoch_kl = float(np.mean(epoch_kls))
                if args.desired_kl > 0.0:
                    if mean_epoch_kl > eff_desired_kl * 2.0:
                        cur_lr = max(3e-5, cur_lr / 1.5)
                    elif 0.0 < mean_epoch_kl < eff_desired_kl * 0.5:
                        cur_lr = min(3e-4, cur_lr * 1.5)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                if mean_epoch_kl > max(0.025, 4.0 * max(0.005, eff_desired_kl)):
                    break

            aux_wm_loss = 0.0
            wm_warmup_active = (iteration - start_iter) < wm_warmup_iters
            if gpu_replay is not None and world_model is not None and wm_opt is not None and enc_aux_opt is not None:
                enc_lr = min(3e-5, 0.25 * cur_lr)
                for pg in enc_aux_opt.param_groups:
                    pg["lr"] = enc_lr
                if gpu_replay.size >= args.aux_batch:
                    wm_losses = []
                    for u_idx in range(args.aux_updates):
                        r_obs_raw, r_nf_raw, r_pe_raw, r_act, r_nd = gpu_replay.sample(args.aux_batch)
                        r_obs = obs_rms.normalize(r_obs_raw) if obs_rms is not None else r_obs_raw
                        r_nf = obs_rms.normalize_tail(r_nf_raw) if obs_rms is not None else r_nf_raw
                        r_pe = priv_rms.normalize(r_pe_raw) if priv_rms is not None else r_pe_raw
                        step_enc = (not wm_warmup_active) and (u_idx % 4 == 0)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            latent = net.encoder(r_obs) if step_enc else net.encoder(r_obs).detach()
                            pred_pe, pred_nf = world_model(latent, r_obs[:, -env.frame_dim :], r_act)
                            l_priv = nn.functional.smooth_l1_loss(pred_pe.float(), r_pe.float())
                            l_dyn = ((pred_nf.float() - r_nf.float()).square().mean(dim=-1) * r_nd).mean()
                            l_wm = l_priv + 0.5 * l_dyn
                        wm_opt.zero_grad(set_to_none=True)
                        if step_enc:
                            enc_aux_opt.zero_grad(set_to_none=True)
                        wm_scaler.scale(l_wm).backward()
                        wm_scaler.unscale_(wm_opt)
                        nn.utils.clip_grad_norm_(world_model.parameters(), 1.0)
                        if step_enc:
                            wm_scaler.unscale_(enc_aux_opt)
                            nn.utils.clip_grad_norm_(net.encoder.parameters(), 0.5)
                        wm_scaler.step(wm_opt)
                        if step_enc:
                            wm_scaler.step(enc_aux_opt)
                        wm_scaler.update()
                        wm_losses.append(float(l_wm.detach()))
                    aux_wm_loss = float(np.mean(wm_losses))

            step += total
            iteration += 1
            recent_succ = float(np.mean([e[2] for e in history])) if history else 0.0
            recent_vx_err = float(np.mean(vx_err_hist)) if vx_err_hist else 0.0
            if params.curriculum:
                if env.curriculum_level >= 3 and env.ctbc_ff_scale > 0.0:
                    env.set_ctbc_ff_scale(max(0.0, env.ctbc_ff_scale - 1.0 / 90.0))
                if env.curriculum_level >= 2 and len(history) >= 64:
                    if recent_succ >= 0.72 and (not vx_err_hist or recent_vx_err <= 0.30):
                        env.set_dr_scale(min(1.0, env.dr_scale + 0.025))
                    elif recent_succ < 0.42:
                        env.set_dr_scale(max(0.35, env.dr_scale - 0.015))
                vx_gate = 0.28 if env.curriculum_level <= 1 else 0.34
                demote_thr = 0.18
                if (
                    env.curriculum_level < 4
                    and len(history) >= 128
                    and (iteration - level_enter_iter) >= 16
                    and recent_succ >= args.curriculum_advance_frac
                    and (not vx_err_hist or recent_vx_err <= vx_gate)
                ):
                    next_lvl = env.curriculum_level + 1
                    env.set_curriculum_level(next_lvl)
                    if next_lvl == 1:
                        env.set_dr_scale(max(env.dr_scale, 0.15))
                    elif next_lvl == 2:
                        env.set_dr_scale(max(env.dr_scale, 0.35))
                    level_enter_iter = iteration
                    history.clear()
                    vx_err_hist.clear()
                elif (
                    env.curriculum_level >= 2
                    and len(history) >= 256
                    and (iteration - level_enter_iter) >= 40
                    and recent_succ < demote_thr
                ):
                    env.set_curriculum_level(env.curriculum_level - 1)
                    level_enter_iter = iteration
                    history.clear()
                    vx_err_hist.clear()

            vram_mib, gpu_util = query_gpu_telemetry(device)
            stats = {
                "update": iteration,
                "steps": step,
                "curriculum_level": env.curriculum_level,
                "dr_scale": round(float(env.dr_scale), 3),
                "ctbc_ff_scale": round(float(env.ctbc_ff_scale), 3),
                "gas_spring_force": float(params.gas_spring_force),
                "lr": round(cur_lr, 7),
                "eff_ent_coef": eff_ent_coef,
                "eff_desired_kl": eff_desired_kl,
                "loss": float(np.mean(losses)),
                "approx_kl": float(np.mean(kls)),
                "entropy": float(np.mean(entropies)),
                "sps": (step - start_steps) / max(0.001, time.perf_counter() - t0),
                "failures": failures,
                "solver_errors": solver_errors,
                "guard_stops": guard_stops,
                "stall_stops": stall_stops,
                "recent_success": recent_succ,
                "recent_vx_err": round(recent_vx_err, 4),
                "recent_return": float(np.mean([e[1] for e in history])) if history else 0.0,
                "hip_torque_mean_nm": round(float(np.mean(hip_tq_means)), 3),
                "hip_torque_max_nm": round(float(np.max(hip_tq_maxs)), 3),
                "aux_wm_loss": round(aux_wm_loss, 5),
                "wm_warmup": bool(wm_warmup_active),
                "replay_size": int(gpu_replay.size) if gpu_replay is not None else 0,
                "gpu_vram_mib": vram_mib,
                "gpu_util_pct": gpu_util,
                "sym_aug": sym_enabled,
                "amp_fp16": use_amp,
            }
            deadline_hit = bool(args.deadline_unix > 0.0 and time.time() >= args.deadline_unix)
            if iteration == 1 or iteration == start_iter + 1 or iteration % args.eval_every == 0 or step >= args.steps or deadline_hit:
                ev = evaluate(args.model, params, net, device, args, obs_rms)
                stats["evaluation"] = ev
                stats.update({k: v for k, v in ev.items() if k.startswith("eval_crouch_")})
                pz = ev.get("per_zone", {})
                s_sl = float(pz.get("slopes", {}).get("success_rate", ev["full_episode_fraction"]))
                s_st = float(pz.get("steps", {}).get("success_rate", ev["full_episode_fraction"]))
                score = (
                    ev["full_episode_fraction"] * 6.0
                    + 2.5 * s_sl
                    + 2.5 * s_st
                    + ev["return_mean"] * 0.01
                )
                if score > best:
                    best = score
                    write_checkpoint(args.out / "best.pt", net, opt, step, iteration, config, best, env.curriculum_level, obs_rms, priv_rms, world_model, wm_opt, env.dr_scale, env.ctbc_ff_scale)
                    wrap = ActorExportWrapper(copy.deepcopy(net).cpu(), obs_rms).eval()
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
                        export_onnx_safe(wrap, env.obs_dim, tmp_onnx)
                        os.replace(tmp_onnx, args.out / "actor_best.onnx")
                    except Exception:
                        pass
            write_checkpoint(args.out / "checkpoint.pt", net, opt, step, iteration, config, best, env.curriculum_level, obs_rms, priv_rms, world_model, wm_opt, env.dr_scale, env.ctbc_ff_scale)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)
            if deadline_hit:
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
