"""PPO for continuous hip and active head recovery. Entry point: train_recovery_v3.py."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

_PROC_T0 = time.time()
_STOP = {'flag': False, 'why': ''}

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from recovery_env_v3 import (
    ACT_DIM, FRAME_DIM,
    ACT_SYM_IDX,
    ACT_SYM_SIGN,
    PRIV_EXTRA_SYM_IDX,
    PRIV_EXTRA_SYM_SIGN,
    RecoveryBatch,
    RecoveryDynamics,
    build_obs_sym_mapping,
)


def _knots(text):
    pts = [tuple(float(x) for x in item.split(':')) for item in text.split(',') if item.strip()]
    pts.sort()
    return pts


def _interp(pts, x):
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / max(1e-12, x1 - x0)
    return pts[-1][1]


def gae_advantages(reward, values, done, last_value, gamma, lam):
    """reward/values/done: [h, n]; done = terminal or truncated (trace mask 0). Returns advantages [h, n].
    Bootstrap mask and trace mask are both (1 - done); truncations add gamma*V(last valid state) into reward beforehand."""
    nextv, carry = last_value, torch.zeros_like(last_value)
    adv = torch.empty_like(values)
    for t in reversed(range(values.shape[0])):
        cont = (~done[t]).float()
        delta = reward[t] + gamma * cont * nextv - values[t]
        carry = delta + gamma * lam * cont * carry
        adv[t] = carry
        nextv = values[t]
    return adv


def truncation_bootstrap(reward_t, mask, v_last, gamma):
    """Add gamma*V(last valid state) to the reward of truncated (not terminal) transitions."""
    reward_t[mask] += gamma * v_last
    return reward_t


def _on_signal(signum, _frame):
    _STOP['flag'] = True
    _STOP['why'] = f'signal {signum}'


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
    """GPU sagittal-plane reflection tensors for stacked obs, privileged features, and 8 actions."""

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
        frame_dim: int = FRAME_DIM,
        arch: str = "history_encoder",
        policy_std: float = 0.40,
        hip_init_std: float = 0.45,
        wheel_init_std: float = 0.55,
        head_init_std: float = 0.35,
        log_std_min: float = -3.5,
        log_std_max: float = 0.5,
    ):
        super().__init__()
        self.arch = arch
        self.frame_dim = frame_dim
        self.obs_dim = obs_dim
        self.latent_dim = 32
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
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
            nn.Linear(128, ACT_DIM),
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
            torch.tensor([math.log(hip_init_std)] * 4 + [math.log(wheel_init_std)] * 2 +
                         [math.log(head_init_std)] * 2, dtype=torch.float32)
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
        std = self.log_std.clamp(self.log_std_min, self.log_std_max).exp().float()
        dist = Normal(mean, std)
        raw = dist.rsample() if raw_action is None else raw_action.float()
        squashed = torch.tanh(raw)
        logp = (dist.log_prob(raw) - torch.log(1.0 - squashed.square() + 1e-6)).sum(-1)
        c_in = obs if critic_obs is None else critic_obs
        val = self.critic(c_in).squeeze(-1).float()
        return raw, logp, dist.entropy().sum(-1), val

    def evaluate_actions(self, obs: torch.Tensor, critic_obs: torch.Tensor | None, raw_action: torch.Tensor):
        mean = self.actor(self._actor_features(obs)).float()
        std = self.log_std.clamp(self.log_std_min, self.log_std_max).exp().float()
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
    env=None,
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
    if env is not None:
        payload['curriculum_state'] = env.curriculum_state()
        payload['torch_rng'] = torch.get_rng_state()
        payload['numpy_rng'] = np.random.get_state()
        if torch.cuda.is_available():
            payload['cuda_rng'] = torch.cuda.get_rng_state_all()
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def clamp_std(net, args):
    for group, channels in (('hip', slice(4)), ('wheel', slice(4, 6)), ('head', slice(6, 8))):
        net.log_std[channels].clamp_(min=math.log(getattr(args, group + '_std_floor')))


class SafetyStop(RuntimeError):
    pass


def checked_step(env, action, out, context, abort=True):
    bad = ~np.isfinite(action).all(1)
    result = None
    traces = []
    if not bad.any():
        result = env.step(action)
        info = result[-1]
        traces = info.get('guard_forensic_traces', [])
        for array in (*result[:3], *result[5:7], info['torques'], info['stand_blend_g']):
            bad |= ~np.isfinite(array.reshape(env.n, -1)).all(1)
        guard = info['differential_stop']
        solver = info['solver_error']
        if not (bad | guard | solver).any():
            return result
    else:
        guard = solver = np.zeros(env.n, bool)
    for i in np.flatnonzero(bad & ~(guard | solver)):
        traces.append(env.trace(i, nonfinite=True, action=action[i].tolist(),
                                history=env._history(i, env.ep_steps[i]) if env.ring else []))
    event = dict(context=context, guard_stops=int(guard.sum()), solver_errors=int(solver.sum()),
                 nonfinite=int(bad.sum()), guard_forensic_traces=traces)
    if out is not None:
        # Keep invalid values explicit and the trace readable by strict JSON parsers.
        atomic_json(out / 'guard_forensics.json',
                    json.loads(json.dumps(event), parse_constant=str))
    if abort or bad.any():
        raise SafetyStop('guard-or-solver-abort', event)
    return result


def rehearse_balance(args, params, net, rms, device, lr, alpha):
    from dataclasses import replace
    from contextlib import closing
    if not 0 < alpha <= 1:
        raise ValueError('Rehearsal requires an accepted assisted checkpoint')
    p = replace(params, stand_blend_alpha=alpha, stagger_init_age=0, guard_forensics=1)
    n = min(256, args.num_envs)
    samples = [[] for _ in range(n)]
    success = []
    with closing(RecoveryBatch(args.model, n, min(n, args.threads), args.seed + 8371, p)) as env, torch.no_grad():
        obs = env.observe()
        active = np.ones(n, bool)
        delayed = deque(maxlen=1 + p.action_delay_steps)
        for _ in range(env.max_steps):
            x = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if rms is not None:
                x = rms.normalize(x)
            teacher = net.actor_mean(x)
            action = teacher.tanh().masked_fill(~torch.isfinite(teacher), float('nan'))
            obs, _, _, done, trunc, _, _, info = checked_step(
                env, action.cpu().numpy(), args.out, dict(phase='rehearsal'))
            delayed.append((x, info['stand_blend_g']))
            if len(delayed) == delayed.maxlen:
                # Pair the command that reached the actuators with its originating observation.
                origin, gate = delayed[0]
                for i in np.flatnonzero(active & (gate >= args.distill_min_g)):
                    samples[i].append((origin[i], info['applied_command'][i, :6].copy()))
            for j, i in enumerate(np.flatnonzero(done | trunc)):
                if active[i] and info['success'][j] and samples[i]:
                    success.append(samples[i])
                active[i] = False
            if not active.any():
                break
    if len(success) < 2:
        return dict(accepted=False, reason='insufficient successful episodes', episodes=len(success))
    cut = max(1, len(success) // 5)
    def tensors(episodes):
        x, y = zip(*(pair for ep in episodes for pair in ep))
        return torch.stack(x).detach(), torch.as_tensor(np.asarray(y), device=device, dtype=torch.float32)
    x, y = tensors(success[cut:])
    vx, vy = tensors(success[:cut])
    snapshot = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        old = net.actor_mean(vx)
        std = net.log_std.clamp(net.log_std_min, net.log_std_max).exp()
    # Separate optimizer leaves PPO moments and likelihood buffers untouched.
    fit = torch.optim.Adam(net.parameters(), lr=lr)
    for ids in torch.randperm(len(x), device=device).split(args.minibatch):
        loss = nn.functional.mse_loss(net.act_deterministic(x[ids])[:, :6], y[ids])
        fit.zero_grad(set_to_none=True)
        loss.backward()
        fit.step()
    with torch.no_grad():
        new = net.actor_mean(vx)
        kl = float(.5 * ((new-old)/std).square().sum(1).mean())
        mse = float(nn.functional.mse_loss(new.tanh()[:, :6], vy))
    accepted = math.isfinite(kl) and math.isfinite(mse) and kl < args.distill_max_kl
    if not accepted:
        net.load_state_dict(snapshot)
    if not math.isfinite(kl + mse):
        raise SafetyStop('nonfinite rehearsal')
    return dict(accepted=accepted, epochs=1, train=len(x), validation=len(vx),
                validation_kl=kl, validation_mse=mse, teacher_alpha=alpha)


def main(args, evaluate):
    torch.set_num_threads(1)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_amp = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from train_recovery_v3 import resume_dynamics, panel, withdrawal_probe, withdrawal_review
    from recovery_env_v3 import POSES
    from dataclasses import replace
    ckpt = {}
    withdrawal = None
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        resume_dynamics(args, ckpt.get('config', {}))
        if args.profile == 'v6.3_360_head' and args.out.resolve() == args.resume.resolve().parent:
            raise ValueError('Use a separate output for each guarded pilot')
        if args.profile == 'v6.3_360_head' and not args.eval_only:
            parent = ckpt['config']
            if args.lane == 'A' and (args.gas_spring_force or parent.get('gas_spring_force')
                                     or parent.get('screened_donor')):
                raise ValueError('Use a separate screened B branch for force transfer')
            if args.lane == 'B' and not args.guard_screen_report:
                raise ValueError('Missing B screen report')
            old_alpha = parent['dynamics']['stand_blend_alpha']
            previous = parent.get('withdrawal')
            if previous and not previous['accepted']:
                if args.stand_blend_alpha != old_alpha or parent['gas_spring_force'] != args.gas_spring_force:
                    raise ValueError('Resume the accepted parent before changing assistance or force')
                withdrawal = copy.deepcopy(previous)
            elif args.stand_blend_alpha < old_alpha:
                if parent['gas_spring_force'] != args.gas_spring_force:
                    raise ValueError('Hold force fixed during withdrawal')
                if not ckpt.get('curriculum_state', {}).get('values', {}).get('pose5_stage', 0):
                    raise ValueError('Require two qualifying full panels before main-branch withdrawal')
                withdrawal = dict(alpha=args.stand_blend_alpha, parent_alpha=old_alpha,
                    parent=str(args.resume), accepted=False, streak=0, seeds=[],
                    start=int(ckpt['iteration']), retained=list(POSES[1:5]))
            if withdrawal:
                args.ladder_frozen = 1
                remaining = 40 - (int(ckpt['iteration']) - withdrawal['start'])
                if remaining <= 0:
                    raise ValueError('Withdrawal failed at 40 updates. Resume the accepted parent.')
                args.max_updates = min(args.max_updates or 20, 20, remaining)
        if args.guard_screen_report and not args.eval_only:
            screen = json.loads(args.guard_screen_report.read_text())
            digest = ckpt.get('config', {}).get('screened_donor') or hashlib.sha256(args.resume.read_bytes()).hexdigest()
            if (not screen.get('passed') or screen.get('checkpoint_sha256') != digest
                    or screen.get('frozen_updates') != 32 or len(screen.get('stress', ())) != 16
                    or any(screen.get(k, 1) for k in ('guard_stops', 'solver_errors', 'nonfinite'))
                    or any(screen.get('lateral', {}).get(k, 0) < 8 for k in ('left','right'))):
                raise ValueError('B training requires a passing screen for this donor')
    params = RecoveryDynamics(**{k: getattr(args, k) for k in asdict(RecoveryDynamics()).keys()})
    args.out.mkdir(parents=True, exist_ok=True)
    env = RecoveryBatch(args.model, args.num_envs, args.threads, seed=args.seed, tuning=params)
    critic_dim = env.priv_dim if args.asymmetric_critic else env.obs_dim
    priv_extra_dim = max(1, env.priv_dim - env.obs_dim)

    log_std_min = min(-3.5, math.log(max(1e-4, min(args.hip_std_floor, args.wheel_std_floor, args.head_std_floor))) - 0.5)
    net = ActorCritic(
        env.obs_dim, critic_dim, env.frame_dim, args.arch, args.initial_policy_std, args.hip_init_std, args.wheel_init_std,
        head_init_std=args.head_init_std, log_std_min=log_std_min,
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
        if params.curriculum:
            env.set_curriculum_level(int(ckpt.get("curriculum_level", 0)))
            env.dr_scale = float(ckpt.get("dr_scale", 0.))
        env.restore_curriculum(ckpt.get('curriculum_state'))
        if 'torch_rng' in ckpt:
            torch.set_rng_state(ckpt['torch_rng'].cpu())
            np.random.set_state(ckpt['numpy_rng'])
            if device.type == 'cuda' and 'cuda_rng' in ckpt:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng']])
        if (args.out / "best.pt").is_file():
            best = float(ckpt.get("best", -1e9))
        if args.resume_clamp_std:
            clamp_std(net, args)
    level_enter_iter = iteration

    if args.export_onnx is not None or args.export_torchscript is not None:
        wrap = ActorExportWrapper(copy.deepcopy(net).cpu(), obs_rms).eval()
        if args.export_onnx is not None:
            export_onnx_safe(wrap, env.obs_dim, args.export_onnx)
        if args.export_torchscript is not None:
            torch.jit.trace(wrap, torch.zeros(1, env.obs_dim)).save(str(args.export_torchscript))
        if args.eval_only:
            env.close()
            return

    config = {
        "env_version": env.environment_version,
        "screened_donor": digest if args.resume and args.guard_screen_report and not args.eval_only else None,
        "patch": env.environment_version,
        "model": str(args.model),
        "scene_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest()[:16],
        "total_mass_kg": round(env.mass, 6),
        "gas_spring_force": float(params.gas_spring_force),
        "hip_mid_delta_max": params.hip_mid_delta_max,
        "act_dim": env.act_dim,
        "priv_dim": env.priv_dim,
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
        "v3_flags": {k: str(v) for k, v in vars(args).items()},
    }

    try:
        if args.eval_only:
            stats = evaluate(args.model, params, net, device, args, obs_rms, env, iteration)
            atomic_json(args.out / "evaluation.json", stats)
            print(json.dumps(stats, indent=2), flush=True)
            return

        use_gpu_aux = device.type == "cuda" and net.encoder is not None and bool(args.aux_world_model)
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
                net.latent_dim, env.frame_dim, env.act_dim, priv_extra_dim, hidden_dim=2048, num_blocks=args.wm_blocks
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
            d_act = torch.zeros((wb, env.act_dim), device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                d_lat = net.encoder(d_obs)
                p_pred, f_pred = world_model(d_lat, d_obs[:, -env.frame_dim :], d_act)
                (p_pred.float().square().mean() + f_pred.float().square().mean()).backward()
            wm_opt.zero_grad(set_to_none=True)
            enc_aux_opt.zero_grad(set_to_none=True)
            net.zero_grad(set_to_none=True)
            del d_obs, d_act, d_lat, p_pred, f_pred
            torch.cuda.synchronize()

            bpe = GPUReplayBuffer.bytes_per_entry(env.obs_dim, env.frame_dim, priv_extra_dim, env.act_dim)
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
            gpu_replay = GPUReplayBuffer(cap, env.obs_dim, env.frame_dim, priv_extra_dim, env.act_dim, device)
            torch.cuda.synchronize()
            config["gpu_replay_capacity"] = cap
            config["gpu_vram_reserved_mib"] = round(torch.cuda.memory_reserved(device) / (1024.0 * 1024.0), 1)
            config["wm_loaded"] = wm_loaded
            config["wm_warmup_iters"] = wm_warmup_iters

        if withdrawal:
            config['withdrawal'] = withdrawal
            if 'probe' not in withdrawal:
                @torch.no_grad()
                def probe(alpha):
                    return {name: sum(r[1] for r in panel(args.model,
                            replace(params, stand_blend_alpha=alpha), net, device, obs_rms,
                            i, args.seed + 901 + i, 10, args.threads, out=args.out, collector=iteration))
                            for i, name in enumerate(POSES[:5])}
                parent_rates = probe(withdrawal['parent_alpha'])
                test = withdrawal_probe(parent_rates, probe(params.stand_blend_alpha), withdrawal['retained'])
                withdrawal['probe'] = test
                if not test['passed']:
                    half = (params.stand_blend_alpha + withdrawal['parent_alpha']) / 2
                    test['half_alpha'] = half
                    test['retry'] = withdrawal_probe(parent_rates, probe(half), withdrawal['retained'])
                    atomic_json(args.out / 'withdrawal_probe.json', test)
                    if test['retry']['passed'] or not args.distill_balance_epoch:
                        raise SafetyStop('withdrawal blocked, see withdrawal_probe.json')
                atomic_json(args.out / 'withdrawal_probe.json', test)
        if args.distill_balance_epoch:
            alpha = ckpt.get('config', {}).get('dynamics', {}).get('stand_blend_alpha', 0)
            config['rehearsal'] = rehearse_balance(args, params, net, obs_rms, device, cur_lr, alpha)
            atomic_json(args.out / 'rehearsal.json', config['rehearsal'])
            if withdrawal and not withdrawal['probe']['passed'] and not config['rehearsal']['accepted']:
                raise SafetyStop('rehearsal rejected, resume accepted parent')
        atomic_json(args.out / "run.json", config)
        print(json.dumps({"startup": config}, ensure_ascii=False), flush=True)
        obs = env.observe()
        priv = env.observe_privileged()
        history = deque(maxlen=512)
        vx_err_hist = deque(maxlen=512)
        t0 = time.perf_counter()
        start_steps = step
        start_iter = iteration
        target_steps = (start_steps + args.steps) if args.relative_steps else args.steps
        ent_mult, lr_scale, best_near = 1.0, 1.0, -1.0
        ent_knots = _knots(args.ent_knots) if args.ent_mode == "knots" else None
        lr_knots = _knots(args.lr_knots) if args.lr_mode == "knots" else None
        if lr_knots is not None:
            cur_lr = float(lr_knots[0][1])
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        elif args.lr_mode == "klcap":
            cur_lr = float(min(cur_lr, args.lr_cap_abs, args.lr_cap_mult * float(args.lr)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        for _sig in (signal.SIGINT, getattr(signal, "SIGTERM", signal.SIGINT)):
            try:
                signal.signal(_sig, _on_signal)
            except Exception:
                pass
        if getattr(env.params, "pb_gamma", args.gamma) != args.gamma:
            print(f"WARNING: reward gamma {env.params.pb_gamma} != PPO gamma {args.gamma}", flush=True)
        to_t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)

        while step < target_steps:
            h = min(args.horizon, math.ceil((target_steps - step) / env.n))
            n = env.n
            obuf = torch.empty((h, n, env.obs_dim), device=device)
            cbuf = torch.empty((h, n, critic_dim), device=device)
            abuf = torch.empty((h, n, env.act_dim), device=device)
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
            head_push_fracs, rate_pre_means, rate_app_means, latent_rate_means, stall_means, cast_err_maxs, blend_g_means = [], [], [], [], [], [], []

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
                    if not torch.isfinite(raw).all() or not torch.isfinite(logp).all() or not torch.isfinite(v).all():
                        act_np[~(torch.isfinite(raw).all(1) & torch.isfinite(logp) & torch.isfinite(v)).cpu().numpy()] = np.nan
                    obs, priv, r, fail, trunc, tobs, tpriv, info = checked_step(
                        env, act_np, args.out, dict(phase='rollout', collector_iteration=iteration,
                        step=step, t=t, normalized=obs_rms is not None), args.abort_on_guard_or_solver)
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
                        truncation_bootstrap(reward[t], mask, net.critic(t_c).flatten(), args.gamma)
                    failures += int(fail.sum() - info["success"].sum())
                    solver_errors += int(info["solver_error"].sum())
                    guard_stops += int(info["differential_stop"].sum())
                    stall_stops += int(info["stall_stop"].sum())
                    hip_tq_means.append(float(info["hip_torque_mean_nm"]))
                    hip_tq_maxs.append(float(info["hip_torque_max_nm"]))
                    if "head_push_contact" in info:
                        head_push_fracs.append(float(np.mean(info["head_push_contact"])))
                    if "rate_cost_pre" in info:
                        rate_pre_means.append(float(np.mean(info["rate_cost_pre"])))
                    if "rate_cost_applied" in info:
                        rate_app_means.append(float(np.mean(info["rate_cost_applied"])))
                    if "latent_rate_cost" in info:
                        latent_rate_means.append(float(np.mean(info["latent_rate_cost"])))
                    if "reward_cast_err" in info:
                        cast_err_maxs.append(float(np.max(np.abs(info["reward_cast_err"]))))
                    if "stand_blend_g" in info:
                        blend_g_means.append(float(np.mean(info["stand_blend_g"])))
                    if "stall_penalty" in info:
                        stall_means.append(float(np.mean(info["stall_penalty"])))
                    vx_err_hist.append(float(info["vx_err"].mean()))
                    history.extend(zip(info["duration"].tolist(), info["return"].tolist(), info["success"].tolist()))

                last_obs_t = to_t(obs)
                last_obs_n = obs_rms.normalize(last_obs_t) if obs_rms is not None else last_obs_t
                if args.asymmetric_critic:
                    last_pe_t = to_t(priv[:, env.obs_dim : env.obs_dim + priv_extra_dim])
                    last_pe_n = priv_rms.normalize(last_pe_t) if priv_rms is not None else last_pe_t
                    last_c = torch.cat((last_obs_n, last_pe_n), dim=-1)
                else:
                    last_c = last_obs_n
                nextv = net.critic(last_c).squeeze(-1)
                adv = gae_advantages(reward, values, done, nextv, args.gamma, args.gae_lambda)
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
            if args.ent_mode == "legacy":
                eff_ent_coef = 0.0040 if lvl <= 1 else (0.0030 if lvl == 2 else (0.0022 if lvl == 4 else args.ent_coef))
                eff_desired_kl = 0.010 if lvl <= 1 else (0.009 if lvl == 2 else args.desired_kl)
            else:
                k_new = iteration - start_iter
                if args.ent_mode == "knots":
                    ent_base = _interp(ent_knots, k_new)
                else:
                    ent_base = args.ent_start + (args.ent_end - args.ent_start) * min(1.0, k_new / max(1, args.ent_anneal_updates))
                if ent_mult > 1.0:
                    ent_base = max(ent_base, args.ent_raise_floor)
                eff_ent_coef = float(min(args.ent_cap, ent_base * ent_mult))
                eff_desired_kl = args.desired_kl
            half_mb = max(1, args.minibatch // 2) if sym_enabled else args.minibatch
            losses, kls, entropies, sat_fracs = [], [], [], []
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
                    mean_pen = torch.tensor(0.0, device=device)
                    if args.mean_reg > 0.0:
                        mean_pen = args.mean_reg * (mean.abs() - args.mean_reg_thr).clamp(min=0.0).square().mean()
                    loss = pol + 0.5 * val - eff_ent_coef * ent + 0.08 * aux_p + sym_loss + mean_pen

                    if not torch.isfinite(loss):
                        raise SafetyStop('nonfinite PPO loss')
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
                    with torch.no_grad():
                        clamp_std(net, args)

                    # Isolate KL measurement strictly to original [:b] transitions
                    kl_val = float(((ratio[:b] - 1.0) - diff[:b]).mean().detach())
                    losses.append(float(loss.detach()))
                    kls.append(kl_val)
                    epoch_kls.append(kl_val)
                    entropies.append(float(ent.detach()))
                    sat_fracs.append(float((mean.abs() > args.mean_reg_thr).float().mean().detach()))

                mean_epoch_kl = float(np.mean(epoch_kls))
                if args.lr_mode == "legacy":
                    if args.desired_kl > 0.0:
                        if mean_epoch_kl > eff_desired_kl * 2.0:
                            cur_lr = max(3e-5, cur_lr / 1.5)
                        elif 0.0 < mean_epoch_kl < eff_desired_kl * 0.5:
                            cur_lr = min(3e-4, cur_lr * 1.5)
                        for pg in opt.param_groups:
                            pg["lr"] = cur_lr
                else:
                    base_lr = _interp(lr_knots, iteration - start_iter) if lr_knots is not None else float(args.lr)
                    cap = min(args.lr_cap_abs, args.lr_cap_mult * float(args.lr)) if args.lr_mode == "klcap" else base_lr
                    if args.desired_kl > 0.0:
                        if mean_epoch_kl > eff_desired_kl * 2.0:
                            lr_scale = max(lr_scale / 1.5, 0.05)
                        elif 0.0 < mean_epoch_kl < eff_desired_kl * 0.5 and args.lr_auto_increase:
                            lr_scale = lr_scale * 1.5
                    lr_scale = min(lr_scale, cap / max(base_lr, 1e-12))
                    cur_lr = float(max(min(base_lr * lr_scale, cap), min(args.lr_min, base_lr)))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                kl_stop = args.kl_stop if args.kl_stop > 0 else max(0.025, 4.0 * max(0.005, eff_desired_kl))
                if not math.isfinite(mean_epoch_kl) or (args.abort_on_guard_or_solver and
                        np.mean(kls) >= min(.025, kl_stop)):
                    raise SafetyStop('update KL limit', float(np.mean(kls)))
                if mean_epoch_kl > kl_stop:
                    break

            if args.ent_mode != "legacy" and entropies:
                mean_ent = float(np.mean(entropies))
                if mean_ent > args.ent_hi:
                    ent_mult = max(args.ent_mult_min, ent_mult * 0.5)
                elif mean_ent < args.ent_lo:
                    ent_mult = min(float(args.ent_mult_max), ent_mult * args.ent_up)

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

            env_status = env.on_update(iteration - start_iter, recent_succ) if hasattr(env, "on_update") else {}
            now = time.time()
            if args.max_minutes > 0 and now - _PROC_T0 >= args.max_minutes * 60 - args.save_margin_s:
                _STOP.update(flag=True, why="max-minutes")
            if args.deadline_unix > 0 and now >= args.deadline_unix - args.save_margin_s:
                _STOP.update(flag=True, why="deadline")
            if args.max_updates > 0 and iteration - start_iter >= args.max_updates:
                _STOP.update(flag=True, why="max-updates")
            if getattr(args, "abort_on_guard_or_solver", 0) and (guard_stops > 0 or solver_errors > 0):
                _STOP.update(flag=True, why="guard-or-solver-abort")
            stop_now = bool(_STOP["flag"])
            vram_mib, gpu_util = query_gpu_telemetry(device)
            with torch.no_grad():
                std_now = net.log_std.clamp(net.log_std_min, net.log_std_max).exp()
                hip_std_mean = round(float(std_now[:4].mean().item()), 4)
                wheel_std_mean = round(float(std_now[4:6].mean().item()), 4)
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
                "hip_std_mean": hip_std_mean,
                "wheel_std_mean": wheel_std_mean,
                "head_std_mean": round(float(std_now[6:].mean().item()), 4),
                "action_stds": [round(float(x), 6) for x in std_now.tolist()],
                "sat_frac": round(float(np.mean(sat_fracs)) if sat_fracs else 0.0, 4),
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
                "head_push_contact_frac": round(float(np.mean(head_push_fracs)) if head_push_fracs else 0.0, 5),
                "rate_cost_pre_mean": round(float(np.mean(rate_pre_means)) if rate_pre_means else 0.0, 6),
                "rate_cost_applied_mean": round(float(np.mean(rate_app_means)) if rate_app_means else 0.0, 6),
                "latent_rate_cost_mean": round(float(np.mean(latent_rate_means)) if latent_rate_means else 0.0, 6),
                "reward_cast_err_max_abs": round(float(np.max(cast_err_maxs)) if cast_err_maxs else 0.0, 10),
                "stand_blend_g_mean": round(float(np.mean(blend_g_means)) if blend_g_means else 0.0, 5),
                "stall_cost_mean": round(float(np.mean(stall_means)) if stall_means else 0.0, 5),
                "aux_wm_loss": round(aux_wm_loss, 5),
                "wm_warmup": bool(wm_warmup_active),
                "replay_size": int(gpu_replay.size) if gpu_replay is not None else 0,
                "gpu_vram_mib": vram_mib,
                "gpu_util_pct": gpu_util,
                "sym_aug": sym_enabled,
                "amp_fp16": use_amp,
                "ent_mult": round(ent_mult, 4),
                "lr_scale": round(lr_scale, 4),
                "wall_min": round((now - _PROC_T0) / 60.0, 2),
                "stop_reason": _STOP["why"] if stop_now else "",
            }
            stats.update({"env_" + k: v for k, v in env_status.items()})
            review_due = ((iteration - start_iter) % args.eval_every == 0 if params.tilt_ladder_deg
                          else iteration == 1 or iteration == start_iter + 1 or iteration % args.eval_every == 0)
            if review_due or step >= target_steps or stop_now:
                ev = evaluate(args.model, params, net, device, args, obs_rms, env, iteration)
                stats["evaluation"] = ev
                if hasattr(env, "on_eval"):
                    stats["stage_name"] = env.on_eval(ev)
                if withdrawal and review_due:
                    withdrawal_review(withdrawal, ev)
                    stats['withdrawal'] = withdrawal
                    atomic_json(args.out / 'withdrawal_review.json', withdrawal)
                    if not withdrawal['accepted'] and iteration - withdrawal['start'] >= 40:
                        raise SafetyStop('withdrawal failed, resume accepted parent')
                if env.review:
                    stop_now = True
                    _STOP.update(flag=True, why='rung-review')
                    stats['stop_reason'] = _STOP['why']
                near_rate = float(ev["per_pose"]["near_upright"]["success_rate"]) if "per_pose" in ev else 0.0
                if args.select_mode == "fallen_first" and near_rate > best_near:
                    best_near = near_rate
                    write_checkpoint(args.out / "best_near.pt", net, opt, step, iteration, config, best, env.curriculum_level, obs_rms, priv_rms, world_model, wm_opt, env.dr_scale, env.ctbc_ff_scale, env)
                pz = ev.get("per_zone", {})
                s_sl = float(pz.get("slopes", {}).get("success_rate", ev["full_episode_fraction"]))
                s_st = float(pz.get("steps", {}).get("success_rate", ev["full_episode_fraction"]))
                score = (
                    ev["full_episode_fraction"] * 6.0
                    + 2.5 * s_sl
                    + 2.5 * s_st
                    + ev["return_mean"] * 0.01
                )
                if args.select_mode == "fallen_first":
                    rank_ret = float(ev.get("unshaped_return_mean", ev["return_mean"]))
                    score = 10.0 * float(ev.get("recovery_success_rate", 0.0)) + near_rate + 1e-4 * rank_ret
                if score > best:
                    best = score
                    write_checkpoint(args.out / "best.pt", net, opt, step, iteration, config, best, env.curriculum_level, obs_rms, priv_rms, world_model, wm_opt, env.dr_scale, env.ctbc_ff_scale, env)
                    wrap = ActorExportWrapper(copy.deepcopy(net).cpu(), obs_rms).eval()
                    dummy = torch.zeros((1, env.obs_dim), dtype=torch.float32)
                    try:
                        tmp_jit = args.out / ".tmp_actor_best.jit.pt"
                        traced = torch.jit.trace(wrap, dummy)
                        traced.save(str(tmp_jit))
                        os.replace(tmp_jit, args.out / "actor_best.jit.pt")
                    except Exception as exc:
                        print(f'Actor export failed: {exc}', file=sys.stderr)
                    try:
                        tmp_onnx = args.out / ".tmp_actor_best.onnx"
                        export_onnx_safe(wrap, env.obs_dim, tmp_onnx)
                        os.replace(tmp_onnx, args.out / "actor_best.onnx")
                    except Exception as exc:
                        print(f'Actor export failed: {exc}', file=sys.stderr)
            write_checkpoint(args.out / "checkpoint.pt", net, opt, step, iteration, config, best, env.curriculum_level, obs_rms, priv_rms, world_model, wm_opt, env.dr_scale, env.ctbc_ff_scale, env)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)
            if stop_now:
                print(f"STOP ({_STOP['why']}): final eval and checkpoint written", flush=True)
                break
    except SafetyStop as exc:
        atomic_json(args.out / 'stop.json', dict(reason=exc.args[0], iteration=iteration, step=step))
        raise SystemExit(exc.args[0]) from None
    finally:
        env.close()
