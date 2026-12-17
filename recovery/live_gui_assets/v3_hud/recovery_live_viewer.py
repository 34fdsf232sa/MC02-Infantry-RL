"""Unified low-priority CPU MuJoCo viewer + run scanner + live_stream.json producer."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("DISPLAY", ":99")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.pop("MUJOCO_GL", None)

import argparse
import collections
import contextlib
from dataclasses import fields
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

HKT = timezone(timedelta(hours=8))
POSE_CN = {
    "near_upright": "近直立",
    "front": "前倒",
    "back": "后倒",
    "left": "左倒",
    "right": "右倒",
    "inverted": "倒扣",
}
ZONE_CN = {
    "flat": "平地",
    "slopes": "斜坡",
    "steps": "台阶",
    "rough": "崎岖",
    "mixed": "综合",
}


class UnifiedRMS(nn.Module):
    """CPU running mean/variance normalizer matching both train_full_vehicle & train_recovery_v3."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))
        self.eps = eps
        self.clip = clip

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(self.var + self.eps)
        return torch.clamp((x.float() - self.mean) * inv, -self.clip, self.clip)


class UnifiedActorCritic(nn.Module):
    """Self-contained CPU inference model compatible with 6D full-vehicle and 8D 360-head checkpoints."""

    def __init__(self, obs_dim: int, critic_dim: int, frame_dim: int, act_dim: int, arch: str = "history_encoder"):
        super().__init__()
        self.arch = arch
        self.frame_dim = frame_dim
        self.obs_dim = obs_dim
        self.act_dim = act_dim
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
            nn.Linear(128, act_dim),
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
        self.log_std = nn.Parameter(torch.zeros(act_dim, dtype=torch.float32))

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            feat = obs
        else:
            feat = torch.cat((obs[:, -self.frame_dim :], self.encoder(obs)), dim=-1)
        return torch.tanh(self.actor(feat))


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def pid_start_ticks(pid: int) -> int | None:
    try:
        s = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rest = s[s.rindex(")") + 2 :].split()
        return int(rest[19])
    except Exception:
        return None


def _cmd_config_path(cmd: str, root: Path) -> Path | None:
    try:
        parts = shlex.split(cmd)
    except Exception:
        parts = cmd.split()
    for i, tok in enumerate(parts):
        if tok == "--config" and i + 1 < len(parts):
            cand = Path(parts[i + 1])
            if not cand.is_absolute():
                cand = (root / cand).resolve()
            return cand if cand.is_file() else None
        if tok.startswith("--config="):
            cand = Path(tok.split("=", 1)[1])
            if not cand.is_absolute():
                cand = (root / cand).resolve()
            return cand if cand.is_file() else None
    return None


def pid_is_alive(pid: int | None, expected_ticks: int | None = None, run_name: str = "", root: Path | None = None) -> bool:
    if not pid or pid <= 0:
        return False
    p = Path(f"/proc/{pid}/cmdline")
    if not p.is_file():
        return False
    try:
        cmd = p.read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
        if "train_" not in cmd:
            return False
        if expected_ticks is not None:
            actual_ticks = pid_start_ticks(pid)
            if actual_ticks is not None and actual_ticks != int(expected_ticks):
                return False
        elif run_name and run_name not in cmd:
            cfg_path = _cmd_config_path(cmd, root or Path("/root/recovery_20261216"))
            cfg = read_json(cfg_path) if cfg_path else None
            out_name = Path(str(cfg.get("out", ""))).name if isinstance(cfg, dict) else ""
            if out_name != run_name:
                return False
        return True
    except Exception:
        return False


def tail_metrics(path: Path, max_bytes: int = 400_000):
    if not path.is_file():
        return []
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - max_bytes))
            raw = f.read().decode("utf-8", "ignore")
        lines = raw.splitlines()
        if n > max_bytes and lines:
            lines = lines[1:]
        rows = []
        for line in lines:
            line = line.strip()
            if line.startswith("{"):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return rows
    except Exception:
        return []


def query_nvidia_smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            timeout=1.5,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_name": first[0].strip(),
            "gpu_util_pct": float(first[1]),
            "gpu_mem_used_mb": float(first[2]),
            "gpu_mem_total_mb": float(first[3]),
        }
    except Exception:
        return {}


def resolve_xml(root: Path, run_dir: Path, rj: dict) -> Path:
    raw = rj.get("model")
    if raw:
        raw_p = Path(str(raw))
        cands = []
        if raw_p.is_absolute():
            cands.append(raw_p)
        for base in (root, root / "recovery/next_boot", root / "recovery/training", run_dir, root / "recovery"):
            cands.append((base / str(raw)).resolve())
        cands.append((root / "recovery/urdf_reexport" / raw_p.name).resolve())
        for cand in cands:
            if cand.is_file():
                return cand
    force = float(rj.get("gas_spring_force", 0.0) or 0.0)
    if rj.get("obs_dim") == 145 or rj.get("frame_dim") == 29:
        cand = root / "recovery/urdf_reexport/recovery_0N_springless_v3.xml"
        if cand.is_file():
            return cand
    if rj.get("act_dim") == 8 or rj.get("obs_dim") == 185 or "360_head" in str(rj.get("env_version", "")):
        name = "recovery_250N_v4_360_head.xml" if force > 0 else "recovery_0N_v4_360_head.xml"
        cand = root / "recovery/urdf_reexport" / name
        if cand.is_file():
            return cand
    name = "recovery_250N.xml" if force > 0 else "recovery_0N.xml"
    return root / "recovery/simulation" / name


def resolve_mesh_rel(root: Path, jupyter_root: Path, xml_path: Path, is_zone: bool, run_dir: Path) -> str:
    if xml_path.is_file():
        try:
            comp = ET.parse(xml_path).getroot().find("compiler")
            meshdir = comp.get("meshdir") if comp is not None else None
            if meshdir:
                cand = (xml_path.parent / meshdir).resolve()
                if cand.is_dir():
                    return cand.relative_to(jupyter_root).as_posix() + "/"
        except Exception:
            pass
    for fallback in (
        root / "recovery/urdf_reexport/meshes_v4",
        root / "recovery/urdf_reexport/meshes",
        root / "recovery/meshes",
    ):
        if fallback.is_dir():
            try:
                return fallback.relative_to(jupyter_root).as_posix() + "/"
            except ValueError:
                pass
    if is_zone:
        try:
            mesh_dir = run_dir.parents[1] / "meshes_visual"
            if mesh_dir.is_dir():
                return mesh_dir.relative_to(jupyter_root).as_posix() + "/"
        except Exception:
            pass
    return "recovery_20261216/recovery/meshes/"


def detect_stack(run_name: str, rj: dict, ev: dict | None) -> tuple[str, str]:
    env_ver = str(rj.get("env_version") or "").lower()
    patch = str(rj.get("patch") or "").lower()
    model_s = str(rj.get("model") or "").lower()
    rname = run_name.lower()
    is_zone_ev = isinstance(ev, dict) and bool(ev.get("per_zone")) and not ev.get("per_pose")
    is_pose_ev = isinstance(ev, dict) and bool(ev.get("per_pose"))
    is_v3 = (
        rj.get("act_dim") == 8
        or rj.get("obs_dim") == 185
        or rj.get("frame_dim") == 37
        or "360_head" in env_ver
        or "v6" in patch
        or "v6" in rname
    )
    if is_zone_ev:
        return "full_vehicle", "zone"
    if is_pose_ev:
        return ("recovery_v3" if is_v3 else "recovery_v2"), "pose"
    if "springless" in env_ver or "springless" in model_s or "v4_20guide" in patch or "stand_flat" in rname or "full_vehicle" in rname:
        return "full_vehicle", "zone"
    if is_v3:
        return "recovery_v3", "pose"
    if "recovery" in env_ver or "recovery" in patch or "getup" in rname:
        return "recovery_v2", "pose"
    if rj.get("obs_dim") == 145 or rj.get("frame_dim") == 29:
        return "full_vehicle", "zone"
    return "recovery_v2", "pose"


def scan_runs(root: Path, jupyter_root: Path):
    candidates = []
    for base in (root / "recovery/results", root / "recovery/runs", root / "balance_full_vehicle_description/runs"):
        if base.is_dir():
            candidates.extend(sorted(p for p in base.iterdir() if p.is_dir()))
    for task_dir in sorted(jupyter_root.glob("balance_task_*")):
        runs_dir = task_dir / "balance_full_vehicle_description/runs"
        if runs_dir.is_dir():
            candidates.extend(sorted(p for p in runs_dir.iterdir() if p.is_dir()))

    now = time.time()
    out = []
    seen = set()
    for d in candidates:
        rd = d.resolve()
        if rd in seen:
            continue
        seen.add(rd)
        rj_path = d / "run.json"
        mj_path = d / "metrics.jsonl"
        if not rj_path.is_file() and not mj_path.is_file():
            continue
        try:
            rel_metrics = mj_path.relative_to(jupyter_root).as_posix()
        except ValueError:
            continue

        has_metrics = mj_path.is_file() and mj_path.stat().st_size > 0
        has_ckpt = any((d / name).is_file() for name in ("best.pt", "checkpoint.pt", "actor_best.jit.pt"))

        rj = read_json(rj_path) or {}
        dl = read_json(d / "deadline.json") or {}
        ev_file = read_json(d / "recovery_evaluation.json")
        rows = tail_metrics(mj_path, max_bytes=260_000) if has_metrics else []
        last_row = rows[-1] if rows else {}
        last_ev_row = None
        for r in reversed(rows):
            if isinstance(r.get("evaluation"), dict):
                last_ev_row = r
                break

        ev = ev_file if isinstance(ev_file, dict) else (last_ev_row.get("evaluation") if last_ev_row else None)
        stack, task_kind = detect_stack(d.name, rj, ev)
        is_zone = task_kind == "zone"

        pid = dl.get("pid")
        expected_ticks = dl.get("start_ticks")
        if pid is None and (d / "training.pid").is_file():
            try:
                pid = int((d / "training.pid").read_text().strip())
            except Exception:
                pid = None
        alive = pid_is_alive(pid, expected_ticks=expected_ticks, run_name=d.name, root=root)
        try:
            mtime = mj_path.stat().st_mtime if has_metrics else rj_path.stat().st_mtime
        except Exception:
            mtime = 0.0

        stop_reason = last_row.get("stop_reason") or ""
        if "aborted" in d.name.lower():
            status = "aborted"
        elif alive or (has_metrics and mtime > 0 and now - mtime < 180 and not stop_reason):
            status = "live"
        else:
            status = "done"

        force = rj.get("gas_spring_force", last_row.get("gas_spring_force"))
        force_n = int(round(float(force))) if force is not None else None
        patch_short = (
            "v3"
            if "_v3" in d.name and stack == "recovery_v2"
            else str(rj.get("patch") or rj.get("env_version") or ("v6" if stack == "recovery_v3" else "v3")).replace("recovery_4310_4438_", "")
        )
        if "aborted" in d.name.lower():
            variant_label = f"{patch_short} · 已中止"
        elif stack == "full_vehicle":
            crouch_p = float((rj.get("dynamics") or {}).get("crouch_start_prob", 0.0) or 0.0)
            mode_cn = "蹲起+平地" if crouch_p > 0 else "平地行走"
            variant_label = f"Route1 · {force_n or 0}N {mode_cn}"
        elif force_n is not None and task_kind == "pose":
            variant_label = f"{patch_short} · {force_n}N {'气弹簧' if force_n > 0 else '无气弹簧'}"
        else:
            variant_label = patch_short

        cfg_steps = None
        if alive and pid:
            try:
                cmd_s = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
                cfg_p = _cmd_config_path(cmd_s, root)
                if cfg_p:
                    cfg_d = read_json(cfg_p) or {}
                    cfg_steps = cfg_d.get("steps")
            except Exception:
                pass
        v2f = rj.get("v2_flags") or {}
        default_steps = 30_000_000 if is_zone else (90_000_000 if stack == "recovery_v3" else 60_000_000)
        target_steps = int(float(cfg_steps or v2f.get("steps") or rj.get("steps") or default_steps))
        stop_ts = dl.get("trainer_stop_unix") or dl.get("deadline_unix")
        shutdown_at = datetime.fromtimestamp(float(stop_ts), HKT).strftime("%H:%M") if stop_ts else None

        xml_path = resolve_xml(root, d, rj)
        mesh_rel = resolve_mesh_rel(root, jupyter_root, xml_path, is_zone, d)

        eval_crouch_sr = None
        eval_crouch_h = None
        eval_stagger_cm = None
        if isinstance(ev, dict):
            eval_crouch_sr = ev.get("eval_crouch_success_rate")
            eval_crouch_h = ev.get("eval_crouch_end_h_mean")
            eval_stagger_cm = ev.get("eval_wheel_stagger_mean_cm")
        if eval_crouch_sr is None:
            eval_crouch_sr = last_row.get("eval_crouch_success_rate")
        if eval_crouch_h is None:
            eval_crouch_h = last_row.get("eval_crouch_end_h_mean")
        if eval_stagger_cm is None:
            eval_stagger_cm = last_row.get("eval_wheel_stagger_mean_cm")

        out.append({
            "id": rel_metrics,
            "name": d.name,
            "path": str(d),
            "status": status,
            "stack": stack,
            "task_kind": task_kind,
            "has_metrics": has_metrics,
            "has_ckpt": has_ckpt,
            "force_n": force_n,
            "variant": patch_short,
            "variant_label": variant_label,
            "metrics_rel": rel_metrics,
            "mesh_rel": mesh_rel,
            "target_steps": target_steps,
            "shutdown_at": shutdown_at,
            "update": last_row.get("update"),
            "steps": last_row.get("steps"),
            "recent_return": last_row.get("recent_return"),
            "recent_success": last_row.get("recent_success"),
            "eval_return_mean": ev.get("return_mean") if isinstance(ev, dict) else None,
            "eval_full_rate": ev.get("full_episode_fraction") if isinstance(ev, dict) else None,
            "recovery_success_rate": ev.get("recovery_success_rate") if isinstance(ev, dict) else None,
            "eval_crouch_success_rate": eval_crouch_sr,
            "eval_crouch_end_h_mean": eval_crouch_h,
            "eval_wheel_stagger_mean_cm": eval_stagger_cm,
            "wall_min": last_row.get("wall_min"),
            "mtime": round(mtime, 3),
        })

    rank = {"live": 0, "done": 1, "aborted": 2}
    out.sort(key=lambda r: (rank.get(r["status"], 9), 0 if (r["has_metrics"] and r["has_ckpt"]) else 1, -r["mtime"]))
    return out


def publish_run_index(assets_dir: Path, runs: list, active_run: dict | None, extra_hud_dir: Path | None):
    active_id = active_run["id"] if active_run else (runs[0]["id"] if runs else None)
    idx_payload = {"updated_at": time.time(), "active_id": active_id, "runs": runs}
    atomic_write_json(assets_dir / "runs_index.json", idx_payload)

    if active_run:
        hud_cfg = {
            "activeRun": active_run["name"],
            "metricsRel": active_run["metrics_rel"],
            "meshRel": active_run["mesh_rel"],
            "runsIndexRel": "live_gui_assets/runs_index.json",
            "targetSteps": active_run["target_steps"],
            "shutdownAt": active_run["shutdown_at"] if active_run["status"] == "live" else None,
            "variantLabel": active_run["variant_label"],
            "viewMode": "native",
        }
        atomic_write_json(assets_dir / "hud_config.json", hud_cfg)
        if not (assets_dir / "arena_terrain.json").is_file():
            atomic_write_json(assets_dir / "arena_terrain.json", {"boxes": [], "hfields": []})
        if extra_hud_dir and extra_hud_dir.is_dir():
            atomic_write_json(extra_hud_dir / "runs_index.json", idx_payload)
            atomic_write_json(extra_hud_dir / "hud_config.json", hud_cfg)


def pick_active_run(root: Path, jupyter_root: Path, pinned: str):
    runs = scan_runs(root, jupyter_root)
    if not runs:
        return None, runs
    if pinned:
        for r in runs:
            if r["path"] == pinned or r["name"] == pinned:
                return r, runs
    for r in runs:
        if r["status"] == "live" and r["has_ckpt"]:
            return r, runs
    for r in runs:
        if r["status"] == "live":
            return r, runs
    for r in runs:
        if r["status"] != "aborted" and r["has_metrics"] and r["has_ckpt"]:
            return r, runs
    for r in runs:
        if r["has_metrics"] and r["has_ckpt"]:
            return r, runs
    return runs[0], runs


def build_full_vehicle_dynamics(FullVehicleDynamics, rj: dict):
    dyn = dict(rj.get("dynamics") or {})
    valid = {f.name for f in fields(FullVehicleDynamics)}
    kw = {k: v for k, v in dyn.items() if k in valid}
    if "gas_spring_force" in rj and "gas_spring_force" not in kw:
        kw["gas_spring_force"] = float(rj["gas_spring_force"])
    defaults = FullVehicleDynamics()
    for k in (
        "motor_strength_rand", "pd_rand", "payload_mass_rand",
        "com_offset_rand", "hip_zero_rand", "tilt_noise", "push_impulse",
        "obs_noise_gyro", "obs_noise_up", "obs_noise_joint", "obs_noise_vel",
        "obs_delay_steps", "action_delay_steps",
    ):
        if k in valid:
            kw[k] = 0.0 if isinstance(getattr(defaults, k), float) else 0
    crouch_prob = float(dyn.get("crouch_start_prob", 0.0) or 0.0)
    kw.update(
        curriculum=0,
        delay_jitter=0,
        initial_level=4,
        scenes=str(dyn.get("scenes") or "flat"),
        crouch_start_prob=0.5 if crouch_prob > 0.0 else 0.0,
    )
    return FullVehicleDynamics(**{k: v for k, v in kw.items() if k in valid})


def build_recovery_dynamics(RecoveryDynamics, rj: dict):
    dyn = dict(rj.get("dynamics") or {})
    valid = {f.name for f in fields(RecoveryDynamics)}
    kw = {k: v for k, v in dyn.items() if k in valid}
    if "gas_spring_force" in rj and "gas_spring_force" not in kw:
        kw["gas_spring_force"] = float(rj["gas_spring_force"])
    defaults = RecoveryDynamics()
    for k in (
        "motor_strength_rand", "pd_rand", "payload_mass_rand",
        "com_offset_rand", "hip_zero_rand", "tilt_noise", "push_impulse",
        "obs_noise_gyro", "obs_noise_up", "obs_noise_joint", "obs_noise_vel",
        "obs_delay_steps", "action_delay_steps", "stall_fail_s",
        "gimbal_rand_yaw", "gimbal_rand_pitch",
    ):
        if k in valid:
            kw[k] = 0.0 if isinstance(getattr(defaults, k), float) else 0
    overrides = dict(
        curriculum=0,
        cur_adaptive=0,
        stage_sampling=0,
        delay_jitter=0,
        recovery_eval=1,
        initial_level=4,
        recovery_pose=0,
        pose5_stage_gate=0,
        pose_reset_probs="",
        tilt_ladder_deg="",
        ladder_init_rung=0,
        ladder_rehearsal="",
        ladder_frozen=0,
        guard_forensics=0,
        eval_tilt_deg=0.0,
        eval_legacy_bin=-1,
    )
    for k, v in overrides.items():
        if k in valid:
            kw[k] = v
    return RecoveryDynamics(**kw)


def read_weight_mode(assets_dir: Path, cli_mode: str) -> str:
    cfg = read_json(assets_dir / "viewer_config.json")
    if isinstance(cfg, dict) and cfg.get("weights") in ("latest", "best"):
        return cfg["weights"]
    return cli_mode


def infer_model_dims(sd: dict, env, rj: dict) -> tuple[int, int, int, int, str]:
    arch = str(rj.get("arch") or ("history_encoder" if "encoder.0.weight" in sd else "mlp"))
    obs_dim = int(sd["encoder.0.weight"].shape[1]) if "encoder.0.weight" in sd else int(rj.get("obs_dim") or env.obs_dim)
    act_dim = int(sd["actor.6.weight"].shape[0]) if "actor.6.weight" in sd else int(rj.get("act_dim") or getattr(env, "act_dim", 6))
    critic_dim = int(sd["critic.0.weight"].shape[1]) if "critic.0.weight" in sd else int(rj.get("critic_dim") or env.priv_dim)
    frame_dim = int(rj.get("frame_dim") or env.frame_dim)
    return obs_dim, critic_dim, frame_dim, act_dim, arch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/recovery_20261216")
    p.add_argument("--jupyter-root", default="/root")
    p.add_argument("--assets", default="/root/live_gui_assets")
    p.add_argument("--run", default="")
    p.add_argument("--weights", choices=("latest", "best"), default="latest")
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()

    root = Path(args.root)
    jupyter_root = Path(args.jupyter_root)
    assets_dir = Path(args.assets)
    extra_hud_dir = root / "recovery/live_gui_hud"

    for extra_p in (
        root / "recovery/next_boot",
        root / "recovery/training",
        root / "balance_full_vehicle_description/training",
    ):
        if extra_p.is_dir() and str(extra_p) not in sys.path:
            sys.path.insert(0, str(extra_p))

    active_run, all_runs = pick_active_run(root, jupyter_root, args.run)
    publish_run_index(assets_dir, all_runs, active_run, extra_hud_dir)
    if active_run is None:
        print("No recovery/training runs found yet; waiting...", flush=True)
        time.sleep(3)
        return 3

    run_dir = Path(active_run["path"])
    rj = read_json(run_dir / "run.json") or {}
    stack = active_run["stack"]
    xml_path = resolve_xml(root, run_dir, rj)

    env = None
    poses_list = None
    if stack == "full_vehicle":
        from full_vehicle_env import ALL_ZONES, FullVehicleBalanceBatch, FullVehicleDynamics

        tuning = build_full_vehicle_dynamics(FullVehicleDynamics, rj)
        env = FullVehicleBalanceBatch(xml_path, 1, 1, seed=2028, tuning=tuning)
    else:
        if stack == "recovery_v3" and (root / "recovery/next_boot/recovery_env_v3.py").is_file():
            from recovery_env_v3 import POSES, RecoveryBatch, RecoveryDynamics
        elif (root / "recovery/next_boot/recovery_env_v2.py").is_file():
            from recovery_env_v2 import POSES, RecoveryBatch, RecoveryDynamics
        else:
            from recovery_env import POSES, RecoveryBatch, RecoveryDynamics

        poses_list = POSES
        tuning = build_recovery_dynamics(RecoveryDynamics, rj)
        env = RecoveryBatch(xml_path, 1, 1, seed=2028, tuning=tuning)

    default_act_dim = int(rj.get("act_dim") or getattr(env, "act_dim", 8 if stack != "full_vehicle" else 6))
    default_critic_dim = int(rj.get("critic_dim") or env.priv_dim)
    default_arch = str(rj.get("arch") or "history_encoder")
    policy_holder = {
        "net": UnifiedActorCritic(env.obs_dim, default_critic_dim, env.frame_dim, default_act_dim, default_arch),
        "rms": UnifiedRMS(env.obs_dim) if rj.get("obs_norm", True) else None,
        "jit": None,
        "mtime": 0.0,
        "src": "init",
        "step": 0,
        "err": "",
    }
    policy_holder["net"].eval()
    if policy_holder["rms"] is not None:
        policy_holder["rms"].eval()

    def reload_weights():
        mode = read_weight_mode(assets_dir, args.weights)
        order = ("best.pt", "checkpoint.pt", "actor_best.jit.pt") if mode == "best" else ("checkpoint.pt", "best.pt", "actor_best.jit.pt")
        cand = next((run_dir / name for name in order if (run_dir / name).is_file()), None)
        if cand is None:
            return
        try:
            st = cand.stat()
            if st.st_mtime <= policy_holder["mtime"] and policy_holder["src"] == cand.name:
                return
            if cand.name == "actor_best.jit.pt":
                jit_m = torch.jit.load(str(cand), map_location="cpu")
                jit_m.eval()
                policy_holder.update(jit=jit_m, mtime=st.st_mtime, src=cand.name, err="")
                return
            snap = torch.load(cand, map_location="cpu", weights_only=False)
            sd = snap["model"]
            obs_dim, critic_dim, frame_dim, act_dim, arch = infer_model_dims(sd, env, rj)
            net = policy_holder["net"]
            if (net.obs_dim, net.act_dim, net.frame_dim, net.arch) != (obs_dim, act_dim, frame_dim, arch) or net.critic[0].in_features != critic_dim:
                net = UnifiedActorCritic(obs_dim, critic_dim, frame_dim, act_dim, arch)
                net.eval()
                policy_holder["net"] = net
            net.load_state_dict(sd)
            if snap.get("obs_rms") is not None:
                rms = policy_holder["rms"]
                if rms is None or rms.mean.shape[0] != obs_dim:
                    rms = UnifiedRMS(obs_dim)
                    rms.eval()
                    policy_holder["rms"] = rms
                rms.load_state_dict(snap["obs_rms"])
            else:
                policy_holder["rms"] = None
            policy_holder.update(jit=None, mtime=st.st_mtime, src=cand.name, step=int(snap.get("step", 0)), err="")
        except Exception as exc:
            policy_holder["err"] = repr(exc)

    reload_weights()

    # Load full visual CAD model (1 copy, CPU-only) so meshes render in Native MuJoCo
    try:
        m_viz = mj.MjModel.from_xml_path(str(xml_path))
    except Exception:
        m_viz = env.m
    d_viz = mj.MjData(m_viz)
    has_visual_meshes = any(
        int(m_viz.geom_group[g]) == 0 and int(m_viz.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH)
        for g in range(m_viz.ngeom)
    )
    body_names = [m_viz.body(b).name for b in range(1, m_viz.nbody)]
    lw_body = mj.mj_name2id(m_viz, mj.mjtObj.mjOBJ_BODY, "left_wheel")
    rw_body = mj.mj_name2id(m_viz, mj.mjtObj.mjOBJ_BODY, "right_wheel")

    pose_idx = 0
    pose_stats = {name: [0, 0] for name in (poses_list or ())}
    walk_stats = {"success": 0, "episodes": 0, "crouch_success": 0, "crouch_episodes": 0}

    def set_pose(idx: int):
        if stack != "full_vehicle":
            env.params.recovery_pose = idx
        env.reset(np.array([0]))

    set_pose(0)
    obs = env.observe()
    d_viz.qpos[:] = env.q[0]
    d_viz.qvel[:] = env.v[0]
    mj.mj_forward(m_viz, d_viz)

    frames = collections.deque(maxlen=25)
    seq = 0
    ep_id = 1
    last_torques = [0.0] * 6
    frame_dt = 1.0 / max(1.0, args.fps)
    sub_steps = max(1, round(frame_dt / env.dt))
    gpu_cache = query_nvidia_smi()
    last_slow_tick = 0.0
    last_stream_write = 0.0

    viewer_ctx = contextlib.nullcontext()
    if not args.headless:
        try:
            viewer_ctx = mj.viewer.launch_passive(m_viz, d_viz, show_left_ui=False, show_right_ui=False)
        except Exception as exc:
            print(f"Passive viewer unavailable ({exc}); continuing headless for 3D CAD + charts", flush=True)
            viewer_ctx = contextlib.nullcontext()

    print(
        f"Viewer active: run={run_dir.name} stack={stack} xml={xml_path.name} "
        f"weights={policy_holder['src']} headless={args.headless or isinstance(viewer_ctx, contextlib.nullcontext)}",
        flush=True,
    )

    with viewer_ctx as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = env.base_body
                viewer.cam.distance = 2.15 if stack == "full_vehicle" else 2.35
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -18.0
                viewer.opt.geomgroup[0] = 1
                viewer.opt.geomgroup[1] = 1
                viewer.opt.geomgroup[2] = 1
                viewer.opt.geomgroup[3] = 0 if has_visual_meshes else 1
                if m_viz.ntendon > 0:
                    viewer.opt.tendongroup[0] = 1
                    viewer.opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = 1
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
                viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 1

        try:
            while viewer is None or viewer.is_running():
                t0 = time.monotonic()
                now = time.time()

                if t0 - last_slow_tick >= 5.0:
                    last_slow_tick = t0
                    new_active, new_runs = pick_active_run(root, jupyter_root, args.run)
                    publish_run_index(assets_dir, new_runs, new_active, extra_hud_dir)
                    if not args.run and new_active and new_active["path"] != str(run_dir):
                        print(f"Active run switched {run_dir.name} -> {new_active['name']}; exiting for clean restart", flush=True)
                        return 3
                    reload_weights()
                    gpu_cache = query_nvidia_smi() or gpu_cache

                for _ in range(sub_steps):
                    with torch.no_grad():
                        inp = torch.as_tensor(obs, dtype=torch.float32)
                        if policy_holder["jit"] is not None:
                            act = policy_holder["jit"](inp).numpy()
                        else:
                            if policy_holder["rms"] is not None:
                                inp = policy_holder["rms"].normalize(inp)
                            act = policy_holder["net"].act_deterministic(inp).numpy()
                    obs, _, _, term, trunc, _, _, info = env.step(act)
                    if isinstance(info, dict) and "torques" in info and len(info["torques"]):
                        last_torques = [round(float(x), 3) for x in info["torques"][0, :6]]
                    elif isinstance(info, dict) and "motor_torque" in info and len(info["motor_torque"]):
                        last_torques = [round(float(x), 3) for x in info["motor_torque"][0, :6]]
                    else:
                        last_torques = [round(float(x), 3) for x in env.controls[0, -1, env.chassis_act]]
                    if bool(term[0] or trunc[0]):
                        if stack == "full_vehicle":
                            ok = bool(info["timeout"][0]) if len(info.get("timeout", [])) else False
                            walk_stats["success"] += int(ok)
                            walk_stats["episodes"] += 1
                            if len(info.get("crouch_done", [])) and bool(info["crouch_done"][0]):
                                walk_stats["crouch_episodes"] += 1
                                walk_stats["crouch_success"] += int(bool(info["crouch_success"][0]))
                            ep_id += 1
                            set_pose(0)
                        else:
                            ok = bool(info["success"][0]) if len(info.get("success", [])) else False
                            pose_stats[poses_list[pose_idx]][0] += int(ok)
                            pose_stats[poses_list[pose_idx]][1] += 1
                            pose_idx = (pose_idx + 1) % len(poses_list)
                            ep_id += 1
                            set_pose(pose_idx)
                        obs = env.observe()
                        break

                d_viz.qpos[:] = env.q[0]
                d_viz.qvel[:] = env.v[0]
                mj.mj_forward(m_viz, d_viz)
                if viewer is not None:
                    viewer.sync()

                seq += 1
                sim_t = float(env.age[0] * env.dt)
                b0_pos = d_viz.xpos[1]
                w, qx, qy, qz = [float(v) for v in d_viz.xquat[1]]
                roll_deg = math.degrees(math.atan2(2.0 * (w * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
                pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * qy - qz * qx)))))
                drift_m = math.hypot(float(d_viz.qvel[0]), float(d_viz.qvel[1]))
                tau = last_torques
                wheel_w = [round(float(d_viz.qvel[env.hv[4]]), 2), round(float(d_viz.qvel[env.hv[5]]), 2)]
                bodies = [[round(float(v), 5) for v in (*d_viz.xpos[b], *d_viz.xquat[b])] for b in range(1, m_viz.nbody)]

                wheel_stagger_cm = None
                if lw_body >= 0 and rw_body >= 0:
                    dx_s = (d_viz.xpos[lw_body] - d_viz.xpos[rw_body]) @ d_viz.xmat[env.base_body, ::3]
                    wheel_stagger_cm = round(abs(float(dx_s)) * 100.0, 2)

                if stack == "full_vehicle":
                    z_idx = int(env.zone_idx[0]) if hasattr(env, "zone_idx") else 0
                    z_key = ALL_ZONES[z_idx] if z_idx < len(ALL_ZONES) else "flat"
                    is_crouch = bool(getattr(env, "is_crouch_ep", np.array([False]))[0])
                    zone_label = f"蹲起·{ZONE_CN.get(z_key, z_key)}" if is_crouch else ZONE_CN.get(z_key, z_key)
                    pose_label = "crouch" if is_crouch else z_key
                    cmd_vals = [round(float(v), 3) for v in env.cmd[0]]
                else:
                    pose_label = poses_list[pose_idx]
                    zone_label = POSE_CN.get(pose_label, pose_label)
                    cmd_vals = [0.0, 0.0, 0.0]

                frames.append({
                    "seq": seq,
                    "ep_id": ep_id,
                    "t": round(sim_t, 2),
                    "zone": zone_label,
                    "pose": pose_label,
                    "cmd": cmd_vals,
                    "pitch_deg": round(pitch_deg, 2),
                    "roll_deg": round(roll_deg, 2),
                    "z_m": round(float(b0_pos[2]), 3),
                    "z_world_m": round(float(b0_pos[2]), 3),
                    "z_terr_m": 0.0,
                    "drift_m": round(drift_m, 3),
                    "wheel_w": wheel_w,
                    "wheel_stagger_cm": wheel_stagger_cm,
                    "tau": tau,
                    "push_xy": [0.0, 0.0],
                    "body_names": body_names,
                    "bodies": bodies,
                })

                if t0 - last_stream_write >= 0.12:
                    last_stream_write = t0
                    rows = tail_metrics(run_dir / "metrics.jsonl", max_bytes=240_000)
                    tel = {}
                    if rows:
                        last_r = rows[-1]
                        tel = {k: v for k, v in last_r.items() if k != "evaluation"}
                        tel["return_mean"] = last_r.get("recent_return")
                        tel["full_rate"] = last_r.get("recent_success")
                        for r in reversed(rows):
                            if isinstance(r.get("evaluation"), dict):
                                ev_d = r["evaluation"]
                                tel["evaluation"] = ev_d
                                tel["eval_update"] = r.get("update")
                                tel["eval_full_rate"] = ev_d.get("full_episode_fraction")
                                tel["eval_standing"] = ev_d.get("duration_mean")
                                tel["eval_return"] = ev_d.get("return_mean")
                                for ek in ("eval_crouch_success_rate", "eval_crouch_end_h_mean", "eval_wheel_stagger_mean_cm"):
                                    if ev_d.get(ek) is not None:
                                        tel[ek] = ev_d.get(ek)
                                    elif r.get(ek) is not None:
                                        tel[ek] = r.get(ek)
                                break
                    for k, v in gpu_cache.items():
                        tel.setdefault(k, v)
                    tel["stack"] = stack
                    tel["task_kind"] = active_run["task_kind"]
                    if wheel_stagger_cm is not None:
                        tel["live_wheel_stagger_cm"] = wheel_stagger_cm
                    if stack == "full_vehicle":
                        tel["live_trials"] = walk_stats
                    else:
                        tel["live_trials"] = {k: {"success": s, "episodes": n} for k, (s, n) in pose_stats.items()}
                    hist = [
                        {
                            "update": r.get("update"),
                            "steps": r.get("steps"),
                            "return_mean": r.get("recent_return"),
                            "standing_s": (r.get("recent_success") or 0) * (10.0 if stack == "full_vehicle" else 12.0),
                            "loss": r.get("loss"),
                        }
                        for r in rows[-300:]
                    ]
                    stream_payload = {
                        "ts": round(now, 3),
                        "run": run_dir.name,
                        "stack": stack,
                        "model": xml_path.name,
                        "weights": policy_holder["src"],
                        "weights_step": policy_holder["step"],
                        "weights_err": policy_holder["err"],
                        "telemetry": tel,
                        "history": hist,
                        "frames": list(frames),
                    }
                    atomic_write_json(assets_dir / "live_stream.json", stream_payload)
                    if extra_hud_dir.is_dir():
                        atomic_write_json(extra_hud_dir / "live_stream.json", stream_payload)

                elapsed = time.monotonic() - t0
                if elapsed < frame_dt:
                    time.sleep(frame_dt - elapsed)
            if viewer is not None and not viewer.is_running():
                print("Native viewer window closed; restarting viewer loop cleanly", flush=True)
                return 3
        finally:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
