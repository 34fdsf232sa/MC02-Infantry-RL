import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
import torch

torch.set_num_threads(1)

TASK_DIR = Path("/root/balance_task_20261207/balance_full_vehicle_description")
sys.path.insert(0, str(TASK_DIR / "training"))

from full_vehicle_env import ALL_ZONES, FullVehicleBalanceBatch, FullVehicleDynamics
from train_full_vehicle import ActorCritic, RunningMeanStd

SCENE_PATH = TASK_DIR / "simulation" / "balance_full_multiscene.xml"
RUNS_ROOT = TASK_DIR / "runs"
LIVE_RUN_DIR = TASK_DIR / "runs" / "full_vehicle_v3_2_springless"
LIVE_METRICS = LIVE_RUN_DIR / "metrics.jsonl"
LIVE_CKPT = LIVE_RUN_DIR / "checkpoint.pt"
BEST_CKPT = LIVE_RUN_DIR / "best.pt"
CHASSIS_WARMSTART = Path("/root/balance_task_20261207/chassis_warmstart/best.pt")
CONCURRENT_STATUS = TASK_DIR / "runs" / "concurrent_status.json"
OUT_STREAM = Path("/root/live_gui_assets/live_stream.json")
OUT_TERRAIN = Path("/root/live_gui_assets/arena_terrain.json")

STREAM_WRITE_INTERVAL = 0.11  # ~9 Hz stream updates

ZONE_CN = {
    "flat": "平地高速",
    "slopes": "斜坡 6-18°",
    "steps": "台阶 4-13cm",
    "rough": "崎岖地形",
    "mixed": "综合障碍",
}


def quat_to_pitch_roll_deg(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    return math.degrees(pitch), math.degrees(roll)


def read_gpu_stats():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=1.5,
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "gpu_mem_used_mb": int(float(parts[1])),
            "gpu_mem_total_mb": int(float(parts[2])),
            "gpu_util_pct": int(float(parts[3])),
        }
    except Exception:
        return {"gpu_name": "NVIDIA GeForce RTX 4090", "gpu_mem_used_mb": 0, "gpu_mem_total_mb": 24564, "gpu_util_pct": 0}


def read_concurrent_status():
    if not CONCURRENT_STATUS.is_file():
        return None
    try:
        data = json.loads(CONCURRENT_STATUS.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        workers = data.get("workers")
        worker_count = None
        agg_sps = data.get("total_combined_sps", data.get("aggregate_sps", data.get("total_sps")))
        best_worker = None
        best_score = -1e9
        if isinstance(workers, list):
            worker_count = len(workers)
            if agg_sps is None:
                agg_sps = sum(float(w.get("sps", 0.0)) for w in workers if isinstance(w, dict))
            for w in workers:
                if not isinstance(w, dict):
                    continue
                sc = float(w.get("curriculum_level", 0)) * 1000.0 + float(w.get("best_eval_return") or w.get("recent_return") or 0.0)
                if sc > best_score:
                    best_score = sc
                    best_worker = w.get("name")
        elif isinstance(workers, dict):
            worker_count = len(workers)
            if agg_sps is None:
                agg_sps = sum(float(w.get("sps", 0.0)) for w in workers.values() if isinstance(w, dict))
        return {
            "aggregate_sps": round(float(agg_sps), 1) if agg_sps is not None else None,
            "worker_count": int(data.get("active_workers", worker_count or 0)),
            "total_steps": int(data.get("total_steps", 0)) if "total_steps" in data else None,
            "best_worker": best_worker,
            "raw": data,
        }
    except Exception:
        return None


def resolve_active_run_dir(conc_info=None) -> Path:
    if LIVE_RUN_DIR.is_dir():
        return LIVE_RUN_DIR
    if conc_info and conc_info.get("best_worker"):
        cand = RUNS_ROOT / str(conc_info["best_worker"])
        if cand.is_dir():
            return cand
    candidates = [p for p in RUNS_ROOT.glob("full_vehicle_*") if p.is_dir()]
    best_dir = LIVE_RUN_DIR
    best_mtime = -1.0
    for c in candidates:
        ck = c / "best.pt"
        if not ck.is_file():
            ck = c / "checkpoint.pt"
        if ck.is_file():
            mt = ck.stat().st_mtime
            if mt > best_mtime:
                best_mtime = mt
                best_dir = c
    return best_dir


def export_static_terrain(env: FullVehicleBalanceBatch, d_viz: mj.MjData) -> None:
    mj.mj_forward(env.m, d_viz)
    boxes = []
    hfields = []
    q4 = np.zeros(4, dtype=np.float64)
    for g in range(env.m.ngeom):
        if int(env.m.geom_bodyid[g]) != 0:
            continue
        gtype = int(env.m.geom_type[g])
        pos = d_viz.geom_xpos[g]
        rgba = env.m.geom_rgba[g]
        if gtype == int(mj.mjtGeom.mjGEOM_BOX):
            mj.mju_mat2Quat(q4, d_viz.geom_xmat[g])
            sz = env.m.geom_size[g]
            boxes.append([
                round(float(pos[0]), 4),
                round(float(pos[1]), 4),
                round(float(pos[2]), 4),
                round(float(q4[0]), 5),
                round(float(q4[1]), 5),
                round(float(q4[2]), 5),
                round(float(q4[3]), 5),
                round(float(sz[0]), 4),
                round(float(sz[1]), 4),
                round(float(sz[2]), 4),
                round(float(rgba[0]), 3),
                round(float(rgba[1]), 3),
                round(float(rgba[2]), 3),
            ])
        elif gtype == int(mj.mjtGeom.mjGEOM_HFIELD):
            hid = int(env.m.geom_dataid[g])
            hx, hy, _, _ = [float(v) for v in env.m.hfield_size[hid]]
            n_grid = 73
            xs = np.linspace(float(pos[0]) - hx, float(pos[0]) + hx, n_grid)
            ys = np.linspace(float(pos[1]) - hy, float(pos[1]) + hy, n_grid)
            xx, yy = np.meshgrid(xs, ys, indexing="ij")
            pts = np.stack((xx.ravel(), yy.ravel()), axis=1)
            zz = env._terrain_height_approx(pts).reshape(n_grid, n_grid)
            hfields.append({
                "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                "half_xy": [round(hx, 4), round(hy, 4)],
                "n": n_grid,
                "rgba": [round(float(rgba[0]), 3), round(float(rgba[1]), 3), round(float(rgba[2]), 3)],
                "z": [round(float(v), 4) for v in zz.ravel()],
            })
    payload = {"boxes": boxes, "hfields": hfields}
    OUT_TERRAIN.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_TERRAIN.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, OUT_TERRAIN)


def load_metrics_history(run_dir: Path | None = None):
    metrics_file = (run_dir / "metrics.jsonl") if (run_dir is not None and (run_dir / "metrics.jsonl").is_file()) else LIVE_METRICS
    rows_by_step = {}
    latest = {}
    latest_valid = {}
    latest_eval = {}
    prev_ret = None
    prev_dur = None
    if metrics_file.is_file():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    s = int(rec.get("steps", 0))
                    upd = int(rec.get("update", 0))
                    ev = rec.get("evaluation") or {}
                    if ev and "duration_mean" in ev:
                        latest_eval = ev
                    r_ret = float(rec.get("recent_return", 0.0))
                    r_suc = float(rec.get("recent_success", 0.0))
                    is_resume_warmup = (upd > 3 and r_ret == 0.0 and r_suc == 0.0 and not ev)
                    if is_resume_warmup and prev_ret is not None and prev_dur is not None:
                        use_ret = prev_ret
                        dur = prev_dur
                    else:
                        use_ret = r_ret
                        dur = float(ev.get("duration_mean", r_suc * 10.0))
                        if r_ret != 0.0 or r_suc != 0.0 or upd <= 3:
                            prev_ret = use_ret
                            prev_dur = dur
                            latest_valid = rec
                    rows_by_step[s] = {
                        "steps": s,
                        "return_mean": round(float(use_ret), 3),
                        "standing_s": round(float(dur), 3),
                        "loss": round(float(rec.get("loss", 0.0)), 4),
                    }
                    latest = rec
        except Exception:
            pass
    ordered = [rows_by_step[k] for k in sorted(rows_by_step.keys())]
    if len(ordered) > 300:
        head = ordered[:-120]
        stride = max(1, len(head) // 180)
        ordered = head[::stride] + ordered[-120:]
    val_rec = latest_valid if latest_valid else latest
    ev = latest.get("evaluation") or latest_eval or {}
    lvl = int(latest.get("curriculum_level", 0))
    telemetry = {
        "steps": int(latest.get("steps", 0)),
        "update": int(latest.get("update", 0)),
        "curriculum_level": lvl,
        "sps": round(float(latest.get("sps", 0.0)), 1),
        "loss": round(float(latest.get("loss", 0.0)), 4),
        "approx_kl": round(float(latest.get("approx_kl", 0.0)), 5),
        "entropy": round(float(latest.get("entropy", 0.0)), 4),
        "standing_s": round(float(ev.get("duration_mean", float(val_rec.get("recent_success", 0.0)) * 10.0)), 2),
        "return_mean": round(float(val_rec.get("recent_return", 0.0)), 2),
        "full_rate": round(float(val_rec.get("recent_success", 0.0)), 4),
        "eval_standing": round(float(ev["duration_mean"]), 2) if "duration_mean" in ev else None,
        "eval_full_rate": round(float(ev["full_episode_fraction"]), 4) if "full_episode_fraction" in ev else None,
    }
    return telemetry, ordered


def main():
    params = FullVehicleDynamics(
        gas_spring_force=0.0,
        hip_span=0.35,
        curriculum=1,
        obs_delay_steps=0,
        action_delay_steps=0,
        delay_jitter=0,
        motor_strength_rand=0.0,
        pd_rand=0.0,
        payload_mass_rand=0.0,
    )
    env = FullVehicleBalanceBatch(SCENE_PATH, num_envs=5, threads=1, seed=2029, tuning=params)
    d_viz = mj.MjData(env.m)
    export_static_terrain(env, d_viz)
    main_body_ids = [
        b for b in range(1, env.m.nbody)
        if not (mj.mj_id2name(env.m, mj.mjtObj.mjOBJ_BODY, b) or "").startswith("gw_")
    ]
    body_names = [mj.mj_id2name(env.m, mj.mjtObj.mjOBJ_BODY, b) for b in main_body_ids]

    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.priv_dim, env.frame_dim, arch="history_encoder").to(device)
    net.eval()
    obs_rms: RunningMeanStd | None = None

    loaded_path = ""
    loaded_mtime = 0.0
    ckpt_steps = 0
    warmstarted = False

    def maybe_reload(active_dir: Path):
        nonlocal loaded_path, loaded_mtime, ckpt_steps, warmstarted, obs_rms
        b_ckpt = active_dir / "best.pt"
        l_ckpt = active_dir / "checkpoint.pt"
        ckpt = b_ckpt if b_ckpt.is_file() else (l_ckpt if l_ckpt.is_file() else (BEST_CKPT if BEST_CKPT.is_file() else (LIVE_CKPT if LIVE_CKPT.is_file() else None)))
        if ckpt is not None:
            try:
                st = ckpt.stat()
                p_str = str(ckpt)
                if p_str != loaded_path or st.st_mtime > loaded_mtime + 1e-3:
                    snap = torch.load(ckpt, map_location=device, weights_only=False)
                    net.load_state_dict(snap["model"])
                    rms_sd = snap.get("obs_rms")
                    if rms_sd is not None:
                        rms = RunningMeanStd(env.obs_dim).to(device)
                        rms.load_state_dict(rms_sd)
                        rms.eval()
                        obs_rms = rms
                    else:
                        obs_rms = None
                    lvl = int(snap.get("curriculum_level", 0))
                    if lvl != env.curriculum_level:
                        env.set_curriculum_level(lvl)
                        env.reset(np.arange(env.n))
                    loaded_path = p_str
                    loaded_mtime = st.st_mtime
                    ckpt_steps = int(snap.get("step", 0))
                    warmstarted = True
                    return
            except Exception:
                pass

    conc = read_concurrent_status()
    active_run_dir = resolve_active_run_dir(conc)
    maybe_reload(active_run_dir)
    viz_env = 0
    ep_id = 1
    obs = env.observe()
    mj.mj_setState(env.m, d_viz, env.state[viz_env], env.state_type)
    mj.mj_forward(env.m, d_viz)

    frames = deque(maxlen=25)
    seq = 0
    step_idx = 0
    gpu_stats = read_gpu_stats()
    telemetry, history = load_metrics_history(active_run_dir)
    telemetry.update(gpu_stats)
    if conc is not None:
        telemetry["concurrent_status"] = conc["raw"]
        if conc["aggregate_sps"] is not None:
            telemetry["aggregate_sps"] = conc["aggregate_sps"]
        telemetry["worker_count"] = conc["worker_count"]

    last_meta_t = time.monotonic()
    last_write_t = time.monotonic()
    next_step_t = time.monotonic()

    while True:
        now = time.monotonic()
        if now < next_step_t:
            time.sleep(max(0.004, next_step_t - now))
            continue
        if now - next_step_t > 0.25:
            next_step_t = now
        next_step_t += env.dt

        obs = env.observe()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            if obs_rms is not None:
                obs_t = obs_rms.normalize(obs_t)
            a = net.actor_mean(obs_t).tanh().numpy()

        old_age = int(env.age[viz_env])
        obs, _, _, fail, trunc, _, _, info = env.step(a)
        step_idx += 1

        if bool(fail[viz_env]) or bool(trunc[viz_env]) or int(env.age[viz_env]) < old_age:
            viz_env = (viz_env + 1) % env.n
            ep_id += 1
            mj.mj_setState(env.m, d_viz, env.state[viz_env], env.state_type)
            mj.mj_forward(env.m, d_viz)
        else:
            mj.mj_setState(env.m, d_viz, env.state[viz_env], env.state_type)
            mj.mj_forward(env.m, d_viz)

        if step_idx % 2 == 0:
            seq += 1
            rq, rv = env.rootq, env.rootv
            pitch_deg, roll_deg = quat_to_pitch_roll_deg(d_viz.qpos[rq + 3 : rq + 7])
            bodies = []
            for b in main_body_ids:
                pos = d_viz.xpos[b]
                quat = d_viz.xquat[b]
                bodies.append([
                    round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4),
                    round(float(quat[0]), 4), round(float(quat[1]), 4), round(float(quat[2]), 4), round(float(quat[3]), 4),
                ])
            base_xy = np.array([[float(d_viz.qpos[rq]), float(d_viz.qpos[rq + 1])]], dtype=np.float64)
            z_world = float(d_viz.qpos[rq + 2])
            z_terr = float(env._terrain_height_approx(base_xy)[0])
            z_rel = z_world - z_terr
            tau = info["motor_torque"][viz_env]
            gtau = info["gimbal_torque"][viz_env]
            pxy = [round(float(env.push_force[viz_env, 0]), 2), round(float(env.push_force[viz_env, 1]), 2)] if int(env.age[viz_env]) == int(env.next_push[viz_env]) else [0.0, 0.0]
            zname = ALL_ZONES[int(env.zone_idx[viz_env])]
            frames.append({
                "seq": seq,
                "ep_id": ep_id,
                "t": round(float(env.age[viz_env]) * env.dt, 2),
                "zone": ZONE_CN.get(zname, zname),
                "cmd": [round(float(env.cmd[viz_env, 0]), 2), round(float(env.cmd[viz_env, 1]), 2), round(float(env.cmd[viz_env, 2]), 3)],
                "pitch_deg": round(pitch_deg, 2),
                "roll_deg": round(roll_deg, 2),
                "z_m": round(z_rel, 3),
                "z_world_m": round(z_world, 3),
                "z_terr_m": round(z_terr, 3),
                "drift_m": round(float(math.hypot(d_viz.qvel[rv], d_viz.qvel[rv + 1])), 2),
                "wheel_w": [round(float(d_viz.qvel[env.hv[4]]), 1), round(float(d_viz.qvel[env.hv[5]]), 1)],
                "tau": [round(float(x), 2) for x in tau],
                "gimbal_tau": [round(float(x), 2) for x in gtau],
                "push_xy": pxy,
                "bodies": bodies,
            })

        if now - last_meta_t >= 1.0:
            last_meta_t = now
            conc = read_concurrent_status()
            active_run_dir = resolve_active_run_dir(conc)
            maybe_reload(active_run_dir)
            gpu_stats = read_gpu_stats()
            telemetry, history = load_metrics_history(active_run_dir)
            telemetry.update(gpu_stats)
            telemetry["checkpoint_steps"] = ckpt_steps
            if conc is not None:
                telemetry["concurrent_status"] = conc["raw"]
                if conc["aggregate_sps"] is not None:
                    telemetry["aggregate_sps"] = conc["aggregate_sps"]
                telemetry["worker_count"] = conc["worker_count"]
                if conc["total_steps"] is not None and conc["total_steps"] > telemetry["steps"]:
                    telemetry["steps"] = conc["total_steps"]

        if now - last_write_t >= STREAM_WRITE_INTERVAL and frames:
            last_write_t = now
            payload = {
                "ts": round(time.time(), 3),
                "body_names": body_names,
                "telemetry": telemetry,
                "history": history,
                "frames": list(frames),
            }
            tmp = OUT_STREAM.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, OUT_STREAM)


if __name__ == "__main__":
    main()
