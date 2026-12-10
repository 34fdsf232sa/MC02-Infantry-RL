import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LP_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("DISPLAY", ":99")

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch

torch.set_num_threads(1)

TASK_DIR = Path("/root/balance_task_20261207/balance_full_vehicle_description")
sys.path.insert(0, str(TASK_DIR / "training"))

from full_vehicle_env import FullVehicleBalanceBatch, FullVehicleDynamics
from train_full_vehicle import ActorCritic, RunningMeanStd

SCENE_PATH = TASK_DIR / "simulation" / "balance_full_multiscene.xml"
RUNS_ROOT = TASK_DIR / "runs"
CONCURRENT_STATUS = RUNS_ROOT / "concurrent_status.json"
RUN_DIR = TASK_DIR / "runs" / "full_vehicle_v3_2_springless"
LIVE_CKPT = RUN_DIR / "checkpoint.pt"
BEST_CKPT = RUN_DIR / "best.pt"
CHASSIS_WARMSTART = Path("/root/balance_task_20261207/chassis_warmstart/best.pt")


def pick_best_ckpt() -> Path | None:
    if BEST_CKPT.is_file():
        return BEST_CKPT
    if LIVE_CKPT.is_file():
        return LIVE_CKPT
    if CONCURRENT_STATUS.is_file():
        try:
            data = json.loads(CONCURRENT_STATUS.read_text(encoding="utf-8"))
            workers = data.get("workers") if isinstance(data, dict) else None
            best_name = None
            best_score = -1e9
            if isinstance(workers, list):
                for w in workers:
                    if isinstance(w, dict):
                        sc = float(w.get("curriculum_level", 0)) * 1000.0 + float(w.get("best_eval_return") or w.get("recent_return") or 0.0)
                        if sc > best_score:
                            best_score = sc
                            best_name = w.get("name")
            if best_name:
                d = RUNS_ROOT / str(best_name)
                if (d / "best.pt").is_file():
                    return d / "best.pt"
                if (d / "checkpoint.pt").is_file():
                    return d / "checkpoint.pt"
        except Exception:
            pass
    return BEST_CKPT if BEST_CKPT.is_file() else (LIVE_CKPT if LIVE_CKPT.is_file() else None)

TARGET_FPS = 15.0
FRAME_DT = 1.0 / TARGET_FPS


def main():
    params = FullVehicleDynamics(
        gas_spring_force=0.0,
        hip_span=0.35,
        scenes="slopes,steps,rough,mixed",
        curriculum=0,
        obs_delay_steps=0,
        action_delay_steps=0,
        delay_jitter=0,
        motor_strength_rand=0.0,
        pd_rand=0.0,
        payload_mass_rand=0.0,
        obs_noise_gyro=0.0,
        obs_noise_up=0.0,
        obs_noise_joint=0.0,
        obs_noise_vel=0.0,
    )
    env = FullVehicleBalanceBatch(SCENE_PATH, num_envs=1, threads=1, seed=2028, tuning=params)
    m = env.m
    d_viz = mj.MjData(m)

    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.priv_dim, env.frame_dim, arch="history_encoder").to(device)
    net.eval()
    obs_rms: RunningMeanStd | None = None

    loaded_path = ""
    loaded_mtime = 0.0
    warmstarted = False

    def maybe_reload():
        nonlocal loaded_path, loaded_mtime, warmstarted, obs_rms
        ckpt = pick_best_ckpt()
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
                    loaded_path = p_str
                    loaded_mtime = st.st_mtime
                    warmstarted = True
                    return
            except Exception:
                pass

    maybe_reload()
    obs = env.observe()
    mj.mj_setState(m, d_viz, env.state[0], env.state_type)
    mj.mj_forward(m, d_viz)
    last_xy = d_viz.xpos[env.body, :2].copy()
    steps_per_frame = max(1, int(round(FRAME_DT / env.dt)))

    with mujoco.viewer.launch_passive(m, d_viz, show_left_ui=True, show_right_ui=True) as viewer:
        with viewer.lock():
            bp = d_viz.xpos[env.body]
            viewer.cam.lookat[:] = [bp[0], bp[1], bp[2] - 0.04]
            viewer.cam.distance = 2.05
            viewer.cam.azimuth = 136.0
            viewer.cam.elevation = -18.0
            viewer.opt.geomgroup[0] = 1
            viewer.opt.geomgroup[1] = 1
            viewer.opt.geomgroup[2] = 1
            viewer.opt.geomgroup[3] = 0  # Hide collision shapes so 17 CAD meshes shine
            viewer.opt.tendongroup[0] = 1
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = 1
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = 1

        last_reload = time.monotonic()
        next_t = time.monotonic()

        while viewer.is_running():
            now = time.monotonic()
            if now < next_t:
                time.sleep(max(0.002, next_t - now))
                continue
            if now - next_t > 0.25:
                next_t = now
            next_t += FRAME_DT

            if now - last_reload > 1.5:
                maybe_reload()
                last_reload = now

            for _ in range(steps_per_frame):
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32)
                    if obs_rms is not None:
                        obs_t = obs_rms.normalize(obs_t)
                    a = net.actor_mean(obs_t).tanh().numpy()
                obs, _, _, _, _, _, _, _ = env.step(a)

            with viewer.lock():
                mj.mj_setState(m, d_viz, env.state[0], env.state_type)
                mj.mj_forward(m, d_viz)
                bp = d_viz.xpos[env.body]
                dx = float(bp[0] - last_xy[0])
                dy = float(bp[1] - last_xy[1])
                if math.hypot(dx, dy) > 1.2:
                    viewer.cam.lookat[:] = [bp[0], bp[1], max(0.24, float(bp[2]) - 0.04)]
                else:
                    viewer.cam.lookat[0] += dx
                    viewer.cam.lookat[1] += dy
                    viewer.cam.lookat[2] += 0.12 * (max(0.24, float(bp[2]) - 0.04) - viewer.cam.lookat[2])
                last_xy[:] = bp[:2]
            viewer.sync()


if __name__ == "__main__":
    main()
