"""Multi-concurrent RTX 4090 / 24GB training supervisor for the 17-link Balance Infantry Full Vehicle."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


WORKER_PROFILES = (
    {
        "name": "full_vehicle_main_s17",
        "seed": 17,
        "lr": 3e-4,
        "initial_policy_std": 0.38,
        "minibatch": 8192,
        "role": "primary",
    },
    {
        "name": "full_vehicle_agile_s42",
        "seed": 42,
        "lr": 4e-4,
        "initial_policy_std": 0.42,
        "minibatch": 8192,
        "role": "agile",
    },
    {
        "name": "full_vehicle_robust_s99",
        "seed": 99,
        "lr": 2.5e-4,
        "initial_policy_std": 0.32,
        "minibatch": 8192,
        "role": "robust",
    },
)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--python", type=str, default=sys.executable, help="Python interpreter for worker processes")
    cli.add_argument("--project-root", type=Path, default=default_root, help="Path to balance_full_vehicle_description")
    cli.add_argument("--warmstart-chassis", type=Path, default=None, help="Optional converged chassis best.pt")
    cli.add_argument("--total-vcpus", type=int, default=None, help="Override detected vCPU count (fallback 12)")
    cli.add_argument("--num-workers", type=int, default=3, help="Number of concurrent training workers")
    cli.add_argument("--envs-per-worker", type=int, default=1536, help="Vectorized MuJoCo envs per worker (3x1536 = 4608 total)")
    cli.add_argument("--horizon", type=int, default=32, help="Rollout horizon steps per PPO update")
    cli.add_argument("--worker-vram-target-mib", type=int, default=6350, help="Per-worker CUDA VRAM budget in MiB")
    cli.add_argument("--aux-updates", type=int, default=8, help="GPU replay world-model updates per rollout")
    cli.add_argument("--steps-per-worker", type=int, default=104857600, help="Total env steps per worker")
    return cli.parse_args()


def detect_total_vcpus() -> int:
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2.exists():
        try:
            parts = cgroup_v2.read_text(encoding="utf-8").strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, round(quota / period))
        except (OSError, ValueError):
            pass

    quota_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_v1.exists() and period_v1.exists():
        try:
            quota = int(quota_v1.read_text(encoding="utf-8").strip())
            period = int(period_v1.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, round(quota / period))
        except (OSError, ValueError):
            pass

    return os.cpu_count() or 12


def allocate_worker_threads(total_vcpus: int, num_workers: int) -> list[int]:
    budget = max(max(3, num_workers), total_vcpus - 1)
    base, rem = divmod(budget, num_workers)
    return [base + (1 if idx < rem else 0) for idx in range(num_workers)]


def build_worker_profiles(num_workers: int) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for idx in range(num_workers):
        if idx < len(WORKER_PROFILES):
            profiles.append(dict(WORKER_PROFILES[idx]))
        else:
            profiles.append(
                {
                    "name": f"full_vehicle_extra_{idx}_s{100 + idx}",
                    "seed": 100 + idx,
                    "lr": 3e-4,
                    "initial_policy_std": 0.38,
                    "minibatch": 8192,
                    "role": f"extra_{idx}",
                }
            )
    return profiles


def ensure_primary_symlink(runs_dir: Path, primary_name: str) -> None:
    link_path = runs_dir / "full_vehicle_multiscene"
    try:
        if link_path.is_symlink():
            if os.readlink(link_path) == primary_name:
                return
            link_path.unlink()
        elif link_path.exists():
            return
        os.symlink(primary_name, link_path, target_is_directory=True)
    except OSError:
        pass


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_last_metric(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        with metrics_path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return None
            offset = min(size, 16384)
            f.seek(-offset, os.SEEK_END)
            lines = f.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            stripped = line.strip()
            if stripped:
                return json.loads(stripped)
    except (OSError, json.JSONDecodeError):
        return None
    return None


def query_nvidia_smi() -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        first_line = proc.stdout.strip().splitlines()[0]
        used_s, total_s, util_s = [part.strip() for part in first_line.split(",")[:3]]
        used_mib = float(used_s)
        total_mib = float(total_s)
        util_pct = float(util_s)
        return {
            "vram_used_mib": used_mib,
            "vram_total_mib": total_mib,
            "vram_used_pct": round(100.0 * used_mib / max(1.0, total_mib), 2),
            "gpu_util_pct": util_pct,
        }
    except Exception:
        return None


def query_memory_gib() -> dict[str, float | None]:
    host_total_gib: float | None = None
    host_free_gib: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            values_kb: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    values_kb[key] = int(parts[0])
            if "MemTotal" in values_kb:
                host_total_gib = values_kb["MemTotal"] / (1024.0 * 1024.0)
            avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree"))
            if avail_kb is not None:
                host_free_gib = avail_kb / (1024.0 * 1024.0)
        except OSError:
            pass

    cgroup_free_gib: float | None = None
    cgroup_limit_gib: float | None = None
    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    cg2_max = Path("/sys/fs/cgroup/memory.max")
    if cg2_cur.exists() and cg2_max.exists():
        try:
            max_raw = cg2_max.read_text(encoding="utf-8").strip()
            if max_raw != "max":
                cur_b = int(cg2_cur.read_text(encoding="utf-8").strip())
                max_b = int(max_raw)
                if max_b > 0:
                    cgroup_limit_gib = max_b / (1024.0**3)
                    cgroup_free_gib = max(0.0, (max_b - cur_b) / (1024.0**3))
        except (OSError, ValueError):
            pass
    else:
        cg1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        cg1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        if cg1_cur.exists() and cg1_max.exists():
            try:
                cur_b = int(cg1_cur.read_text(encoding="utf-8").strip())
                max_b = int(cg1_max.read_text(encoding="utf-8").strip())
                if 0 < max_b < (1 << 60):
                    cgroup_limit_gib = max_b / (1024.0**3)
                    cgroup_free_gib = max(0.0, (max_b - cur_b) / (1024.0**3))
            except (OSError, ValueError):
                pass

    effective_free: float | None = host_free_gib
    if cgroup_free_gib is not None:
        effective_free = cgroup_free_gib if effective_free is None else min(effective_free, cgroup_free_gib)

    return {
        "host_total_gib": round(host_total_gib, 2) if host_total_gib is not None else None,
        "host_free_gib": round(host_free_gib, 2) if host_free_gib is not None else None,
        "cgroup_limit_gib": round(cgroup_limit_gib, 2) if cgroup_limit_gib is not None else None,
        "cgroup_free_gib": round(cgroup_free_gib, 2) if cgroup_free_gib is not None else None,
        "effective_free_gib": round(effective_free, 2) if effective_free is not None else None,
    }


def set_process_paused(pid: int, pause: bool) -> bool:
    if os.name != "posix":
        return False
    sig = getattr(signal, "SIGSTOP" if pause else "SIGCONT", None)
    if sig is None:
        return False
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    train_script = project_root / "training" / "train_full_vehicle.py"
    model_xml = project_root / "simulation" / "balance_full_multiscene.xml"
    runs_dir = project_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    total_vcpus = args.total_vcpus if args.total_vcpus is not None else detect_total_vcpus()
    thread_alloc = allocate_worker_threads(total_vcpus, args.num_workers)
    profiles = build_worker_profiles(args.num_workers)

    ensure_primary_symlink(runs_dir, profiles[0]["name"])

    child_env = os.environ.copy()
    child_env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )

    workers: list[dict[str, Any]] = []
    log_handles = []
    for profile, threads in zip(profiles, thread_alloc):
        out_dir = runs_dir / profile["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = (out_dir / "train.log").open("a", encoding="utf-8")
        log_handles.append(log_file)
        cmd = [
            args.python,
            str(train_script),
            "--model",
            str(model_xml),
            "--out",
            str(out_dir),
            "--num-envs",
            str(args.envs_per_worker),
            "--horizon",
            str(args.horizon),
            "--threads",
            str(threads),
            "--steps",
            str(args.steps_per_worker),
            "--seed",
            str(profile["seed"]),
            "--lr",
            str(profile["lr"]),
            "--initial-policy-std",
            str(profile["initial_policy_std"]),
            "--minibatch",
            str(profile["minibatch"]),
        ]
        ckpt_file = out_dir / "checkpoint.pt"
        if ckpt_file.is_file():
            cmd.extend(["--resume", str(ckpt_file)])
        elif args.warmstart_chassis is not None:
            cmd.extend(["--warmstart-chassis", str(args.warmstart_chassis)])
        if args.worker_vram_target_mib > 0:
            cmd.extend([
                "--gpu-vram-target-mib", str(args.worker_vram_target_mib),
                "--aux-world-model",
                "--aux-updates", str(args.aux_updates),
            ])

        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=child_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        workers.append(
            {
                "profile": profile,
                "threads": threads,
                "out_dir": out_dir,
                "metrics_path": out_dir / "metrics.jsonl",
                "proc": proc,
                "paused_by_guard": False,
                "best_eval_return": None,
                "total_solver_errors": 0,
                "last_update": -1,
            }
        )
        if args.worker_vram_target_mib > 0:
            time.sleep(3.5)

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        for w in workers:
            if w["paused_by_guard"]:
                set_process_paused(w["proc"].pid, False)
                w["paused_by_guard"] = False
            if w["proc"].poll() is None:
                w["proc"].terminate()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    guard_idx = next(
        (idx for idx, w in enumerate(workers) if w["profile"]["name"] == "full_vehicle_robust_s99"),
        len(workers) - 1,
    )
    status_path = runs_dir / "concurrent_status.json"
    exit_code = 0

    try:
        while True:
            gpu_info = query_nvidia_smi()
            mem_info = query_memory_gib()
            free_ram = mem_info["effective_free_gib"]
            vram_pct = gpu_info["vram_used_pct"] if gpu_info is not None else None

            low_ram = free_ram is not None and free_ram < 4.0
            high_vram = vram_pct is not None and vram_pct > 97.5
            recovered = (free_ram is None or free_ram >= 6.0) and (vram_pct is None or vram_pct <= 95.0)

            guard_worker = workers[guard_idx]
            if guard_worker["proc"].poll() is None:
                if (low_ram or high_vram) and not guard_worker["paused_by_guard"]:
                    if set_process_paused(guard_worker["proc"].pid, True):
                        guard_worker["paused_by_guard"] = True
                elif recovered and guard_worker["paused_by_guard"]:
                    if set_process_paused(guard_worker["proc"].pid, False):
                        guard_worker["paused_by_guard"] = False

            total_sps = 0.0
            total_steps = 0
            total_solver_errors = 0
            active_count = 0
            worker_snapshots: list[dict[str, Any]] = []

            for w in workers:
                rc = w["proc"].poll()
                if rc is None:
                    active_count += 1
                elif rc != 0 and not stop_requested:
                    exit_code = rc

                last = read_last_metric(w["metrics_path"])
                if last is not None:
                    upd = int(last.get("update", -1))
                    if upd > w["last_update"]:
                        w["last_update"] = upd
                        w["total_solver_errors"] += int(last.get("solver_errors", 0))
                    ev = last.get("evaluation")
                    if isinstance(ev, dict) and "return_mean" in ev:
                        ret_val = float(ev["return_mean"])
                        if w["best_eval_return"] is None or ret_val > w["best_eval_return"]:
                            w["best_eval_return"] = ret_val
                    sps = float(last.get("sps", 0.0)) if (rc is None and not w["paused_by_guard"]) else 0.0
                    steps = int(last.get("steps", 0))
                    level = int(last.get("curriculum_level", 0))
                    last_solver_err = int(last.get("solver_errors", 0))
                    recent_succ = float(last.get("recent_success", 0.0))
                    recent_ret = float(last.get("recent_return", 0.0))
                else:
                    sps = 0.0
                    steps = 0
                    level = 0
                    last_solver_err = 0
                    recent_succ = 0.0
                    recent_ret = 0.0

                total_sps += sps
                total_steps += steps
                total_solver_errors += w["total_solver_errors"]

                state = "paused_guard" if (rc is None and w["paused_by_guard"]) else ("running" if rc is None else f"exited({rc})")
                worker_snapshots.append(
                    {
                        "name": w["profile"]["name"],
                        "role": w["profile"]["role"],
                        "pid": w["proc"].pid,
                        "state": state,
                        "paused_by_guard": w["paused_by_guard"],
                        "threads": w["threads"],
                        "seed": w["profile"]["seed"],
                        "lr": w["profile"]["lr"],
                        "update": w["last_update"],
                        "steps": steps,
                        "sps": round(sps, 2),
                        "curriculum_level": level,
                        "recent_success": round(recent_succ, 4),
                        "recent_return": round(recent_ret, 3),
                        "best_eval_return": round(w["best_eval_return"], 3) if w["best_eval_return"] is not None else None,
                        "last_solver_errors": last_solver_err,
                        "total_solver_errors": w["total_solver_errors"],
                        "solver_errors_zero": w["total_solver_errors"] == 0,
                    }
                )

            status_payload = {
                "timestamp": time.time(),
                "total_vcpus": total_vcpus,
                "allocated_mujoco_threads": sum(thread_alloc),
                "reserved_gui_vcpus": max(0, total_vcpus - sum(thread_alloc)),
                "total_combined_sps": round(total_sps, 2),
                "total_steps": total_steps,
                "total_solver_errors": total_solver_errors,
                "all_solver_errors_zero": total_solver_errors == 0,
                "active_workers": active_count,
                "guard_triggered": bool(low_ram or high_vram),
                "gpu": gpu_info,
                "memory": mem_info,
                "workers": worker_snapshots,
            }
            atomic_json(status_path, status_payload)
            print(
                json.dumps(
                    {
                        "active": active_count,
                        "sps": round(total_sps, 1),
                        "steps": total_steps,
                        "solver_err": total_solver_errors,
                        "free_ram_gib": free_ram,
                        "vram_pct": vram_pct,
                        "guard": status_payload["guard_triggered"],
                    }
                ),
                flush=True,
            )

            if active_count == 0:
                break
            time.sleep(5.0)
    finally:
        for w in workers:
            if w["proc"].poll() is None:
                if w["paused_by_guard"]:
                    set_process_paused(w["proc"].pid, False)
                w["proc"].terminate()
        deadline = time.time() + 10.0
        for w in workers:
            remaining = max(0.1, deadline - time.time())
            try:
                w["proc"].wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                w["proc"].kill()
        for handle in log_handles:
            handle.close()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
