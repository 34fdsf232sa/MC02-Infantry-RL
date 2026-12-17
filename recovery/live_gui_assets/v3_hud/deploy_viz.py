"""Deploy and verify the v3 HUD & unified live visualization stack on a remote training instance."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

HERE = Path(__file__).resolve().parent
NEXT_BOOT = HERE.parents[1] / "next_boot"
REMOTE_V3 = "/root/recovery_20261216/recovery/live_gui_assets/v3_hud"
FILES = (
    "dashboard_embed.js",
    "recovery_live_viewer.py",
    "mujoco_embed.html",
    "live_rl_dashboard.ipynb",
    "start_live_viz.sh",
)


def _exec(client, cmd: str, check: bool = True):
    _, out, err = client.exec_command(cmd)
    rc = out.channel.recv_exit_status()
    stdout = out.read().decode("utf-8", "replace").strip()
    stderr = err.read().decode("utf-8", "replace").strip()
    if check and rc != 0:
        raise RuntimeError(f"Remote cmd failed ({rc}): {stdout} | {stderr}")
    return rc, stdout, stderr


def deploy_remote(client, run_dir: str = "", restart: bool = True, check_only: bool = False) -> dict:
    if not check_only:
        _exec(client, f"mkdir -p {shlex.quote(REMOTE_V3)}")
        with client.open_sftp() as sftp:
            for name in FILES:
                local_path = HERE / name
                raw = local_path.read_bytes()
                if name.endswith(".sh"):
                    raw = raw.replace(b"\r\n", b"\n")
                expected = hashlib.sha256(raw).hexdigest()
                remote_path = f"{REMOTE_V3}/{name}"
                tmp_path = remote_path + ".tmp"
                with sftp.open(tmp_path, "wb") as f:
                    f.write(raw)
                sftp.posix_rename(tmp_path, remote_path)
                _, got, _ = _exec(client, f"sha256sum -- {shlex.quote(remote_path)}")
                if got.split()[0] != expected:
                    raise RuntimeError(f"SHA256 mismatch uploading {name}")
        _exec(client, f"chmod +x {shlex.quote(REMOTE_V3 + '/start_live_viz.sh')}")
        cmd = f"bash {shlex.quote(REMOTE_V3 + '/start_live_viz.sh')}"
        if restart:
            cmd += " --restart"
        if run_dir:
            cmd += f" --run {shlex.quote(run_dir)}"
        rc, out, err = _exec(client, cmd, check=False)
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                data = json.loads(line)
                data["exit_code"] = rc
                if err:
                    data["stderr"] = err[-500:]
                return data
        return {"ok": False, "exit_code": rc, "stdout": out[-500:], "stderr": err[-500:]}

    rc, out, err = _exec(client, f"bash {shlex.quote(REMOTE_V3 + '/start_live_viz.sh')} --check", check=False)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            data = json.loads(line)
            data["exit_code"] = rc
            return data
    return {"ok": False, "exit_code": rc, "stdout": out[-500:], "stderr": err[-500:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="", help="astra_feed_v2 profile name (e.g. harvest_l35n, active_4090_b)")
    ap.add_argument("--lane", choices=("A", "B"), default="B")
    ap.add_argument("--profile", default="new")
    ap.add_argument("--run", default="")
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(NEXT_BOOT))
    if args.target:
        import astra_feed_v2
        client = astra_feed_v2.connect(args.target)
    elif args.lane == "B":
        import monitor_B_v2
        client = monitor_B_v2.connect()
    else:
        import astra_feed_v2
        prof = "old" if args.profile == "new" else args.profile
        client = astra_feed_v2.connect(prof)
    try:
        res = deploy_remote(client, run_dir=args.run, restart=not args.no_restart, check_only=args.check_only)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
