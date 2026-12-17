#!/usr/bin/env bash
# Idempotent, CPU-only, low-priority, self-healing visualization launcher + health verifier.
# Leaves all running trainers, screening jobs, and JupyterLab completely untouched.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export LP_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1

ASSETS_DIR=/root/live_gui_assets
ROOT=/root/recovery_20261216
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="ensure"
PIN_RUN=""
VIZ_PY="${VIZ_PY:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --restart) MODE="restart"; shift ;;
    --check) MODE="check"; shift ;;
    --run) PIN_RUN="${2:-}"; shift 2 ;;
    --python) VIZ_PY="${2:-}"; shift 2 ;;
    *) shift ;;
  esac
done

PY=""
SYS_PY="$(command -v python3 2>/dev/null || true)"
for cand in "$VIZ_PY" /opt/conda/bin/python /root/balance_runtime_20261207/venv/bin/python "$SYS_PY"; do
  [ -n "$cand" ] && [ -x "$cand" ] || continue
  if "$cand" -c "import mujoco, torch" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  if [ "$MODE" = "check" ]; then
    for cand in "$VIZ_PY" /opt/conda/bin/python /root/balance_runtime_20261207/venv/bin/python "$SYS_PY"; do
      if [ -n "$cand" ] && [ -x "$cand" ]; then
        PY="$cand"
        break
      fi
    done
  fi
fi
if [ -z "$PY" ]; then
  echo "No Python environment found with mujoco and torch installed" >&2
  exit 2
fi

detach_spawn() {
  local log_path="$1"
  shift
  "$PY" - "$log_path" "$@" <<'PY'
import os, subprocess, sys
log_path = sys.argv[1]
cmd = sys.argv[2:]
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = ""
env.setdefault("LP_NUM_THREADS", "1")
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("OPENBLAS_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
env.pop("MUJOCO_GL", None)
with open(log_path, "ab", buffering=0) as logf:
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
    )
PY
}

check_health() {
  "$PY" - "$ASSETS_DIR" <<'PY'
import json, socket, subprocess, sys, time, urllib.request
from pathlib import Path

assets = Path(sys.argv[1])
def pgrep(pat):
    r = subprocess.run(["pgrep", "-f", pat], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return [int(x) for x in r.stdout.split() if x.isdigit()]

def tcp_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except Exception:
        return False

def probe_http(url):
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            return int(resp.status)
    except Exception:
        return 0

http_root = probe_http("http://127.0.0.1:6080/")
http_embed = probe_http("http://127.0.0.1:6080/mujoco_embed.html")

stream_path = assets / "live_stream.json"
runs_path = assets / "runs_index.json"
hud_path = assets / "hud_config.json"
stream_age = None
stream_valid = False
stream_run = None
stream_stack = None
if stream_path.is_file():
    stream_age = round(max(0.0, time.time() - stream_path.stat().st_mtime), 2)
    try:
        sp = json.loads(stream_path.read_text(encoding="utf-8"))
        stream_valid = isinstance(sp, dict) and "ts" in sp and "telemetry" in sp
        stream_run = sp.get("run")
        stream_stack = sp.get("stack")
    except Exception:
        stream_valid = False

active_run = None
runs_count = 0
if runs_path.is_file():
    try:
        ri = json.loads(runs_path.read_text(encoding="utf-8"))
        runs_count = len(ri.get("runs") or [])
        aid = ri.get("active_id")
        for r in (ri.get("runs") or []):
            if r.get("id") == aid:
                active_run = r.get("name")
                break
    except Exception:
        pass

xvfb = bool(pgrep("Xvfb :99"))
openbox = bool(pgrep("^openbox$"))
x11vnc = bool(pgrep("x11vnc.*5900"))
websockify = bool(pgrep("websockify.*6080"))
viewer_alive = bool(pgrep("recovery_live_viewer.py"))
ok = bool(
    xvfb and x11vnc and websockify and http_root == 200 and http_embed == 200
    and viewer_alive and stream_valid and stream_age is not None and stream_age < 10.0
    and hud_path.is_file() and (assets / "dashboard_embed.js").is_file()
)
print(json.dumps({
    "ok": ok,
    "xvfb": xvfb,
    "openbox": openbox,
    "x11vnc": x11vnc,
    "vnc_5900": tcp_open(5900),
    "websockify_6080": websockify,
    "root_http": http_root,
    "mujoco_embed_http": http_embed,
    "viewer_alive": viewer_alive,
    "stream_valid": stream_valid,
    "live_stream_age_s": stream_age,
    "stream_run": stream_run,
    "stream_stack": stream_stack,
    "active_run": active_run,
    "runs_count": runs_count,
}))
sys.exit(0 if ok else 1)
PY
}

if [ "$MODE" = "check" ]; then
  check_health
  exit $?
fi

for bin in Xvfb openbox x11vnc websockify; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Missing binary: $bin" >&2
    exit 2
  fi
done

mkdir -p "$ASSETS_DIR" /root/.config/openbox "$ROOT/recovery/live_gui_assets"
if [ -f "$ASSETS_DIR/dashboard_embed.js" ] && [ ! -f "$ASSETS_DIR/dashboard_embed.js.pre_v3_hud_bak" ]; then
  cp -f "$ASSETS_DIR/dashboard_embed.js" "$ASSETS_DIR/dashboard_embed.js.pre_v3_hud_bak" || true
fi
cp -f "$SRC_DIR/dashboard_embed.js" "$ASSETS_DIR/dashboard_embed.js"
cp -f "$SRC_DIR/recovery_live_viewer.py" "$ASSETS_DIR/recovery_live_viewer.py"
cp -f "$SRC_DIR/mujoco_embed.html" /usr/share/novnc/mujoco_embed.html
cp -f "$SRC_DIR/mujoco_embed.html" /usr/share/novnc/index.html
cp -f "$SRC_DIR/live_rl_dashboard.ipynb" /root/live_rl_dashboard.ipynb
cp -f "$SRC_DIR/live_rl_dashboard.ipynb" "$ASSETS_DIR/live_rl_dashboard.ipynb"
if [ -f /root/live_recovery_250N.ipynb ] && [ ! -f /root/live_recovery_250N.ipynb.legacy_bak ]; then
  cp -f /root/live_recovery_250N.ipynb /root/live_recovery_250N.ipynb.legacy_bak || true
fi
if [ -f /root/live_recovery_250N.ipynb ]; then
  cp -f "$SRC_DIR/live_rl_dashboard.ipynb" /root/live_recovery_250N.ipynb
fi
if [ -d "$ROOT/recovery/live_gui_hud" ]; then
  cp -f "$SRC_DIR/dashboard_embed.js" "$ROOT/recovery/live_gui_hud/dashboard_embed.js"
fi
if [ ! -f "$ASSETS_DIR/arena_terrain.json" ]; then
  printf '{"boxes":[],"hfields":[]}\n' > "$ASSETS_DIR/arena_terrain.json"
fi

cat >/root/.config/openbox/rc.xml <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc"><applications><application class="*"><decor>no</decor><maximized>yes</maximized></application></applications></openbox_config>
XML

stop_gui_only() {
  pkill -f "[n]ative_mujoco_gui.py" || true
  pkill -f "[s]tatus_writer.py" || true
  pkill -f "[h]ud_adapter.py" || true
  pkill -f "[r]un_cad_loop" || true
  pkill -f "[v]iz_viewer_loop" || true
  pkill -f "[r]ecovery_live_viewer.py" || true
  if [ "$MODE" = "restart" ]; then
    pkill -f "[w]ebsockify.*6080" || true
    pkill -f "[x]11vnc.*5900" || true
    pkill -x openbox || true
    pkill -f "[X]vfb :99" || true
  fi
  for _ in $(seq 1 20); do
    if ! pgrep -f "[r]ecovery_live_viewer.py|[v]iz_viewer_loop" >/dev/null 2>&1; then
      if [ "$MODE" != "restart" ] || ! pgrep -f "[X]vfb :99|[w]ebsockify.*6080|[x]11vnc.*5900" >/dev/null 2>&1; then
        break
      fi
    fi
    sleep 0.2
  done
}

stop_gui_only

if ! pgrep -f "Xvfb :99" >/dev/null 2>&1; then
  rm -f /tmp/.X99-lock /tmp/.X11-unix/X99 || true
  detach_spawn "$ASSETS_DIR/xvfb.log" nice -n 15 Xvfb :99 -screen 0 1280x800x24 -ac +extension GLX +render -noreset
  for _ in $(seq 1 40); do
    [ -S /tmp/.X11-unix/X99 ] && break
    sleep 0.25
  done
fi

if ! pgrep -x openbox >/dev/null 2>&1; then
  DISPLAY=:99 detach_spawn "$ASSETS_DIR/openbox.log" nice -n 15 openbox
  sleep 0.3
fi

if ! pgrep -f "x11vnc.*5900" >/dev/null 2>&1; then
  detach_spawn "$ASSETS_DIR/x11vnc.log" nice -n 15 x11vnc -display :99 -rfbport 5900 -forever -shared -nopw
  for _ in $(seq 1 32); do
    "$PY" -c "import socket; socket.create_connection(('127.0.0.1', 5900), 0.3).close()" 2>/dev/null && break
    sleep 0.25
  done
fi

if ! pgrep -f "websockify.*6080" >/dev/null 2>&1; then
  detach_spawn "$ASSETS_DIR/novnc.log" nice -n 15 websockify --web=/usr/share/novnc 6080 localhost:5900
  for _ in $(seq 1 32); do
    "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:6080/mujoco_embed.html', timeout=0.5)" 2>/dev/null && break
    sleep 0.25
  done
fi

cat >"$ASSETS_DIR/_viewer_loop.sh" <<EOF
#!/usr/bin/env bash
set -u
export CUDA_VISIBLE_DEVICES=""
export DISPLAY=:99
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1
unset MUJOCO_GL || true
while true; do
  if [ -n "$PIN_RUN" ]; then
    nice -n 15 "$PY" -u "$ASSETS_DIR/recovery_live_viewer.py" --root "$ROOT" --assets "$ASSETS_DIR" --run "$PIN_RUN" >> "$ASSETS_DIR/viewer.log" 2>&1
  else
    nice -n 15 "$PY" -u "$ASSETS_DIR/recovery_live_viewer.py" --root "$ROOT" --assets "$ASSETS_DIR" >> "$ASSETS_DIR/viewer.log" 2>&1
  fi
  rc=\$?
  echo "[\$(date '+%F %T')] recovery_live_viewer.py exited rc=\$rc; restarting in 2s" >> "$ASSETS_DIR/viewer.log"
  sleep 2
done
EOF
chmod +x "$ASSETS_DIR/_viewer_loop.sh"
detach_spawn /dev/null bash -c "exec -a viz_viewer_loop bash '$ASSETS_DIR/_viewer_loop.sh'"

for _ in $(seq 1 60); do
  if [ -f "$ASSETS_DIR/live_stream.json" ] && [ -f "$ASSETS_DIR/hud_config.json" ] && [ -f "$ASSETS_DIR/runs_index.json" ]; then
    age_ok="$("$PY" -c "import time; from pathlib import Path; p=Path('$ASSETS_DIR/live_stream.json'); print(int(time.time()-p.stat().st_mtime < 5))" 2>/dev/null || echo 0)"
    [ "$age_ok" = "1" ] && break
  fi
  sleep 0.25
done

check_health
