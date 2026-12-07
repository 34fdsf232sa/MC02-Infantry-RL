#!/usr/bin/env bash
set -euo pipefail

export LP_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DISPLAY=:99

VENV_PY=/root/balance_runtime_20261207/venv/bin/python
ASSETS_DIR=/root/live_gui_assets
MESH_SRC=/root/balance_task_20261207/balance_full_vehicle_description/meshes_visual

mkdir -p "$ASSETS_DIR/meshes" /root/.config/openbox
cp -f "$MESH_SRC"/*.stl "$ASSETS_DIR/meshes/"
cp -f "$ASSETS_DIR/live_rl_dashboard.ipynb" /root/live_rl_dashboard.ipynb

cat >/root/.config/openbox/rc.xml <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc">
  <applications>
    <application class="*">
      <decor>no</decor>
      <maximized>yes</maximized>
    </application>
  </applications>
</openbox_config>
XML

pkill -f "native_mujoco_gui.py" || true
pkill -f "live_arena.py" || true
pkill -f "websockify.*6080" || true
pkill -f "x11vnc.*5900" || true
pkill -f "openbox" || true
pkill -f "Xvfb :99" || true
sleep 0.5

nohup Xvfb :99 -screen 0 960x880x24 -ac +extension GLX +render -noreset > "$ASSETS_DIR/xvfb.log" 2>&1 &
sleep 0.8
nohup openbox > "$ASSETS_DIR/openbox.log" 2>&1 &
sleep 0.4
nohup x11vnc -display :99 -rfbport 5900 -forever -shared -nopw > "$ASSETS_DIR/x11vnc.log" 2>&1 &
sleep 0.4
nohup websockify --web=/usr/share/novnc 6080 localhost:5900 > "$ASSETS_DIR/novnc.log" 2>&1 &
sleep 0.3

nohup "$VENV_PY" -u "$ASSETS_DIR/native_mujoco_gui.py" > "$ASSETS_DIR/native_mujoco.log" 2>&1 &
nohup "$VENV_PY" -u "$ASSETS_DIR/live_arena.py" > "$ASSETS_DIR/live_arena.log" 2>&1 &

echo "4090 GUI stack started cleanly"
