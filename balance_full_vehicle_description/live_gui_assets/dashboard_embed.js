(() => {
  const _nbMatch = String(window.location.pathname || '').match(/^(\/notebook\/[^/]+)/);
  const NB_BASE = _nbMatch ? _nbMatch[1] : '/notebook/jupyter-nbyosirj-6m00hxcx';
  const PREFIX = `${NB_BASE}/files/live_gui_assets`;
  const BODY_NAMES = [
    'base_link',
    'left_thigh', 'left_shin', 'left_wheel', 'left_three_hole_rocker', 'left_upper_tie', 'left_front_crank', 'left_two_hole_coupler',
    'right_thigh', 'right_shin', 'right_wheel', 'right_three_hole_rocker', 'right_upper_tie', 'right_front_crank', 'right_two_hole_coupler',
    'gimbal_yaw_link', 'gimbal_pitch_link'
  ];
  const BODY_COLORS = {
    base_link: [0.20, 0.25, 0.32],
    left_wheel: [0.11, 0.12, 0.14],
    right_wheel: [0.11, 0.12, 0.14],
    left_thigh: [0.68, 0.72, 0.78],
    right_thigh: [0.68, 0.72, 0.78],
    left_shin: [0.64, 0.68, 0.74],
    right_shin: [0.64, 0.68, 0.74],
    left_front_crank: [0.35, 0.56, 0.80],
    right_front_crank: [0.35, 0.56, 0.80],
    left_three_hole_rocker: [0.46, 0.54, 0.64],
    right_three_hole_rocker: [0.46, 0.54, 0.64],
    left_upper_tie: [0.52, 0.58, 0.66],
    right_upper_tie: [0.52, 0.58, 0.66],
    left_two_hole_coupler: [0.52, 0.58, 0.66],
    right_two_hole_coupler: [0.52, 0.58, 0.66],
    gimbal_yaw_link: [0.28, 0.34, 0.42],
    gimbal_pitch_link: [0.85, 0.48, 0.18],
  };

  if (window.__rlLiveDestroy) {
    try { window.__rlLiveDestroy(); } catch (_) {}
  }
  const mountEl = document.getElementById('rl-nb-mount');
  const isDockedMode = Boolean(mountEl);
  if (!isDockedMode && !String(document.title || '').toLowerCase().includes('jupyterlab')) {
    try { document.title = '平衡步兵 RL 实时训练监控'; } catch (_) {}
  }
  const old = document.getElementById('rl-live-root');
  if (old) old.remove();

  const style = document.createElement('style');
  style.id = 'rl-live-style';
  const oldStyle = document.getElementById('rl-live-style');
  if (oldStyle) oldStyle.remove();
  style.textContent = `
    #rl-nb-mount { width: 100%; margin: 0; padding: 0; }
    .jp-Notebook .jp-Cell:has(#rl-nb-mount) { padding: 2px 4px !important; margin: 0 !important; }
    .jp-Notebook .jp-Cell:has(#rl-nb-mount) .jp-Cell-inputWrapper { display: none !important; }
    .jp-Notebook:has(#rl-nb-mount) { overflow: hidden !important; }
    .jp-Notebook .jp-OutputArea-child:has(#rl-nb-mount) { padding: 0 !important; }
    .jp-Notebook .jp-OutputPrompt:has(+ .jp-OutputArea-output #rl-nb-mount) { display: none !important; }
    #rl-live-root {
      background: #0b101b; color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      display: flex; flex-direction: column; overflow: hidden; user-select: none;
      box-sizing: border-box;
    }
    #rl-live-root.rl-docked {
      position: relative; width: 100%;
      height: calc(100vh - 124px); min-height: 320px;
      border-radius: 8px; border: 1px solid #1e293b;
    }
    #rl-live-root.rl-fullscreen {
      position: fixed; inset: 0; z-index: 99999;
      width: 100vw; height: 100vh; border-radius: 0; border: none;
    }
    .rl-topbar {
      height: 52px; flex: 0 0 52px;
      background: #111827; border-bottom: 1px solid #1e293b;
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 18px; gap: 16px;
    }
    .rl-brand { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; white-space: nowrap; }
    .rl-pulse {
      width: 10px; height: 10px; border-radius: 50%; background: #22c55e;
      box-shadow: 0 0 0 0 rgba(34,197,94,0.7);
      animation: rlPulse 1.6s infinite;
    }
    @keyframes rlPulse {
      0% { box-shadow: 0 0 0 0 rgba(34,197,94,0.75); }
      70% { box-shadow: 0 0 0 8px rgba(34,197,94,0); }
      100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
    }
    .rl-live-pill {
      background: rgba(34,197,94,0.14); color: #4ade80; border: 1px solid rgba(34,197,94,0.35);
      padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; letter-spacing: 0.3px;
    }
    .rl-top-metrics { display: flex; align-items: center; gap: 14px; font-size: 12.5px; white-space: nowrap; }
    .rl-kv { display: flex; flex-direction: column; align-items: flex-end; }
    .rl-kv-label { font-size: 11px; color: #94a3b8; }
    .rl-kv-val { font-family: "JetBrains Mono", Consolas, monospace; font-weight: 600; color: #f8fafc; font-size: 14px; }
    .rl-main { flex: 1; display: flex; min-height: 0; }
    .rl-native-pane { flex: 1.32; position: relative; min-width: 0; background: #0b101b; border-right: 1px solid #1e293b; display: flex; flex-direction: column; }
    .rl-native-iframe { width: 100%; height: 100%; border: 0; display: block; background: #0b101b; }
    .rl-viewport { flex: 1; position: relative; min-width: 0; background: #0b101b; }
    .rl-mode-group { display: flex; gap: 4px; background: #0b101b; padding: 3px; border-radius: 7px; border: 1px solid #1e293b; }
    .rl-mode-btn { background: transparent; color: #94a3b8; border: 0; padding: 4px 9px; border-radius: 5px; font-size: 11.5px; cursor: pointer; font-weight: 600; }
    .rl-mode-btn.active { background: #2563eb; color: #fff; }
    #rl-gl-canvas { width: 100%; height: 100%; display: block; cursor: grab; }
    #rl-gl-canvas:active { cursor: grabbing; }
    .rl-cam-bar {
      position: absolute; top: 14px; left: 14px; display: flex; gap: 8px; flex-wrap: wrap;
    }
    .rl-btn {
      background: rgba(17,24,39,0.85); color: #cbd5e1; border: 1px solid #334155;
      padding: 6px 12px; border-radius: 6px; font-size: 12px; cursor: pointer;
      backdrop-filter: blur(6px); transition: all 0.15s;
    }
    .rl-btn:hover, .rl-btn.active { background: #2563eb; color: #fff; border-color: #3b82f6; }
    .rl-push-banner {
      position: absolute; top: 14px; right: 14px;
      background: rgba(220,38,38,0.9); color: #fff; border: 1px solid #f87171;
      padding: 7px 14px; border-radius: 8px; font-size: 13px; font-weight: 600;
      display: none; box-shadow: 0 4px 16px rgba(220,38,38,0.45);
    }
    .rl-hud-bottom {
      position: absolute; bottom: 12px; left: 14px;
      background: rgba(17,24,39,0.78); border: 1px solid #1e293b; border-radius: 6px;
      padding: 6px 12px; font-size: 11px; color: #94a3b8;
    }
    .rl-sidebar {
      width: 430px; flex: 0 0 430px; background: #0f172a; border-left: 1px solid #1e293b;
      display: flex; flex-direction: column; overflow-y: auto; padding: 14px; gap: 12px;
    }
    .rl-card {
      background: #111827; border: 1px solid #1e293b; border-radius: 10px; padding: 12px;
    }
    .rl-card-title {
      font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px;
      display: flex; justify-content: space-between; align-items: center;
    }
    .rl-card-sub { font-size: 11px; color: #64748b; font-weight: 400; }
    .rl-pose-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .rl-pose-box {
      background: #0b101b; border: 1px solid #1e293b; border-radius: 6px; padding: 7px 9px;
    }
    .rl-pose-lbl { font-size: 11px; color: #94a3b8; }
    .rl-pose-num { font-family: "JetBrains Mono", Consolas, monospace; font-size: 14px; font-weight: 600; color: #f8fafc; margin-top: 2px; }
    .rl-torque-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; }
    .rl-torque-row:last-child { margin-bottom: 0; }
    .rl-torque-name { width: 88px; color: #cbd5e1; flex-shrink: 0; }
    .rl-torque-track {
      flex: 1; height: 10px; background: #0b101b; border: 1px solid #1e293b;
      border-radius: 5px; position: relative; overflow: hidden;
    }
    .rl-torque-center { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: #475569; }
    .rl-torque-fill { position: absolute; top: 1px; bottom: 1px; border-radius: 3px; transition: width 0.05s, left 0.05s; }
    .rl-torque-val { width: 62px; text-align: right; font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; color: #e2e8f0; }
    .rl-chart-wrap { height: 118px; width: 100%; position: relative; margin-bottom: 8px; }
    .rl-chart-wrap:last-child { margin-bottom: 0; }
    .rl-chart-canvas { width: 100%; height: 100%; display: block; }
    @media (max-height: 760px) {
      .rl-topbar { height: 42px; flex: 0 0 42px; padding: 0 14px; }
      .rl-brand { font-size: 13.5px; }
      .rl-kv-val { font-size: 13px; }
      .rl-sidebar { width: 320px; flex: 0 0 320px; padding: 7px 9px; gap: 7px; }
      .rl-card { padding: 8px 10px; border-radius: 8px; }
      .rl-card-title { margin-bottom: 5px; font-size: 12px; }
      .rl-pose-grid { gap: 6px; }
      .rl-pose-box { padding: 4px 7px; }
      .rl-pose-num { font-size: 12.5px; }
      .rl-torque-row { margin-bottom: 4px; font-size: 11px; }
      .rl-chart-wrap { height: 80px; margin-bottom: 6px; }
    }
  `;
  document.head.appendChild(style);

  const root = document.createElement('div');
  root.id = 'rl-live-root';
  root.innerHTML = `
    <div class="rl-topbar">
      <div class="rl-brand">
        <span class="rl-pulse"></span>
        <span>平衡步兵轮腿机器人 · 实时强化学习监控</span>
        <span class="rl-live-pill" id="rl-live-badge">LIVE · RTX 4090 · 3-Worker</span>
        <div class="rl-mode-group">
          <button class="rl-mode-btn active" data-vmode="dual">双视窗同屏</button>
          <button class="rl-mode-btn" data-vmode="native">原生 MuJoCo</button>
          <button class="rl-mode-btn" data-vmode="cad">CAD 网格</button>
        </div>
      </div>
      <div class="rl-top-metrics">
        <div class="rl-kv"><span class="rl-kv-label">总训练步数</span><span class="rl-kv-val" id="m-steps">--</span></div>
        <div class="rl-kv"><span class="rl-kv-label">吞吐率 (SPS)</span><span class="rl-kv-val" id="m-sps">--</span></div>
        <div class="rl-kv"><span class="rl-kv-label">迭代轮次</span><span class="rl-kv-val" id="m-update">--</span></div>
        <div class="rl-kv"><span class="rl-kv-label">评估满分率</span><span class="rl-kv-val" id="m-eval" style="color:#4ade80">--</span></div>
        <div class="rl-kv"><span class="rl-kv-label">显存占用</span><span class="rl-kv-val" id="m-vram">--</span></div>
      </div>
    </div>
    <div class="rl-main">
      <div class="rl-native-pane" id="rl-native-pane">
        <iframe class="rl-native-iframe" id="rl-native-iframe" src="${NB_BASE}/proxy/6080/mujoco_embed.html" allow="fullscreen"></iframe>
      </div>
      <div class="rl-viewport" id="rl-cad-pane">
        <canvas id="rl-gl-canvas"></canvas>
        <div class="rl-cam-bar">
          <button class="rl-btn active" data-cam="iso">跟随等轴测</button>
          <button class="rl-btn" data-cam="front">正视</button>
          <button class="rl-btn" data-cam="side">侧视</button>
          <button class="rl-btn" data-cam="top">俯视</button>
          <button class="rl-btn" id="rl-btn-close" style="background:rgba(127,29,29,0.75);border-color:#991b1b;">收起面板</button>
        </div>
        <div class="rl-push-banner" id="rl-push-banner">⚡ 外部推力扰动: 0.0 N</div>
        <div class="rl-hud-bottom" id="rl-hud-status">正在加载 17 个全车 CAD STL 网格...</div>
      </div>
      <div class="rl-sidebar">
        <div class="rl-card">
          <div class="rl-card-title"><span>机身实时姿态</span><span class="rl-card-sub" id="m-sim-t">t = 0.00s</span></div>
          <div class="rl-pose-grid">
            <div class="rl-pose-box"><div class="rl-pose-lbl">俯仰角 Pitch</div><div class="rl-pose-num" id="p-pitch">0.00°</div></div>
            <div class="rl-pose-box"><div class="rl-pose-lbl">横滚角 Roll</div><div class="rl-pose-num" id="p-roll">0.00°</div></div>
            <div class="rl-pose-box"><div class="rl-pose-lbl">离地净高 Z</div><div class="rl-pose-num" id="p-z">0.000 m</div></div>
            <div class="rl-pose-box"><div class="rl-pose-lbl">线速度 |v|</div><div class="rl-pose-num" id="p-drift">0.000 m</div></div>
            <div class="rl-pose-box"><div class="rl-pose-lbl">左轮转速</div><div class="rl-pose-num" id="p-wl">0.0 rad/s</div></div>
            <div class="rl-pose-box"><div class="rl-pose-lbl">右轮转速</div><div class="rl-pose-num" id="p-wr">0.0 rad/s</div></div>
          </div>
        </div>
        <div class="rl-card">
          <div class="rl-card-title"><span>6 路执行器实时扭矩</span><span class="rl-card-sub">铁蛋 ±26N·m / 轮 ±4.2N·m + 250N气弹簧</span></div>
          <div id="rl-torque-list"></div>
        </div>
        <div class="rl-card">
          <div class="rl-card-title"><span>PPO 训练演化曲线</span><span class="rl-card-sub" id="m-hist-count">0 点</span></div>
          <div class="rl-chart-wrap"><canvas class="rl-chart-canvas" id="c-return"></canvas></div>
          <div class="rl-chart-wrap"><canvas class="rl-chart-canvas" id="c-stand"></canvas></div>
          <div class="rl-chart-wrap"><canvas class="rl-chart-canvas" id="c-loss"></canvas></div>
        </div>
      </div>
    </div>
  `;
  root.className = isDockedMode ? 'rl-docked' : 'rl-fullscreen';
  (mountEl || document.body).appendChild(root);

  const actionBtn = document.getElementById('rl-btn-close');
  if (isDockedMode) {
    actionBtn.textContent = '网页全屏';
    actionBtn.style.background = 'rgba(37,99,235,0.32)';
    actionBtn.style.borderColor = '#3b82f6';
    actionBtn.onclick = () => {
      const goFull = root.classList.contains('rl-docked');
      root.classList.toggle('rl-docked', !goFull);
      root.classList.toggle('rl-fullscreen', goFull);
      actionBtn.textContent = goFull ? '返回工作区' : '网页全屏';
      setTimeout(() => redrawAllCharts(), 40);
    };
  } else {
    actionBtn.onclick = () => {
      window.__rlLiveDestroy && window.__rlLiveDestroy();
    };
  }


  const nativePane = document.getElementById('rl-native-pane');
  const cadPane = document.getElementById('rl-cad-pane');
  document.querySelectorAll('[data-vmode]').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('[data-vmode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const m = btn.getAttribute('data-vmode');
      nativePane.style.display = (m === 'dual' || m === 'native') ? 'flex' : 'none';
      cadPane.style.display = (m === 'dual' || m === 'cad') ? 'block' : 'none';
      setTimeout(() => redrawAllCharts(), 50);
    };
  });

  const torqueMeta = [
    { name: '左前髋', max: 26.0, color: '#38bdf8' },
    { name: '左后髋', max: 26.0, color: '#38bdf8' },
    { name: '右前髋', max: 26.0, color: '#818cf8' },
    { name: '右后髋', max: 26.0, color: '#818cf8' },
    { name: '左轮 M3508', max: 4.2, color: '#34d399' },
    { name: '右轮 M3508', max: 4.2, color: '#34d399' },
  ];
  const tList = document.getElementById('rl-torque-list');
  const tBars = torqueMeta.map((m) => {
    const row = document.createElement('div');
    row.className = 'rl-torque-row';
    row.innerHTML = `
      <span class="rl-torque-name">${m.name}</span>
      <div class="rl-torque-track"><div class="rl-torque-center"></div><div class="rl-torque-fill" style="background:${m.color};left:50%;width:0%"></div></div>
      <span class="rl-torque-val">0.00</span>
    `;
    tList.appendChild(row);
    return {
      max: m.max,
      fill: row.querySelector('.rl-torque-fill'),
      val: row.querySelector('.rl-torque-val'),
    };
  });

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }
  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
    const o = new Float32Array(16);
    o[0] = f / aspect; o[5] = f; o[10] = (far + near) * nf; o[11] = -1; o[14] = 2 * far * near * nf;
    return o;
  }
  function mat4LookAt(eye, center, up) {
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let len = Math.hypot(zx, zy, zz) || 1; zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1; xx /= len; xy /= len; xz /= len;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    const o = new Float32Array(16);
    o[0] = xx; o[1] = yx; o[2] = zx; o[3] = 0;
    o[4] = xy; o[5] = yy; o[6] = zy; o[7] = 0;
    o[8] = xz; o[9] = yz; o[10] = zz; o[11] = 0;
    o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    o[15] = 1;
    return o;
  }
  function mat4FromPosQuat(px, py, pz, w, x, y, z) {
    const xx = x * x, yy = y * y, zz = z * z;
    const xy = x * y, xz = x * z, yz = y * z;
    const wx = w * x, wy = w * y, wz = w * z;
    return new Float32Array([
      1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy), 0,
      2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx), 0,
      2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy), 0,
      px, py, pz, 1
    ]);
  }
  function mat4FromPosQuatScale(px, py, pz, w, x, y, z, sx, sy, sz) {
    const xx = x * x, yy = y * y, zz = z * z;
    const xy = x * y, xz = x * z, yz = y * z;
    const wx = w * x, wy = w * y, wz = w * z;
    return new Float32Array([
      (1 - 2 * (yy + zz)) * sx, 2 * (xy + wz) * sx, 2 * (xz - wy) * sx, 0,
      2 * (xy - wz) * sy, (1 - 2 * (xx + zz)) * sy, 2 * (yz + wx) * sy, 0,
      2 * (xz + wy) * sz, 2 * (yz - wx) * sz, (1 - 2 * (xx + yy)) * sz, 0,
      px, py, pz, 1
    ]);
  }

  const canvas = document.getElementById('rl-gl-canvas');
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
  if (!gl) {
    document.getElementById('rl-hud-status').textContent = 'WebGL2 不可用';
    return;
  }

  function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function createProgram(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  const meshProg = createProgram(
    `#version 300 es
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec3 aNorm;
    uniform mat4 uVP;
    uniform mat4 uModel;
    out vec3 vNorm;
    out vec3 vWorld;
    void main() {
      vec4 w = uModel * vec4(aPos, 1.0);
      vWorld = w.xyz;
      vec3 c0 = uModel[0].xyz / max(length(uModel[0].xyz), 1e-5);
      vec3 c1 = uModel[1].xyz / max(length(uModel[1].xyz), 1e-5);
      vec3 c2 = uModel[2].xyz / max(length(uModel[2].xyz), 1e-5);
      vNorm = c0 * aNorm.x + c1 * aNorm.y + c2 * aNorm.z;
      gl_Position = uVP * w;
    }`,
    `#version 300 es
    precision highp float;
    in vec3 vNorm;
    in vec3 vWorld;
    uniform vec3 uColor;
    uniform vec3 uEmissive;
    uniform vec3 uCamPos;
    uniform float uTerrainGrid;
    uniform vec2 uFocusXY;
    uniform vec3 uWheelL3;
    uniform vec3 uWheelR3;
    out vec4 outColor;
    void main() {
      vec3 N = normalize(vNorm);
      vec3 V = normalize(uCamPos - vWorld);
      vec3 L1 = normalize(vec3(2.2, -1.8, 3.8));
      vec3 L2 = normalize(vec3(-2.0, 2.4, 1.4));
      float d1 = max(dot(N, L1), 0.0);
      float d2 = max(dot(N, L2), 0.0) * 0.35;
      float hemi = 0.5 + 0.5 * N.z;
      vec3 amb = mix(vec3(0.14, 0.16, 0.20), vec3(0.36, 0.42, 0.52), hemi);
      vec3 H = normalize(L1 + V);
      float spec = pow(max(dot(N, H), 0.0), 36.0) * (uTerrainGrid > 0.5 ? 0.10 : 0.28);
      vec3 col = uColor * (amb + d1 * 0.85 + d2) + vec3(spec) + uEmissive;
      if (uTerrainGrid > 0.5) {
        vec2 gp = vWorld.xy * 2.0;
        vec2 g = abs(fract(gp - 0.5) - 0.5) / max(fwidth(gp), vec2(1e-4));
        float line = (1.0 - min(min(g.x, g.y), 1.0)) * smoothstep(0.20, 0.55, abs(N.z));
        col = mix(col, col * 1.38 + vec3(0.10, 0.14, 0.18), line * 0.48);
        float elevTint = clamp(vWorld.z * 0.85, 0.0, 1.0);
        col += vec3(0.10, 0.07, 0.03) * elevTint;
        float dl = length(vWorld - vec3(uWheelL3.xy, uWheelL3.z - 0.073));
        float dr = length(vWorld - vec3(uWheelR3.xy, uWheelR3.z - 0.073));
        float sh = min(smoothstep(0.03, 0.17, dl), smoothstep(0.03, 0.17, dr));
        col *= mix(0.38, 1.0, sh);
        float fog = smoothstep(14.0, 32.0, length(vWorld.xy - uFocusXY));
        col = mix(col, vec3(0.043, 0.063, 0.106), fog);
      }
      outColor = vec4(col, 1.0);
    }`
  );

  const groundProg = createProgram(
    `#version 300 es
    layout(location=0) in vec3 aPos;
    uniform mat4 uVP;
    uniform vec2 uFocusXY;
    out vec3 vWorld;
    void main() {
      vec3 wp = vec3(aPos.xy + floor(uFocusXY), 0.0);
      vWorld = wp;
      gl_Position = uVP * vec4(wp, 1.0);
    }`,
    `#version 300 es
    precision highp float;
    in vec3 vWorld;
    uniform vec2 uFocusXY;
    uniform vec3 uWheelL3;
    uniform vec3 uWheelR3;
    out vec4 outColor;
    void main() {
      vec2 p = vWorld.xy;
      float c = mod(floor(p.x * 2.0) + floor(p.y * 2.0), 2.0);
      vec3 base = mix(vec3(0.085, 0.11, 0.16), vec3(0.115, 0.145, 0.205), c);
      vec2 g = abs(fract(p - 0.5) - 0.5) / fwidth(p);
      float line = 1.0 - min(min(g.x, g.y), 1.0);
      base = mix(base, vec3(0.22, 0.30, 0.42), line * 0.45);
      float dl = length(vec3(p, 0.0) - vec3(uWheelL3.xy, uWheelL3.z - 0.073));
      float dr = length(vec3(p, 0.0) - vec3(uWheelR3.xy, uWheelR3.z - 0.073));
      float sh = min(smoothstep(0.03, 0.16, dl), smoothstep(0.03, 0.16, dr));
      base *= mix(0.32, 1.0, sh);
      float dist = length(p - uFocusXY);
      float fog = smoothstep(9.0, 26.0, dist);
      vec3 col = mix(base, vec3(0.043, 0.063, 0.106), fog);
      outColor = vec4(col, 1.0);
    }`
  );

  const gVao = gl.createVertexArray();
  gl.bindVertexArray(gVao);
  const gBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, gBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
    -30, -30, 0,  30, -30, 0,  30, 30, 0,
    -30, -30, 0,  30, 30, 0,  -30, 30, 0
  ]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  function createArrowMesh() {
    const verts = [], norms = [];
    const segs = 16;
    function pushTri(a, b, c) {
      const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2];
      const vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
      let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      verts.push(...a, ...b, ...c);
      norms.push(nx,ny,nz, nx,ny,nz, nx,ny,nz);
    }
    const rShaft = 0.016, rHead = 0.040, xSplit = 0.72;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
      const y0 = Math.cos(a0), z0 = Math.sin(a0), y1 = Math.cos(a1), z1 = Math.sin(a1);
      pushTri([0, y0*rShaft, z0*rShaft], [xSplit, y0*rShaft, z0*rShaft], [xSplit, y1*rShaft, z1*rShaft]);
      pushTri([0, y0*rShaft, z0*rShaft], [xSplit, y1*rShaft, z1*rShaft], [0, y1*rShaft, z1*rShaft]);
      pushTri([xSplit, y0*rHead, z0*rHead], [1.0, 0, 0], [xSplit, y1*rHead, z1*rHead]);
      pushTri([xSplit, 0, 0], [xSplit, y1*rHead, z1*rHead], [xSplit, y0*rHead, z0*rHead]);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const nb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norms), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return { vao, count: verts.length / 3 };
  }
  const arrowMesh = createArrowMesh();

  function createUnitBoxMesh() {
    const faces = [
      { n: [1, 0, 0], v: [[1,-1,-1],[1,1,-1],[1,1,1], [1,-1,-1],[1,1,1],[1,-1,1]] },
      { n: [-1, 0, 0], v: [[-1,-1,-1],[-1,-1,1],[-1,1,1], [-1,-1,-1],[-1,1,1],[-1,1,-1]] },
      { n: [0, 1, 0], v: [[-1,1,-1],[-1,1,1],[1,1,1], [-1,1,-1],[1,1,1],[1,1,-1]] },
      { n: [0, -1, 0], v: [[-1,-1,-1],[1,-1,-1],[1,-1,1], [-1,-1,-1],[1,-1,1],[-1,-1,1]] },
      { n: [0, 0, 1], v: [[-1,-1,1],[1,-1,1],[1,1,1], [-1,-1,1],[1,1,1],[-1,1,1]] },
      { n: [0, 0, -1], v: [[-1,-1,-1],[-1,1,-1],[1,1,-1], [-1,-1,-1],[1,1,-1],[1,-1,-1]] },
    ];
    const verts = [], norms = [];
    for (const f of faces) {
      for (const p of f.v) {
        verts.push(p[0], p[1], p[2]);
        norms.push(f.n[0], f.n[1], f.n[2]);
      }
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const nb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norms), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return { vao, count: verts.length / 3 };
  }
  const unitBoxMesh = createUnitBoxMesh();

  function buildHfieldMesh(hf) {
    const n = hf.n;
    const hx = hf.half_xy[0], hy = hf.half_xy[1];
    const cx = hf.pos[0], cy = hf.pos[1];
    const zArr = hf.z;
    const dx = (2 * hx) / (n - 1);
    const dy = (2 * hy) / (n - 1);
    const zAt = (i, j) => zArr[Math.max(0, Math.min(n - 1, i)) * n + Math.max(0, Math.min(n - 1, j))];
    const nAt = (i, j) => {
      const dzdx = (zAt(i + 1, j) - zAt(i - 1, j)) / (2 * dx);
      const dzdy = (zAt(i, j + 1) - zAt(i, j - 1)) / (2 * dy);
      const nx = -dzdx, ny = -dzdy, nz = 1.0;
      const l = Math.hypot(nx, ny, nz) || 1.0;
      return [nx / l, ny / l, nz / l];
    };
    const pAt = (i, j) => [cx - hx + i * dx, cy - hy + j * dy, zAt(i, j)];
    const triCount = (n - 1) * (n - 1) * 2;
    const verts = new Float32Array(triCount * 9);
    const norms = new Float32Array(triCount * 9);
    let k = 0;
    function pushV(p, nm) {
      verts[k] = p[0]; verts[k + 1] = p[1]; verts[k + 2] = p[2];
      norms[k] = nm[0]; norms[k + 1] = nm[1]; norms[k + 2] = nm[2];
      k += 3;
    }
    for (let i = 0; i < n - 1; i++) {
      for (let j = 0; j < n - 1; j++) {
        const p00 = pAt(i, j), p10 = pAt(i + 1, j), p01 = pAt(i, j + 1), p11 = pAt(i + 1, j + 1);
        const n00 = nAt(i, j), n10 = nAt(i + 1, j), n01 = nAt(i, j + 1), n11 = nAt(i + 1, j + 1);
        pushV(p00, n00); pushV(p10, n10); pushV(p11, n11);
        pushV(p00, n00); pushV(p11, n11); pushV(p01, n01);
      }
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const nb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nb);
    gl.bufferData(gl.ARRAY_BUFFER, norms, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return {
      vao,
      count: triCount * 3,
      model: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
      color: [
        (hf.rgba ? hf.rgba[0] : 0.53) * 0.82,
        (hf.rgba ? hf.rgba[1] : 0.60) * 0.82,
        (hf.rgba ? hf.rgba[2] : 0.48) * 0.82
      ]
    };
  }

  let terrainBoxes = [];
  let terrainHfields = [];
  async function loadArenaTerrain() {
    if (stopped) return;
    try {
      const r = await fetch(`${PREFIX}/arena_terrain.json?t=${Date.now()}`, { cache: 'no-store' });
      if (r.ok) {
        const data = await r.json();
        terrainBoxes = (data.boxes || []).map((b) => ({
          cx: b[0],
          cy: b[1],
          model: mat4FromPosQuatScale(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]),
          color: [b[10] * 0.92 + 0.05, b[11] * 0.88 + 0.04, b[12] * 0.82 + 0.03],
        }));
        terrainHfields = (data.hfields || []).map((hf) => buildHfieldMesh(hf));
        return;
      }
    } catch (_) {}
    if (!stopped) setTimeout(loadArenaTerrain, 1500);
  }
  loadArenaTerrain();

  function parseBinarySTL(buf) {
    const dv = new DataView(buf);
    const count = dv.getUint32(80, true);
    const pos = new Float32Array(count * 9);
    const norm = new Float32Array(count * 9);
    let off = 84;
    for (let i = 0; i < count; i++) {
      const x0 = dv.getFloat32(off + 12, true), y0 = dv.getFloat32(off + 16, true), z0 = dv.getFloat32(off + 20, true);
      const x1 = dv.getFloat32(off + 24, true), y1 = dv.getFloat32(off + 28, true), z1 = dv.getFloat32(off + 32, true);
      const x2 = dv.getFloat32(off + 36, true), y2 = dv.getFloat32(off + 40, true), z2 = dv.getFloat32(off + 44, true);
      const ux = x1 - x0, uy = y1 - y0, uz = z1 - z0;
      const vx = x2 - x0, vy = y2 - y0, vz = z2 - z0;
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const p = i * 9;
      pos[p] = x0; pos[p+1] = y0; pos[p+2] = z0;
      pos[p+3] = x1; pos[p+4] = y1; pos[p+5] = z1;
      pos[p+6] = x2; pos[p+7] = y2; pos[p+8] = z2;
      norm[p] = nx; norm[p+1] = ny; norm[p+2] = nz;
      norm[p+3] = nx; norm[p+4] = ny; norm[p+5] = nz;
      norm[p+6] = nx; norm[p+7] = ny; norm[p+8] = nz;
      off += 50;
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const pb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pb);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const nb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nb);
    gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return { vao, count: count * 3 };
  }

  const bodyMeshes = new Array(BODY_NAMES.length).fill(null);
  let loadedCount = 0;
  Promise.all(BODY_NAMES.map(async (name, idx) => {
    const r = await fetch(`${PREFIX}/meshes/${name}.stl`);
    if (!r.ok) throw new Error(`STL ${name} HTTP ${r.status}`);
    const buf = await r.arrayBuffer();
    bodyMeshes[idx] = { ...parseBinarySTL(buf), color: BODY_COLORS[name] || [0.6, 0.6, 0.6] };
    loadedCount++;
    document.getElementById('rl-hud-status').textContent =
      loadedCount === BODY_NAMES.length
        ? '17 个全车 CAD STL 网格已就绪 · 左键旋转 / 滚轮缩放 / 右键平移'
        : `正在加载 CAD STL 网格 (${loadedCount}/${BODY_NAMES.length})...`;
  })).catch((e) => {
    document.getElementById('rl-hud-status').textContent = '网格加载失败: ' + e.message;
  });

  const cam = { yaw: 0.72, pitch: 0.34, dist: 1.68, target: [0, 0, 0.32], followPos: [0, 0, 0.32], initialized: false, lastEpId: -1, follow: true, panOffset: [0, 0, 0] };
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.getAttribute('data-cam');
      cam.panOffset = [0, 0, 0];
      cam.follow = true;
      if (mode === 'iso') { cam.yaw = 0.72; cam.pitch = 0.34; cam.dist = 1.68; }
      else if (mode === 'front') { cam.yaw = 0.0; cam.pitch = 0.18; cam.dist = 1.50; }
      else if (mode === 'side') { cam.yaw = Math.PI / 2; cam.pitch = 0.18; cam.dist = 1.50; }
      else if (mode === 'top') { cam.yaw = 0.0; cam.pitch = 1.45; cam.dist = 2.15; }
    };
  });

  let dragMode = null, lastX = 0, lastY = 0;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('mousedown', (e) => {
    dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
    lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragMode) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragMode === 'orbit') {
      cam.yaw -= dx * 0.008;
      cam.pitch = Math.max(-0.1, Math.min(1.48, cam.pitch + dy * 0.008));
    } else {
      const s = cam.dist * 0.0015;
      cam.panOffset[0] += (Math.sin(cam.yaw) * dx) * s;
      cam.panOffset[1] -= (Math.cos(cam.yaw) * dx) * s;
      cam.panOffset[2] += dy * s;
    }
  });
  window.addEventListener('mouseup', () => { dragMode = null; });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    cam.dist = Math.max(0.45, Math.min(4.8, cam.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  const queue = [];
  let lastSeq = -1;
  let curFrame = null, nextFrame = null, interp = 0;
  let lastHistLen = -1, lastHistStep = -1;
  let latestHist = [];
  let stopped = false;

  function redrawAllCharts() {
    if (!latestHist || !latestHist.length) return;
    drawChart('c-return', '平均回报 (Return)', latestHist, (d) => d.return_mean, '#38bdf8', null);
    drawChart('c-stand', '存活时长 (Max 10s)', latestHist, (d) => d.standing_s, '#4ade80', 10.0);
    drawChart('c-loss', 'PPO Loss', latestHist, (d) => d.loss, '#f59e0b', null);
  }
  const ro = new ResizeObserver(() => { if (!stopped) redrawAllCharts(); });
  ro.observe(root);

  function drawChart(canvasId, title, data, accessor, color, refLine) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0b101b';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#1e293b';
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

    const vals = [];
    for (const d of data) {
      const v = accessor(d);
      if (v !== null && v !== undefined && Number.isFinite(v)) vals.push({ s: d.steps, v });
    }
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px sans-serif';
    const lastV = vals.length ? vals[vals.length - 1].v : 0;
    const fmtV = Math.abs(lastV) < 0.1 && lastV !== 0 ? lastV.toFixed(4) : lastV.toFixed(2);
    ctx.fillText(`${title}: ${fmtV}`, 8, 15);
    if (vals.length < 2) return;

    let minV = Math.min(...vals.map((p) => p.v));
    let maxV = Math.max(...vals.map((p) => p.v));
    if (refLine !== null && refLine !== undefined) {
      minV = Math.min(minV, refLine);
      maxV = Math.max(maxV, refLine);
    }
    if (maxV - minV < 1e-4) { maxV += 1; minV -= 1; }
    const padL = 8, padR = 8, padT = 22, padB = 8;
    const pw = w - padL - padR, ph = h - padT - padB;
    const s0 = vals[0].s, s1 = Math.max(vals[vals.length - 1].s, s0 + 1);

    if (refLine !== null && refLine !== undefined) {
      const ry = padT + ph * (1 - (refLine - minV) / (maxV - minV));
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(74,222,128,0.5)';
      ctx.beginPath(); ctx.moveTo(padL, ry); ctx.lineTo(w - padR, ry); ctx.stroke();
      ctx.restore();
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    vals.forEach((pt, idx) => {
      const x = padL + ((pt.s - s0) / (s1 - s0)) * pw;
      const y = padT + ph * (1 - (pt.v - minV) / (maxV - minV));
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  async function pollStream() {
    if (stopped) return;
    try {
      const r = await fetch(`${PREFIX}/live_stream.json?t=${Date.now()}`, { cache: 'no-store' });
      if (r.ok) {
        const data = await r.json();
        const tel = data.telemetry || {};
        document.getElementById('m-steps').textContent = (tel.steps || 0).toLocaleString();
        const dispSps = tel.aggregate_sps != null ? tel.aggregate_sps : (tel.sps || 0);
        const wCount = tel.worker_count || 0;
        document.getElementById('m-sps').textContent = wCount > 1 ? `${dispSps.toFixed(0)} (${wCount}x)` : dispSps.toFixed(0);
        document.getElementById('m-update').textContent = `#${tel.update || 0}`;
        const evalRate = tel.eval_full_rate != null ? `${(tel.eval_full_rate * 100).toFixed(0)}% (${(tel.eval_standing || 0).toFixed(2)}s)` : `${(tel.full_rate * 100 || 0).toFixed(0)}%`;
        document.getElementById('m-eval').textContent = evalRate;
        document.getElementById('m-vram').textContent = `${tel.gpu_mem_used_mb || 0} / ${tel.gpu_mem_total_mb || 24564} MiB`;
        if (tel.gpu_name) {
          const shortGpu = tel.gpu_name.replace('NVIDIA GeForce ', '').replace('NVIDIA ', '');
          const wTag = wCount > 0 ? ` · ${wCount}W` : '';
          document.getElementById('rl-live-badge').textContent = `LIVE · ${shortGpu}${wTag} · Lv.${tel.curriculum_level ?? 0}`;
        }

        const hist = data.history || [];
        const tailStep = hist.length ? hist[hist.length - 1].steps : -1;
        if (hist.length !== lastHistLen || tailStep !== lastHistStep) {
          lastHistLen = hist.length;
          lastHistStep = tailStep;
          latestHist = hist;
          const mSteps = ((tel.steps || tailStep || 0) / 1e6).toFixed(2);
          document.getElementById('m-hist-count').textContent = `0 → ${mSteps}M 步`;
          redrawAllCharts();
        }

        const frames = data.frames || [];
        if (frames.length && frames[frames.length - 1].seq < lastSeq) {
          lastSeq = -1;
          queue.length = 0;
        }
        for (const f of frames) {
          if (f.seq > lastSeq) {
            queue.push(f);
            lastSeq = f.seq;
          }
        }
        if (queue.length > 40) {
          queue.splice(0, queue.length - 20);
        }
        if ((!curFrame || document.hidden) && queue.length > 0) {
          curFrame = queue[queue.length - 1];
          nextFrame = null;
          interp = 0;
          document.getElementById('m-sim-t').textContent = `${curFrame.zone || '多场景'} · vx=${curFrame.cmd ? curFrame.cmd[0].toFixed(1) : '0.0'} · t=${curFrame.t.toFixed(1)}s`;
          document.getElementById('p-pitch').textContent = `${curFrame.pitch_deg.toFixed(2)}°`;
          document.getElementById('p-roll').textContent = `${curFrame.roll_deg.toFixed(2)}°`;
          document.getElementById('p-z').textContent = `${curFrame.z_m.toFixed(3)} m`;
          document.getElementById('p-drift').textContent = `${curFrame.drift_m.toFixed(2)} m/s`;
          document.getElementById('p-wl').textContent = `${curFrame.wheel_w[0].toFixed(1)} rad/s`;
          document.getElementById('p-wr').textContent = `${curFrame.wheel_w[1].toFixed(1)} rad/s`;
        }
      }
    } catch (_) {}
    if (!stopped) setTimeout(pollStream, 120);
  }
  pollStream();

  let lastRafT = performance.now();
  let rafId = 0;

  function lerpFrame(a, b, t) {
    if (!b) return a;
    if (a.ep_id !== undefined && b.ep_id !== undefined && a.ep_id !== b.ep_id) {
      return t < 0.5 ? a : b;
    }
    if (a.bodies && b.bodies && a.bodies[0] && b.bodies[0]) {
      const jump = Math.hypot(
        b.bodies[0][0] - a.bodies[0][0],
        b.bodies[0][1] - a.bodies[0][1],
        b.bodies[0][2] - a.bodies[0][2]
      );
      if (jump > 0.45) {
        return t < 0.5 ? a : b;
      }
    }
    const bodies = a.bodies.map((ba, i) => {
      const bb = b.bodies[i];
      const px = ba[0] + (bb[0] - ba[0]) * t;
      const py = ba[1] + (bb[1] - ba[1]) * t;
      const pz = ba[2] + (bb[2] - ba[2]) * t;
      let dot = ba[3]*bb[3] + ba[4]*bb[4] + ba[5]*bb[5] + ba[6]*bb[6];
      const s = dot < 0 ? -1 : 1;
      let w = ba[3] + (s*bb[3] - ba[3]) * t;
      let x = ba[4] + (s*bb[4] - ba[4]) * t;
      let y = ba[5] + (s*bb[5] - ba[5]) * t;
      let z = ba[6] + (s*bb[6] - ba[6]) * t;
      const l = Math.hypot(w, x, y, z) || 1;
      return [px, py, pz, w/l, x/l, y/l, z/l];
    });
    return { ...a, bodies };
  }

  function render(now) {
    if (stopped) return;
    const dt = Math.min(0.05, (now - lastRafT) / 1000);
    lastRafT = now;

    if (!curFrame && queue.length > 0) {
      curFrame = queue.shift();
      nextFrame = queue.shift() || null;
      interp = 0;
    }
    if (curFrame) {
      if (!nextFrame && queue.length > 0) nextFrame = queue.shift();
      if (nextFrame) {
        const speed = queue.length > 12 ? 34.0 : (queue.length > 5 ? 27.0 : 24.0);
        interp += dt * speed;
        while (interp >= 1.0 && nextFrame) {
          curFrame = nextFrame;
          nextFrame = queue.shift() || null;
          interp -= 1.0;
        }
        if (!nextFrame) interp = 0;
      }
    }

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w > 0 && h > 0 && (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr))) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.043, 0.063, 0.106, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const frame = curFrame ? lerpFrame(curFrame, nextFrame, interp) : null;
    if (frame) {
      const basePos = frame.bodies[0];
      const targetZ = basePos[2] - 0.03;
      const epNow = frame.ep_id !== undefined ? frame.ep_id : -1;
      if (
        !cam.initialized ||
        (epNow !== -1 && epNow !== cam.lastEpId) ||
        Math.hypot(basePos[0] - cam.followPos[0], basePos[1] - cam.followPos[1], targetZ - cam.followPos[2]) > 1.2
      ) {
        cam.followPos = [basePos[0], basePos[1], targetZ];
        cam.initialized = true;
        cam.lastEpId = epNow;
      } else {
        const aXY = Math.min(1.0, dt * 18.0);
        const aZ = Math.min(1.0, dt * 12.0);
        cam.followPos[0] += (basePos[0] - cam.followPos[0]) * aXY;
        cam.followPos[1] += (basePos[1] - cam.followPos[1]) * aXY;
        cam.followPos[2] += (targetZ - cam.followPos[2]) * aZ;
      }
      cam.target = [
        cam.followPos[0] + cam.panOffset[0],
        cam.followPos[1] + cam.panOffset[1],
        cam.followPos[2] + cam.panOffset[2]
      ];

      document.getElementById('m-sim-t').textContent = `${curFrame.zone || '多场景'} · vx=${curFrame.cmd ? curFrame.cmd[0].toFixed(1) : '0.0'} · t=${curFrame.t.toFixed(1)}s`;
      document.getElementById('p-pitch').textContent = `${curFrame.pitch_deg.toFixed(2)}°`;
      document.getElementById('p-roll').textContent = `${curFrame.roll_deg.toFixed(2)}°`;
      document.getElementById('p-z').textContent = `${curFrame.z_m.toFixed(3)} m`;
      document.getElementById('p-drift').textContent = `${curFrame.drift_m.toFixed(2)} m/s`;
      document.getElementById('p-wl').textContent = `${curFrame.wheel_w[0].toFixed(1)} rad/s`;
      document.getElementById('p-wr').textContent = `${curFrame.wheel_w[1].toFixed(1)} rad/s`;

      curFrame.tau.forEach((v, i) => {
        const b = tBars[i];
        const frac = Math.min(1, Math.abs(v) / b.max) * 50;
        if (v >= 0) {
          b.fill.style.left = '50%';
          b.fill.style.width = `${frac}%`;
        } else {
          b.fill.style.left = `${50 - frac}%`;
          b.fill.style.width = `${frac}%`;
        }
        b.val.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
      });

      const pxy = curFrame.push_xy || [0, 0];
      const pMag = Math.hypot(pxy[0], pxy[1]);
      const pBanner = document.getElementById('rl-push-banner');
      if (pMag > 0.5) {
        pBanner.style.display = 'block';
        pBanner.textContent = `⚡ 外部推力扰动: ${pMag.toFixed(1)} N`;
      } else {
        pBanner.style.display = 'none';
      }
    }

    const eye = [
      cam.target[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
      cam.target[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
      cam.target[2] + cam.dist * Math.sin(cam.pitch)
    ];
    const vp = mat4Mul(
      mat4Perspective(45 * Math.PI / 180, Math.max(0.1, canvas.width / Math.max(1, canvas.height)), 0.03, 55.0),
      mat4LookAt(eye, cam.target, [0, 0, 1])
    );

    const wl = frame ? frame.bodies[3] : [0, 0.22, 0.075];
    const wr = frame ? frame.bodies[10] : [0, -0.22, 0.075];
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.0, 1.0);
    gl.useProgram(groundProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(groundProg, 'uVP'), false, vp);
    gl.uniform2f(gl.getUniformLocation(groundProg, 'uFocusXY'), cam.target[0], cam.target[1]);
    gl.uniform3f(gl.getUniformLocation(groundProg, 'uWheelL3'), wl[0], wl[1], wl[2]);
    gl.uniform3f(gl.getUniformLocation(groundProg, 'uWheelR3'), wr[0], wr[1], wr[2]);
    gl.bindVertexArray(gVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    gl.useProgram(meshProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, 'uVP'), false, vp);
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uCamPos'), eye[0], eye[1], eye[2]);
    gl.uniform2f(gl.getUniformLocation(meshProg, 'uFocusXY'), cam.target[0], cam.target[1]);
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uWheelL3'), wl[0], wl[1], wl[2]);
    gl.uniform3f(gl.getUniformLocation(meshProg, 'uWheelR3'), wr[0], wr[1], wr[2]);
    const uModel = gl.getUniformLocation(meshProg, 'uModel');
    const uColor = gl.getUniformLocation(meshProg, 'uColor');
    const uEmissive = gl.getUniformLocation(meshProg, 'uEmissive');
    const uTerrainGrid = gl.getUniformLocation(meshProg, 'uTerrainGrid');
    gl.uniform3f(uEmissive, 0, 0, 0);

    if (terrainBoxes.length > 0 || terrainHfields.length > 0) {
      gl.uniform1f(uTerrainGrid, 1.0);
      gl.bindVertexArray(unitBoxMesh.vao);
      for (let i = 0; i < terrainBoxes.length; i++) {
        const tb = terrainBoxes[i];
        if (Math.hypot(tb.cx - cam.target[0], tb.cy - cam.target[1]) > 36.0) continue;
        gl.uniformMatrix4fv(uModel, false, tb.model);
        gl.uniform3f(uColor, tb.color[0], tb.color[1], tb.color[2]);
        gl.drawArrays(gl.TRIANGLES, 0, unitBoxMesh.count);
      }
      for (let i = 0; i < terrainHfields.length; i++) {
        const hf = terrainHfields[i];
        gl.uniformMatrix4fv(uModel, false, hf.model);
        gl.uniform3f(uColor, hf.color[0], hf.color[1], hf.color[2]);
        gl.bindVertexArray(hf.vao);
        gl.drawArrays(gl.TRIANGLES, 0, hf.count);
      }
    }

    if (frame) {
      gl.uniform1f(uTerrainGrid, 0.0);

      for (let i = 0; i < bodyMeshes.length; i++) {
        const m = bodyMeshes[i];
        if (!m) continue;
        const b = frame.bodies[i];
        const model = mat4FromPosQuat(b[0], b[1], b[2], b[3], b[4], b[5], b[6]);
        gl.uniformMatrix4fv(uModel, false, model);
        gl.uniform3f(uColor, m.color[0], m.color[1], m.color[2]);
        gl.bindVertexArray(m.vao);
        gl.drawArrays(gl.TRIANGLES, 0, m.count);
      }

      const pxy = curFrame.push_xy || [0, 0];
      const pMag = Math.hypot(pxy[0], pxy[1]);
      if (pMag > 0.5) {
        const angle = Math.atan2(pxy[1], pxy[0]);
        const arrowLen = Math.min(0.65, 0.28 + pMag * 0.008);
        const bp = frame.bodies[0];
        const dx = Math.cos(angle), dy = Math.sin(angle);
        const sx = bp[0] - dx * (arrowLen + 0.14);
        const sy = bp[1] - dy * (arrowLen + 0.14);
        const sz = bp[2] + 0.06;
        const c = Math.cos(angle), s = Math.sin(angle);
        const aModel = new Float32Array([
          c * arrowLen, s * arrowLen, 0, 0,
          -s, c, 0, 0,
          0, 0, 1, 0,
          sx, sy, sz, 1
        ]);
        gl.uniformMatrix4fv(uModel, false, aModel);
        gl.uniform3f(uColor, 1.0, 0.16, 0.16);
        gl.uniform3f(uEmissive, 0.45, 0.05, 0.05);
        gl.bindVertexArray(arrowMesh.vao);
        gl.drawArrays(gl.TRIANGLES, 0, arrowMesh.count);
      }
    }

    rafId = requestAnimationFrame(render);
  }
  rafId = requestAnimationFrame(render);

  window.__rlLiveDestroy = () => {
    stopped = true;
    try { ro.disconnect(); } catch (_) {}
    cancelAnimationFrame(rafId);
    root.remove();
    style.remove();
  };
})();
