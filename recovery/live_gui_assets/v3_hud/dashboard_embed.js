/* MC02 // RL HUD v3 — calm, native-MuJoCo-first + dynamic task/pose switcher. */
setTimeout(function () {
(() => {
  'use strict';
  const CFG = Object.assign({
    variant: 'notebook',
    mode: 'live',
    targetSteps: 60000000,
    shutdownAt: null,
    bootAt: null,
    variantLabel: '',
    viewMode: 'native',
    metricsRel: 'recovery_20261216/recovery/results/getup_250N_v3/metrics.jsonl',
    runsIndexRel: 'live_gui_assets/runs_index.json',
    meshRel: 'recovery_20261216/recovery/meshes/',
  }, window.__MC02_HUD__ || {});

  const _nb = String(window.location.pathname || '').match(/^(\/notebook\/[^/]+)/);
  const NB_BASE = CFG.nbBase != null ? CFG.nbBase : (_nb ? _nb[1] : '');
  const PREFIX = CFG.prefix || `${NB_BASE}/files/live_gui_assets`;
  const URLS = {
    stream: CFG.streamUrl || `${PREFIX}/live_stream.json`,
    terrain: CFG.terrainUrl || `${PREFIX}/arena_terrain.json`,
    meshes: CFG.meshPrefix || `${NB_BASE}/files/${CFG.meshRel}`,
    native: CFG.nativeUrl || `${NB_BASE}/proxy/6080/mujoco_embed.html?t=${Date.now()}`,
    metrics: CFG.metricsUrl || `${NB_BASE}/files/${CFG.metricsRel}`,
    runsIndex: CFG.runsIndexUrl || `${NB_BASE}/files/${CFG.runsIndexRel}`,
  };

  let BODY_NAMES = [
    'base_link',
    'left_thigh', 'left_shin', 'left_wheel', 'left_three_hole_rocker', 'left_upper_tie', 'left_front_crank', 'left_two_hole_coupler',
    'right_thigh', 'right_shin', 'right_wheel', 'right_three_hole_rocker', 'right_upper_tie', 'right_front_crank', 'right_two_hole_coupler'
  ];

  const P = {
    bg: '#0C0E12', card: '#13161C', line: '#232832', grid: '#1A1E25',
    ink: '#E6EAF0', ink2: '#8892A2', ink3: '#5C6573',
    accent: '#3B6EF5', pass: '#34B37E', warn: '#D99B38', bad: '#C9534A',
  };

  const BODY_COLORS = {
    base_link: [0.34, 0.36, 0.40],
    left_wheel: [0.12, 0.13, 0.15], right_wheel: [0.12, 0.13, 0.15],
    left_thigh: [0.70, 0.72, 0.76], right_thigh: [0.70, 0.72, 0.76],
    left_shin: [0.64, 0.66, 0.70], right_shin: [0.64, 0.66, 0.70],
    left_front_crank: [0.30, 0.45, 0.85], right_front_crank: [0.30, 0.45, 0.85],
    left_three_hole_rocker: [0.48, 0.50, 0.54], right_three_hole_rocker: [0.48, 0.50, 0.54],
    left_upper_tie: [0.54, 0.56, 0.60], right_upper_tie: [0.54, 0.56, 0.60],
    left_two_hole_coupler: [0.54, 0.56, 0.60], right_two_hole_coupler: [0.54, 0.56, 0.60],
    gimbal_yaw_link: [0.26, 0.28, 0.32], gimbal_pitch_link: [0.78, 0.58, 0.28],
    speed_monitor_17mm: [0.22, 0.24, 0.28],
  };

  const ZONES_5 = [
    { k: 'flat', cn: '平地' }, { k: 'slopes', cn: '斜坡' }, { k: 'rough', cn: '崎岖' }, { k: 'mixed', cn: '综合' }, { k: 'steps', cn: '台阶' },
  ];
  const POSES_6 = [
    { k: 'near_upright', cn: '近直立' }, { k: 'front', cn: '前倒' }, { k: 'back', cn: '后倒' },
    { k: 'left', cn: '左倒' }, { k: 'right', cn: '右倒' }, { k: 'inverted', cn: '倒扣' },
  ];
  const TORQUE_META = [
    { name: '左前髋', max: 26.0, tol: 10 }, { name: '左后髋', max: 26.0, tol: 10 },
    { name: '右前髋', max: 26.0, tol: 10 }, { name: '右后髋', max: 26.0, tol: 10 },
    { name: '左轮', max: 4.2, tol: 2.5 }, { name: '右轮', max: 4.2, tol: 2.5 },
  ];

  // ---------------------------------------------------------------- mount
  if (window.__rlLiveDestroy) { try { window.__rlLiveDestroy(); } catch (_) {} }
  const mountEl = document.getElementById('rl-nb-mount');
  const isDocked = Boolean(mountEl);
  const old = document.getElementById('rl-live-root'); if (old) old.remove();
  const oldStyle = document.getElementById('rl-live-style'); if (oldStyle) oldStyle.remove();

  const style = document.createElement('style');
  style.id = 'rl-live-style';
  style.textContent = `
  #rl-nb-mount { width: 100%; margin: 0; padding: 0; }
  .jp-Notebook .jp-Cell:has(#rl-nb-mount) { padding: 2px 4px !important; margin: 0 !important; }
  .jp-Notebook .jp-Cell:has(#rl-nb-mount) .jp-Cell-inputWrapper { display: none !important; }
  .jp-Notebook:has(#rl-nb-mount) { overflow: hidden !important; }
  .jp-Notebook .jp-OutputArea-child:has(#rl-nb-mount) { padding: 0 !important; }
  .jp-Notebook .jp-OutputPrompt:has(+ .jp-OutputArea-output #rl-nb-mount) { display: none !important; }
  #rl-live-root {
    --bg:${P.bg}; --card:${P.card}; --line:${P.line}; --grid:${P.grid}; --ink:${P.ink}; --ink2:${P.ink2}; --ink3:${P.ink3};
    --accent:${P.accent}; --pass:${P.pass}; --warn:${P.warn}; --bad:${P.bad};
    --mono: 'JetBrains Mono', 'Cascadia Mono', Consolas, monospace;
    --sans: 'PingFang SC', 'Microsoft YaHei UI', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Segoe UI', sans-serif;
    background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 12px; line-height: 1.4;
    display: grid; grid-template-rows: 42px minmax(0, 1fr); overflow: hidden; box-sizing: border-box;
    -webkit-font-smoothing: antialiased; font-variant-numeric: tabular-nums;
  }
  #rl-live-root *, #rl-live-root *::before, #rl-live-root *::after { box-sizing: border-box; border-radius: 0 !important; }
  #rl-live-root.rl-docked { position: relative; width: 100%; height: calc(100vh - 140px); min-height: 560px; border: 1px solid var(--line); }
  #rl-live-root.rl-fullscreen { position: fixed; inset: 0; z-index: 2147483647; width: 100%; height: 100%; max-width: 100%; max-height: 100%; border: 0; }
  :where(#rl-live-root) button { font: inherit; color: inherit; background: none; border: 0; margin: 0; padding: 0; cursor: pointer; }
  :where(#rl-live-root) input, :where(#rl-live-root) select { font: inherit; }
  #rl-live-root button:focus-visible, #rl-live-root select:focus-visible { outline: 1px solid var(--accent); outline-offset: 2px; }
  .n { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* ---- top bar ---- */
  .tb { display: flex; align-items: center; padding: 0 6px 0 12px; border-bottom: 1px solid var(--line); min-width: 0; white-space: nowrap; }
  .tb-id { display: flex; align-items: center; gap: 8px; padding-right: 12px; flex: 0 0 auto; }
  .tb-id b { font-family: var(--mono); font-weight: 700; font-size: 13px; letter-spacing: .2px; }
  .tb-id .ver { font-family: var(--mono); color: var(--ink2); font-size: 11.5px; max-width: 140px; overflow: hidden; text-overflow: ellipsis; }
  .tb-sel {
    height: 24px; max-width: 190px; padding: 0 6px; background: var(--card); color: var(--ink);
    border: 1px solid var(--line); font-family: var(--mono); font-size: 11px; cursor: pointer;
  }
  .tb-sel:hover { border-color: var(--ink3); }
  .live { display: inline-flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: 11px; color: var(--ink2); padding: 3px 0; cursor: pointer; }
  .live i { width: 6px; height: 6px; background: var(--ink3); display: inline-block; }
  .live.on i { background: var(--pass); } .live.stale i { background: var(--warn); } .live.hist i { background: var(--accent); }
  .tb-k { display: flex; align-items: baseline; gap: 6px; padding: 0 11px; border-left: 1px solid var(--line); line-height: 42px; flex: 0 1 auto; min-width: 0; overflow: hidden; }
  .tb-k label { color: var(--ink2); font-size: 11.5px; }
  .tb-k span { font-family: var(--mono); font-size: 13px; color: var(--ink); }
  .tb-k span small { color: var(--ink2); font-size: 11px; margin-left: 2px; }
  .tb-k.warn span { color: var(--warn); } .tb-k.crit span { color: var(--bad); }
  .tb-sp { flex: 1 1 auto; }
  .seg { display: flex; align-items: stretch; height: 42px; flex: 0 0 auto; }
  .seg button { padding: 0 10px; color: var(--ink2); font-size: 12px; position: relative; white-space: nowrap; }
  .seg button:hover { color: var(--ink); }
  .seg button.on { color: var(--ink); }
  .seg button.on::after { content: ''; position: absolute; left: 10px; right: 10px; bottom: 0; height: 2px; background: var(--accent); }
  .tb .seg { border-left: 1px solid var(--line); padding: 0 2px; }
  .btn { height: 26px; padding: 0 10px; color: var(--ink2); box-shadow: inset 0 0 0 1px var(--line); font-size: 12px; white-space: nowrap; }
  .btn:hover { color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink3); }
  .tb > .btn { margin-left: 6px; flex: 0 0 auto; }

  /* ---- main ---- */
  .main { display: grid; grid-template-columns: minmax(0, 1fr) clamp(330px, 29%, 430px); min-height: 0; overflow: hidden; }
  .stage { position: relative; display: flex; min-width: 0; min-height: 0; border-right: 1px solid var(--line); background: #000; }
  .pane { position: relative; flex: 1 1 0; min-width: 0; display: flex; flex-direction: column; }
  .pane + .pane { border-left: 1px solid var(--line); }
  .pane-body { position: relative; flex: 1 1 auto; min-height: 0; }
  .pane-body > iframe, .pane-body > canvas { position: absolute; inset: 0; width: 100%; height: 100%; border: 0; display: block; }
  #rl-gl-canvas { cursor: grab; } #rl-gl-canvas:active { cursor: grabbing; }
  .pane-foot { flex: 0 0 30px; display: flex; align-items: stretch; border-top: 1px solid var(--line); background: var(--bg); }
  .pane-foot .seg { height: 30px; }
  .pane-foot .seg button { font-size: 11.5px; padding: 0 10px; }
  .pane-foot .seg button.on::after { left: 10px; right: 10px; }
  .pane-foot .meta { margin-left: auto; padding: 0 12px; display: flex; align-items: center; gap: 12px; color: var(--ink2); font-size: 11.5px; white-space: nowrap; overflow: hidden; }
  .pane-foot .meta .n { color: var(--ink); font-size: 11.5px; font-weight: 400; }
  .cad-status { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); color: var(--ink3); font-size: 12px; pointer-events: none; }

  /* ---- sidebar ---- */
  .side { display: flex; flex-direction: column; min-height: 0; overflow-y: auto; overflow-x: hidden; scrollbar-width: thin; scrollbar-color: var(--line) transparent; }
  .blk { padding: 14px 16px; border-bottom: 1px solid var(--line); flex: 0 0 auto; }
  .blk-h { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; gap: 10px; }
  .blk-h h3 { margin: 0; font-size: 12px; font-weight: 600; color: var(--ink2); letter-spacing: .2px; }
  .tabs { display: flex; gap: 12px; }
  .tabs button { font-size: 11.5px; color: var(--ink3); padding: 1px 0 3px; position: relative; }
  .tabs button:hover { color: var(--ink2); }
  .tabs button.on { color: var(--ink); }
  .tabs button.on::after { content: ''; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: var(--accent); }

  .ev-top { display: flex; align-items: flex-end; gap: 18px; }
  .ev-big { font-family: var(--mono); font-size: 30px; font-weight: 700; line-height: 1; letter-spacing: -0.5px; }
  .ev-big small { font-size: 15px; font-weight: 400; color: var(--ink2); margin-left: 1px; }
  .ev-sub { display: flex; flex-direction: column; gap: 1px; padding-bottom: 1px; }
  .ev-sub label { color: var(--ink2); font-size: 11px; }
  .ev-sub span { font-family: var(--mono); font-size: 14px; }
  .ev-sub span small { color: var(--ink2); font-size: 11px; margin-left: 2px; }
  .ev-meta { margin-top: 8px; color: var(--ink3); font-size: 11px; font-family: var(--mono); }
  .zb { display: grid; grid-template-columns: 42px minmax(0, 1fr) 76px; align-items: center; gap: 10px; height: 19px; }
  .zb label { color: var(--ink2); font-size: 12px; white-space: nowrap; }
  .zb .tr { height: 3px; background: var(--line); position: relative; }
  .zb .tr i { position: absolute; left: 0; top: 0; bottom: 0; background: var(--pass); width: 0; }
  .zb span { font-family: var(--mono); font-size: 12px; text-align: right; white-space: nowrap; }
  .zb span small { color: var(--ink3); font-size: 10.5px; margin-right: 6px; }
  .zbars { margin-top: 10px; display: grid; gap: 3px; }

  .blk.charts { flex: 1 1 auto; display: flex; flex-direction: column; gap: 14px; min-height: 225px; }
  .ch { flex: 1 1 0; display: flex; flex-direction: column; min-height: 92px; overflow: hidden; }
  .ch .blk-h { margin-bottom: 6px; }
  .ch-v { font-family: var(--mono); font-size: 12px; color: var(--ink); white-space: nowrap; }
  .ch-v small { color: var(--ink3); margin-left: 4px; font-size: 10.5px; }
  .ch-c { position: relative; flex: 1 1 auto; min-height: 62px; }
  .ch-c canvas { position: absolute; inset: 0; width: 100%; height: 100%; }

  .kp { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 16px; }
  .kp div label { display: block; color: var(--ink2); font-size: 11px; }
  .kp div span { font-family: var(--mono); font-size: 15px; }
  .kp div span small { color: var(--ink2); font-size: 11px; margin-left: 3px; }
  .more { margin-top: 14px; width: 100%; display: flex; justify-content: space-between; align-items: center; height: 28px; padding: 0 10px; color: var(--ink2); box-shadow: inset 0 0 0 1px var(--line); font-size: 12px; }
  .more:hover { color: var(--ink); }
  .drawer { display: none; }
  .drawer.open { display: block; }
  .dsec { padding: 14px 16px; border-bottom: 1px solid var(--line); }
  .dsec h4 { margin: 0 0 10px; font-size: 11.5px; font-weight: 600; color: var(--ink2); }
  .tq { display: grid; grid-template-columns: 44px minmax(0, 1fr) 54px; gap: 10px; align-items: center; height: 18px; }
  .tq label { color: var(--ink2); font-size: 11.5px; }
  .tq .tr { position: relative; height: 3px; background: var(--line); }
  .tq .tr i { position: absolute; top: 0; bottom: 0; background: var(--pass); }
  .tq .tr b { position: absolute; left: calc(50% - .5px); top: -3px; bottom: -3px; width: 1px; background: var(--ink3); }
  .tq span { font-family: var(--mono); font-size: 11.5px; text-align: right; }
  .g3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px 12px; }
  .g3 label { display: block; color: var(--ink3); font-size: 10.5px; }
  .g3 span { font-family: var(--mono); font-size: 12.5px; }
  .rlist { display: grid; gap: 4px; }
  .ritem {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    width: 100%; padding: 6px 8px; text-align: left; background: var(--card);
    box-shadow: inset 0 0 0 1px var(--line); font-size: 11px;
  }
  .ritem:hover { box-shadow: inset 0 0 0 1px var(--ink3); }
  .ritem.on { box-shadow: inset 0 0 0 1px var(--accent); background: #161B24; }
  .ritem .rname { display: inline-flex; align-items: center; gap: 6px; font-family: var(--mono); color: var(--ink); min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ritem .rdot { width: 6px; height: 6px; flex: 0 0 6px; background: var(--ink3); }
  .ritem .rdot.live { background: var(--pass); }
  .ritem .rdot.aborted { background: var(--bad); }
  .ritem .rmeta { font-family: var(--mono); color: var(--ink2); font-size: 10.5px; flex: 0 0 auto; }
  .msg { color: var(--ink3); font-size: 11px; line-height: 1.5; word-break: break-all; }
  .msg.err { color: var(--warn); }

  @media (max-width: 1440px) { .tb-k { padding: 0 9px; } .tb-id { padding-right: 9px; } .seg button { padding: 0 8px; } }
  @media (max-width: 1220px) { .tb-k.opt { display: none; } .tb-id .ver { display: none; } }
  @media (max-height: 760px) { .blk { padding: 10px 14px; } .blk.charts { min-height: 190px; gap: 8px; } .ch { min-height: 80px; } .ch-c { min-height: 48px; } .kp { gap: 6px 16px; } .zb { height: 17px; } .ev-big { font-size: 26px; } .more { margin-top: 10px; } }
  `;
  document.head.appendChild(style);

  const root = document.createElement('div');
  root.id = 'rl-live-root';
  root.setAttribute('aria-label', '平衡步兵 RL 实时训练监控');
  root.innerHTML = `
  <header class="tb">
    <div class="tb-id">
      <b>MC02</b>
      <select class="tb-sel" id="t-task" aria-label="切换训练任务" title="切换训练任务"><option value="auto">自动跟随 LIVE</option></select>
      <span class="ver" id="t-ver">v3</span>
      <button class="live" id="t-live" title="数据源"><i></i><span id="t-live-t">OFFLINE</span></button>
    </div>
    <div class="tb-k"><label>步数</label><span id="t-steps">--</span></div>
    <div class="tb-k"><label>成功率</label><span id="t-succ">--</span></div>
    <div class="tb-k"><label>回报</label><span id="t-ret">--</span></div>
    <div class="tb-k opt"><label>GPU</label><span id="t-gpu">--</span></div>
    <div class="tb-k" id="t-time-k"><label id="t-time-l">训练时长</label><span id="t-time">--</span></div>
    <div class="tb-sp"></div>
    <div class="seg">
      <button data-vm="native">原生 MuJoCo</button>
      <button data-vm="dual">双视窗</button>
      <button data-vm="cad">3D CAD</button>
    </div>
    <button class="btn" id="t-full">全屏</button>
  </header>
  <div class="main">
    <div class="stage" id="stage">
      <section class="pane" id="pane-native"><div class="pane-body" id="native-body"></div></section>
      <section class="pane" id="pane-cad">
        <div class="pane-body"><canvas id="rl-gl-canvas" aria-label="3D CAD 视窗"></canvas><div class="cad-status" id="cad-status">正在载入 CAD 网格…</div></div>
        <div class="pane-foot">
          <div class="seg"><button class="on" data-cam="iso">跟随</button><button data-cam="front">正视</button><button data-cam="side">侧视</button><button data-cam="top">俯视</button></div>
          <div class="meta"><span id="c-zone">--</span><span>t <b class="n" id="c-t">--</b></span><span>v <b class="n" id="c-vx">--</b></span><span id="c-w">--</span></div>
        </div>
      </section>
    </div>
    <aside class="side">
      <section class="blk">
        <div class="blk-h"><h3 id="ev-title">评估概览 · 六类起身</h3><div class="tabs"><button class="on" data-ev="latest">最新</button><button data-ev="best">最佳</button></div></div>
        <div class="ev-top">
          <div class="ev-big" id="e-full">--</div>
          <div class="ev-sub"><label>评估回报</label><span id="e-ret">--</span></div>
          <div class="ev-sub"><label>持续时长</label><span id="e-dur">--</span></div>
        </div>
        <div class="ev-meta" id="e-meta">等待首次评估</div>
        <div class="zbars" id="zbars"></div>
      </section>
      <section class="blk charts">
        <div class="ch">
          <div class="blk-h"><div class="tabs"><button class="on" data-c1="ret">评估回报</button><button data-c1="succ">成功率</button></div><span class="ch-v" id="c1-v">--</span></div>
          <div class="ch-c"><canvas id="c1"></canvas></div>
        </div>
        <div class="ch">
          <div class="blk-h"><div class="tabs"><button class="on" data-c2="stand">持续时长</button><button data-c2="loss">损失</button></div><span class="ch-v" id="c2-v">--</span></div>
          <div class="ch-c"><canvas id="c2"></canvas></div>
        </div>
      </section>
      <section class="blk">
        <div class="kp">
          <div><label id="k-lvl-l">课程</label><span id="k-lvl">--</span></div>
          <div><label>域随机化 DR</label><span id="k-dr">--</span></div>
          <div><label>髋均矩</label><span id="k-hip">--</span></div>
          <div><label id="k-x-l">守护 / 失败</label><span id="k-x">--</span></div>
        </div>
        <button class="more" id="more" aria-expanded="false"><span>更多细节 · 任务列表</span><span id="more-a">▾</span></button>
      </section>
      <div class="drawer" id="drawer">
        <section class="dsec" id="dsec-runs"><h4>训练任务列表</h4><div class="rlist" id="d-runs">等待扫描训练任务…</div></section>
        <section class="dsec"><h4>执行器扭矩 (N·m)</h4><div id="tq"></div></section>
        <section class="dsec"><h4>训练指标</h4><div class="g3">
          <div><label>近似 KL</label><span id="d-kl">--</span></div><div><label>策略熵</label><span id="d-ent">--</span></div><div><label>世界模型损失</label><span id="d-wm">--</span></div>
          <div><label>吞吐 SPS</label><span id="d-sps">--</span></div><div><label>显存</label><span id="d-vram">--</span></div><div><label>失败局</label><span id="d-fail">--</span></div>
          <div><label>迭代</label><span id="d-upd">--</span></div><div><label>检查点</label><span id="d-ckpt">--</span></div><div><label>髋峰值</label><span id="d-hipmax">--</span></div>
        </div></section>
        <section class="dsec"><h4>机身姿态</h4><div class="g3">
          <div><label>俯仰</label><span id="p-pitch">--</span></div><div><label>横滚</label><span id="p-roll">--</span></div><div><label>离地高</label><span id="p-z">--</span></div>
          <div><label>线速度</label><span id="p-v">--</span></div><div><label>左轮 ω</label><span id="p-wl">--</span></div><div><label>右轮 ω</label><span id="p-wr">--</span></div>
        </div></section>
        <section class="dsec" id="dsec-src"><h4>数据源</h4><div class="msg" id="src-msg">连接中…</div></section>
      </div>
    </aside>
  </div>`;
  root.className = isDocked ? 'rl-docked' : 'rl-fullscreen';
  (mountEl || document.body).appendChild(root);

  const $ = (id) => document.getElementById(id);
  const setText = (id, v) => { const e = $(id); if (e && e.textContent !== v) e.textContent = v; };
  const setHTML = (id, v) => { const e = $(id); if (e && e._h !== v) { e._h = v; e.innerHTML = v; } };
  let stopped = false; const timers = [];
  const later = (fn, ms) => { const t = setTimeout(() => { if (!stopped) fn(); }, ms); timers.push(t); return t; };

  const fmt = {
    int: (v) => (v == null || !isFinite(v)) ? '--' : Math.round(v).toLocaleString('en-US'),
    f: (v, d = 2) => (v == null || !isFinite(v)) ? '--' : Number(v).toFixed(d),
    sgn: (v, d = 2) => (v == null || !isFinite(v)) ? '--' : `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`,
    pct: (v, d = 1) => (v == null || !isFinite(v)) ? '--' : `${(v * 100).toFixed(d)}%`,
    M: (v) => (v == null || !isFinite(v)) ? '--' : `${(v / 1e6).toFixed(2)}M`,
    hms: (s) => {
      if (s == null || !isFinite(s)) return '--:--:--';
      const neg = s < 0; s = Math.abs(Math.floor(s));
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
      return `${neg ? '−' : ''}${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}`;
    },
  };
  const unit = (v, u) => `${v}<small>${u}</small>`;
  const MONO = "'JetBrains Mono','Cascadia Mono',Consolas,monospace";
  function fitCanvas(c) {
    const dpr = window.devicePixelRatio || 1; const w = c.clientWidth, h = c.clientHeight; if (!w || !h) return null;
    const W = Math.round(w * dpr), H = Math.round(h * dpr); if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return { ctx, w, h };
  }

  // ---------------------------------------------------------------- dynamic task bars
  let currentBarKind = null;
  function ensureTaskBars(kind) {
    if (currentBarKind === kind) return;
    currentBarKind = kind;
    const schema = kind === 'zone' ? ZONES_5 : POSES_6;
    setText('ev-title', kind === 'zone' ? '评估概览 · 地形与蹲起' : '评估概览 · 六类起身');
    const extraCrouch = kind === 'zone'
      ? '<div class="zb" id="zb-crouch-row" style="display:none"><label>蹲起</label><div class="tr"><i id="z-crouch"></i></div><span id="zv-crouch">--</span></div>'
      : '';
    $('zbars').innerHTML = schema.map((z) => `<div class="zb"><label>${z.cn}</label><div class="tr"><i id="z-${z.k}"></i></div><span id="zv-${z.k}">--</span></div>`).join('') + extraCrouch;
  }
  ensureTaskBars('pose');

  // ---------------------------------------------------------------- data model & run switching
  const M = {
    tel: {}, hist: [], evals: [], histVer: 0, evalVer: 0, wallSec: null,
    link: { kind: 'off', stale: true, lastTs: 0, lastNew: 0 },
    feed: { ok: false, msg: '', rows: null },
    runTag: null, streamErr: '', streamRun: null, streamTel: {}, taskKind: 'pose',
    runs: [], activeRunId: null, selectedRunId: 'auto', resolvedRun: null,
  };
  const evalPick = { mode: 'latest' };
  const bestEval = (evs) => {
    let b = null;
    for (const e of evs) {
      if (e.full != null && (!b || e.full > b.full + 1e-9 || (Math.abs(e.full - b.full) < 1e-9 && (e.ret || 0) > (b.ret || 0)))) b = e;
    }
    return b;
  };
  const pick = (...xs) => { for (const x of xs) if (x != null) return x; return null; };

  function normEval(rec) {
    const ev = rec.evaluation || {};
    const hasPose = ev.per_pose && Object.keys(ev.per_pose).length > 0;
    const kind = hasPose ? 'pose' : 'zone';
    const schema = kind === 'zone' ? ZONES_5 : POSES_6;
    const src = hasPose ? ev.per_pose : (ev.per_zone || {});
    const pz = {}, pe = {};
    for (const z of schema) { const v = src[z.k]; if (v) { pz[z.k] = v.success_rate; pe[z.k] = v.episodes; } }
    return {
      u: rec.update, s: rec.steps, kind,
      full: ev.full_episode_fraction, recRate: ev.recovery_success_rate,
      crouchRate: ev.eval_crouch_success_rate != null ? ev.eval_crouch_success_rate : rec.eval_crouch_success_rate,
      crouchH: ev.eval_crouch_end_h_mean != null ? ev.eval_crouch_end_h_mean : rec.eval_crouch_end_h_mean,
      staggerCm: ev.eval_wheel_stagger_mean_cm != null ? ev.eval_wheel_stagger_mean_cm : rec.eval_wheel_stagger_mean_cm,
      ret: ev.return_mean, dur: ev.duration_mean, pz, pe,
      vx: ev.vx_err_mean, n: ev.episodes,
    };
  }

  function applyMetricsRows(rows) {
    if (!rows || !rows.length) return;
    const fl = rows[rows.length - 1];
    M.feed.rows = rows; M.feed.ok = true;
    const evs = rows.filter((x) => x.evaluation && typeof x.evaluation === 'object').map(normEval);
    if (evs.length) M.taskKind = evs[evs.length - 1].kind;
    M.hist = rows.map((x) => ({
      u: x.update, s: x.steps, ret: x.recent_return,
      stand: (x.recent_success || 0) * (M.taskKind === 'zone' ? 10 : 12), loss: x.loss,
    }));
    M.histVer++;
    if (evs.length !== M.evals.length || (evs.length && evs[evs.length - 1].u !== M.evals[M.evals.length - 1].u)) {
      M.evals = evs; M.evalVer++;
    }
    if (fl.wall_min != null && isFinite(fl.wall_min)) {
      M.wallSec = fl.wall_min * 60;
    } else {
      let acc = 0;
      for (let i = 0; i < rows.length; i++) {
        const ds = i === 0 ? rows[i].steps : Math.max(0, rows[i].steps - rows[i - 1].steps);
        acc += ds / Math.max(1, rows[i].sps || 1);
      }
      M.wallSec = acc;
    }
    M.feed.msg = `metrics.jsonl：${rows.length} 次迭代 · ${evs.length} 次评估`;
  }

  function rebuildTel() {
    const fl = M.feed.rows && M.feed.rows.length ? M.feed.rows[M.feed.rows.length - 1] : null;
    const targetName = M.resolvedRun ? M.resolvedRun.name : null;
    const streamMatchesSelected = !targetName || !M.streamRun || M.streamRun === targetName;
    const t = streamMatchesSelected ? (M.streamTel || {}) : {};
    const evL = M.evals.length ? M.evals[M.evals.length - 1] : null;
    M.tel = {
      steps: pick(t.steps, fl && fl.steps),
      update: pick(t.update, fl && fl.update),
      lvl: pick(t.curriculum_level, fl && fl.curriculum_level),
      unlockedBins: pick(t.env_unlocked_bins, fl && fl.env_unlocked_bins),
      sps: pick(t.aggregate_sps, fl && fl.sps, t.sps),
      loss: pick(t.loss, fl && fl.loss),
      kl: pick(t.approx_kl, fl && fl.approx_kl),
      ent: pick(t.entropy, fl && fl.entropy),
      ret: pick(t.return_mean, fl && fl.recent_return),
      succ: pick(t.full_rate, fl && fl.recent_success),
      evalFull: pick(t.eval_full_rate, evL && evL.full),
      evalStand: pick(t.eval_standing, evL && evL.dur),
      crouchRate: pick(t.eval_crouch_success_rate, fl && fl.eval_crouch_success_rate, evL && evL.crouchRate),
      crouchH: pick(t.eval_crouch_end_h_mean, fl && fl.eval_crouch_end_h_mean, evL && evL.crouchH),
      staggerCm: pick(t.eval_wheel_stagger_mean_cm, fl && fl.eval_wheel_stagger_mean_cm, evL && evL.staggerCm),
      liveStaggerCm: t.live_wheel_stagger_cm,
      vramUsed: pick(fl && fl.gpu_vram_mib, t.gpu_mem_used_mb),
      vramTotal: t.gpu_mem_total_mb || 24564,
      util: pick(fl && fl.gpu_util_pct, t.gpu_util_pct),
      dr: pick(t.dr_scale, fl && fl.dr_scale),
      hipMean: pick(t.hip_torque_mean_nm, fl && fl.hip_torque_mean_nm),
      hipMax: pick(t.hip_torque_max_nm, fl && fl.hip_torque_max_nm),
      fails: pick(fl && fl.failures, t.failures),
      guardStops: pick(fl && fl.guard_stops, t.guard_stops),
      wm: pick(fl && fl.aux_wm_loss, t.aux_wm_loss),
      ckpt: pick(t.checkpoint_steps, evL && evL.s),
      ctbc: pick(t.ctbc_ff_scale, fl && fl.ctbc_ff_scale),
      stall: pick(fl && fl.stall_stops, t.stall_stops),
      streamMatchesSelected,
    };
  }

  function applyRunTarget(runObj, hudCfg) {
    const newRel = (runObj && runObj.metrics_rel) || (hudCfg && hudCfg.metricsRel) || CFG.metricsRel;
    const changed = newRel !== CFG.metricsRel;
    M.resolvedRun = runObj || null;
    CFG.metricsRel = newRel;
    URLS.metrics = `${NB_BASE}/files/${newRel}`;
    CFG.targetSteps = (runObj && runObj.target_steps) || (hudCfg && hudCfg.targetSteps) || 60000000;
    const isLiveRun = runObj ? runObj.status === 'live' : true;
    CFG.shutdownAt = isLiveRun ? ((runObj && runObj.shutdown_at) || (hudCfg && hudCfg.shutdownAt) || null) : null;
    CFG.variantLabel = (runObj && runObj.variant_label) || (hudCfg && hudCfg.variantLabel) || '';
    const nextKind = (runObj && runObj.task_kind) || M.taskKind || 'pose';
    M.taskKind = nextKind;
    ensureTaskBars(nextKind);
    const nextMeshRel = (runObj && runObj.mesh_rel) || (hudCfg && hudCfg.meshRel);
    if (nextMeshRel && `${NB_BASE}/files/${nextMeshRel}` !== URLS.meshes) {
      URLS.meshes = `${NB_BASE}/files/${nextMeshRel}`;
      loadMeshes();
    }
    if (changed) {
      M.hist = []; M.evals = []; M.histVer++; M.evalVer++; M.feed.rows = null; M.feed.ok = false; M.runTag = null; M.wallSec = null;
      rebuildTel(); renderEval(); drawCharts(); pollMetrics(true);
    }
  }

  function renderRunControls() {
    const sel = $('t-task');
    if (sel) {
      const active = M.runs.find((r) => r.id === M.activeRunId) || M.runs[0];
      const opts = [`<option value="auto">自动跟随${active ? ` · ${active.name}` : ''}</option>`].concat(
        M.runs.map((r) => {
          const mark = r.status === 'live' ? '● ' : (r.status === 'aborted' ? '× ' : '○ ');
          const tag = r.force_n != null ? `${r.force_n}N` : (r.variant || '');
          return `<option value="${r.id}">${mark}${r.name}${tag ? ` [${tag}]` : ''}</option>`;
        })
      ).join('');
      if (sel._opts !== opts) { sel._opts = opts; sel.innerHTML = opts; }
      if (sel.value !== M.selectedRunId) sel.value = M.selectedRunId;
    }
    if (drawer && drawer.classList.contains('open')) {
      const box = $('d-runs');
      if (box) {
        if (!M.runs.length) {
          box.textContent = '暂无扫描到的训练任务';
        } else {
          const curId = M.resolvedRun ? M.resolvedRun.id : M.activeRunId;
          const html = M.runs.map((r) => {
            const on = r.id === curId ? ' on' : '';
            const dot = r.status === 'live' ? 'live' : (r.status === 'aborted' ? 'aborted' : '');
            const evTxt = r.eval_return_mean != null ? `评估 ${fmt.f(r.eval_return_mean, 1)}` : (r.recent_return != null ? `回报 ${fmt.f(r.recent_return, 1)}` : '--');
            const stTxt = r.steps != null ? `${(r.steps / 1e6).toFixed(2)}M` : '--';
            const uTxt = r.update != null ? `#${r.update}` : '--';
            return `<button class="ritem${on}" data-run="${r.id}"><span class="rname"><i class="rdot ${dot}"></i>${r.name}</span><span class="rmeta">${uTxt} · ${stTxt} · ${evTxt}</span></button>`;
          }).join('');
          setHTML('d-runs', html);
          box.querySelectorAll('[data-run]').forEach((b) => {
            b.onclick = () => {
              M.selectedRunId = b.getAttribute('data-run');
              const target = M.runs.find((x) => x.id === M.selectedRunId);
              if (target) applyRunTarget(target, null);
              renderRunControls(); renderTelemetry();
            };
          });
        }
      }
    }
  }

  $('t-task').addEventListener('change', (e) => {
    M.selectedRunId = e.target.value || 'auto';
    const target = M.selectedRunId === 'auto'
      ? (M.runs.find((x) => x.id === M.activeRunId) || M.runs[0])
      : M.runs.find((x) => x.id === M.selectedRunId);
    if (target) applyRunTarget(target, null);
    renderRunControls(); renderTelemetry();
  });

  async function pollRunsAndConfig() {
    if (stopped) return;
    const t = Date.now();
    const [hc, ri] = await Promise.all([
      fetch(`${PREFIX}/hud_config.json?t=${t}`, { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(`${URLS.runsIndex}?t=${t}`, { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    if (hc) {
      if (hc.viewMode && !M._initView) { M._initView = true; setView(hc.viewMode); }
      if (hc.runsIndexUrl) URLS.runsIndex = hc.runsIndexUrl;
      else if (hc.runsIndexRel) URLS.runsIndex = `${NB_BASE}/files/${hc.runsIndexRel}`;
    }
    if (ri && Array.isArray(ri.runs)) {
      M.runs = ri.runs;
      M.activeRunId = ri.active_id || (ri.runs[0] && ri.runs[0].id) || null;
    }
    const desired = M.selectedRunId === 'auto'
      ? (M.runs.find((r) => r.id === M.activeRunId) || M.runs[0] || null)
      : (M.runs.find((r) => r.id === M.selectedRunId) || null);
    if (desired || hc) applyRunTarget(desired, hc);
    renderRunControls();
    if (!stopped) later(pollRunsAndConfig, 10000);
  }

  async function pollStream() {
    if (stopped) return;
    try {
      const r = await fetch(`${URLS.stream}${URLS.stream.includes('?') ? '&' : '?'}t=${Date.now()}`, { cache: 'no-store' });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      ingestLive(await r.json());
      M.streamErr = '';
    } catch (e) {
      M.link.kind = 'err'; M.link.stale = true;
      M.streamErr = `读取 live_stream.json 失败（${e.message || e}），请确认 recovery_live_viewer.py 在运行`;
    }
    if (!stopped) later(pollStream, 120);
  }

  function ingestLive(d) {
    const t = d.telemetry || {}; const now = performance.now();
    if (d.ts && d.ts !== M.link.lastTs) { M.link.lastTs = d.ts; M.link.lastNew = now; }
    M.link.kind = 'live'; M.link.stale = !M.link.lastNew || now - M.link.lastNew > 3000;
    M.streamRun = d.run || null;
    M.streamTel = t;
    M.streamWeightTag = d.weights ? `${d.weights}${d.weights_step ? ` · ${(d.weights_step / 1e6).toFixed(2)}M` : ''}` : '';
    rebuildTel();
    if (!M.feed.rows && M.tel.streamMatchesSelected) {
      const h = d.history || []; const tail = h.length ? h[h.length - 1].steps : -1;
      if (h.length !== M._lh || tail !== M._lt) {
        M._lh = h.length; M._lt = tail;
        M.hist = h.map((x) => ({ u: x.update, s: x.steps, ret: x.return_mean, stand: x.standing_s, loss: x.loss }));
        M.histVer++;
      }
      if (M.wallSec == null && t.steps && t.sps) M.wallSec = t.steps / Math.max(1, t.sps);
      const ev = t.evaluation || null;
      if (ev) {
        const e = normEval({ update: t.eval_update || t.update, steps: t.steps, evaluation: ev });
        M.taskKind = e.kind;
        if (!M.evals.length || M.evals[M.evals.length - 1].u !== e.u) { M.evals = M.evals.concat([e]).slice(-64); M.evalVer++; }
      }
    }
    const frames = d.frames || [];
    if (frames.length) {
      const last = frames[frames.length - 1];
      if (Array.isArray(last.body_names) && last.body_names.length) {
        const key = last.body_names.join(',');
        if (key !== loadedBodyKey) { BODY_NAMES = last.body_names.slice(); loadMeshes(); }
      }
      if (last.seq < lastSeq) { lastSeq = -1; queue.length = 0; }
      for (const f of frames) if (f.seq > lastSeq) { queue.push(f); lastSeq = f.seq; }
      if (queue.length > 40) queue.splice(0, queue.length - 20);
    }
  }

  let metricsPollToken = 0;
  let metricsTimer = null;
  async function pollMetrics(immediate) {
    if (stopped) return;
    if (metricsTimer) { clearTimeout(metricsTimer); metricsTimer = null; }
    const token = ++metricsPollToken;
    const reqRel = CFG.metricsRel;
    try {
      const r = await fetch(`${URLS.metrics}?t=${Date.now()}`, { cache: 'no-store' });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const txt = await r.text();
      if (reqRel !== CFG.metricsRel || token !== metricsPollToken) return;
      const rows = [];
      for (const line of txt.split('\n')) {
        const s = line.trim();
        if (s) { try { rows.push(JSON.parse(s)); } catch (_) {} }
      }
      if (!rows.length) throw new Error('空文件');
      applyMetricsRows(rows);
      rebuildTel();
      if (!M.runTag) {
        try {
          const rj = await fetch(URLS.metrics.replace(/metrics\.jsonl$/, 'run.json') + `?t=${Date.now()}`, { cache: 'no-store' });
          if (rj.ok && reqRel === CFG.metricsRel) {
            const c = await rj.json();
            const g = c.gas_spring_force != null ? `${Math.round(c.gas_spring_force)}N` : '';
            M.runTag = [String(c.patch || c.env_version || 'v3').replace('recovery_4310_4438_', ''), g].filter(Boolean).join(' · ');
          }
        } catch (_) {}
      }
    } catch (e) {
      if (reqRel === CFG.metricsRel) {
        M.feed.ok = false; M.feed.rows = null;
        M.feed.msg = `metrics.jsonl 不可用（${e.message || e}）`;
      }
    }
    if (!stopped && token === metricsPollToken) metricsTimer = later(() => pollMetrics(false), 10000);
  }

  // ---------------------------------------------------------------- view modes + Web fullscreen
  const paneNative = $('pane-native'), paneCad = $('pane-cad'), nativeBody = $('native-body');
  let iframe = null;
  let viewMode = CFG.viewMode || 'native';
  function setView(m) {
    viewMode = m;
    document.querySelectorAll('[data-vm]').forEach((b) => b.classList.toggle('on', b.getAttribute('data-vm') === m));
    paneNative.style.display = m === 'cad' ? 'none' : 'flex';
    paneCad.style.display = m === 'native' ? 'none' : 'flex';
    if (m !== 'cad' && URLS.native && !iframe) {
      iframe = document.createElement('iframe');
      iframe.allow = 'fullscreen';
      iframe.title = '原生 MuJoCo 视窗';
      iframe.src = URLS.native;
      nativeBody.appendChild(iframe);
    }
    later(redrawAll, 30);
  }
  document.querySelectorAll('[data-vm]').forEach((b) => { b.onclick = () => setView(b.getAttribute('data-vm')); });

  const fullBtn = $('t-full');
  const mv = (parent, node) => { try { if (parent.moveBefore) { parent.moveBefore(node, null); return; } } catch (_) {} parent.appendChild(node); };
  function setFull(go) {
    if (go === root.classList.contains('rl-fullscreen')) return;
    mv(go ? document.body : mountEl, root);
    root.classList.toggle('rl-docked', !go); root.classList.toggle('rl-fullscreen', go);
    fullBtn.textContent = go ? '退出全屏' : '全屏'; later(redrawAll, 60);
  }
  const onEsc = (e) => { if (e.key === 'Escape' && isDocked && root.classList.contains('rl-fullscreen')) setFull(false); };
  window.addEventListener('keydown', onEsc);
  if (isDocked) fullBtn.onclick = () => setFull(root.classList.contains('rl-docked'));
  else { fullBtn.textContent = '关闭'; fullBtn.onclick = () => window.__rlLiveDestroy && window.__rlLiveDestroy(); }

  const drawer = $('drawer');
  function toggleDrawer(open) {
    const o = open != null ? open : !drawer.classList.contains('open');
    drawer.classList.toggle('open', o); $('more').setAttribute('aria-expanded', String(o)); setText('more-a', o ? '▴' : '▾');
    if (o) { renderRunControls(); renderTelemetry(); }
  }
  $('more').onclick = () => toggleDrawer();
  $('t-live').onclick = () => { toggleDrawer(true); later(() => $('dsec-runs').scrollIntoView({ block: 'nearest' }), 30); };

  document.querySelectorAll('[data-ev]').forEach((b) => { b.onclick = () => { evalPick.mode = b.getAttribute('data-ev'); document.querySelectorAll('[data-ev]').forEach((x) => x.classList.toggle('on', x === b)); M.evalVer++; }; });
  let c1Mode = 'ret', c2Mode = 'stand';
  document.querySelectorAll('[data-c1]').forEach((b) => { b.onclick = () => { c1Mode = b.getAttribute('data-c1'); document.querySelectorAll('[data-c1]').forEach((x) => x.classList.toggle('on', x === b)); drawCharts(); }; });
  document.querySelectorAll('[data-c2]').forEach((b) => { b.onclick = () => { c2Mode = b.getAttribute('data-c2'); document.querySelectorAll('[data-c2]').forEach((x) => x.classList.toggle('on', x === b)); drawCharts(); }; });

  const tRows = TORQUE_META.map((m) => {
    const d = document.createElement('div'); d.className = 'tq';
    d.innerHTML = `<label>${m.name}</label><div class="tr"><i></i><b></b></div><span>--</span>`; $('tq').appendChild(d);
    return { m, f: d.querySelector('i'), v: d.querySelector('span') };
  });

  // ---------------------------------------------------------------- WebGL2 3D CAD
  const canvas = $('rl-gl-canvas');
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
  const cam = { yaw: 0.72, pitch: 0.30, dist: 1.75, target: [0, 0, 0.32], followPos: [0, 0, 0.32], initialized: false, lastEpId: -1, panOffset: [0, 0, 0] };
  const queue = []; let lastSeq = -1, curFrame = null, nextFrame = null, interp = 0;
  let bodyMeshes = []; let loadedMeshPrefix = ''; let loadedBodyKey = '';
  let terrainBoxes = [], terrainHfields = [];
  const BGc = [12 / 255, 14 / 255, 18 / 255];
  function mat4Mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; }
  function mat4Perspective(fovy, aspect, near, far) { const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far); const o = new Float32Array(16); o[0] = f / aspect; o[5] = f; o[10] = (far + near) * nf; o[11] = -1; o[14] = 2 * far * near * nf; return o; }
  function mat4LookAt(eye, c, up) {
    let zx = eye[0] - c[0], zy = eye[1] - c[1], zz = eye[2] - c[2]; let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx; l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx; const o = new Float32Array(16);
    o[0] = xx; o[1] = yx; o[2] = zx; o[4] = xy; o[5] = yy; o[6] = zy; o[8] = xz; o[9] = yz; o[10] = zz;
    o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]); o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]); o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]); o[15] = 1; return o;
  }
  function mat4PQS(px, py, pz, w, x, y, z, sx = 1, sy = 1, sz = 1) {
    const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
    return new Float32Array([(1 - 2 * (yy + zz)) * sx, 2 * (xy + wz) * sx, 2 * (xz - wy) * sx, 0, 2 * (xy - wz) * sy, (1 - 2 * (xx + zz)) * sy, 2 * (yz + wx) * sy, 0, 2 * (xz + wy) * sz, 2 * (yz - wx) * sz, (1 - 2 * (xx + yy)) * sz, 0, px, py, pz, 1]);
  }
  let meshProg = null, groundProg = null, gVao = null, boxMesh = null, arrowMesh = null, glReady = false;
  function initGL() {
    if (!gl || gl.isContextLost()) { glReady = false; return; }
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
    const prog = (v, f) => { const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, v)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, f)); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p; };
    meshProg = prog(`#version 300 es
      layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNorm; uniform mat4 uVP; uniform mat4 uModel; out vec3 vNorm; out vec3 vWorld;
      void main() { vec4 w = uModel * vec4(aPos, 1.0); vWorld = w.xyz;
        vec3 c0 = uModel[0].xyz / max(length(uModel[0].xyz), 1e-5); vec3 c1 = uModel[1].xyz / max(length(uModel[1].xyz), 1e-5); vec3 c2 = uModel[2].xyz / max(length(uModel[2].xyz), 1e-5);
        vNorm = c0 * aNorm.x + c1 * aNorm.y + c2 * aNorm.z; gl_Position = uVP * w; }`,
    `#version 300 es
      precision highp float; in vec3 vNorm; in vec3 vWorld;
      uniform vec3 uColor; uniform vec3 uEmissive; uniform vec3 uCamPos; uniform float uTerrain; uniform vec2 uFocusXY; uniform vec3 uBg; out vec4 outColor;
      void main() {
        vec3 N = normalize(vNorm); if (!gl_FrontFacing) N = -N; vec3 V = normalize(uCamPos - vWorld);
        vec3 L1 = normalize(vec3(2.2, -1.8, 3.8)); vec3 L2 = normalize(vec3(-2.0, 2.4, 1.4));
        float d1 = max(dot(N, L1), 0.0), d2 = max(dot(N, L2), 0.0) * 0.30; float hemi = 0.5 + 0.5 * N.z;
        vec3 amb = mix(vec3(0.10, 0.11, 0.13), vec3(0.26, 0.28, 0.32), hemi);
        float spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 40.0) * (uTerrain > 0.5 ? 0.04 : 0.22);
        vec3 col = uColor * (amb + d1 * 0.80 + d2) + vec3(spec) + uEmissive;
        if (uTerrain > 0.5) {
          vec2 gp = vWorld.xy * 2.0; vec2 g = abs(fract(gp - 0.5) - 0.5) / max(fwidth(gp), vec2(1e-4));
          col = mix(col, col * 1.25, (1.0 - min(min(g.x, g.y), 1.0)) * smoothstep(0.2, 0.55, abs(N.z)) * 0.5);
          col = mix(col, uBg, smoothstep(9.0, 22.0, length(vWorld.xy - uFocusXY)));
        }
        outColor = vec4(col, 1.0);
      }`);
    groundProg = prog(`#version 300 es
      layout(location=0) in vec3 aPos; uniform mat4 uVP; uniform vec2 uFocusXY; out vec3 vWorld;
      void main() { vec3 wp = vec3(aPos.xy + floor(uFocusXY), 0.0); vWorld = wp; gl_Position = uVP * vec4(wp, 1.0); }`,
    `#version 300 es
      precision highp float; in vec3 vWorld; uniform vec2 uFocusXY; uniform vec3 uBg; uniform vec3 uWheelL3; uniform vec3 uWheelR3; out vec4 outColor;
      float gl1(vec2 p, float k) { vec2 q = p * k; vec2 g = abs(fract(q - 0.5) - 0.5) / fwidth(q); return 1.0 - min(min(g.x, g.y), 1.0); }
      void main() { vec2 p = vWorld.xy; vec3 col = uBg + vec3(0.012);
        col = mix(col, vec3(0.105, 0.118, 0.145), gl1(p, 1.0) * 0.9);
        float dl = length(p - uWheelL3.xy), dr = length(p - uWheelR3.xy);
        col *= mix(0.55, 1.0, min(smoothstep(0.02, 0.16, dl), smoothstep(0.02, 0.16, dr)));
        col = mix(col, uBg, smoothstep(6.0, 18.0, length(p - uFocusXY))); outColor = vec4(col, 1.0); }`);
    gVao = gl.createVertexArray(); gl.bindVertexArray(gVao); const gb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, gb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-30, -30, 0, 30, -30, 0, 30, 30, 0, -30, -30, 0, 30, 30, 0, -30, 30, 0]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    boxMesh = makeBox(); arrowMesh = makeArrow();
    glReady = true;
  }
  if (gl) {
    initGL();
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); glReady = false; setText('cad-status', '3D WebGL 上下文待恢复…'); });
    canvas.addEventListener('webglcontextrestored', () => {
      initGL(); loadedMeshPrefix = ''; loadedBodyKey = ''; setText('cad-status', ''); loadTerrain(); loadMeshes();
    });
  } else { setText('cad-status', 'WebGL2 不可用'); }
  function upload(pos, norm) {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    return { vao, count: pos.length / 3 };
  }
  function faceN(pos) {
    const n = new Float32Array(pos.length);
    for (let i = 0; i < pos.length; i += 9) {
      const ux = pos[i + 3] - pos[i], uy = pos[i + 4] - pos[i + 1], uz = pos[i + 5] - pos[i + 2], vx = pos[i + 6] - pos[i], vy = pos[i + 7] - pos[i + 1], vz = pos[i + 8] - pos[i + 2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
      for (let k = 0; k < 3; k++) { n[i + k * 3] = nx; n[i + k * 3 + 1] = ny; n[i + k * 3 + 2] = nz; }
    }
    return n;
  }
  function makeBox() {
    const F = [[[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, -1], [1, 1, 1], [1, -1, 1]], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, -1, -1], [-1, 1, 1], [-1, 1, -1]],
      [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [-1, 1, -1], [1, 1, 1], [1, 1, -1]], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, -1], [1, -1, 1], [-1, -1, 1]],
      [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, -1, 1], [1, 1, 1], [-1, 1, 1]], [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [-1, -1, -1], [1, 1, -1], [1, -1, -1]]];
    const p = new Float32Array(F.flat(2)); return upload(p, faceN(p));
  }
  function makeArrow() {
    const v = []; const S = 16, rs = 0.016, rh = 0.04, xs = 0.72; const t = (a, b, c) => v.push(...a, ...b, ...c);
    for (let i = 0; i < S; i++) { const a0 = i / S * Math.PI * 2, a1 = (i + 1) / S * Math.PI * 2; const y0 = Math.cos(a0), z0 = Math.sin(a0), y1 = Math.cos(a1), z1 = Math.sin(a1);
      t([0, y0 * rs, z0 * rs], [xs, y0 * rs, z0 * rs], [xs, y1 * rs, z1 * rs]); t([0, y0 * rs, z0 * rs], [xs, y1 * rs, z1 * rs], [0, y1 * rs, z1 * rs]); t([xs, y0 * rh, z0 * rh], [1, 0, 0], [xs, y1 * rh, z1 * rh]); t([xs, 0, 0], [xs, y1 * rh, z1 * rh], [xs, y0 * rh, z0 * rh]); }
    const p = new Float32Array(v); return upload(p, faceN(p));
  }
  function meshSTL(buf) { const dv = new DataView(buf); const n = dv.getUint32(80, true); const pos = new Float32Array(n * 9); let off = 84; for (let i = 0; i < n; i++) { for (let k = 0; k < 9; k++) pos[i * 9 + k] = dv.getFloat32(off + 12 + k * 4, true); off += 50; } return upload(pos, faceN(pos)); }
  function hfield(hf) {
    const n = hf.n, hx = hf.half_xy[0], hy = hf.half_xy[1], cx = hf.pos[0], cy = hf.pos[1], z = hf.z, dx = 2 * hx / (n - 1), dy = 2 * hy / (n - 1);
    const zA = (i, j) => z[Math.max(0, Math.min(n - 1, i)) * n + Math.max(0, Math.min(n - 1, j))]; const pA = (i, j) => [cx - hx + i * dx, cy - hy + j * dy, zA(i, j)];
    const pos = new Float32Array((n - 1) * (n - 1) * 18); let k = 0; const pu = (p) => { pos[k++] = p[0]; pos[k++] = p[1]; pos[k++] = p[2]; };
    for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) { const a = pA(i, j), b = pA(i + 1, j), c = pA(i + 1, j + 1), d = pA(i, j + 1); pu(a); pu(b); pu(c); pu(a); pu(c); pu(d); }
    return { ...upload(pos, faceN(pos)), model: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), color: [0.17, 0.18, 0.21] };
  }
  function ingestTerrain(d) {
    terrainBoxes = (d.boxes || []).map((b) => { const g = (b[10] + b[11] + b[12]) / 3; return { cx: b[0], cy: b[1], model: mat4PQS(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]), color: [0.13 + g * 0.12, 0.14 + g * 0.12, 0.16 + g * 0.13] }; });
    terrainHfields = (d.hfields || []).map(hfield);
  }
  async function loadTerrain() {
    if (!gl || stopped) return;
    try { const r = await fetch(`${URLS.terrain}?t=${Date.now()}`, { cache: 'no-store' }); if (r.ok) { ingestTerrain(await r.json()); return; } } catch (_) {}
    later(loadTerrain, 5000);
  }
  async function loadMeshes() {
    if (!gl) return;
    const key = BODY_NAMES.join(',');
    if (loadedMeshPrefix === URLS.meshes && loadedBodyKey === key && bodyMeshes.some(Boolean)) return;
    loadedMeshPrefix = URLS.meshes; loadedBodyKey = key;
    const names = BODY_NAMES.slice();
    bodyMeshes = new Array(names.length).fill(null);
    let n = 0;
    await Promise.all(names.map(async (nm, i) => {
      try {
        const r = await fetch(`${URLS.meshes}${nm}.stl`);
        if (!r.ok) throw new Error(String(r.status));
        const mesh = { ...meshSTL(await r.arrayBuffer()), color: BODY_COLORS[nm] || [0.5, 0.52, 0.56] };
        if (loadedMeshPrefix === URLS.meshes && loadedBodyKey === key) {
          bodyMeshes[i] = mesh; n++;
          setText('cad-status', n === names.length ? '' : `正在载入 CAD 网格 ${n}/${names.length}…`);
        }
      } catch (_) {}
    }));
    if (loadedMeshPrefix === URLS.meshes && loadedBodyKey === key) setText('cad-status', n ? '' : 'CAD 网格未找到，以方块显示');
  }
  loadTerrain(); loadMeshes();

  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('[data-cam]').forEach((b) => b.classList.toggle('on', b === btn)); const m = btn.getAttribute('data-cam'); cam.panOffset = [0, 0, 0];
      Object.assign(cam, m === 'front' ? { yaw: 0, pitch: 0.18, dist: 1.5 } : m === 'side' ? { yaw: Math.PI / 2, pitch: 0.18, dist: 1.5 } : m === 'top' ? { yaw: 0, pitch: 1.45, dist: 2.15 } : { yaw: 0.72, pitch: 0.30, dist: 1.75 });
    };
  });
  let drag = null, lx = 0, ly = 0;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('mousedown', (e) => { drag = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit'; lx = e.clientX; ly = e.clientY; });
  const onMove = (e) => {
    if (!drag) return; const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
    if (drag === 'orbit') { cam.yaw -= dx * 0.008; cam.pitch = Math.max(-0.1, Math.min(1.48, cam.pitch + dy * 0.008)); }
    else { const s = cam.dist * 0.0015; cam.panOffset[0] += Math.sin(cam.yaw) * dx * s; cam.panOffset[1] -= Math.cos(cam.yaw) * dx * s; cam.panOffset[2] += dy * s; }
  };
  const onUp = () => { drag = null; };
  window.addEventListener('mousemove', onMove); window.addEventListener('mouseup', onUp);
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); cam.dist = Math.max(0.45, Math.min(4.8, cam.dist * (1 + e.deltaY * 0.001))); }, { passive: false });

  function lerpFrame(a, b, t) {
    if (!b) return a;
    if (a.ep_id !== undefined && b.ep_id !== undefined && a.ep_id !== b.ep_id) return t < 0.5 ? a : b;
    if (!a.bodies || !b.bodies || a.bodies.length !== b.bodies.length) return t < 0.5 ? a : b;
    if (Math.hypot(b.bodies[0][0] - a.bodies[0][0], b.bodies[0][1] - a.bodies[0][1], b.bodies[0][2] - a.bodies[0][2]) > 0.45) return t < 0.5 ? a : b;
    return { ...a, bodies: a.bodies.map((p, i) => {
      const q = b.bodies[i]; const s = (p[3] * q[3] + p[4] * q[4] + p[5] * q[5] + p[6] * q[6]) < 0 ? -1 : 1;
      const r = [3, 4, 5, 6].map((k) => p[k] + (s * q[k] - p[k]) * t); const l = Math.hypot(...r) || 1;
      return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t, r[0] / l, r[1] / l, r[2] / l, r[3] / l];
    }) };
  }

  // ---------------------------------------------------------------- charts
  const nice = (x) => { const e = Math.pow(10, Math.floor(Math.log10(Math.max(1e-12, x)))); const f = x / e; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * e; };
  function rangeOf(vals, ref, fixed) {
    if (fixed) return { lo: fixed[0], hi: fixed[1] };
    let lo = Infinity, hi = -Infinity; for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (ref != null) { lo = Math.min(lo, ref); hi = Math.max(hi, ref); }
    if (!isFinite(lo)) { lo = 0; hi = 1; } if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
    const step = nice((hi - lo) / 2); return { lo: Math.floor(lo / step) * step, hi: Math.ceil(hi / step) * step };
  }
  const smooth = (a, k) => { if (a.length < 4) return a; const o = []; let s = 0; const q = []; for (const v of a) { q.push(v); s += v; if (q.length > k) s -= q.shift(); o.push(s / q.length); } return o; };
  const hover = { c1: null, c2: null };
  function chartSpec(which) {
    const H = M.hist, E = M.evals;
    const isPose = M.taskKind !== 'zone';
    const maxSec = isPose ? 12 : 10;
    if (which === 'c1' && c1Mode === 'ret') return { series: [
      { pts: H.filter((p) => p.ret != null).map((p) => [p.s, p.ret]), color: P.ink3, w: 1, smooth: 4 },
      { pts: E.filter((e) => e.ret != null).map((e) => [e.s, e.ret]), color: P.accent, w: 1.6, dots: true } ], fmt: (v) => fmt.f(v, 1), main: 1, fallback: 0 };
    if (which === 'c1') return { series: [
      { pts: H.filter((p) => p.stand != null).map((p) => [p.s, p.stand / maxSec]), color: P.ink3, w: 1, smooth: 4 },
      { pts: E.filter((e) => e.full != null).map((e) => [e.s, e.full]), color: P.accent, w: 1.6, dots: true } ], fmt: (v) => `${(v * 100).toFixed(1)}%`, fixed: [0, 1], pct: true, main: 1, fallback: 0 };
    if (c2Mode === 'stand') return { series: [
      { pts: H.filter((p) => p.stand != null).map((p) => [p.s, p.stand]), color: P.ink3, w: 1, smooth: 4 },
      { pts: E.filter((e) => e.dur != null).map((e) => [e.s, e.dur]), color: P.accent, w: 1.6, dots: true } ], fmt: (v) => `${v.toFixed(2)} s`, ref: maxSec, fixed: [0, maxSec], main: 1, fallback: 0 };
    return { series: [
      { pts: H.filter((p) => p.loss != null).map((p) => [p.s, p.loss]), color: P.ink3, w: 1, alpha: 0.45 },
      { pts: H.filter((p) => p.loss != null).map((p) => [p.s, p.loss]), color: P.accent, w: 1.6, smooth: 9 } ], fmt: (v) => v.toFixed(3), main: 1, fallback: 1 };
  }
  function drawChart(id) {
    const c = $(id); const k = fitCanvas(c); if (!k) return; const { ctx, w, h } = k; ctx.clearRect(0, 0, w, h);
    const sp = chartSpec(id); const pad = { l: 0, r: 42, t: 4, b: 14 }; const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const ser = sp.series.map((s) => ({ ...s, ys: s.smooth ? smooth(s.pts.map((p) => p[1]), s.smooth) : s.pts.map((p) => p[1]) }));
    const all = ser.flatMap((s) => s.ys); const xs = ser.flatMap((s) => s.pts.map((p) => p[0]));
    const vEl = $(`${id}-v`);
    if (all.length < 2) { ctx.fillStyle = P.ink3; ctx.font = '11.5px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('等待数据', pad.l + pw / 2, pad.t + ph / 2); vEl.textContent = '--'; return; }
    const R = rangeOf(all, sp.ref, sp.fixed);
    const minX = Math.min(...xs), maxX = Math.max(...xs, 1);
    const x0 = (xs.length > 1 && minX > 0.25 * maxX) ? Math.floor(minX / 1e6) * 1e6 : 0;
    const x1 = Math.max(maxX, x0 + 1);
    const X = (s) => pad.l + (s - x0) / (x1 - x0) * pw, Y = (v) => pad.t + ph * (1 - (v - R.lo) / (R.hi - R.lo));
    ctx.font = `10px ${MONO}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    for (let i = 0; i <= 2; i++) {
      const v = R.lo + (R.hi - R.lo) * i / 2; const y = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = P.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillStyle = P.ink3; ctx.fillText(sp.pct ? `${Math.round(v * 100)}%` : (Math.abs(R.hi - R.lo) < 20 ? v.toFixed(1) : v.toFixed(0)), pad.l + pw + 6, y);
    }
    ctx.textBaseline = 'alphabetic'; ctx.fillStyle = P.ink3; ctx.textAlign = 'left'; ctx.fillText(x0 > 0 ? `${(x0 / 1e6).toFixed(1)}M` : '0', pad.l, h - 2);
    ctx.textAlign = 'right'; ctx.fillText(`${(x1 / 1e6).toFixed(1)}M`, pad.l + pw, h - 2);
    if (sp.ref != null) { const y = Math.round(Y(sp.ref)) + 0.5; ctx.strokeStyle = P.line; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke(); ctx.setLineDash([]); }
    for (const s of ser) {
      if (s.pts.length < 1) continue; ctx.strokeStyle = s.color; ctx.globalAlpha = s.alpha || 1; ctx.lineWidth = s.w; ctx.beginPath();
      s.pts.forEach((p, i) => { const x = X(p[0]), y = Y(s.ys[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.globalAlpha = 1;
      if (s.dots) { ctx.fillStyle = s.color; s.pts.forEach((p, i) => ctx.fillRect(X(p[0]) - 1.5, Y(s.ys[i]) - 1.5, 3, 3)); }
    }
    const main = ser[sp.main].pts.length ? ser[sp.main] : ser[sp.fallback];
    const hx = hover[id];
    if (hx != null && main.pts.length) {
      const sx = x0 + hx * (x1 - x0); let bi = 0; main.pts.forEach((p, i) => { if (Math.abs(p[0] - sx) < Math.abs(main.pts[bi][0] - sx)) bi = i; });
      const cx = Math.round(X(main.pts[bi][0])) + 0.5; ctx.strokeStyle = P.ink3; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
      ctx.fillStyle = P.ink; ctx.fillRect(cx - 2.5, Y(main.ys[bi]) - 2.5, 5, 5);
      vEl.innerHTML = `${sp.fmt(main.ys[bi])}<small>@ ${(main.pts[bi][0] / 1e6).toFixed(2)}M</small>`;
    } else {
      const L = main.pts.length - 1; ctx.fillStyle = main.color; ctx.fillRect(X(main.pts[L][0]) - 2.5, Y(main.ys[L]) - 2.5, 5, 5);
      vEl.textContent = `${sp.main && ser[sp.main] === main && sp.fallback === 0 ? '评估 ' : ''}${sp.fmt(main.pts[L][1])}`;
    }
  }
  function drawCharts() { drawChart('c1'); drawChart('c2'); }
  ['c1', 'c2'].forEach((id) => {
    const c = $(id);
    c.addEventListener('mousemove', (e) => { const r = c.getBoundingClientRect(); hover[id] = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width - 42))); drawChart(id); });
    c.addEventListener('mouseleave', () => { hover[id] = null; drawChart(id); });
  });

  // ---------------------------------------------------------------- render eval + telemetry + frame
  function selectedEval() { if (!M.evals.length) return null; return evalPick.mode === 'best' ? bestEval(M.evals) : M.evals[M.evals.length - 1]; }
  function renderEval() {
    const e = selectedEval();
    const kind = (e && e.kind) || M.taskKind || 'pose';
    ensureTaskBars(kind);
    const schema = kind === 'zone' ? ZONES_5 : POSES_6;
    setHTML('e-full', e && e.full != null ? unit((e.full * 100).toFixed(1), '%') : '--');
    setText('e-ret', e && e.ret != null ? fmt.f(e.ret, 1) : '--');
    setHTML('e-dur', e && e.dur != null ? unit(fmt.f(e.dur, 2), 's') : '--');
    const fallenTxt = e && e.kind === 'pose' && e.recRate != null ? ` · 五类倒地 ${fmt.pct(e.recRate, 1)}` : '';
    const cRate = e && e.crouchRate != null ? e.crouchRate : M.tel.crouchRate;
    const cH = e && e.crouchH != null ? e.crouchH : M.tel.crouchH;
    const sCm = e && e.staggerCm != null ? e.staggerCm : M.tel.staggerCm;
    const crouchTxt = kind === 'zone' && (cRate != null || cH != null || sCm != null)
      ? [cRate != null ? `蹲起 ${fmt.pct(cRate, 1)}` : '', cH != null ? `终高 ${fmt.f(cH, 3)}m` : '', sCm != null ? `错位 ${fmt.f(sCm, 2)}cm` : ''].filter(Boolean).join(' · ')
      : '';
    setText('e-meta', e ? `评估 #${e.u} · ${fmt.M(e.s)} 步${e.n ? ` · ${e.n} 局` : ''}${fallenTxt}${crouchTxt ? ` · ${crouchTxt}` : ''}${evalPick.mode === 'best' ? ' · 最佳' : ''}` : (!M.feed.ok ? '等待评估数据（metrics.jsonl）' : '等待首次评估'));
    const crouchRow = $('zb-crouch-row');
    if (crouchRow) {
      if (cRate != null) {
        crouchRow.style.display = 'grid';
        const cb = $('z-crouch');
        if (cb) { cb.style.width = `${Math.max(1.5, cRate * 100)}%`; cb.style.background = cRate >= 0.8 ? P.pass : cRate >= 0.4 ? P.warn : P.bad; }
        const cz = $('zv-crouch');
        if (cz) {
          setHTML('zv-crouch', `<small>${cH != null ? `${fmt.f(cH, 3)}m` : ''}</small>${(cRate * 100).toFixed(cRate >= 0.999 ? 0 : 1)}%`);
          cz.style.color = cRate >= 0.8 ? P.ink : cRate >= 0.4 ? P.warn : P.bad;
        }
      } else {
        crouchRow.style.display = 'none';
      }
    }
    for (const z of schema) {
      const v = e && e.pz ? e.pz[z.k] : null; const n = e && e.pe ? e.pe[z.k] : null;
      const bar = $(`z-${z.k}`); if (!bar) continue;
      bar.style.width = v == null ? '0' : `${Math.max(1.5, v * 100)}%`;
      bar.style.background = v == null ? 'transparent' : (v >= 0.8 ? P.pass : v >= 0.4 ? P.warn : P.bad);
      const zv = $(`zv-${z.k}`);
      if (zv) {
        setHTML(`zv-${z.k}`, v == null ? '--' : `<small>${n != null ? `${Math.round(v * n)}/${n}` : ''}</small>${(v * 100).toFixed(v >= 0.999 ? 0 : 1)}%`);
        zv.style.color = v == null ? P.ink3 : v >= 0.8 ? P.ink : v >= 0.4 ? P.warn : P.bad;
      }
    }
  }
  function clock(s) {
    if (!s) return null;
    const [hh, mm] = String(s).split(':').map(Number);
    const d = new Date(); d.setHours(hh, mm || 0, 0, 0);
    if (d.getTime() - Date.now() < -12 * 3600 * 1000) d.setDate(d.getDate() + 1);
    return d;
  }
  function renderTelemetry() {
    const t = M.tel;
    const live = $('t-live');
    if (M.resolvedRun && M.resolvedRun.status !== 'live') { live.className = 'live hist'; setText('t-live-t', M.resolvedRun.status === 'aborted' ? 'ABORTED' : 'DONE'); }
    else if (M.link.kind === 'live' && !M.link.stale) { live.className = 'live on'; setText('t-live-t', 'LIVE'); }
    else if (M.link.kind === 'live' || M.link.kind === 'err') { live.className = 'live stale'; setText('t-live-t', 'STALE'); }
    else { live.className = 'live'; setText('t-live-t', 'OFFLINE'); }

    setText('t-ver', CFG.variantLabel || M.runTag || 'v3 · 起身');
    setHTML('t-steps', t.steps != null ? unit(`${(t.steps / 1e6).toFixed(2)}M`, `/ ${(CFG.targetSteps / 1e6).toFixed(0)}M`) : '--');
    const le = M.evals.length ? M.evals[M.evals.length - 1] : null;
    setText('t-succ', le && le.full != null ? fmt.pct(le.full, 1) : (t.evalFull != null ? fmt.pct(t.evalFull, 1) : fmt.pct(t.succ, 1)));
    setText('t-ret', le && le.ret != null ? fmt.f(le.ret, 1) : (t.ret != null ? fmt.f(t.ret, 1) : '--'));
    setHTML('t-gpu', t.util != null ? `${t.util}%<small>·</small> ${fmt.int(t.sps)}<small>SPS</small>` : (t.sps != null ? unit(fmt.int(t.sps), 'SPS') : '--'));

    let lab = '训练时长', txt = fmt.hms(M.wallSec), cls = '';
    if (CFG.shutdownAt) {
      const d = clock(CFG.shutdownAt); const rem = (d - Date.now()) / 1000;
      lab = `停训 ${CFG.shutdownAt}`; txt = fmt.hms(rem); cls = rem < 300 ? 'crit' : rem < 900 ? 'warn' : '';
    }
    setText('t-time-l', lab); setText('t-time', txt);
    $('t-time-k').className = `tb-k ${cls}`;
    $('t-time-k').title = `训练墙钟 ${fmt.hms(M.wallSec)}`;

    if (t.lvl != null && t.lvl === 0 && Array.isArray(t.unlockedBins)) {
      setText('k-lvl-l', '解锁 / 课程');
      setHTML('k-lvl', `${t.unlockedBins.join('/')}<small>Lv.0</small>`);
    } else {
      setText('k-lvl-l', '课程');
      setHTML('k-lvl', t.lvl != null ? unit(`Lv.${t.lvl}`, '/ 4') : '--');
    }
    setText('k-dr', t.dr != null ? fmt.f(t.dr, 2) : '--');
    setHTML('k-hip', t.hipMean != null ? unit(fmt.f(t.hipMean, 2), 'N·m') : '--');
    if (M.taskKind === 'zone' && (t.staggerCm != null || t.liveStaggerCm != null)) {
      const stag = t.staggerCm != null ? t.staggerCm : t.liveStaggerCm;
      setText('k-x-l', t.staggerCm != null ? '评估轮错 / 失败' : '实时轮错 / 守护');
      setHTML('k-x', `${fmt.f(stag, 2)}<small>cm /</small> ${t.staggerCm != null ? (t.fails != null ? t.fails : '—') : (t.guardStops != null ? t.guardStops : '—')}`);
    } else if (t.guardStops != null && (t.ctbc == null || t.ctbc === 0)) {
      setText('k-x-l', '守护 / 失败');
      setHTML('k-x', `${t.guardStops}<small>/</small> ${t.fails != null ? t.fails : '—'}`);
    } else if (t.ctbc != null || t.stall != null) {
      setText('k-x-l', 'CTBC / 停滞');
      setHTML('k-x', `${t.ctbc != null ? fmt.f(t.ctbc, 2) : '—'}<small>/</small> ${t.stall != null ? t.stall : '—'}`);
    } else {
      setText('k-x-l', '失败局');
      setText('k-x', t.fails != null ? String(t.fails) : '--');
    }

    if (drawer.classList.contains('open')) {
      setText('d-kl', fmt.f(t.kl, 4)); setText('d-ent', fmt.f(t.ent, 3)); setText('d-wm', fmt.f(t.wm, 4));
      setText('d-sps', fmt.int(t.sps)); setText('d-vram', t.vramUsed != null ? `${(t.vramUsed / 1024).toFixed(1)}/${(t.vramTotal / 1024).toFixed(0)} GiB` : '--');
      setText('d-fail', t.fails != null ? String(t.fails) : '--'); setText('d-upd', t.update != null ? `#${t.update}` : '--');
      setText('d-ckpt', t.ckpt ? fmt.M(t.ckpt) : '--'); setText('d-hipmax', t.hipMax != null ? fmt.f(t.hipMax, 2) : '--');
      const liveHint = M.streamRun ? `3D/原生演示: ${M.streamRun}${M.streamWeightTag ? ` (${M.streamWeightTag})` : ''}` : '';
      const msg = [M.streamErr, M.feed.msg, liveHint].filter(Boolean).join(' · ');
      setText('src-msg', msg || '等待数据…');
      $('src-msg').classList.toggle('err', Boolean(M.streamErr || !M.feed.ok));
    }
  }
  function renderFrame(f) {
    if (!f) return;
    setText('c-zone', f.zone || '--');
    setText('c-t', `${fmt.f(f.t, 1)}s`);
    const vShow = (f.cmd && Math.abs(f.cmd[0]) > 1e-4) ? f.cmd[0] : f.drift_m;
    setText('c-vx', vShow != null ? fmt.sgn(vShow, 2) : '--');
    setText('c-w', M.streamWeightTag || M.streamRun || '--');
    if (!drawer.classList.contains('open')) return;
    setText('p-pitch', `${fmt.sgn(f.pitch_deg, 2)}°`); setText('p-roll', `${fmt.sgn(f.roll_deg, 2)}°`); setText('p-z', `${fmt.f(f.z_m, 3)} m`);
    setText('p-v', `${fmt.f(f.drift_m, 2)} m/s`); setText('p-wl', f.wheel_w ? fmt.sgn(f.wheel_w[0], 1) : '--'); setText('p-wr', f.wheel_w ? fmt.sgn(f.wheel_w[1], 1) : '--');
    (f.tau || []).forEach((v, i) => {
      const r = tRows[i]; if (!r) return; const fr = Math.min(1, Math.abs(v) / r.m.max) * 50;
      r.f.style.left = v >= 0 ? '50%' : `${50 - fr}%`; r.f.style.width = `${fr}%`;
      r.f.style.background = Math.abs(v) >= r.m.max * 0.95 ? P.bad : Math.abs(v) > r.m.tol ? P.warn : P.pass;
      r.v.textContent = fmt.sgn(v, 2);
    });
  }

  // ---------------------------------------------------------------- loop
  let lastRaf = performance.now(), rafId = 0, lastUi = 0, lastHV = -1, lastEV = -1, frameN = 0;
  function step(now) {
    const dt = Math.min(0.05, (now - lastRaf) / 1000); lastRaf = now;
    if (!curFrame && queue.length) { curFrame = queue.shift(); nextFrame = queue.shift() || null; interp = 0; }
    let frame = null;
    if (curFrame) {
      if (!nextFrame && queue.length) nextFrame = queue.shift();
      if (nextFrame) {
        interp += dt * (queue.length > 12 ? 34 : queue.length > 5 ? 27 : 24);
        while (interp >= 1 && nextFrame) { curFrame = nextFrame; nextFrame = queue.shift() || null; interp -= 1; }
        if (!nextFrame) interp = 0;
      }
      frame = lerpFrame(curFrame, nextFrame, interp);
    }
    if (gl && viewMode !== 'native') drawGL(frame, dt);
    if (++frameN % 4 === 0) renderFrame(frame);
    if (now - lastUi > 120) {
      lastUi = now; renderTelemetry();
      if (M.histVer !== lastHV || M.evalVer !== lastEV) drawCharts();
      lastHV = M.histVer;
      if (M.evalVer !== lastEV) { lastEV = M.evalVer; renderEval(); }
    }
  }
  function render(now) { if (stopped) return; step(now); rafId = requestAnimationFrame(render); }
  const bgTick = setInterval(() => { if (!stopped && performance.now() - lastRaf > 400) step(performance.now()); }, 250);

  function drawGL(frame, dt) {
    if (!gl || !glReady || gl.isContextLost()) return;
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(BGc[0], BGc[1], BGc[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    if (frame && frame.bodies && frame.bodies.length) {
      const bp = frame.bodies[0], tz = bp[2] - 0.03, ep = frame.ep_id !== undefined ? frame.ep_id : -1;
      if (!cam.initialized || (ep !== -1 && ep !== cam.lastEpId) || Math.hypot(bp[0] - cam.followPos[0], bp[1] - cam.followPos[1], tz - cam.followPos[2]) > 1.2) {
        cam.followPos = [bp[0], bp[1], tz]; cam.initialized = true; cam.lastEpId = ep;
      } else {
        const a = Math.min(1, dt * 18), az = Math.min(1, dt * 12);
        cam.followPos[0] += (bp[0] - cam.followPos[0]) * a; cam.followPos[1] += (bp[1] - cam.followPos[1]) * a; cam.followPos[2] += (tz - cam.followPos[2]) * az;
      }
      cam.target = [cam.followPos[0] + cam.panOffset[0], cam.followPos[1] + cam.panOffset[1], cam.followPos[2] + cam.panOffset[2]];
    }
    const eye = [cam.target[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw), cam.target[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw), cam.target[2] + cam.dist * Math.sin(cam.pitch)];
    const vp = mat4Mul(mat4Perspective(45 * Math.PI / 180, Math.max(0.1, canvas.width / Math.max(1, canvas.height)), 0.03, 55), mat4LookAt(eye, cam.target, [0, 0, 1]));
    const lwIdx = BODY_NAMES.indexOf('left_wheel'), rwIdx = BODY_NAMES.indexOf('right_wheel');
    const wl = (frame && lwIdx >= 0 && frame.bodies[lwIdx]) ? frame.bodies[lwIdx] : [0, 0.22, 0.075];
    const wr = (frame && rwIdx >= 0 && frame.bodies[rwIdx]) ? frame.bodies[rwIdx] : [0, -0.22, 0.075];
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); gl.useProgram(groundProg);
    const G = (n) => gl.getUniformLocation(groundProg, n);
    gl.uniformMatrix4fv(G('uVP'), false, vp); gl.uniform2f(G('uFocusXY'), cam.target[0], cam.target[1]); gl.uniform3f(G('uBg'), BGc[0], BGc[1], BGc[2]);
    gl.uniform3f(G('uWheelL3'), wl[0], wl[1], wl[2]); gl.uniform3f(G('uWheelR3'), wr[0], wr[1], wr[2]);
    gl.bindVertexArray(gVao); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.useProgram(meshProg); const U = (n) => gl.getUniformLocation(meshProg, n);
    gl.uniformMatrix4fv(U('uVP'), false, vp); gl.uniform3f(U('uCamPos'), eye[0], eye[1], eye[2]); gl.uniform2f(U('uFocusXY'), cam.target[0], cam.target[1]); gl.uniform3f(U('uBg'), BGc[0], BGc[1], BGc[2]);
    const uM = U('uModel'), uC = U('uColor'), uE = U('uEmissive'), uT = U('uTerrain'); gl.uniform3f(uE, 0, 0, 0);
    gl.uniform1f(uT, 1); gl.bindVertexArray(boxMesh.vao);
    for (const tb of terrainBoxes) { if (Math.hypot(tb.cx - cam.target[0], tb.cy - cam.target[1]) > 28) continue; gl.uniformMatrix4fv(uM, false, tb.model); gl.uniform3f(uC, tb.color[0], tb.color[1], tb.color[2]); gl.drawArrays(gl.TRIANGLES, 0, boxMesh.count); }
    for (const hf of terrainHfields) { gl.uniformMatrix4fv(uM, false, hf.model); gl.uniform3f(uC, hf.color[0], hf.color[1], hf.color[2]); gl.bindVertexArray(hf.vao); gl.drawArrays(gl.TRIANGLES, 0, hf.count); }
    if (!frame || !frame.bodies) return;
    gl.uniform1f(uT, 0);
    for (let i = 0; i < BODY_NAMES.length && i < frame.bodies.length; i++) {
      const b = frame.bodies[i]; if (!b) continue; const m = bodyMeshes[i];
      if (m) { gl.uniformMatrix4fv(uM, false, mat4PQS(b[0], b[1], b[2], b[3], b[4], b[5], b[6])); gl.uniform3f(uC, m.color[0], m.color[1], m.color[2]); gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.count); }
      else { gl.uniformMatrix4fv(uM, false, mat4PQS(b[0], b[1], b[2], b[3], b[4], b[5], b[6], 0.02, 0.02, 0.02)); const c = BODY_COLORS[BODY_NAMES[i]] || [0.5, 0.52, 0.56]; gl.uniform3f(uC, c[0], c[1], c[2]); gl.bindVertexArray(boxMesh.vao); gl.drawArrays(gl.TRIANGLES, 0, boxMesh.count); }
    }
    const pxy = frame.push_xy || [0, 0], pm = Math.hypot(pxy[0], pxy[1]);
    if (pm > 0.5) {
      const a = Math.atan2(pxy[1], pxy[0]), len = Math.min(0.65, 0.28 + pm * 0.008), bp = frame.bodies[0], c = Math.cos(a), s = Math.sin(a);
      gl.uniformMatrix4fv(uM, false, new Float32Array([c * len, s * len, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, bp[0] - c * (len + 0.14), bp[1] - s * (len + 0.14), bp[2] + 0.06, 1]));
      gl.uniform3f(uC, 0.79, 0.33, 0.29); gl.bindVertexArray(arrowMesh.vao); gl.drawArrays(gl.TRIANGLES, 0, arrowMesh.count);
    }
  }

  function redrawAll() { drawCharts(); renderEval(); }
  const ro = new ResizeObserver(() => { if (!stopped) redrawAll(); }); ro.observe(root);
  const onVis = () => { if (!document.hidden && !stopped) { redrawAll(); if (gl && !gl.isContextLost() && !glReady) { initGL(); loadedMeshPrefix = ''; loadedBodyKey = ''; loadTerrain(); loadMeshes(); } } };
  document.addEventListener('visibilitychange', onVis);

  setView(viewMode);
  pollRunsAndConfig();
  pollStream();
  pollMetrics(false);
  rafId = requestAnimationFrame(render);

  window.__rlLiveDestroy = () => {
    stopped = true; timers.forEach(clearTimeout); clearInterval(bgTick); try { ro.disconnect(); } catch (_) {} cancelAnimationFrame(rafId);
    window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); window.removeEventListener('keydown', onEsc);
    document.removeEventListener('visibilitychange', onVis);
    root.remove(); style.remove();
  };
})();
}, 150);
