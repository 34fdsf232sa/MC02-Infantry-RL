# UI MASTER SPEC — MC02 RL HUD v3 (calm, native-MuJoCo-first)

> [!IMPORTANT]
> v3 replaces the v2 "MATRIX // VOID" direction. The user found v2 too busy and loud (#241: "UI太杂了，我需要少一点冲击性，同时原mojoco的界面我也要看所以，简单点"), and v3 is the answer to that. v3 also follows the coordinator's #251 rule: a thin loader notebook plus one lean JS file.

## 1. Deliverables
| File | Size | Role |
|---|---|---|
| [dashboard_embed_v3.js](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/dashboard_embed_v3.js) | 46,067 B (limit 46,080 B), sha256 `f0acbaa9…e1e8e2` | Live HUD. Deploy as `/root/live_gui_assets/dashboard_embed.js`. System fonts, no inline replay data, init deferred by `setTimeout(…,150)`. |
| [live_rl_dashboard_v2.ipynb](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/live_rl_dashboard_v2.ipynb) | 1.3 KB | Thin loader, same code as v1: it fetches `files/live_gui_assets/dashboard_embed.js` and runs it with `(0,eval)`. The server notebook needs no change. |
| [hud_config.example.json](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/hud_config.example.json) | — | Optional `/root/live_gui_assets/hud_config.json`: `shutdownAt`, `metricsRel`, `targetSteps`, `viewMode`. Lets you change settings without editing the notebook. |
| [mc02_rl_hud_preview.html](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/mc02_rl_hud_preview.html) | 524 KB | Offline preview that needs no server. It replays Session 1 (500 updates and 36 evals from the real `metrics.jsonl`, plus the real 25-frame clip from `live_stream.json`) with decimated CAD meshes (28 k triangles) and the arena terrain. The drawer has a live `live_stream.json` toggle. |
| [build/hud_core.js](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/build/hud_core.js) | source | Single source for both outputs. `build/build.py` removes preview-only blocks (`/*<P:…*/…/*P>*/`, `<!--P-->…<!--/P-->`), then runs terser to produce the embed. |

**Deploy, with zero training downtime:**
1. Back up the current file: `cp /root/live_gui_assets/dashboard_embed.js /root/live_gui_assets/dashboard_embed.v2.bak.js`.
2. Upload `dashboard_embed_v3.js` as `/root/live_gui_assets/dashboard_embed.js`.
3. Optionally, write `hud_config.json` with `{"shutdownAt":"11:37"}`.
4. In JupyterLab, re-run the existing loader cell (Shift+Enter) or reload the page.

## 2. Design stance
- **The stage belongs to native MuJoCo.** About 69% of the width and the full height below a 42 px bar go to the `proxy/6080/mujoco_embed.html` iframe. Nothing is drawn over it: no crosshairs, badges, strips or banners.
- **Calm.** One quiet accent (#3B6EF5), used only for 2 px underlines and the evaluation curve lines. There are no saturated fills, dot-matrix numerals, hazard stripes, index boxes or rainbow matrices.
- **Heritage, kept quiet.** From MC02-DS5-Remote: 0 px geometry everywhere, 1 px hairline structure, tabular mono numerals, and CJK labels kept apart from the numbers. From the Pinterest curation (#238/#240): generous 14–16 px padding, thin 3 px progress bars (hydro-04/08), knockout emphasis used sparingly, and the `numeral / denominator` grammar (neon-05: `15.73M / 32M`, `Lv.4 / 4`).

## 3. Tokens
| Role | Hex |
|---|---|
| Canvas | `#0C0E12` |
| Card / raised | `#13161C` |
| Hairline | `#232832` |
| Chart grid | `#1A1E25` |
| Ink / secondary / tertiary | `#E6EAF0` / `#8892A2` / `#5C6573` |
| Accent (2 px indicators, eval lines) | `#3B6EF5` |
| Pass / caution / fault | `#34B37E` / `#D99B38` / `#C9534A` |

**Type.** System sans (PingFang SC / Microsoft YaHei / Noto Sans CJK SC) for labels. System mono (JetBrains Mono if installed, else Cascadia Mono / Consolas) with `tabular-nums` for numbers. Scale: hero 30 bold, KPI 13–15, labels 11–12.

**Radius** 0 everywhere. **Spacing** sits on a 4 px base, with 14–16 px inside blocks.

## 4. Layout (1280×800)
```
┌ MC02 v3.4 ■LIVE │ 步数 18.12M/32M │ 成功率 85.0% │ 回报 455.5 │ GPU 98%·3,340SPS │ 距关机 11:37 01:12:40 │ 原生MuJoCo│双视窗│3D CAD │[全屏] ┐ 42
├──────────────────────────────────────────────────────────────┬──────────────────────────┤
│                                                              │ 评估概览       最新 最佳 │
│                                                              │ 85.0%  回报 455.5 9.19s  │
│          NATIVE MUJOCO (noVNC :6080) — unobstructed          │ 平地 ━━━━━━━━━━ 100%     │
│          (双视窗: native | 3D CAD 50/50,                      │ 斜坡/崎岖/综合/台阶 …     │
│           3D CAD: WebGL2 17 STL bodies, camera row below)    ├──────────────────────────┤
│                                                              │ [评估回报|成功率]  470.5 │
│                                                              │ ─── thin lines ───        │
│                                                              │ [站立时长|损失]    9.51 s │
│                                                              ├──────────────────────────┤
│                                                              │ 课程 Lv.4/4   DR 1.00     │
│                                                              │ 髋均矩 9.69   CTBC/停滞   │
│                                                              │ [ 更多细节 ▾ ]            │
└──────────────────────────────────────────────────────────────┴──────────────────────────┘
  sidebar clamp(330px, 31%, 440px); 3D CAD pane has its own 30 px camera row (跟随/正视/侧视/俯视 · zone · t · vx) *below* the canvas
```
- **Collapsed drawer (`更多细节 ▾`).** Holds 6 thin bidirectional torque bars (hip ±26, wheel ±4.2 N·m), training metrics (KL, entropy, world-model loss, SPS, VRAM, failures, update, checkpoint, hip peak), body pose (pitch, roll, z, |v|, ωL, ωR) and the data source (preview: replay/live toggle, play, 2/8/32 updates per second, scrubber, URL; live: feed status). Clicking the `LIVE/REPLAY` status in the top bar opens the drawer at the data-source section.
- **Docked height** is `calc(100vh − 140px)`, minimum 560 px. The sidebar scrolls if needed; nothing clips at the bottom.

## 5. Data bindings
| UI | Source (preferred → fallback) |
|---|---|
| Steps / update / level | `telemetry.steps/update/curriculum_level` → last `metrics.jsonl` row |
| Success rate / return (top) | latest eval `full_episode_fraction` / `return_mean` → `telemetry.eval_full_rate` / `return_mean` |
| GPU / SPS | `metrics.jsonl` `gpu_util_pct`, `gpu_vram_mib`, `sps` → `telemetry.gpu_*`, `aggregate_sps‖sps`. This fixes the 1 % reading in #247, which came from nvidia-smi sampling between updates. |
| Shutdown countdown | `hud_config.json.shutdownAt` (or `window.__MC02_HUD__.shutdownAt`). Amber under 15 min, red under 5 min. Without it, the cell shows training wall time (Σ32768/sps). |
| Eval overview + 5 zone bars | `evaluation.per_zone.{flat,slopes,rough,mixed,steps}` with `success_rate × episodes`, shown as e.g. `6/7 85.7%`. Bars are green ≥80 %, amber ≥40 %, red below. |
| Chart 1 | `评估回报`: eval `return_mean` (accent, with dots) over training `recent_return` (grey). `成功率`: eval `full_episode_fraction` (pass colour) over `recent_success` (grey). |
| Chart 2 | `站立时长`: eval `duration_mean` over `recent_success×10`, with a dotted 10 s reference line. `损失`: PPO loss, smoothed, over the raw values (faint). |
| Quiet KPIs | `dr_scale`, `hip_torque_mean_nm`, `ctbc_ff_scale` / `stall_stops` (v3.4). Shows `failures` when the CTBC fields are absent (Session 1). |
| Patch tag | `run.json.patch` next to `metrics.jsonl` (e.g. `v3.4`) |
| Frames | `frames[]` queue with interpolation, `seq` reset and `ep_id` snapping (unchanged from v1) |

## 6. Compatibility
- Mount id `rl-nb-mount`, root `rl-live-root`, the JupyterLab `:has()` input-hiding CSS, and `window.__rlLiveDestroy` are all unchanged.
- URLs are the same: `files/live_gui_assets/{live_stream.json, arena_terrain.json, meshes/*.stl}` and `proxy/6080/mujoco_embed.html`. The additive polls are `metrics.jsonl` and `run.json` every 10 s, plus `hud_config.json` once.
- In background tabs, rAF pauses but a 4 Hz fallback tick keeps the telemetry current.

## 7. QA
| Check | Result |
|---|---|
| Preview 1280×800 ([preview_qa_calm_v3.png](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/preview_qa_calm_v3.png)), `?u=480&pause=1` | 92.5 % / 470.5 / 9.51 s, zones 100/100/100/80/85.7 (6/7), hip mean 9.69, GPU 98 % · 3,362 SPS, countdown 00:12:15 in amber. The top bar does not clip at 1280. |
| Thin loader + embed in a mock Jupyter path layout, docked 1280×720 ([preview_qa_calm_v3_jupyter720.png](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/preview_qa_calm_v3_jupyter720.png)) | The native iframe fills the stage with nothing over it. The metrics feed gives GPU 96 % (not 1 %) and the label `v3.3 · 0N 无气弹簧`. `hud_config.json` sets `关机 11:27` and the countdown. The sidebar fits at 720 p with no overlapping elements. The link correctly reads STALE for a static file. |
| Dual view + open drawer | Native and CAD split 50/50. The drawer scrolls inside the sidebar, and the charts shrink to their minimum height. |
| Size budget | Embed 46,067 B (limit 46,080 B) and notebook 1,284 B, both checked by assert in `build.py`. `node --check` passes. |
| Web fullscreen (#271 fix): mock with a `transform` + `contain` + `overflow:hidden` containing block, like JupyterLab's `.jp-WindowedPanel` ([preview_qa_calm_v3_fullscreen.png](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/preview_qa_calm_v3_fullscreen.png)) | `全屏` moves the root under `<body>` (`moveBefore` keeps the noVNC iframe alive where supported) with `position:fixed; inset:0; width/height:100%`. Root measured 1560×806 = viewport, and 0 top-bar or sidebar elements were off-screen. `退出全屏` and the Esc key return it to `#rl-nb-mount` as docked, with the iframe kept. |

> [!NOTE]
> v2 artefacts are kept for reference only: `build/hud_core_v2_1_loud.js` and [ds5_design_system_audit.md](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/ui_redesign/ds5_design_system_audit.md). Do not deploy them.
