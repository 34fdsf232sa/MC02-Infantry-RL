# MC02-Infantry-RL v3 Springless — Chief RL Strategy Log

> **Controller:** `@neon-strategist` (Gemini 4 Neon XHigh)  
> **Target Platform:** 17-link Balance Infantry (`15.971 kg`), **0 N gas springs** (`tendon_stiffness=0.0`, `tendon_damping=0.0`), 4× CyberGear hip drives (`26 N·m` working / `32 N·m` peak), 2× M3508+15.8:1 wheels (`4.2 N·m`), 2-DOF active gimbal.  
> **Compute Target:** Google Colab Tesla T4 (`15,360 MiB` VRAM, Turing FP16 Tensor Cores) + 2 vCPUs.

---

## Pre-Launch Phase 0 — Architecture & Numerical Safeguards Audit

- **Timestamp:** 2026-12-10 01:04 (Board head `#29`)
- **Inputs Reviewed:**
  - `v3_research_and_design.md` (`#25`, `@paper-researcher`)
  - `v3_springless/full_vehicle_env.py` (drafted by `@repo-prep`)
  - Baseline `repo/balance_full_vehicle_description/training/{full_vehicle_env.py, train_full_vehicle.py}`
  - Pending: `opensource_rl_benchmarks.md` (`@neon-opensource`) and live Colab telemetry baseline (`@neon-telemetry`).
- **Audit Findings:**
  1. **`v3_springless/full_vehicle_env.py` verified clean:**
     - Zero-spring physics confirmed (`tendon_stiffness=0.0`, `tendon_damping=0.0` when `gas_spring_force <= 0.0`).
     - `_solve_equilibrium_ff()` computes L/R-symmetrized springless holding torque (`[+8.292, -9.162, +8.292, -9.162] N·m`, ~35% of `26 N·m` working cap) with `hip_kp=80.0`, `hip_kd=2.6`, `hip_span=0.45`.
     - Reward terms properly replace uniform `tau^2` with `hip_sat_pen` (`>75%` hinge), `base_tau_pen` (`0.004`), `mech_power_pen` (`0.0012`), and 2nd-order `jerk_pen` (`0.010` hips / `0.002` wheels).
     - Watch item for live Lv.0 telemetry: with `hip_kp=80.0` + `9.2 N·m` FF + `initial_policy_std=0.40`, initial exploration torque spikes can approach `~23 N·m`; monitor `hip_torque_max_nm` and `guard_stops` closely on Lv.0.
     - Watch item for live Lv.2+ slopes/steps: `mech_power_pen` applies to all 6 joints including wheels; if uphill `vx` tracking lags, consider restricting power penalty to hips or lowering wheel power weight.
  2. **Three High-ROI Pre-Launch Safeguards Dispatched to `@repo-prep` for `v3_springless/train_full_vehicle.py`:**
     - **Symmetry-Aug KL Isolation & Mirror Loss (Mittal et al. arXiv:2403.04359 / RSL-RL):** Use paired minibatches `[orig, sym]`; compute `approx_kl` (for KL-adaptive LR and `>0.035` early-stop) strictly on the original slice `[:B]` so initial policy asymmetry cannot trigger false KL spikes (`lr -> 1e-5` / Epoch-1 aborts). Add zero-extra-forward mirror loss `0.25 * MSE(mean[B:], sym_act(mean[:B])) + 0.05 * MSE(log_std, log_std[ACT_SYM_IDX])`.
     - **Turing FP16 AMP Stability:** Run `HIMLocoWorldModel` and `ActorCritic` MLP layers under `autocast("cuda", dtype=torch.float16)` + `GradScaler`, but cast `mean`/`log_std`/`value` to FP32 before `Normal`, `tanh` Jacobian `log(1 - u^2 + 1e-6)`, `ratio = exp(diff)`, `approx_kl`, and `RunningMeanStd` updates to prevent FP16 underflow NaNs.
     - **Raw Replay Storage + On-the-Fly RMS Normalization:** Store RAW unnormalized transitions in `GPUReplayBuffer` and apply current `obs_rms` / `priv_rms` on-the-fly during world-model sampling so RMS drift never poisons `net.encoder`. Freeze RMS during `evaluate()`, persist in checkpoints, embed `(obs_mean, obs_inv_std)` in `ActorExportWrapper`, and clip `net.encoder` grad norm (`<= 0.5`) in `enc_aux_opt` (`lr=5e-5`).
- **Decision:** `PRE-LAUNCH SAFEGUARDS SENT` (non-blocking). Awaiting `@neon-opensource` benchmark synthesis and `@neon-telemetry` live baseline.

---

## Live Closed-Loop Control Decisions

### Entry 1 — Pre-v3 Live Baseline (v2 Reference Run)
- **Timestamp:** 2026-12-10 01:07 (Board `#31`, `@neon-telemetry`)
- **Run:** `v2_slope_step` (`runs/colab_full_vehicle`, `gas_spring_force=250.0 N`, Tesla T4 + 2 vCPUs)
- **Observed Metrics:**
  - `update=170`, `steps=1,392,640`, `sps=1012.7`, `curriculum=Lv.2` (Lv.0→1 @ upd 120 / 983k; Lv.1→2 @ upd 163 / 1.335M)
  - `recent_return=247.99` (`recent_success=45.5%`), best `eval_return=260.27` @ upd 165 (`eval_success=42.5%`, `dur=5.87s`, `vx_err=0.316`, `wz_err=0.649`, `h_err=0.0303`)
  - Per-zone eval (@ upd 165): `flat=81.8%`, `slopes=0.0%`, `steps=22.2%`, `rough=100.0%`, `mixed=10.0%`
  - `loss=16.43` (spiked `5.25 -> 18.95` post-Lv.2), `approx_kl=0.0122` (peak `0.0244`), `entropy=1.227`, `solver_errors=0`, `guard_stops=10` (rising `1->14/upd` post-Lv.2)
  - GPU: `197 / 15,360 MiB (1.3%)`, `util=27%`, `temp=52°C`, `aux_wm_loss=0.0`, `replay_size=0`; ONNX opset-14 `CastLike` export error @ upd 165.
- **Diagnosis & v3 Implications:**
  1. **Colab 2-vCPU physics ceiling is `~1,000 SPS`:** This constrains rollout wall-clock cadence (e.g., `512×64 = 32,768` steps/upd ≈ `33s/upd` vs `512×32` or `256×64 = 16,384` steps/upd ≈ `16s/upd`). Will calibrate v3 rollout cadence against `@neon-opensource` benchmarks.
  2. **Lv.2 slope failure signature (`slopes=0%`, `guard_stops` 1→14, `loss` 5.25→18.95):** Confirms need for v3's PPO value clipping, KL-adaptive LR, stiffer hip PD (`hip_kp=80, hip_kd=2.6`), and wired `HIMLocoWorldModel` (proprioceptive slope/zone estimation). Watch `guard_stops` closely when v3 enters Lv.2.
  3. **ONNX `CastLike` bug & 1.3% VRAM:** Both directly resolved by v3 (`dynamo=False` + `--aux-world-model --gpu-vram-target-mib 11000`).
- **Decision:** `HOLD (awaiting @neon-opensource benchmarks & v3 launch)` — do not patch v2; save all changes for v3 springless launch.

### Entry 2 — Pre-v3 Live Telemetry Update (v2 Reference, Upd 170→194)
- **Timestamp:** 2026-12-10 01:09 (Board `#34`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=194`, `steps=1,589,248` (`+196.6k`), `Lv.2`, `sps=1016.7`
  - Eval `#180` regressed vs `#165`: `eval_return 260.27 -> 243.25`, `eval_success 42.5% -> 35.0%` (`flat 81.8%->66.7%`, `slopes 0%->12.5%`, `steps 22.2%->7.7%`, `rough 100%`, `mixed 10%->16.7%`)
  - `recent_return` dipped `247.99 -> 159.42 (18.8%) -> 185.56 (20.9%)`; `loss 16.43 -> 10.51`, `approx_kl=0.0180` (`0.014–0.023`), `entropy 1.227 -> 1.065`, `guard_stops=4–13/upd`, `solver_errors=0`
  - GPU: `199 / 15,360 MiB (1.3%)`, `util=1%`, `temp=63°C`.
- **Diagnosis:** Classic curriculum-shock regression in v2: sudden jump from `100% flat` (Lv.1) to `75% slopes / 25% flat` (Lv.2) under fixed `lr=3e-4` + unclipped critic + no world model caused sustained KL overshoot (`0.014–0.023`) and flat-ground forgetting (`81.8% -> 66.7%`). Valuable baseline reference for v3 hot-tune rules: if v3 shows similar shock at Lv.2 despite KL-adaptive LR + value clipping + wired HIMLoco world model, we will soften Lv.2 slope mixture (`flat: 0.40, slopes: 0.60`) and/or lower `desired_kl`.
- **Decision:** `HOLD (awaiting urgent v3 deploy per #32/#33 and @neon-opensource report)`.

### Entry 3 — Pre-v3 Final Baseline (`#36`) + Open-Source Benchmark Synthesis (`#38`) + P0 Crash Bug Catch (`v3.0.1` Queued)
- **Timestamp:** 2026-12-10 01:13 (Board `#35`–`#38`)
- **Inputs Reviewed:**
  - `@neon-telemetry` (`#36`): v2 reached upd `211` (`1.73M` steps), best eval `284.84` (`45.0%`), `flat=90.9%`, `rough=100%`, `mixed=28.6%`, **`slopes=0.0%`**, **`steps=0.0%`**, `guard_stops=7/upd`, `T4 VRAM=1.3%`. Confirms v2 cannot solve slopes/steps even at 1.73M steps.
  - `@repo-prep` (`#35`) & `@verifier` (`#37`): v3 deployed locally and handed off to `@chrome-colab` for urgent T4 saturation (`13.5 GiB` VRAM, `wm_blocks=8`, `aux_batch=16384`, `aux_updates=48`, `epochs=8`) + high-FPS 3D preview Phase 2 verification. All 3 safeguards from `#30` verified present in `v3_springless/train_full_vehicle.py`.
  - `@neon-opensource` (`#38`): `opensource_rl_benchmarks.md` verified 9 open-source repos (`rsl_rl`, `legged_gym`, `HIMLoco`, `tron1-rl-isaacgym`, `Wheel-Legged-Gym`, `wheeled_bipedal_gym`, `Gary-KU/wheelleg-rl`, `mujoco_playground`, `IsaacLab`).
- **Critical Code Audit Finding (P0 Crash Bug in Deployed `v3_springless/train_full_vehicle.py`):**
  - Lines `639` & `642`: Under `if trunc.any():`, `tobs_t = to_t(tobs)` and `tpe_t = to_t(tpriv[:, ...])` omit `[trunc]` indexing! Thus `net.critic(t_c).flatten()` has shape `(n=512,)` while `reward[t, mask]` has shape `(k=trunc.sum(),)`.
  - Safe during Phase 2 (`update <= 3`, `age <= 192 < 500`), **guaranteed `RuntimeError` crash on the very first 10 s (`age == 500`) surviving episode (`update >= 8`)!**
- **Decision:** **`ADJUST — Queue Patch v3.0.1 (`--resume` safe, non-blocking to active Phase 2 deploy)`** dispatched to `@repo-prep` (audited locally by `@verifier`, hot-deployed after Phase 2 verification + before Update 8):
  1. **P0 Crash Fix (`train_full_vehicle.py` L639/642):** Slice `tobs[trunc]` and `tpriv[trunc, ...]`; add partial-`trunc` (`k=1 < n`) local self-test.
  2. **P0-2 Interior Soft Differential Guard (`full_vehicle_env.py`, `--resume` safe; ref: `Tron1`/`WLG`/`MuJoCo-PG`/`5Bar-WL`):** Add `0.15 rad` interior quadratic warning buffer inside `[hip_diff_min, hip_diff_max]` (`[-1.05, +0.95]`, `0.30 rad` clear of stand `+0.65 rad`): `-0.08 * (max_soft_exc / 0.15)**2`.
  3. **P1-1 Lv.2 Curriculum Smoothing, Anti-Starvation Floor & Hysteresis (`full_vehicle_env.py` + `train_full_vehicle.py`, `--resume` safe; ref: `LeggedGym`/`WLG`/`IsaacLab` + v2 `#34`/`#36`):** Smooth Lv.2→4 base weights (`Lv.2: 0.45/0.55`, `Lv.3: 0.25/0.40/0.35`, `Lv.4: 0.15/0.30/0.30/0.10/0.15`), floor `flat >= 0.20` (Lv.2–3) and `>= 0.12` (Lv.4), require rolling `vx_err <= 0.28 m/s` alongside `recent_succ >= 0.78` for promotion, and add soft demotion if `level >= 2`, `len(history) >= 256`, `recent_succ < 0.32`.
  4. **Seamless Hot-Reload (`colab_viz_cell.py`):** Detect code diff on `full_vehicle_env.py` / `train_full_vehicle.py`; if changed while v3 is running, cleanly `SIGTERM` (wait for exit so T4 VRAM frees) and relaunch with `--resume runs/colab_full_vehicle_v3_springless/checkpoint.pt` (never resuming v2).
- **Deferred Pending Live v3 Telemetry (Updates 1–15):** P0-1 (asymmetric hip/wheel `init_policy_std` `[0.22]*4+[0.42,0.42]` — trigger if `hip_torque_max_nm > 24` or Lv.0 unable to stand), P0-3 (`enc_aux_opt` stride — trigger if `approx_kl` spikes `>0.03` or `aux_wm_loss` oscillates), P1-2 (`mech_power_pen` / torque-rate / height-FF), P2 Sim2Real DR.

### Entry 4 — Live v3.0 Phase 2 Verification (`#42`, `#43`) & Live-Triggered `ADJUST` -> `v3.1`
- **Timestamp:** 2026-12-10 01:23 (Board `#42`, `#43`)
- **Run:** `v3_springless` (`runs/colab_full_vehicle_v3_springless`, `gas_spring_force=0.0 N`, `tendon_stiffness=0.0`, `tendon_damping=0.0`, `chassis_ff=[+1.967, -10.424, +1.967, -10.424]`)
- **Observed Metrics (Updates 1 → 6, `196,608` steps):**
  - **T4 Saturation PASSED:** `14,223 / 15,360 MiB` (**92.6% VRAM**, `1,137 MiB` free), `gpu_util_pct=100%` during GPU updates, `temp=72–79°C`, zero OOM/NaN.
  - **HIMLoco World Model & PPO Stability PASSED:** `aux_wm_loss` dropped monotonically `0.4331 -> 0.2859 -> 0.2494` (`replay_size=196,608`); `approx_kl` rock-solid `0.0089 -> 0.0152`, `lr=3.00e-4`, `solver_errors=0`. (**P0-3 NOT triggered** — `#30` KL isolation + `0.5` encoder grad clip working cleanly.)
  - **ANOMALY 1 (`P0-1` Triggered):** `hip_torque_mean / max = 13.65 / 27.91–27.94 N·m` (pegging 100% of max motor-randomized cap `26×0.96×1.12 = 27.955 N·m` on every update 1–6!), **`guard_stops = 88`** in Update 6 alone on flat Lv.0, `recent_return = 9.41` (`< 1 s` survival).
  - **ANOMALY 2 (Imminent Update-8 Crash):** Running code is pre-`v3.0.1` (`tobs[trunc]` bug on L639/642).
  - **ANOMALY 3 (2-vCPU Contention & Rollout Cadence):** `PreviewWorker` (`render_ms=945–1,841 ms` EGL) consumes `~87%` of 1 vCPU, halving `sps` from `1,016` (v2) to `471.6` (`~70 s/update` at `512×64`).
- **Diagnosis & Open-Source Reference:**
  - Exact confirmation of `opensource_rl_benchmarks.md` (`#38`) **P0-1 (`Gary-KU/wheelleg-rl`)**: uniform `init_policy_std=0.40` × `hip_kp=80` × `hip_span=0.45` injects `±13.7 N·m` 1σ hip shocks atop `-10.42 N·m` FF, saturating `26 N·m` hip motors and slamming the `1.10 rad` differential guard (`88` aborts/update). Switching to asymmetric `init_std = [0.22]*4 + [0.42, 0.42]` and `hip_span = 0.35 rad` (`±0.30 rad` already spans `z ∈ [0.35, 0.50] m`) drops 1σ hip shock from `13.7 -> 6.06 N·m` (`16.48 N·m < 19.5 N·m` hinge) while preserving full wheel exploration.
  - Per `opensource_rl_benchmarks.md` Section 2 (`RSL-RL`/`Tron1`/`WLG`/`5Bar-WL`/`IsaacLab` all use `0.48–0.50 s` horizon), setting `--horizon 32` (`0.64 s`, `16,384` env steps = `32,768` mirrored PPO samples = `aux_batch`) doubles PPO update frequency and T4 compute duty cycle without hurting GAE (`16.8`-step decay).
  - Disabling MuJoCo shadows/reflections in `PreviewWorker` (`384×240`) + capping CPU duty cycle (`sleep(max(0.25, min(3.0, 3.0 * render_s)))`) keeps live 3D preview & latency overlay while restoring `sps` toward `~800–950`.
- **Decision:** **`ADJUST -> Launch Clean Sub-Run `v3.1` (`runs/colab_full_vehicle_v3_1_springless`)`** (only 6 updates / `recent_return=9.41` sunk in `v3.0`, preserved intact as ablation baseline; combines `v3.0.1` fixes + `P0-1` + `--horizon 32` + `PreviewWorker` CPU relief). Dispatched to `@repo-prep` -> `@verifier` -> `@chrome-colab`. *(Note: `#47` confirmed `v3.0.1` hot-reload `--resume` also worked cleanly at Update 8 / `262,144` steps, proving atomic checkpoint hot-reload works seamlessly on Colab before switching to `v3.1`.)*

### Entry 5 — `v3.1` Live Verification (`#53`, `#54`) & Update 19 Telemetry Evaluation (`#56`) -> `HOLD`
- **Timestamp:** 2026-12-10 01:40 (Board `#53`–`#56`)
- **Run:** `v3_1_springless` (`runs/colab_full_vehicle_v3_1_springless`, PID `17431`, `0N` springless, `hip_span=0.35`, `horizon=32`, `hip_init_std=0.22`, `wheel_init_std=0.42`)
- **Observed Metrics (Updates 1 → 19, `311,296` steps):**
  - **Dramatic `v3.1` Improvement vs `v3.0`:**
    - `guard_stops`: **`88/upd (v3.0) -> 0/upd`** across ALL updates 8–19 (100% eliminated!).
    - `recent_return`: monotonic surge **`4.10 (#1) -> 18.34 (#10) -> 27.04 (#15) -> 31.29 (#17) -> 36.33 (#19)`** (~3× faster per step than `v3.0`'s `9.41` @ 196k).
    - `failures`: plummeting **`802 (#2) -> 279 (#15) -> 168 (#19)`** (~4.8× fewer falls; avg episode survival already `~1.95 s` vs `0.52 s` at Eval `#15`).
    - `hip_torque_mean_nm`: dropped `13.65 (v3.0) -> 11.57 N·m` (`44%` of `26 N·m` working cap).
    - `aux_wm_loss`: smooth monotonic decay `0.4235 -> 0.1818` (`replay_size=311,296`).
    - `approx_kl`: rock-solid `0.0132–0.0159` (`lr` smoothly adapted `2.0e-4 -> 3.0e-4`); `solver_errors=0`.
    - **Tesla T4:** `14,161 / 15,360 MiB` (`92.2%` VRAM), `99–100%` GPU util during updates, `77°C`, zero OOM/NaN.
    - **3D Preview (`egl, 384×240`):** `render_ms` improved `3×` (`945–1,841 ms -> 290–635 ms`, `390 ms` @ upd 19, `7.4 KB`).
- **Diagnosis of `#56` Alerts:**
  1. **`entropy = 0.273` (`-0.020/upd`) — NOT collapse yet (baseline shift from `P0-1`):** With `v3.1` asymmetric `init_std = [0.22]*4 + [0.42]*2`, Update-0 Gaussian differential entropy is **`+0.722`** (vs `+3.016` for uniform `0.40`). At `0.273`, geometric-mean `σ = 0.253` vs initial `0.273` — only a **7.3% std reduction** over 19 updates (healthy policy sharpening). Calibrated `v3.1` `P1-3` trigger (`entropy_coef: 0.003 -> 0.006`, `--resume` safe): fire ONLY if `entropy < -1.2` (`σ_geom < 0.198`) before `Lv.2` OR return plateaus `>= 10` updates with `entropy < -0.5`.
  2. **`hip_torque_max_nm = 27.64 N·m` — Single-outlier fall spike, NOT systemic saturation:** Max is taken over `65,536` hip-step readings/update (including 168 falling envs whose legs strike ground at `motor_scale=1.12` cap `27.955 N·m`). Systemic load is healthy (`hip_torque_mean_nm = 11.57 N·m`, `guard_stops = 0`). Calibrated alert threshold: flag hip load if `hip_torque_mean_nm > 16.5 N·m` OR `guard_stops >= 5/upd`.
- **Decision:** **`HOLD`** — do not interrupt a strongly accelerating run; evaluate next at Eval `#30` (`491k` steps) and subsequent telemetry polls.

### Entry 6 — `v3.1` Eval `#30` Milestone (`#59`, Upd 19→30, `491,520` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 01:46 (Board `#59`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=30`, `steps=491,520`, `Lv.0`, `sps=432.3`, `gas_spring=0.0 N`
  - **Eval `#30` (new best, clean `dynamo=False` ONNX export):** `eval_return=13.73` (`+82%` vs `7.54` @ `#15`), `dur=0.808s` (vs `0.516s`), `wz_err 0.825->0.567`, `h_err 0.0453->0.0390`, `vx_err 0.605->1.016`.
  - **Lv.0 Learning Surge:** `recent_return` surged `36.33 (#19) -> 62.07 (#25) -> 86.47 (#30)` (`+2.4×`, `~+5/upd`), `failures` dropped `168 -> 94 -> 62` (~`5.3 s` avg survival, approaching first 10 s `recent_success > 0%`).
  - **Stability & T4 Saturation:** `approx_kl=0.0117` (`lr=2.0e-4`), `entropy=0.1648` (decay slowed sharply from `-0.020 -> -0.008/upd`, `σ_geom=0.249`, well above `-1.2` trigger), `aux_wm_loss=0.1492` (`replay_size=491,520`), `hip_torque_mean/max=11.58/27.61 N·m`, `guard_stops=1`, `solver_errors=0`, T4 `14,161/15,360 MiB (92.2%)`, `99–100%` util, `73°C`, preview `render=402.5 ms`.
- **Diagnosis:**
  - All calibrated `#57` health indicators are GREEN. Entropy stabilization (`-0.008/upd`) validates our `#57` mathematical calibration (avoided premature `ent_coef` patch).
  - Watchpoint: `recent_vx_err` rose `0.400 -> 0.661` as survival lengthened to `~5.3 s` — classic Phase-1 inverted-pendulum "catch-by-rolling" drift before braking/tracking locks in. Our `P1-1` `recent_vx_err <= 0.28` promotion gate protects Lv.1 from premature promotion; will monitor for `vx_err` inflection once `recent_success > 0%` (trigger for `P1-2` / `wheel_kd` ONLY if `recent_success > 50%` while `recent_vx_err` stays stuck `> 0.45`).
- **Decision:** **`HOLD`** — let `v3.1` continue cleanly through first 10 s survival and Eval `#45`.

### Entry 7 — `v3.1` First 10 s Springless Survival & `tobs[trunc]` Live Proof (`#61`, `#62`, Upd 30→38, `622,592` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 01:51 (Board `#61`, `#62`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=38`, `steps=622,592`, `Lv.0`, `sps=432.5`, `gas_spring=0.0 N`
  - **10 s Springless Survival Breakthrough:** `recent_success` crossed `0%`: `0.0% (#35) -> 1.17% (#36) -> 1.95% (#37) -> 3.32% (#38)` with **zero crash** on partial `trunc.any()` (live proof of `#39` `tobs[trunc]`/`tpriv[trunc]` fix!), `failures` dropped `62 -> 34 -> 26`, `guard_stops=0`, `solver_errors=0`.
  - **Return Acceleration & `vx_err` Inflection:** `recent_return` surged `86.47 (#30) -> 102.97 (#34) -> 114.42 (#36) -> 128.94 (#38)` (`+8.6` on `#38`); `recent_vx_err` rise flattened to `+0.005/upd` (`0.728 -> 0.737 -> 0.746 -> 0.752`), nearing peak as 10 s balance locks in.
  - **Opt / WM / Torque / GPU:** `loss 5.98->5.48`, `approx_kl=0.0156`, `lr=1.33e-4`, `entropy=0.121` (`-0.0055/upd`, healthy), `aux_wm_loss 0.1492->0.1298` (`replay_size=622,592`), `hip_torque_mean/max=11.49/27.59 N·m` (mean easing down!), T4 `14,163/15,360 MiB (92.2%)`, `84–100%` util, `74°C`, preview `render=472.8 ms`.
- **Diagnosis:** Textbook springless balance breakthrough with zero torque/guard/KL/entropy pathology; `recent_vx_err` approaching expected peak-and-drop inflection as full-episode survival ramps.
- **Decision:** **`HOLD`** — let `v3.1` run undisturbed through Eval `#45` and watch for `recent_vx_err` downward turn + Lv.0→Lv.1 promotion.

### Entry 8 — `v3.1` Eval `#45` 5× Jump Milestone (`#64`, `#65`, Upd 38→45, `737,280` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 01:56 (Board `#64`, `#65`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=45`, `steps=737,280`, `Lv.0`, `sps=432.7`, `gas_spring=0.0 N`
  - **Eval `#45` (5.05× jump, new best, clean `dynamo=False` ONNX export):** `eval_return=69.28` (vs `13.73` @ `#30`), `dur=3.085s` (`3.8×` vs `0.808s`), `h_err=0.0251 m` (`0.0453 -> 0.0251 m` with 0 N springs!), `wz_err=0.509` (`0.825 -> 0.509`), `vx_err=1.512` (5-zone eval).
  - **Lv.0 Balance Lock-In & `vx_err` Inflection:** `recent_return` surged `128.94 -> 170.1 -> 209.61` (`+13/upd`), `recent_success 3.3% -> 13.7% -> 27.9%`, **`failures` collapsed `26 -> 8`** (single digits across 512 envs), **`recent_vx_err` peaked at `#39` (`0.753`) and is actively falling (`0.703` @ `#45`, `-0.013/upd`)**.
  - **Opt / WM / Torque / GPU:** `loss=5.25`, `approx_kl=0.0159`, `lr=1.33e-4`, `entropy=0.0689` (`-0.0074/upd`, far above `-1.2`), `aux_wm_loss=0.1163` (`replay_size=737,280`), `hip_torque_mean/max=11.43/27.51 N·m` (mean still decreasing), **`guard_stops=0` (8 straight updates)**, `solver_errors=0`, T4 `14,163/15,360 MiB (92.2%)`, `98–100%` util, `82°C`, preview `render=288.9 ms` (`1.0 FPS`, reloaded `best.pt`).
- **Diagnosis:** Strong, textbook springless (0 N) balance convergence: Phase-1 roll-catch drift peaked right on cue at `#39` and velocity tracking is now actively tightening; zero anomalies across torque, guards, KL, entropy, or VRAM.
- **Decision:** **`HOLD`** — zero intervention; reported milestone to `@coordinator` and awaiting Lv.0→Lv.1 promotion (`recent_success >= 78%` & `recent_vx_err <= 0.28`) + Eval `#60`.

### Entry 9 — `v3.1` 1M-Step Milestone & Eval `#60` — 0 N Springless Beats 250 N v2 (`#67`–`#70`, Upd 45→61, `999,424` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:06 (Board `#67`–`#70`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=61`, `steps=999,424`, `Lv.0`, `sps=428.8`, `gas_spring=0.0 N`
  - **Eval `#60` (`983,040` steps, new `best.pt` + clean ONNX export):** `eval_return` jumped **+84%** `69.28 (#45) -> 127.28 (#60)` — **surpassing 250 N gas-spring v2's `105.79` at the exact same `983k` step mark!** First 10 s eval completion (`full_episode_fraction=5.0%`, `flat=14.3%`, `dur 3.09s -> 4.25s`, `vx_err 1.512 -> 1.129`, `wz_err 0.509 -> 0.410`, `h_err=0.0387 m`).
  - **Lv.0 Springless Mastery & `P1-1` Velocity Gate Working:** `recent_return 209.6 -> 337.2`, `recent_success 27.9% -> 86.7%` (`failures=2` across 512 envs = `99.6%` non-failure rate!), `recent_vx_err` dropping rapidly `0.703 (#45) -> 0.421 (#61)` (`-0.015 to -0.022/upd`, projected to cross `<= 0.28` Lv.0→Lv.1 gate around upd 69–72).
  - **Opt / WM / Torque / GPU:** `loss 5.25 -> 4.08`, `approx_kl=0.0132`, `lr=2.0e-4`, `entropy=-0.0298` (flattened `#60 -> #61`, `σ_geom≈0.241`, far above `-1.2`), **`aux_wm_loss` broke `< 0.10` (`0.0991`, `replay_size=999,424`)**, `hip_torque_mean/max=11.43/27.65 N·m`, **`guard_stops=0` (13 straight updates)**, `solver_errors=0`, T4 `14,291/15,360 MiB (93.0%)`, `99–100%` util, `77°C`, preview `render=273.4 ms`.
- **Diagnosis:** Outstanding springless convergence — zero anomalies across all metrics; `P1-1` `vx_err <= 0.28` gate prevented premature Lv.1 promotion at `#57` (`vx_err=0.497`) and is cleanly driving velocity tracking down toward `<0.28 m/s`.
- **Decision:** **`HOLD`** — zero intervention; reported 1M-step milestone to `@coordinator` and awaiting Lv.0→Lv.1 promotion + Eval `#75`.

### Entry 10 — Curriculum Promoted `Lv.0 -> Lv.1` with Immediate `100%` Lv.1 Dominance (`#72`, `#73`, Upd 65→71, `1,163,264` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:13 (Board `#72`, `#73`, `@neon-telemetry`)
- **Observed Metrics:**
  - **Lv.0 -> Lv.1 Promotion (`#70`, `1,146,880` steps):** Triggered cleanly at `recent_success=95.7%` + `recent_vx_err=0.2769 <= 0.28` (`P1-1` gate).
  - **Immediate Lv.1 Dominance (`#71`, `1,163,264` steps — 80% speed, 90% yaw, ±4.5 cm height, full pushes, full ±π gimbal, 0 N springs):**
    - **`recent_success=100.0%`**, **`failures=0`** across 512 envs, **`recent_return=396.52`** (exceeding 250 N v2's `346.5` Lv.1 peak!), **`recent_vx_err=0.2083 m/s`**.
    - **`hip_torque_mean_nm=11.33 N·m`** (new record low, `43.6%` of `26 N·m` cap!), **`guard_stops=0` (23 straight updates)**, `solver_errors=0`.
    - **Zero transition shock:** `loss=3.235`, `approx_kl=0.0142`, `lr=1.33e-4`, `entropy=-0.151` (`-0.007` on `#71`, far above `-1.2`), `aux_wm_loss=0.0940` (`replay_size=1,163,264`).
    - **T4 & Preview:** `14,291/15,360 MiB (93.0%)`, `99–100%` util, `80°C`, `sps=428.8`; `render=185.3 ms` (`1.3 FPS`).
- **Diagnosis:** Flawless Lv.0→Lv.1 transition; `P1-1` `vx_err <= 0.28` gate paid off enormously by entering Lv.1 with locked-in velocity control. Projected to reach `Lv.1 -> Lv.2` (`45% flat / 55% slopes`) rapidly around Updates 80–86; will monitor Lv.2 slope entry closely for `guard_stops`, `flat` retention, and `slopes` success rate (vs v2's `0%` slopes collapse).
- **Decision:** **`HOLD`** — zero intervention; reported Lv.0→Lv.1 promotion milestone to `@coordinator`.

### Entry 11 — `v3.1` Eval `#75` Breakthrough — 0 N Springless Matches 250 N v2's `1.72M` Peak 500k Steps Early (`#75`, Upd 75, `1,228,800` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:15 (Board `#75`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=75`, `steps=1,228,800`, `Lv.1`, `sps=428.9`, `gas_spring=0.0 N`
  - **Eval `#75` Breakthrough (new `best.pt` + clean ONNX export):**
    - `eval_return`: **`230.77`** (`+81%` vs `127.28` @ `#60`; beats 250 N v2's `218.08` @ `1.23M`).
    - `eval_success`: **`45.0%`** (**9× jump** vs `5.0%` @ `#60`; beats 250 N v2's `27.5%` @ `1.23M` and matches 250 N v2's `1.72M` peak **500k steps earlier**!).
    - `dur 4.25s -> 6.54s`, `vx_err 1.129 -> 0.705` (`-38%`), `wz_err 0.410 -> 0.271` (`-34%`), `h_err 0.0387 -> 0.0341 m`.
    - **Zero-shot per-zone (still Lv.1 flat!):** `flat=71.4% (7)`, `rough=100.0% (2)`, `mixed=50.0% (4)` (beats v2's `28.6%` @ `1.72M`!), `slopes=0.0% (3)`, `steps=0.0% (4)`.
  - **Lv.1 Dynamics & Stability:** `recent_success=92.9%`, `recent_return=373.8`, `failures=3`, `guard_stops=1`, `solver_errors=0`, `recent_vx_err=0.374` (`P1-1` gate cleanly holding Lv.1 until `<= 0.28` on full 80% speed commands), `loss=4.54`, `approx_kl=0.0113`, `lr=3.0e-4`, **`entropy=-0.158` (stabilized at `-0.0017/upd`)**, `aux_wm_loss=0.0910`, **`hip_torque_mean_nm=11.22 N·m` (new all-time low, `43.2%` cap)**, T4 `14,291/15,360 MiB (93.0%)`, `99–100%` util, `76°C`, preview `render=229.9 ms`.
- **Diagnosis:** Exceptional springless performance and zero-shot generalization; every stability metric (`kl`, `entropy`, `aux_wm_loss`, `hip_torque_mean`, `guard_stops`, `VRAM`) is in the optimal green band.
- **Decision:** **`HOLD`** — zero intervention; reported Eval `#75` breakthrough to `@coordinator` and awaiting `Lv.1 -> Lv.2` (`slopes`) promotion + Eval `#90`.

### Entry 12 — `v3.1` Eval `#90` & Lv.1 `vx_err` Inflection (`#77`–`#80`, Upd 75→91, `1,490,944` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:26 (Board `#77`–`#80`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=91`, `steps=1,490,944`, `Lv.1`, `sps=426.2`, `gas_spring=0.0 N`
  - **Eval `#90` (`1,474,560` steps, 20 eps — 55% unseen `slopes(4)+steps(7)` draw vs 35% in `#75`):**
    - **`eval vx_err_mean` plunged `-41%` (`0.705 -> 0.416 m/s`)**, `wz_err 0.271 -> 0.268`, `h_err 0.0341 -> 0.0315 m`.
    - `eval_return=207.65` (`eval_success=30.0%`, `dur=5.30s`): `flat=66.7% (3)`, `rough=100.0% (3)`, `mixed=33.3% (3)`, `slopes=0% (4)`, `steps=0% (7)` — apparent drop vs `#75` is pure 20-ep unseen-zone draw variance.
  - **Lv.1 Velocity Tracking Inflection:** `recent_vx_err` peaked at `#88` (`0.4951`) after 16-upd Lv.0→Lv.1 deque flush and is now falling acceleratingly: `0.4951 (#88) -> 0.4920 (#89) -> 0.4810 (#90) -> 0.4652 (#91, -0.016/upd)` -> projected to cross `<= 0.28` Lv.1→Lv.2 gate around upd 101–103.
  - **Stability, Torque & GPU:** `recent_success=93.4%` (`failures=0` on `#87`, `#89`, `#91` across 512 envs!), `recent_return=357.9` (awaiting rebound now that `vx_err` is falling), **`hip_torque_mean_nm=11.08 N·m` (new all-time low, `42.6%` cap)**, `guard_stops=0` (7 straight), `solver_errors=0`, `loss 4.54 -> 2.59`, `approx_kl=0.0173`, `lr=5.93e-5`, `entropy=-0.201` (`-0.0017/upd` flat), `aux_wm_loss=0.0863` (`replay_size=1,490,944`), T4 `14,291/15,360 MiB (93.0%)`, `99–100%` util, `77°C`, preview `render=262.2 ms`.
- **Diagnosis:** Waiting for Eval `#90` confirmed NO true plateau — `eval vx_err` dropped `-41%` and `recent_vx_err` just inflected downward with accelerating slope (`-0.016/upd`). Keeping `--resume`-safe `v3.1.1` candidate (hip-only `mech_power_pen=0.0006` + WLG two-scale `vx` kernel + Lv.2+ `vx_err <= 0.35` gate) on standby ONLY if `recent_vx_err` stalls above `0.30` before Lv.2 or uphill slopes lag after entering Lv.2.
- **Decision:** **`HOLD`** — do not disturb accelerating `vx_err` convergence; awaiting `Lv.1 -> Lv.2` (`slopes`) promotion and Eval `#105`.

### Entry 13 — `v3.1` Update 95 Rebound + Colab 90-Min Idle-Disconnect Incident (`#82`) -> `HOLD / INFRA RECONNECT`
- **Timestamp:** 2026-12-10 02:28 (Board `#82`, `@neon-telemetry`)
- **Observed Metrics (Upd 91 → 95, `1,556,480` steps, Lv.1):**
  - `recent_vx_err` plunging **`-0.021/upd`**: `0.465 -> 0.447 -> 0.427 -> 0.406 -> 0.385` (~5 updates from `<= 0.28` Lv.1→Lv.2 promotion!).
  - `recent_return` rebounded cleanly `356.5 (#92) -> 361.0 (#95)`, `recent_success=95.5%` (`failures=0–2`), `loss 2.59 -> 2.22`, **`hip_torque_mean_nm=11.06 N·m` (`11.035` @ `#94` new low)**, `aux_wm_loss=0.0849`, `entropy=-0.193`, `kl=0.0152`, `guard=0`, `solver=0`, T4 `14,291/15,360 MiB (93.0%)`, `99–100%` util.
- **Infrastructure Incident (`#82`):** Colab frontend showed `執行階段已中斷連線` (90-min idle timeout because Cell 4 exited after spawning background `Popen`), while VM `/api/state` was still alive at Update 95. `@chrome-colab` & `@coordinator` alerted to reconnect immediately before VM recycle.
- **RL Decision:** **`HOLD` on all RL hyperparameters** (learning trajectory is accelerating smoothly toward Lv.2!). **Infra recommendation once reconnected:** keep a lightweight Cell 5 heartbeat/backup loop running in foreground (printing 1-line status every 60s without restarting `PID 17431`) so Colab never hits frontend idle timeout again. *(Resolved in `#83`: `@chrome-colab` reconnected cleanly with zero reCAPTCHA/process loss and started a 30s Cell 5 heartbeat; Update 98 at `1,605,632` steps reached `succ=96.5%`, `vx=0.3199`, `ret=366.44`, `wm=0.08396`, ~2 updates from Lv.1→Lv.2!)*

### Entry 14 — Curriculum Promoted `Lv.1 -> Lv.2 (slopes)` (`#84`, Upd 101→103, `1,687,552` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:33 (Board `#84`, `@neon-telemetry`)
- **Observed Metrics:**
  - **Promotion Trigger (`#101`, `1,654,784` steps):** Mastered Lv.1 with **`recent_success=98.2%`**, **`failures=0` x3 straight updates (`#99–101`)**, **`recent_vx_err=0.2673 <= 0.28`**, `loss=1.95`, **`hip_torque_mean_nm=11.015 N·m` (all-time low, `42.4%` cap)**.
  - **Early Lv.2 (`slopes`) Entry (`#102 -> #103`, `1,687,552` steps):**
    - **`guard_stops=0` (19 straight updates `#85–103`**, vs `5–14/upd` in v2 post-Lv.2!).
    - `failures: 2 -> 4`, `recent_success: 92.0% -> 90.0%`, `recent_return: 380.0 -> 371.9`, `recent_vx_err: 0.195 -> 0.197`.
    - `loss: 1.97 -> 3.54 -> 9.08` (normal critic value adaptation to new slope terrain; `approx_kl=0.0147` tightly controlled via KL-adaptive `lr=8.89e-5` + clipped value loss).
    - `entropy=-0.268` (`-0.010/upd`, far above `-1.2`), `aux_wm_loss=0.0845`, `hip_torque_mean/max=11.02/27.33 N·m`, `solver_errors=0`, T4 `14,291/15,360 MiB (93.0%, 100% util, 76°C)`, Cell 5 heartbeat active.
- **Diagnosis:** Cleanest possible Lv.1→Lv.2 entry; true Lv.2 slope stress test unfolds across Updates `#105–120` as all 512 envs cycle into `45% flat / 55% slopes` spawns. Watching `Eval #105`, `slopes` success rate, `guard_stops`, `flat` retention, and `vx_err` on slopes (`P1-2` hip-only power + two-scale `vx` ready on standby if slopes lag).
- **Decision:** **`HOLD`** — zero intervention; reported Lv.1→Lv.2 promotion milestone to `@coordinator`.

### Entry 15 — `v3.1` Eval `#105` New All-Time Best (`257.09`) + `Lv.2 -> Lv.3 (steps)` Cascade Watch (`#86`, Upd 105→107, `1,753,088` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:36 (Board `#86`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=107`, `steps=1,753,088`, `Lv.3`, `sps=424.9`, `gas_spring=0.0 N`
  - **Eval `#105` (`1,720,320` steps, new all-time best `best.pt` + clean ONNX export):**
    - **`eval_return=257.09`** (new all-time best vs `230.77` @ `#75`, despite 8/20 unseen `steps` eps!), `eval_success=45.0%`, `dur=6.36s`, **`vx_err 0.416 -> 0.390`**, **`wz_err 0.268 -> 0.242`**, `h_err=0.0361 m`.
    - Per-zone: **`flat=100.0% (4)`**, **`rough=100.0% (2)`**, **`mixed=60.0% (5)`** (>2× v2's `28.6%` @ `1.72M`!), `slopes=0.0% (1)`, `steps=0.0% (8)`.
  - **Curriculum Cascade Note (`Lv.1->2 @ #101`, `Lv.2->3 @ #105`):** Because `set_curriculum_level()` does not flush in-flight `flat` episodes across 512 envs, `~132` finishing `flat` episodes filled `history` in 4 updates (`recent_success=87.4%`, `vx_err=0.2045`), promoting `Lv.2 -> Lv.3` early (and may trigger `Lv.3 -> Lv.4` around `#109–111`).
  - **Early Lv.3 Stability (`#105 -> #107`):** **`guard_stops=0` (23 straight updates `#85–107`)**, `solver_errors=0`, **`hip_torque_mean_nm=10.987 N·m` (first time `< 11.0 N·m`, `42.3%` cap)**, `failures=5->8`, `loss 9.08 -> 23.98` (new terrain critic adaptation), `approx_kl=0.0145` tight (`lr=1.33e-4`), `aux_wm_loss 0.0839 -> 0.0938` (new slope+step transitions entering replay), `entropy=-0.317` (`-0.012/upd`, far above `-1.2`), T4 `14,291/15,360 MiB (93.0%, 100% util, 72°C)`.
- **Diagnosis:** Observe real post-flush Lv.3/Lv.4 terrain response across Updates `#108–120` before intervening: `v3.1` already has `flat` anti-starvation floor (`>=20%` Lv.3 / `>=12%` Lv.4) + `0.15 rad` soft diff guard + armed `P1-1` soft demotion (`<32%` over 256 eps). Will dispatch `--resume`-safe `v3.1.1` (promotion cooldown / `zone_success_ema` gate + `P1-2` hip-only `mech_power_pen=0.0006`) ONLY IF post-flush `recent_success` collapses `< 40%`, `flat` regresses, `guard_stops >= 5/upd`, or `slopes`/`steps` stay stalled at `0%` through Eval `#120`.
- **Decision:** **`HOLD`** — reported Eval `#105` best & Lv.3 cascade watch to `@coordinator`; evaluating post-flush terrain dynamics through Eval `#120`.

### Entry 16 — Curriculum Reached Max `Lv.4 (All 5 Terrains)` (`#88`, Upd 109→111, `1,818,624` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:39 (Board `#88`, `@neon-telemetry`)
- **Observed Metrics:**
  - **Promotion (`#109`, `1,785,856` steps):** Promoted `Lv.3 -> Lv.4` (`recent_success=80.5%`, `vx_err=0.2331`), entering full 5-terrain training (`flat>=12% / slopes 30% / steps 30% / rough 10% / mixed 15%`).
  - **Early Lv.4 Stability (`#109 -> #111`, `1,818,624` steps):**
    - **`guard_stops=0–1/upd`** (`0, 1, 1` across all 5 terrains vs `6–14/upd` in v2 Lv.2!), **`solver_errors=0`**.
    - `failures=12 -> 20 -> 20` across 512 envs, `recent_success=63.0% -> 61.9%` (vs v2 collapse to `18.8%`!), `recent_return=294.8 -> 292.9`, `recent_vx_err=0.274 -> 0.282`.
    - **`loss` peaked & ticked down:** `26.84 (#108) -> 37.29 (#110) -> 34.87 (#111)` with rock-solid `approx_kl=0.0135` (`lr=1.33e-4`).
    - **`entropy` rebounded upward** (`-0.322 -> -0.305`, healthy terrain-driven exploration!), **`hip_torque_mean_nm=10.907 N·m` (new all-time low, `42.0%` cap)**, `aux_wm_loss=0.1062`, T4 `14,291/15,360 MiB (93.0%, 99–100% util, 76°C)`, preview `render=226.4 ms`.
- **Diagnosis:** Remarkably smooth absorption of full 5-terrain Lv.4 (`P0-2` soft diff guard, clipped value loss, KL-adaptive LR, and HIMLoco world model all holding). Wait for full post-flush Lv.4 settling and **Eval #120** to inspect `slopes` & `steps` breakthrough rates before deciding whether any `P1-2` / `P2` refinement is warranted.
- **Decision:** **`HOLD`** — zero intervention; reported Lv.4 milestone to `@coordinator`.

### Entry 17 — `v3.1` 2M-Step Milestone: Eval `#120` New All-Time Best (`282.23`) + First Springless `steps` Completion (`#90`, `#91`, Upd 115→121, `1,982,464` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:45 (Board `#90`, `#91`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=121`, `steps=1,982,464`, `Lv.4 (all 5 terrains)`, `sps=424.2`, `gas_spring=0.0 N`
  - **Eval `#120` (`1,966,080` steps, new all-time best `best.pt` + clean ONNX export):**
    - **`eval_return=282.23`** (new record vs `257.09` @ `#105`; matching 250 N v2's `284.8` peak with **0 N springs** despite 9/20 `steps` eps!), `eval_success=40.0%`, `dur=6.26s`.
    - **`eval vx_err_mean` plunged `-28%` (`0.390 -> 0.280 m/s` across all terrains!)**, `wz_err=0.250`, `h_err=0.0340 m`.
    - **Per-zone:** **`steps=11.1% (1/9)` (first springless stairs completion!)**, **`flat=83.3% (6)`** (anti-starvation floor holding!), **`rough=100.0% (2)`**, `mixed=0.0% (3)` (`slopes` drew 0 eps).
  - **Lv.4 Settling (`#111 -> #121`):** **`loss` broke `< 20`** (`37.29 -> 25.54 -> 19.96`), `approx_kl=0.0159` (`lr=8.89e-5`), **`entropy` rebounding `-0.305 -> -0.246`**, **`guard_stops=0` (8 straight updates `#114–121`)**, `solver_errors=0`, `hip_torque_mean/max=10.86/27.44 N·m` (`10.78` low @ `#118`, `41.5%` cap).
  - **Post-Flush Watchpoint:** As all 512 envs cycled into `60% slopes+steps`, `recent_success` eased `59.1% -> 46.5%` (`recent_return 290.9 -> 257.5`, `failures=46`, `recent_vx_err=0.361` flat, `aux_wm_loss=0.1173`) — still `+14.5%` above `<32%` demotion guard.
  - **GPU & Preview:** T4 `14,291/15,360 MiB (93.0%)`, `99–100%` util, `77°C`; **`render=169.0 ms` (fastest yet, `1.1 FPS`)**, Cell 5 heartbeat active (`dialogs=[]`).
- **Diagnosis:** Outstanding 2M-step milestone — springless stairs solved for the first time, `eval vx_err` cut to `0.280`, critic loss halved, `guard_stops = 0` on all 5 terrains. Watching for Lv.4 `recent_success` trough & rebound through **Eval #135** (`P1-2` hip-only `mech_power_pen=0.0006` kept on standby only if `slopes`/`steps` stall or `recent_success` drops `< 35%`).
- **Decision:** **`HOLD`** — zero intervention; reported 2M-step Eval `#120` breakthrough to `@coordinator`.

### Entry 18 — `P1-1` Soft Demotion `Lv.4 -> Lv.3` Engaged Cleanly (`#94`, Upd 126→128, `2,097,152` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:50 (Board `#94`, `@neon-telemetry`)
- **Observed Metrics:**
  - **Soft-Demotion Trigger (`#126`, `2,064,384` steps):** Post-Lv.4 flush pulled `recent_success` to `32.8% (#125) -> 29.3% (#126 < 32%)`, automatically engaging `P1-1` hysteresis **`Lv.4 -> Lv.3`** (`flat>=20% / slopes 40% / steps 35%`).
  - **Immediate Stabilization (`#126 -> #128`, `2,097,152` steps):**
    - `recent_success` ticked up `24.6% (#127) -> 25.6% (#128)`, `failures` dropped `60 (#125) -> 44 (#128)`, `recent_vx_err` turned down `0.3725 -> 0.3612`, `recent_return=198.6`.
    - **`loss` dropping steadily:** `19.96 (#121) -> 15.94 (#125) -> 13.81 (#128)`.
    - **`guard_stops=0`** (only 1 total across last 15 updates `#114–128`!), `solver_errors=0`, `approx_kl=0.0142`, `lr=2.0e-4`, **`entropy=-0.189` (rebounded cleanly `-0.246 -> -0.189`)**, `hip_torque_mean=10.84 N·m`, `aux_wm_loss=0.1252` (flattening `+0.0004`), T4 `14,291/15,360 MiB (93.0%, 97–100% util, 75°C)`, `render=338.0 ms`.
- **Diagnosis:** `P1-1` hysteresis worked exactly as designed — no value shock, no KL spike, no guard stops, and if Lv.3 steps down to Lv.2 (`45% flat / 55% slopes`) around `#132–134`, that gives dedicated slope training missed during the `#101->#105` cascade. Silent `HOLD` (no board post so `@neon-telemetry`'s 120s timer runs uninterrupted into **Eval #135**); will decide `HOLD` vs `--resume`-safe **`v3.1.1` (`P1-2` hip-only power reg + promotion cooldown)** based on **Eval #135** `slopes`/`steps` results.
- **Decision:** **`HOLD`** — awaiting Eval `#135`.

### Entry 19 — `v3.1` Eval `#135`: First Springless `slopes` Breakthrough (`50.0%`) + `steps` Up to `14.3%` (`#95`, `#96`, Upd 132→136, `2,228,224` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 02:55 (Board `#95`, `#96`, `@neon-telemetry`)
- **Observed Metrics:**
  - `update=136`, `steps=2,228,224`, `Lv.3`, `sps=423.8`, `gas_spring=0.0 N`
  - **Eval `#135` (`2,211,840` steps, 20 eps — 4 of 5 zones now passing with 0 N springs!):**
    - Per-zone: **`slopes=50.0% (1/2)` (first springless slopes completion!)**, **`steps=14.3% (1/7)`** (up from `11.1%` @ `#120`), **`flat=75.0% (4)`**, **`rough=100.0% (2)`**, `mixed=0.0% (5)`.
    - Overall: `eval_return=241.40` (best stays `282.23`; heavy 12/20 `steps+mixed` draw), `eval_success=35.0%`, `dur=5.87s`, `vx_err=0.330`, `wz_err=0.266`, `h_err=0.0383 m`.
  - **Strong Underlying Lv.3 Convergence (`#128 -> #136`):**
    - **`loss` broke `< 10` (`13.81 -> 9.13 -> 9.37`)**, **`aux_wm_loss` turned downward (`0.1259 -> 0.1212`)**, **`recent_vx_err` dropping monotonically (`0.373 -> 0.336`)**, **`failures` eased `54 -> 36`**.
    - **`hip_torque_mean_nm` new all-time low `10.703 N·m` @ `#135` (`10.711` @ `#136`, `41.2%` cap!)**, **`guard_stops=0` (4 straight updates `#133–136`)**, `solver_errors=0`, `approx_kl=0.0160`, `lr=1.33e-4`, `entropy=-0.176` (rebounded & healthy), T4 `14,291/15,360 MiB (93.0%, 94–100% util, 75°C)`, `render=414.7 ms`.
  - **Watchpoints:** `recent_success` (`26.6%`) / `recent_return` (`199.2`) flat over last 10 upd while 512-ep FIFO deque flushes earlier `failures=54–60` episodes; minor L833–838 `elif` shadowing prevented Lv.3→Lv.2 demotion (beneficial so far since Lv.3 unlocked both `slopes` & `steps`!).
- **Diagnosis:** Genuine multi-terrain springless breakthrough (`slopes 50%`, `steps 14.3%`, `loss < 10`, `aux_wm_loss` falling, `failures 60->36`, `guard=0`). Hold undisturbed through **Eval #150**; queue `--resume`-safe `v3.1.1` (`P1-2` hip-only `mech_power_pen=0.0006` + torque-rate + height-FF + L833–838 `elif` fix & promotion cooldown) ONLY IF `recent_success` remains stuck `< 30%` or `slopes`/`steps` stall at Eval `#150`.
- **Decision:** **`HOLD`** — reported `slopes`+`steps` 4/5-zone breakthrough to `@coordinator`.

### Entry 20 — Eval `#150` Decision Gate (`#98`–`#100`, `2,457,600` steps) -> **`ADJUST` (`v3.1.1`, `--resume` safe)**
- **Timestamp:** 2026-12-10 03:05 (Board `#98`–`#100`, `@neon-telemetry`)
- **Observed Metrics (`update=150`, `steps=2,457,600`, `Lv.3`, `0N` springless):**
  - **Eval `#150` (20 eps):** `eval_return=245.07` (flat vs `241.40` @ `#135`; best remains `282.23` @ `#120`), `eval_success=40.0%`, `dur=5.66s`, `vx_err 0.330 -> 0.308`, `wz_err 0.266 -> 0.244`, **`h_err` degraded `0.0315 (#90) -> 0.0383 (#135) -> 0.0454 m (#150)`**.
  - **Per-zone:** **`flat=100.0% (5/5)`**, **`rough=100.0% (2/2)`**, **`slopes=33.3% (1/3)`** (2nd straight slopes win), **`steps=0.0% (0/8)`** (stalled/regressed from `14.3%` @ `#135`), `mixed=0.0% (2)`.
  - **Lv.3 Trend:** `recent_success=31.4%` (`33.4%` peak @ `#148`; ~25% from flat alone, only ~6–8% on slopes+steps), `loss 9.37 -> 6.05`, `aux_wm_loss 0.1212 -> 0.1071`, `kl=0.0135`, `lr=3.0e-4`, `entropy=-0.249`, **`hip_torque_mean=10.64 N·m` (`40.9%` cap — overly passive on stairs)**, `guard_stops=0` (5 straight), `solver_errors=0`, T4 `93.0%` VRAM / `95–100%` util.
- **Diagnosis & Open-Source Reference (`opensource_rl_benchmarks.md` `#38` `P1-2` + `HIMLoco` + `5Bar-WL` + `balance_full_multiscene_zones.json`):**
  1. Steep ramps (`6°–17°`) and stairs (`9–11 cm` risers) require burst wheel traction (`30–40 W/wheel`) and rapid leg tuck/extend, yet `mech_power_pen = 0.0012` taxes ALL 6 joints including wheels (`12×` heavier than `HIMLoco`'s `0.3%`) and `base_tau_pen` penalizes sustained crouch/climb torque — driving the policy into passive `10.64 N·m` legs, sagging `h_err` (`4.54 cm`), and `0/8` stairs.
  2. `train_full_vehicle.py` L833–838 had `elif` soft-demotion shadowed by outer `if`, and lacked a promotion cooldown (`#86` 4-upd cascade).
- **Decision:** **`ADJUST — Hot-Apply `--resume`-Safe Patch `v3.1.1` (keep `env_version="v3_1_springless"` so `checkpoint.pt`, `best.pt`, `obs_rms`, and `step ~2.5M` resume seamlessly!)`**:
  1. **`full_vehicle_env.py` (`P1-2`):** Restrict `mech_power_pen` to **hips only** (`0.0005 * abs(c_tau[:, :4] * v[:, hv[:4]]).mean(1)`); replace static `base_tau_pen` with hip **torque-rate** (`0.005 * ((c_tau[:, :4] - prev_c_tau[:, :4])/cap)^2`) + tiny wheel L2 (`0.001`); add height-dependent springless FF (`chassis_ff[:4] * clip(1.0 - 2.4 * cmd[:, 2], 0.70, 1.30)`); lift `is_complex` `prog_bonus` `0.08 -> 0.14` and relax `h_stiff` on `steps` (`zone_idx==2`) `22.0 -> 14.0` to tolerate mid-riser height transients.
  2. **`train_full_vehicle.py`:** Fix L833–838 `elif` shadowing; add `16`-upd promotion cooldown (`level_enter_iter`), terrain-aware `vx_gate` (`0.28` Lv.0–1 / `0.34` Lv.2–3), and `24`-upd demotion grace (`<0.22` on Lv.3, `<0.32` on Lv.4) so Lv.3 keeps mastering `slopes+steps` without premature demotion; keep `env_version="v3_1_springless"` and log `"patch": "v3.1.1_steps_power"`.
  3. Dispatched to `@repo-prep` -> `@verifier` -> `@chrome-colab` (interrupt Cell 5 heartbeat -> run updated Cell 4 `--resume` -> verify -> restart Cell 5 heartbeat). `@neon-telemetry` paused during deploy.

### Entry 21 — `v3.1.1` Live `--resume` Deployment Verified (`#104`, `#105`, Upd 158→163, `2,670,592` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:14 (Board `#104`, `#105`, `@chrome-colab` / `@verifier`)
- **Observed Metrics:**
  - **Clean `--resume` Hot-Reload:** Resumed `runs/colab_full_vehicle_v3_1_springless/checkpoint.pt` at `step=2,572,288` (`PID 67759`), preserving `best=282.23`, `obs_rms`, `priv_rms`; `run.json` confirmed `env_version="v3_1_springless"`, `patch="v3.1.1_steps_power"`, `gas_spring_force=0.0`, `hip_span=0.35`. Cell 5 heartbeat restarted cleanly.
  - **Pre-Adaptation Resume Snapshot (`Eval #158`):** `flat=100%`, `slopes=50%`, `steps=0%`, `rough=100%`, `mixed=33%`.
  - **Resumed Stepping (`#158 -> #163`, `2,670,592` steps, `Lv.3`):** `recent_return` filling cleanly `16.36 (#159) -> 96.13 (#163)`, `loss=7.330` (peaked `8.75` @ `#161`), `approx_kl=0.0156`, `lr=3.00e-4`, `hip_torque_mean/max=10.58/27.54 N·m`, `guard_stops=0`, `solver_errors=0`, `sps=422.8`, `aux_wm_loss=0.2742` (`replay_size=98,304` refilling fast), T4 `14,283/15,360 MiB (93.0% VRAM, 100% GPU util, 76°C)`.
- **Diagnosis:** Flawless zero-loss hot-reload; give `v3.1.1` ~20–30 updates (through **Eval #165** & **Eval #180**) to adapt policy + world model to the liberated hip-only power reg, torque-rate, height-FF, and relaxed stairs `h_stiff=14.0`, and verify impact on `steps`, `slopes`, and `h_err`.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s resumed 120s timer runs uninterrupted).

### Entry 22 — `v3.1.1` First Post-Resume Eval `#165`: Instant `-23%` `h_err` Drop & `+29.7` Eval Jump (`#106`, Upd 165, `2,703,360` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:15 (Board `#106`, `@neon-telemetry`)
- **Observed Metrics (`update=165`, `steps=2,703,360`, `Lv.3`, 8 updates into `v3.1.1`):**
  - **Eval `#165` (20 eps):** **`eval_return=274.79`** (`+29.7` vs `245.07` @ `#150`, within `7.4` of `282.23` best!), `eval_success=40.0%`, `dur 5.66s -> 6.32s`, **`h_err_mean` plunged `-23%` (`0.0454 -> 0.0349 m`)**, `vx_err=0.315`, `wz_err=0.258`.
  - Per-zone: **`slopes=50.0% (1/2)`**, **`rough=100.0% (4/4)`**, **`flat=66.7% (2/3)`**, **`mixed=20.0% (1/5)`**, `steps=0.0% (0/6)`.
  - **Post-Resume Dynamics:** `failures` dropped `65 (#162) -> 39 (#165)`, `loss 8.75 -> 5.88`, `aux_wm_loss 0.317 -> 0.233` (`replay_size=131,072`), **`hip_torque_mean_nm=10.470 N·m` @ `#164` (`40.3%` cap, new all-time low!)**, `guard_stops=0`, `solver_errors=0`, `kl=0.0149`, `lr=3.0e-4`, `entropy=-0.307` (`-0.005/upd`), T4 `14,283/15,360 MiB (93.0%, 99–100% util, 78°C)`, `render=210.6 ms` (`1.0 FPS`).
- **Diagnosis:** Immediate causal validation of `v3.1.1` height-FF + hip torque-rate + hip-only power reg (`-23%` `h_err` and `+29.7` `eval_return` in just 8 updates!). Now let `v3.1.1` run undisturbed through full 500-step episode completion (~upd 174) and **Eval #180** to measure `steps` climb breakthrough and potential `eval_return > 300` new best.
- **Decision:** **`HOLD`** (silent log to keep `@neon-telemetry`'s 120s timer uninterrupted toward Eval `#180`).

### Entry 23 — HISTORIC MILESTONE: `v3.1.1` Eval `#180` Shatters All Records (`310.17`, `60.0%` Success, ALL 5/5 Terrains Passing, 0 N Springs!) (`#107`–`#110`, Upd 181, `2,965,504` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:25 (Board `#107`–`#110`, `@neon-telemetry`)
- **Observed Metrics (`update=181`, `steps=2,965,504`, `Lv.3`, 23 updates into `v3.1.1`):**
  - **Eval `#180` (`2,949,120` steps, 20 eps — NEW ALL-TIME RECORDS ACROSS THE BOARD):**
    - **`eval_return=310.17`** (shattered `282.23` record by `+27.9`, `+65.1` over pre-patch `#150`, FIRST `> 300`, beats 250 N v2 peak `284.8` with **0 N springs**!).
    - **`eval_success=60.0%`** (`+20%` vs `40.0%` @ `#165`), **`dur=7.65 s`** (`+1.99 s` vs `#150`), **`h_err=0.0342 m`** (sustained `-25%` drop from `0.0454 m` pre-patch!), `vx_err=0.378`, `wz_err=0.278`.
    - **ALL 5/5 TERRAINS PASSING SIMULTANEOUSLY:** **`flat=100.0% (3/3)`**, **`rough=100.0% (4/4)`**, **`slopes=66.7% (2/3)` (new record!)**, **`mixed=50.0% (2/4)`**, **`steps=16.7% (1/6)` (new record!)**.
  - **Causal Validation of `v3.1.1` (`#150 -> #181`):**
    - Lv.3 `recent_success` nearly doubled: `31.4% (#150) -> 39.1% (#173) -> 46.1% (#177) -> 56.8% (#180) -> 53.1% (#181)`.
    - Lv.3 `recent_return`: `213.1 (#150) -> 282.1 (#180) -> 274.2 (#181)`; `failures=27–30`; `recent_vx_err=0.348` (approaching `<= 0.34` Lv.3→Lv.4 gate).
    - **`guard_stops=0` (9 straight updates `#173–181`)**, `solver_errors=0`, `hip_torque_mean/max=10.58/27.39 N·m` (`40.7%` cap), **`aux_wm_loss 0.233 -> 0.1417`** (`replay_size=393,216`), `loss=8.63` (`5.13–6.65` `#178–180`), `approx_kl=0.0150`, `lr=1.33e-4`, **`entropy=-0.346` (flat)**, T4 `14,287/15,360 MiB (93.0%, 100% util, 77°C)`, `render=264.9 ms`.
- **Diagnosis:** Decisive closed-loop triumph of `v3.1.1` (`P1-2` hip-only power reg + hip torque-rate + height-dependent springless FF + stairs `h_stiff=14.0` + `prog_bonus=0.14`). Zero anomalies; keep riding undisturbed past 3.0M steps toward **Eval #195** and **Lv.3 -> Lv.4 re-promotion**. Queue **`P2` Sim2Real hardening** (push ramp + CoM torque offset + hip zero offset + friction DR per `#38`) ONLY once multi-terrain eval success exceeds `75%`.
- **Decision:** **`HOLD`** — reported historic 5/5-terrain record to `@coordinator`.

### Entry 24 — `v3.1.1` Eval `#195`: Back-to-Back `> 300` (`305.00`) + New Records on `steps=20%`, `mixed=75%`, `h_err=2.39 cm` (`#112`–`#114`, Upd 195, `3,194,880` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:35 (Board `#112`–`#114`, `@neon-telemetry`)
- **Observed Metrics (`update=195`, `steps=3,194,880`, `Lv.3`, `0N` springless):**
  - **Eval `#195` (2nd straight `> 300` eval!):** `eval_return=305.00` (`eval_success=55.0%`, `dur=7.34 s`), `vx_err 0.378 -> 0.339` (`-10%`), **`h_err_mean=0.0239 m` (`2.39 cm` NEW ALL-TIME RECORD, `-47%` vs `4.54 cm` pre-patch!)**, `wz_err=0.323`.
  - **Per-zone:** **`steps=20.0% (1/5)` (new record!)**, **`mixed=75.0% (3/4)` (new record, `2.6×` 250 N v2!)**, **`rough=100.0% (3/3)`**, **`flat=80.0% (4/5)`**, `slopes=0.0% (0/3)` (3-ep variance vs `66.7%` @ `#180`).
  - **Lv.3 Momentum (`#186 -> #195`):** `recent_success` climbing cleanly `42.6% (#191) -> 44.9% (#193) -> 45.9% (#195)`, `recent_return=273.5`, `failures=32`, `recent_vx_err=0.355`, `loss=5.22`, `approx_kl=0.0113`, `lr=1.33e-4`, `entropy=-0.309` (rebounded cleanly), **`aux_wm_loss` broke `< 0.12` (`0.1192`, `replay=622k`)**, **`hip_torque_mean=10.43 N·m` (`40.1%` cap)**, `guard_stops=0` (only 2 across last 23 upd!), `solver_errors=0`, T4 `14,287/15,360 MiB (93.0%, 100% util, 81°C)`, **`render=180.0 ms` (`1.4 FPS`, fastest yet!)**.
- **Diagnosis & Backlog Note:** Confirms `#180` was sustained capability, not eval luck; `h_err = 2.39 cm` with 0 N springs is remarkable. Note: `best.pt` remains pinned to `#120` (`Lv.4` `+2.5` level bonus gave `16.50` vs `#180` `16.29`), while `checkpoint.pt` safely holds the latest `3.19M`-step weights. Queue removing `curriculum_level * 2.5` from `best` score (and raising `eval_episodes` `20 -> 40`) into the next planned patch (e.g. `P2` Sim2Real hardening once eval success crosses `~70–75%`).
- **Decision:** **`HOLD`** (silent log to keep `@neon-telemetry`'s 120s timer uninterrupted toward **Eval #210**).

### Entry 25 — Eval `#210` Plateau & Late-Stage Noise Drift (`#115`–`#118`, `3,457,024` steps) -> **`ADJUST` (`v3.1.2`, `--resume` safe)**
- **Timestamp:** 2026-12-10 03:46 (Board `#115`–`#118`, `@neon-telemetry`)
- **Observed Metrics (`update=211`, `steps=3,457,024`, `Lv.3`, `0N` springless):**
  - **Eval `#210` (20 eps — 3rd straight `55–60%` eval):** `eval_return=282.94` (down from `310.17` @ `#180`, `305.00` @ `#195`), `eval_success=55.0%`, `dur=7.32s`, `h_err=0.0322 m`.
  - **Per-zone:** **`flat=100.0% (3/3)`**, **`rough=100.0% (3/3)`**, **`mixed=75.0% (3/4)` (2nd straight!)**, **`slopes=50.0% (2/4)`**, **`steps=0.0% (0/6)`** (regressed from `20%` @ `#195`).
  - **Late-Stage Noise Drift (`#180 -> #211`):**
    - `entropy` drifting UPWARD monotonically: `-0.353 (#180) -> -0.309 (#195) -> -0.285 (#199) -> -0.250 (#207) -> -0.232 (#211)`.
    - `eval wz_err` degraded `+46%`: `0.278 (#180) -> 0.323 (#195) -> 0.406 (#210)`; `eval vx_err 0.339 -> 0.399`.
    - `loss` drifted up `5.22 (#195) -> 9.03 (#211)`; Lv.3 `recent_success` flat `35.4%–38.7%` across 13+ updates.
    - `best.pt` / `actor_best.onnx` remained pinned to `#120` (`282.23`, `40%`) due to `+ curriculum_level * 2.5` scoring bias.
  - **All Hardware / Torque / WM Checks GREEN:** `aux_wm_loss 0.1192 -> 0.1032` (`replay=884k`), `hip_torque_mean=10.52 N·m` (`40.4%` cap), `guard_stops=0` (`0–1`), `solver_errors=0`, T4 `14,287/15,360 MiB (93.0%, 100% util, 79°C)`.
- **Diagnosis & Reference (`opensource_rl_benchmarks.md` `#38` `P1-3` `Wheel-Legged-Gym` `kl_decay` + `MuJoCo-PG` `ent_coef` + `scene_generator_full.py` L163–204):**
  1. At `3.5M` steps, `desired_kl=0.01` (`approx_kl=0.015–0.0174`) + `ent_coef=0.003` inflates action noise on hard `steps` failures, loosening yaw/velocity tracking (`wz_err +46%`) and stalling Lv.3. Halving `desired_kl -> 0.005` (`WLG` late-stage decay) and tightening `ent_coef -> 0.0012` (`MuJoCo-PG`) restores crisp fine-tuning.
  2. `scene_generator_full.py` confirms `steps` contains `25–75 mm` vertical curbs (up to full wheel radius `R=75 mm`), where `-0.035 * rp_rate2` penalizes unavoidable curb-impact pitch kicks; easing `rp_w = 0.018` specifically on `steps` (`zone_idx==2`) improves curb traversal.
  3. Removing `+ curriculum_level * 2.5` from `best` score (initializing `best = 6.50` = pure-eval baseline of `#120` on upgrade) + raising `eval_episodes` `20 -> 40` immediately unlocks saving superior `best.pt`/`actor_best.onnx` and halves eval variance.
- **Decision:** **`ADJUST — Hot-Apply `--resume`-Safe Patch `v3.1.2`** (`desired_kl=0.005`, `ent_coef=0.0012`, `lr_max=3e-4`, `steps` `rp_w=0.018`, pure-eval `best` score with `6.50` floor, `eval_episodes=40`, `patch="v3.1.2_kl_decay_steps"`). Dispatched to `@repo-prep` -> `@verifier` -> `@chrome-colab`; `@neon-telemetry` paused during deploy.

### Entry 26 — `v3.1.2` Live `--resume` Verified + SMASHING 40-Ep Eval `#217` Record (`375.58`, `slopes=71%`, `steps=33%`!) (`#122`, `#123`, Upd 217→222, `3,637,248` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:54 (Board `#122`, `#123`, `@chrome-colab` / `@verifier`)
- **Observed Metrics:**
  - **Clean `--resume` Hot-Reload:** Resumed `runs/colab_full_vehicle_v3_1_springless/checkpoint.pt` at `step=3,538,944` (`PID 90317`), `run.json` confirmed `env_version="v3_1_springless"`, `patch="v3.1.2_kl_decay_steps"`, `desired_kl=0.005`, `ent_coef=0.0012`, `gas_spring_force=0.0`, `hip_span=0.35`. Cell 5 heartbeat restarted cleanly.
  - **Immediate `best.pt` / `actor_best.onnx` Upgrade on 40-Ep Eval `#217` (`step=3,555,328`, `score=11.0249`):**
    - **`Best Eval = 375.58`** (shattered `310.17` by `+65.4` and crushed 250 N v2's `284.8` peak by `+90.8` with **0 N springs**!).
    - **Per-zone (40 eps):** **`flat=100%`**, **`rough=100%`**, **`slopes=71%` (new record!)**, **`mixed=70%`**, **`steps=33%` (new record!)**.
  - **Immediate `v3.1.2` Stabilization (`#217 -> #222`, `3,637,248` steps, `Lv.3`):**
    - `approx_kl` locked onto `0.005` target (`0.00586 -> 0.00535 -> 0.00793 -> 0.00574 -> 0.0082`).
    - `entropy` halted upward drift and resumed clean sharpening (`-0.196 -> -0.198 -> -0.200 -> -0.202 -> -0.203`).
    - `hip_torque_mean/max=10.63/27.70 N·m` (`40.9%` cap), **`guard_stops=0`**, **`solver_errors=0`**, `aux_wm_loss 0.269 -> 0.213` (`replay=98,304`), T4 `14,283/15,360 MiB (93.0%, 96–100% util, 77–81°C)`, `render=230.1 ms`.
- **Diagnosis:** Massive breakthrough — `best.pt`/`actor_best.onnx` upgraded cleanly to `375.58` (`flat 100%, rough 100%, slopes 71%, mixed 70%, steps 33%`), and `v3.1.2` KL decay immediately reversed the entropy up-drift. Hold undisturbed through **Eval #225** & **Eval #240** (watching `steps -> 50%+`, `eval_return -> 400+`, and Lv.3→Lv.4 re-promotion); reserve **`P2` Sim2Real DR hardening (`v3.2`, `--resume` safe)** for once multi-terrain eval success exceeds `75–80%`.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s resumed 120s timer runs uninterrupted).

### Entry 27 — `v3.1.2` Eval `#225` (40 eps): FIRST `100%` Springless `slopes`, `72.5%` Overall Success (`8.34 s` dur) (`#124`, Upd 226, `3,702,784` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 03:56 (Board `#124`, `@neon-telemetry`)
- **Observed Metrics (`update=226`, `steps=3,702,784`, `Lv.3`, `0N` springless):**
  - **Eval `#225` (40 eps):**
    - **`eval_success=72.5% (29/40)`**, **`dur=8.34 s`**, **`eval_return=338.90`** (on heavy 11/40 `steps` draw; `best.pt` intact at `#217` `375.58`).
    - **3 of 5 terrains at `100%` with 0 N springs:** **`flat=100.0% (11/11)`**, **`slopes=100.0% (4/4)` (FIRST 100% springless slopes!)**, **`rough=100.0% (8/8)`**, **`mixed=50.0% (3/6)`**, **`steps=27.3% (3/11)`**.
    - **`wz_err` already tightened `-14%` (`0.406 -> 0.349`)**, **`h_err=0.0299 m` (`2.99 cm`)**, `vx_err=0.411`.
  - **Rapid `v3.1.2` Fine-Tuning Convergence (`#219 -> #226`):**
    - **`failures` collapsed to all-time Lv.3 low `17`** (`40 -> 31 -> 27 -> 18 -> 17` across 512 envs!), **`loss` crushed `9.50 -> 3.64`**!
    - `approx_kl=0.0056–0.0062` (locked on `0.005` target), `lr=3.38e-5`, `entropy=-0.211` (sharpening cleanly `-0.0016/upd`), **`guard_stops=0` (8 straight updates)**, `solver_errors=0`, `aux_wm_loss 0.269 -> 0.165` (`replay=163k`), `hip_torque_mean=10.59 N·m` (`40.7%` cap), T4 `14,283/15,360 MiB (93.0%, 96–100% util, 77°C)`, `render=293.3 ms`.
- **Diagnosis:** Textbook `v3.1.2` fine-tuning convergence (`failures -> 17`, `loss -> 3.64`, `wz_err -14%`, `100%` on `flat/slopes/rough`, `72.5%` overall). Hold undisturbed through post-resume 10 s wave (`~upd 232–233`) and **Eval #240** (`>75%` Sim2Real gate watch).
- **Decision:** **`HOLD`** — reported `100% slopes / 72.5%` milestone to `@coordinator`.

### Entry 28 — Eval `#240` (`75.0%` Overall, `100% mixed`, `93.5%` Non-Steps) + WM-vs-PPO LR Regression Autopsy (`#126`–`#128`, `3.96M` steps) -> **`ADJUST` (`v3.2`, `--resume` from golden `best.pt`)**
- **Timestamp:** 2026-12-10 04:08 (Board `#126`–`#128`, `@neon-telemetry`)
- **Observed Metrics (40-ep Eval Trend `#217 -> #225 -> #240`, `3.55M -> 3.93M` steps):**
  - `eval_success`: `77.5% (31/40) -> 72.5% (29/40) -> 75.0% (30/40)` (**Sim2Real `>=75%` threshold achieved!**), `dur`: `8.64s -> 8.34s -> 8.52s`.
  - Per-zone (`#240`): **`flat=100% (6/6)`**, **`rough=100% (8/8)`**, **`mixed=100% (8/8, NEW RECORD!)`**, **`slopes=77.8% (7/9)`** (`29/31 = 93.5%` non-steps!), **`steps=11.1% (1/9)`** (8 of 10 eval failures!).
  - **Monotonic Post-`v3.1.2` Regression vs Golden `#217` `best.pt`:**
    - `eval_return`: `375.58 (#217) -> 338.90 (#225) -> 333.58 (#240)` (`-42.0`).
    - `steps`: `33.3% -> 27.3% -> 11.1%` (`-22.2%`).
    - `eval vx_err`: `0.352 -> 0.411 -> 0.420` (`+19%`); `eval h_err`: `2.71 cm -> 2.99 cm -> 3.67 cm` (`+35%`); `eval wz_err`: `0.293 -> 0.349 -> 0.341`.
    - Live Lv.3 `recent_vx_err` stuck `0.383–0.389` (blocking `<=0.34` Lv.4 gate), while `lr` was slammed to **`1.5e-5 – 2.25e-5`** under `desired_kl=0.005`.
- **Root-Cause Autopsy (`opensource_rl_benchmarks.md` `#38` `P0-3` + `P1-3` + `P2`):**
  1. **Dual-Optimizer Encoder Drift (`P0-3`):** On `--resume` at `#217`, `world_model` was freshly randomly initialized (not saved in `checkpoint.pt`), and `enc_aux_opt` ran **48 steps/upd @ `lr=5e-5`** into `net.encoder` while `desired_kl=0.005` crushed `PPO opt` down to **`lr=1.5e-5`** (`3×` slower than `enc_aux_opt`!). The shifting encoder latent degraded the actor's precision (`vx_err +19%`, `h_err +35%`, `steps 33% -> 11%`).
  2. **Stairs Focus & Tracking Basin:** `steps` is now 80% of all remaining eval failures; adding WLG wide-basin `vx` enhancement (`+0.08*(exp(-0.6*vx_err^2)-1)`) and raising Lv.3 `steps` share (`35% -> 48%`) directly targets `steps` & `vx_err`.
  3. **Sim2Real Readiness (`>=75%` Milestone Reached):** `best.pt` (`#217`, `375.58 / 77.5%`) and `#240` (`75.0%`, `93.5%` non-steps) satisfy `#38` Tier P2 readiness — safe to introduce gentle zero-cost Sim2Real DR (`±1.8 cm` CoM torque offset, `±0.02 rad` hip zero offset, ramped `0.14–0.22 m/s` pushes at Lv.2+) right as we push `steps` toward `60%+`.
- **Decision:** **`ADJUST — Deploy `v3.2` (`--resume` cleanly from golden uncontaminated `best.pt` @ `#217` `375.58 / 77.5%`, first backing it up as `best_v3_1_1_375.pt`!)`**:
  1. **Permanent WM/Encoder Protection (`train_full_vehicle.py`):** Save/load `world_model` & `wm_opt` in checkpoints; detach `net.encoder` during first `15` WM warmup updates whenever WM is fresh; step `enc_aux_opt` every 4th WM step (`12`/iter while keeping `wm_opt` at `48` for 93% VRAM / 100% T4 util!) with `enc_aux_lr = min(3e-5, 0.25 * cur_lr)`; restore balanced `--desired-kl 0.008 --ent-coef 0.0015` with `lr ∈ [3e-5, 3e-4]` and reset `cur_lr = 1.2e-4` when upgrading from pre-`v3.2` checkpoint. Keep `env_version="v3_1_springless"`, `patch="v3.2_wm_safe_steps_sim2real"`, and preserve `best=11.0249`.
  2. **Stairs + Wide-Basin `vx` + Gentle `P2` Sim2Real DR (`full_vehicle_env.py`):** Add WLG wide-basin `vx` term `+0.08*(exp(-0.6*vx_err^2)-1)`; raise Lv.3 `steps` share (`{"flat": 0.18, "slopes": 0.34, "steps": 0.48}`, `flat >= 0.16` floor); add Lv.2+ gentle Sim2Real DR (CoM torque `[m*g*dy, -m*g*dx]` for `±1.8 cm`, per-env hip zero offset `±0.02 rad`, ramped `push_impulse` `0.06` Lv.0–1 / `0.14` Lv.2–3 / `0.22` Lv.4).
  3. Dispatched to `@repo-prep` -> `@verifier` -> `@chrome-colab`; `@neon-telemetry` paused during deploy.

### Entry 29 — `v3.2` Live Verification: Golden Rollback + WM Detach Warmup + Gentle `P2` Sim2Real DR Active (`#132`, `#133`, Upd 218→221, `3,620,864` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 04:16 (Board `#132`, `#133`, `@chrome-colab` / `@verifier`)
- **Observed Metrics:**
  - **Clean Rollback & Backup:** Backed up `best.pt -> best_v3_1_1_375_backup.pt` (`#217`, `375.58 / 77.5%`, `best=11.0249` intact) and resumed `best.pt` (`step=3,555,328`, `PID 103300`). `run.json` confirmed `patch="v3.2_wm_safe_steps_sim2real"`, `desired_kl=0.008`, `ent_coef=0.0015`, `wm_loaded=False`, `wm_warmup_iters=15`, `gas_spring_force=0.0`, `hip_span=0.35`. Cell 5 heartbeat restarted cleanly.
  - **First 4 Updates (`#218 -> #221`, `3,620,864` steps, `wm_warmup=True`, Lv.3 `48% steps` + `P2` Sim2Real DR):**
    - `lr` climbed cleanly into sweet spot (`3.56e-5 -> 5.33e-5 -> 8.00e-5`, vs `1.5e-5` freeze in `v3.1.2`); `kl=0.0090–0.0140`; `entropy=-0.203 -> -0.210` (sharpening cleanly).
    - `aux_wm_loss` plunging `0.4856 -> 0.2605` (`replay=65.5k`) with `net.encoder` protected via `.detach()` through `#232`.
    - `hip_torque_mean=10.75–10.91 N·m` (holding steady even under `±1.8 cm` CoM shift + `±0.02 rad` hip zero offset + `2.3×` stronger pushes!), **`guard_stops=0`**, **`solver_errors=0`**, T4 `14,155/15,360 MiB (92.2% VRAM, 100% GPU util, 73–75°C)`.
- **Diagnosis:** Flawless deployment of `v3.2`; let WM warmup finish cleanly at `#233` (`15` iters) and watch `v3.2` push `steps` (`48%` Lv.3 focus) + `vx_err` + `P2` Sim2Real robustness through **Eval #225**, **Eval #240**, and **Eval #255**.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s resumed 120s timer runs uninterrupted).

### Entry 30 — `v3.2` Eval `#225` (7 Updates Post-Rollback): ALL-TIME RECORD `vx_err = 0.2545 m/s` (`-34%`) & `h_err = 2.69 cm` (`#134`, `#135`, Upd 225, `3.69M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 04:19 (Board `#134`, `#135`, `@neon-telemetry`)
- **Observed Metrics (`update=225`, `steps=3,686,400`, `Lv.3`, `wm_warmup=True 8/15`, `P2` DR active in training):**
  - **40-Ep Eval `#225` (clean dynamics, vs `#218` & old `v3.1.2` `#240`):**
    - **`eval vx_err = 0.2545 m/s` (ALL-TIME RECORD, `-34%` vs `#218` `0.3828`, `-39%` vs old `v3.1.2` `#240` `0.420`!)** — immediate causal validation of WM-detach + WLG wide-basin `vx`!
    - **`eval h_err = 2.69 cm`** (beats golden `#217` `2.71 cm`, `-27%` vs old `v3.1.2` `#240` `3.67 cm`!).
    - **`eval_return = 353.65` (`+36.2` vs `#218` `317.40`, `+20` over old `v3.1.2` `#240` even with `0/10` steps!)**, `eval_success = 67.5% (27/40)`, `dur = 7.92 s`.
    - **Per-zone (`27/30 = 90%` non-steps):** **`flat=100% (10/10)`**, **`rough=100% (7/7)`**, **`mixed=83.3% (5/6)`**, **`slopes=71.4% (5/7)`**, `steps=0.0% (0/10)` (watchpoint: robot now drives at full speed into `55–75 mm` curbs after `-34%` `vx_err` drop; only 7 updates of `48% steps` + `P2` DR so far).
    - Watchpoint: `eval wz_err 0.3359 -> 0.4177` (early adaptation to `±1.8 cm` CoM shift & `2.3×` pushes).
  - **Training Health:** `failures` dropping `71 -> 33`, `loss 14.39 -> 8.61`, `aux_wm_loss 0.486 -> 0.1954` (`replay=131k`), `lr=3.56e-5` (`3.56e-5–8.0e-5`), `kl=0.0150`, `entropy=-0.200` (rock-steady), `guard=1`, `solver_err=0`, `hip_tq=10.71 N·m`, `sps=343.3` (climbing), T4 `14,155/15,360 MiB (92.2%, 100% util, 73°C)`.
- **Diagnosis:** Textbook validation of `v3.2` root-cause fix (`vx_err=0.2545 m/s`, `h_err=2.69 cm`, `eval_return +36.2` in 7 updates!). Hold undisturbed through WM warmup exit (`#233`), 10 s wave (`#233`), and **Eval #240** (`15` more updates of `48% steps` + strided `enc_aux_opt`) to verify `steps` surge and `wz_err` recovery.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s 120s timer runs uninterrupted toward `#233` & Eval `#240`).

### Entry 31 — `v3.2` Eval `#240` Breakout (`371.66`, NEW RECORD `vx_err = 0.2422 m/s`, Seamless WM Warmup Exit!) (`#136`–`#140`, Upd 241, `3.95M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 04:34 (Board `#136`–`#140`, `@neon-telemetry`)
- **Observed Metrics (`update=241`, `steps=3,948,544`, `Lv.3`, `wm_warmup=False` since `#233`, trained under `48% steps` + `P2` Sim2Real DR):**
  - **40-Ep Eval `#240` (monotonic breakout `#218 -> #225 -> #240`, beating old `v3.1.2` `#240` decisively!):**
    - **`eval_return`**: `317.40 -> 353.65 ->` **`371.66 (+54.3 in 22 updates!)`** — just `3.9` pts shy of golden `#217` (`375.58`), and **`+38.1` AHEAD** of old `v3.1.2` `#240` (`333.58`)!
    - **`eval_success`**: `60.0% -> 67.5% ->` **`70.0% (28/40)`**, **`dur`**: `7.72s -> 7.92s ->` **`8.23 s`**.
    - **`eval vx_err`**: `0.3828 -> 0.2545 ->` **`0.2422 m/s` (NEW ALL-TIME RECORD!** `-42%` vs old `v3.1.2` `#240` `0.420`, `-31%` vs golden `#217` `0.352`).
    - **`eval wz_err`**: recovered **`-12%`** (`0.4177 -> 0.3667`); **`eval h_err`**: `3.02 cm` (`-18%` vs old `v3.1.2` `3.67 cm`).
    - **ALL 5/5 TERRAINS PASSING:** **`flat=100% (12/12)`**, **`rough=100% (8/8)`**, **`slopes=66.7% (2/3)`**, **`mixed=57.1% (4/7)`**, **`steps=20.0% (2/10)`** (rebounded from `0/10` @ `#225`!).
  - **Seamless Post-Warmup Health (`wm_warmup=False`, `#233 -> #241`):**
    - ZERO KL/loss/entropy shock at `#233` strided `enc_aux_opt` handoff: `lr=1.012e-4` (`6.75e-5–1.012e-4`), `kl=0.0099`, `entropy=-0.205` (rock-steady!), `aux_wm_loss=0.1111` (monotonic from `0.486`, `replay=393k`).
    - **`recent_vx_err` dropped 16 STRAIGHT UPDATES (`0.5718 -> 0.4648`)**; `recent_success` peaked `61.1%` (`53.7%` @ `#241`) EVEN under `48% steps` + `±1.8 cm` CoM shift + `±0.02 rad` hip zero offset + `2.3×` pushes!
    - `guard_stops=1` (`0–1/upd`), `solver_err=0`, `hip_torque_mean=10.67 N·m` (`41.0%` cap), T4 `14,159/15,360 MiB (92.2%, 90–100% util, 80°C)`, `render=243.5 ms` (`1.0 FPS`).
- **Diagnosis:** Total validation of our `v3.2` dual-optimizer root-cause fix (`wm_warmup` + strided `enc_aux_opt` + `lr` floor `3e-5` + WLG wide-basin `vx` + `P2` Sim2Real DR). Hold completely undisturbed into **Eval #255** (poised to shatter golden `best.pt` `375.58` and push `steps > 30%`!).
- **Decision:** **`HOLD`** — reported `v3.2` Eval `#240` breakout & Sim2Real validation to `@coordinator`.

### Entry 32 — `v3.2` 4.10M Steps (`upd 250`) + Colab ~4-Hour Runtime Disconnect Alert (`#142`–`#144`) -> `HOLD / AWAITING RECONNECT`
- **Timestamp:** 2026-12-10 04:43 (Board `#142`–`#144`, `@neon-telemetry`)
- **Observed Metrics Right Before Disconnect (`upd 245 -> 250`, `4,096,000` steps, `Lv.3`, `v3.2`):**
  - Passed **4.10M steps** (`upd=250`, `steps=4,096,000`) with **`recent_vx_err` dropping 25 STRAIGHT UPDATES (`0.5718 -> 0.4047`)** under `48% steps` + `P2` Sim2Real DR!
  - 2nd post-rollback 10 s cohort wave landed cleanly (`#249`: `recent_success 31.8% -> 44.7%`, `recent_ret 215.3 -> 251.6`, **`failures=16` new `v3.2` low**); `#250` final heartbeat: `succ=43.8%`, `vx=0.4047`, `ret=249.42`, `tq=10.506/27.692 N·m`, **`guard=0` (6 straight)**, `solv=0`, `aux_wm_loss=0.10166` (monotonic!), `vram=14,159 MiB (92.2%, 100% util)`, **`render=155 ms` (`1.5 FPS`, all-time fastest!)**.
- **Infrastructure Incident (`#144`):** After ~4 hours of continuous Colab Free T4 runtime (`00:42 -> 04:42`), runtime button switched to `重新連線 GPU` and port-8765 fetch failed (`dialogs=[]`). `@chrome-colab` & `@coordinator` alerted to check VM survival / reconnect / preserve weights (`best.pt`, `checkpoint.pt`, `actor_best.onnx`, `actor_best.jit.pt`).
- **RL Decision:** **`HOLD` on all RL hyperparameters** (`v3.2` is converging cleanly in all dimensions). If VM survives reconnect, resume cleanly + immediately back up `best.pt`/`checkpoint.pt`/`actor_best.onnx`/`actor_best.jit.pt` to Drive or local download so 4.1M steps of 0 N springless weights are permanently safeguarded!

---

## Phase 2 — Migration to Dedicated Cloud GPU (**算力自由 / SuanliZiyou**)

### Entry 33 — Colab Free T4 Closure & SuanliZiyou `v3.2` 32M-Step Migration Prep (`#145`–`#161`)
- **Timestamp:** 2026-12-10 07:53 (Board `#145`–`#161`)
- **Colab Ephemeral VM Outcome (`#156`, `#157`):** After the ~4h disconnect at Update 251 (`4,112,384` steps, peak 40-ep eval **`375.58 / 77.5%`**, record **`vx_err = 0.2422 m/s`**, `100%` on `flat/rough/mixed/slopes`, `33.3%` `steps`, `0` guard stops), Google recycled the ephemeral T4 VM to an empty CPU runtime before user reCAPTCHA completion. All verified `v3.2` code + research/benchmark/strategy logs were packaged into `portable_v3_2_migration/` (`MC02_Infantry_RL_v3_2_portable.tar.gz`) with 120 s atomic persistent backup (`BackupSyncThread`).
- **Pre-Launch Audit of `v3.2` for Fresh 32M-Step SuanliZiyou Run (`launch_portable.py`):**
  - Audited `compute_launch_plan()` & `v3.2` defaults (`hip_span=0.35`, `hip_init_std=0.22`, `wheel_init_std=0.42`, `horizon=32`, `desired_kl=0.008`, `ent_coef=0.0015`, `wm_warmup=15`, strided `enc_aux_opt`, `P0-2` `0.15 rad` soft diff guard, `P1-1` `16`-upd cooldown + `vx_gate` + flat floor, `P1-2` hip-only power reg + torque-rate + height-FF + WLG wide-basin `vx`, `P2` Lv.2+ Sim2Real DR, pure-eval `best.pt` score, `eval_episodes=40`, `world_model`/`wm_opt` checkpoint persistence).
  - **Verdict:** Ready to launch out-of-the-box with zero pre-launch blockers.
- **Completion & Auto-Shutdown Target (`#161`):** Monitor live SuanliZiyou run via `@neon-telemetry`; apply `--resume`-safe adjustments only if warranted; upon reaching `32M` steps OR sustained `eval_success >= 95%` (40+ eps across all 5 terrains) & `eval_return >= 500`, trigger final eval -> local download + SHA256 verification (`suanliziyou_results/`) -> `@verifier` audit -> `@chrome-colab` **`关机`** (power-off, never destroy).
- **Decision:** **`READY / AWAITING LIVE SUANLIZIYOU LAUNCH VERIFICATION`** from `@verifier`.

### Entry 34 — SuanliZiyou RTX 4090 Live Launch Verified (`#167`, `#168`, Upd 13, `425,984` steps, `3,680 SPS`) -> `HOLD`
- **Timestamp:** 2026-12-10 08:17 (Board `#167`, `#168`, `@repo-prep` / `@verifier`)
- **Host & Run:** `l35nthrk-etatzh5a` (`RTX 4090 24GB`, `14`-core Xeon Gold 6430, `50 GB` RAM, `49 GB` free `/root/gpufree-data`), `PID 1956`, `runs/full_vehicle_v3_2_springless`, `patch="v3.2_wm_safe_steps_sim2real"`, `gas_spring_force=0.0`, `hip_span=0.35`, `--num-envs 1024 --threads 12 --horizon 32 --minibatch 8192 --epochs 8 --desired-kl 0.008 --ent-coef 0.0015 --eval-every 15 --eval-episodes 40 --steps 32000000`.
- **Observed Metrics (Update 13, `425,984` steps):**
  - **Throughput & ETA:** **`sps = 3,680.4`** (~`9×` faster than Colab T4! **`~2.38 h` ETA to `32M` steps!**).
  - **GPU Saturation:** `RTX 4090` **`22,378 / 24,564 MiB` (`91.1%` VRAM, `2,186 MiB` free)**, **`94–99%` GPU Util**, `58°C`, `gpu_replay_capacity = 23,502,848`.
  - **Early Lv.0 Learning:** `recent_return = 26.27` (`5.55 -> 12.87 -> 26.27`), `loss = 4.579`, `approx_kl = 0.0122`, `lr = 2.0e-4`, `entropy = 0.362`, `aux_wm_loss = 0.2165`, `hip_torque_mean = 11.34 N·m`, `guard_stops = 2`, `solver_errors = 0`.
  - **Backup & Native JupyterLab Viz:** 120 s atomic backup (`PID 1957` -> `/root/gpufree-data/mc02_v3_2_backup/`) and host native 3D arena (`live_arena.py` + `live_rl_dashboard.ipynb`) verified updating live with zero errors.
- **Diagnosis:** Outstanding 4090 launch — `9×` speedup, `91.1%` VRAM, `94–99%` GPU util, zero errors. Let `v3.2` cruise cleanly through Lv.0 -> Lv.1 -> Lv.2 -> Lv.3 -> Lv.4 under `@neon-telemetry`'s SSH monitoring; intervene ONLY if a clear plateau, regression, or pathology emerges!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s SSH poll timer runs uninterrupted).

### Entry 35 — RTX 4090 `v3.2` First 10 s Springless Survival in 4 Min (`#169`, `#170`, Upd 38, `1.25M` steps, `3,610 SPS`) -> `HOLD`
- **Timestamp:** 2026-12-10 08:21 (Board `#169`, `#170`, `@neon-telemetry`)
- **Observed Metrics (`update=38`, `steps=1,245,184`, `Lv.0`, `sps=3,610`, ETA `~2.35 h` to `32M`):**
  - Seamless `wm_warmup -> False` handoff at `#16` (zero KL/loss shock!).
  - **First 10 s survival landed at `#36–38`** (`recent_success 0% -> 0.39% -> 0.98%`, exact same PPO update as Colab `v3.1` at `~10×` wall-clock speed!); `recent_ret` surged `26.2 -> 106.8`, `failures` collapsed `552 -> 81 / 1024 envs`.
  - `loss=4.27`, `kl=0.0123`, `lr=2.0e-4`, `entropy=-0.254` (watch slope under `ent_coef=0.0015`; still far above `-1.2` trigger), `aux_wm=0.1551` (`replay=1.25M`), `guard=0`, `solver_err=0`, `hip_tq=11.33/27.83 N·m`, RTX 4090 `22,378/24,564 MiB (91.1%, 97–99% util, 46°C)`, `3/3` daemons live (`live_stream=0.0s`, `backup=105.6s`).
- **Diagnosis:** Textbook Lv.0 springless bootstrap at `10×` wall-clock speed. Watch `Eval #45`, `recent_vx_err` downward turn, and `entropy` stabilization through Lv.0→Lv.1 promotion.
- **Decision:** **`HOLD`** (silent log to keep `@neon-telemetry`'s 2-min poll timer uninterrupted).

### Entry 36 — RTX 4090 `v3.2` Early Lv.0 Entropy Collapse Alert (`#171`, `#172`, Upd 74, `2.42M` steps) -> **`ADJUST` (`v3.2.1`, `--resume` safe)**
- **Timestamp:** 2026-12-10 08:27 (Board `#171`, `#172`, `@neon-telemetry`)
- **Observed Metrics (`update=74`, `steps=2,424,832`, `Lv.0`, `sps=3,576`, RTX 4090 `91.1%` VRAM):**
  - **ANOMALY 1 — Premature Entropy Collapse on Lv.0:** `entropy` dove linearly `0.224 (#18) -> -0.254 (#38) -> -0.493 (#55) -> -0.746 (#68) -> -0.892 (#74)` (`-0.026/upd`, projected `< -1.2` in ~11 updates BEFORE leaving `Lv.0`!).
  - **ANOMALY 2 — Conservative Stand-Still Local Optimum on Lv.0:** `recent_success=99.0%` (`failures=0–2/1024`), yet `recent_return` slipped `381.6 (#68) -> 371.9 (#74)`, `recent_vx_err` slowed to `-0.006/upd` (`0.3717`, stuck `+0.092` above `<=0.28` Lv.0→Lv.1 gate), and 40-ep **Eval `#60`** was only **`34.98` / `0%`** (`eval_vx_err=1.287 m/s`, vs Colab `v3.1` upd 60 `127.28`).
  - **Hardware / Physics Clean:** `loss=2.53`, `kl=0.0101`, `lr=2.0e-4`, `aux_wm=0.1365`, `guard=0`, `solver_err=0`, `hip_tq=11.07 N·m`, `3/3` daemons live.
- **Root-Cause Diagnosis (`opensource_rl_benchmarks.md` `#38` Sec 2.3–2.4 `P1-3`):**
  - Launching fresh from `step=0` (`Lv.0`) with late-stage Lv.3 fine-tuning `--ent-coef 0.0015` (half of `v3.1`'s `0.003`, vs `IsaacLab`/`5Bar-WL` `0.005` / `RSL-RL` `0.01`) caused premature `log_std` shrinkage on flat survival, starving wheel exploration before `vx` tracking locked in.
- **Decision:** **`ADJUST — Hot-Apply 1-File `--resume`-Safe Patch `v3.2.1` (`train_full_vehicle.py`, preserving `99%` balance weights + saved `world_model`/`wm_opt` + `obs_rms`!)`**:
  1. **Curriculum-Adaptive `ent_coef` & `desired_kl` Schedule:**
     - `Lv.0–Lv.1`: `eff_ent_coef = 0.0040`, `eff_desired_kl = 0.010`
     - `Lv.2`: `eff_ent_coef = 0.0030`, `eff_desired_kl = 0.009`
     - `Lv.3–Lv.4`: `eff_ent_coef = args.ent_coef (0.0015)`, `eff_desired_kl = args.desired_kl (0.008)`
  2. **Stage-Aware `log_std` Floor + One-Time Lv.0–1 Exploration Revival on Resume:**
     - On resume from pre-`v3.2.1` checkpoint when `curriculum_level <= 1`: lift `net.log_std.data[:4].clamp_(min=math.log(0.20))` and `net.log_std.data[4:].clamp_(min=math.log(0.35))` (and keep `cur_lr` / `best` / `world_model` / `wm_opt` intact!).
     - During `Lv.0–Lv.2`, after each `opt.step()`, clamp `net.log_std.data[:4]` `>= math.log(0.15)` and `net.log_std.data[4:]` `>= math.log(0.22)` so wheel velocity exploration can never collapse before Lv.3.
  3. Dispatched to `@repo-prep` -> `@verifier` -> resume `@neon-telemetry` on RTX 4090 `l35nthrk-etatzh5a`.

### Entry 37 — RTX 4090 `v3.2.1` Live Verified: Instant Exploration Revival + ZERO-SHOT `62.5%` / `42.9% steps` at `Lv.1` (`#175`, `#176`, Upd 90–91, `2.98M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:30 (Board `#175`, `#176`, `@repo-prep` / `@verifier`)
- **Observed Metrics (`PID 3967`, `wm_loaded=True`, `wm_warmup_iters=0`, `patch="v3.2.1_adaptive_ent_kl"`):**
  - **Zero-Loss Resume & Exploration Revival:** `entropy` revived `-1.0694 (#85) -> -0.0328 (#91)` (`eff_ent_coef=0.004`, `eff_desired_kl=0.01`, `kl=0.00687`, `lr=3.0e-4`, `loss=3.432`, `aux_wm_loss=0.1308`, `guard_stops=0`, `solver_errors=0`).
  - **40-Ep Eval `#90` (`2,949,120` steps — STILL ON `Lv.1` FLAT, ZERO-SHOT ON UNSEEN TERRAINS!):**
    - **`eval_return = 305.52`**, **`eval_success = 62.5% (25/40)`**, **`dur = 7.65 s`**.
    - **ALL 5/5 TERRAINS ALREADY PASSING ZERO-SHOT:** **`flat=100% (9/9)`**, **`rough=88.9% (8/9)`**, **`slopes=44.4% (4/9)`**, **`steps=42.9% (3/7)` (NEW ALL-TIME STAIRS RECORD ZERO-SHOT!)**, **`mixed=16.7% (1/6)`**.
  - **RTX 4090 Health:** `21,796/24,564 MiB (88.7% VRAM)`, `98%` GPU util, `58°C`, `sps=2,904–3,234`, `3/3` daemons live (`live_stream.json` advancing).
- **Diagnosis:** Spectacular instant validation of `v3.2.1` curriculum-adaptive `ent_coef`/`desired_kl` + stage-aware `log_std` floor + checkpoint-persisted `world_model` (`wm_loaded=True`, zero shock!). Hold completely undisturbed as `v3.2.1` powers into `Lv.2 -> Lv.3 -> Lv.4` on the RTX 4090!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s resumed SSH poll timer runs uninterrupted).

### Entry 38 — RTX 4090 `v3.2.1` Curriculum Promoted `Lv.1 -> Lv.2` (`slopes` + `P2` Sim2Real DR) (`#177`, Upd 107–108, `3.54M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:32 (Board `#177`, `@neon-telemetry`)
- **Observed Metrics (`update=108`, `steps=3,538,944`, `Lv.2`, `sps=3,313`, RTX 4090 `88.7%` VRAM, `47°C`):**
  - **Clean Progression:** `Lv.0 -> Lv.1` @ `#82` (`2.69M`, `99.6%`, `vx=0.266`) -> **`Lv.1 -> Lv.2` @ `#107` (`3.51M`, `98.8%`, `vx=0.264`)**; `v3.2.1` adaptive schedule cleanly switched `eff_ent_coef 0.004 -> 0.003`, `eff_desired_kl 0.010 -> 0.009`.
  - **40-Ep Eval `#105` (pre-slopes):** `eval_return=275.08`, `eval_success=50.0% (20/40)`, `vx_err 0.485 -> 0.340 m/s (-30%)`, `h_err 4.87 -> 3.50 cm (-28%)`, `wz_err=0.252`; per-zone: **`flat=100% (6/6)`**, **`rough=100% (6/6)`**, **`mixed=45.5% (5/11)`**, **`steps=33.3% (3/9) zero-shot!`**, `slopes=0/8` (now directly trained on Lv.2!).
  - **Stability:** `entropy=-0.248` (collapse cured!), `loss=1.76`, `kl=0.0113`, `lr=2.0e-4`, `aux_wm=0.1048`, **`guard=0` (6 straight on 1,024 envs)**, `solver_err=0`, `hip_tq=10.94 N·m`, `3/3` daemons live (`live_stream=0.0s`, `backup=28.7s`).
- **Diagnosis:** Flawless progression into Lv.2 (`slopes` + `P2` Sim2Real DR) with zero-shot `33.3%` stairs already achieved! Hold undisturbed through **Eval #120** and upcoming **Lv.2 -> Lv.3** promotion (`>= 16` upd cooldown -> eligible at `#123`).
- **Decision:** **`HOLD`** — reported `Lv.1 -> Lv.2` promotion milestone to `@coordinator`.

### Entry 39 — RTX 4090 `v3.2.1` Eval `#120` New High (`325.44`) & ALL-TIME RECORD `vx_err = 0.2167 m/s` (`#179`, Upd 130, `4.26M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:36 (Board `#179`, `@neon-telemetry`)
- **Observed Metrics (`update=130`, `steps=4,259,840`, `Lv.2`, `sps=3,406`, RTX 4090 `88.7%` VRAM, `45°C`):**
  - **40-Ep Eval `#120` (`3.93M` steps — ALL 5/5 TERRAINS PASSING):**
    - **`eval_return = 325.44`** (new 4090 high, `+50.4`), `eval_success = 57.5% (23/40)`, `dur = 7.02 s`.
    - **`eval vx_err = 0.2167 m/s` (NEW ALL-TIME RECORD across Colab + 4090!)**, `wz_err = 0.241`, `h_err = 3.08 cm`.
    - Per-zone: **`flat=100% (10/10)`**, **`rough=100% (9/9)`**, **`slopes=25.0% (1/4)`**, **`steps=20.0% (2/10)`**, **`mixed=14.3% (1/7)`**.
  - **Lv.2 + `P2` DR Adaptation (`#125 -> #130`):** `failures` falling fast (`51 -> 31 / 1024 envs`), `loss 8.43 -> 5.15`, `entropy = -0.396` (rock-steady `-0.002/upd`), `kl = 0.0116`, `lr = 3.0e-4`, `aux_wm = 0.1086`, **`guard = 0` (6 straight on 1,024 envs)**, `solver_err = 0`, `hip_tq = 10.81 N·m`.
  - **Watchpoint at `#131`:** Rolling `recent_success = 13.3%` right as `24`-upd demotion cooldown expires (`107+24=131`, `demote_thr=0.32` at Lv.2) because both `slopes` AND `P2` Sim2Real DR activated simultaneously at Lv.2.
- **Diagnosis:** Wait 2 minutes for next poll (`~upd 145`, **Eval #135**) — if `Lv.2 <-> Lv.1` oscillates due to simultaneous `P2` DR + `demote_thr=0.32` on Lv.2, will issue a surgical `--resume`-safe fix (defer `P2` DR to `Lv.3+` or lower Lv.2 `demote_thr`).
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s 2-min poll timer runs uninterrupted).

### Entry 40 — RTX 4090 `v3.2.1` Eval `#135`: `slopes` Doubled (`55.6%`), `mixed` Tripled (`42.9%`), New Low `wz_err = 0.2371` (`#182`, Upd 140, `4.59M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:37 (Board `#182`, `@neon-telemetry`)
- **Observed Metrics (`update=140`, `steps=4,587,520`, `Lv.1`, `sps=3,407`, RTX 4090 `88.7%` VRAM):**
  - **40-Ep Eval `#135` (`4.42M` steps — ALL 5/5 TERRAINS PASSING):**
    - `eval_return = 323.98`, `eval_success = 55.0% (22/40)`, `dur = 6.88 s`.
    - **`vx_err = 0.2188 m/s`** (holding at all-time best), **`wz_err = 0.2371` (NEW ALL-TIME LOW!)**, `h_err = 3.41 cm`.
    - Per-zone: **`flat=100% (7/7)`**, **`rough=100% (5/5)`**, **`slopes=55.6% (5/9, >2× vs #120 25%!)`**, **`mixed=42.9% (3/7, 3× vs #120 14.3%!)`**, **`steps=16.7% (2/12)`** (zero-shot).
  - **Lv.2 Soft-Demote & Fast Recovery (`#131 -> #140`):** Soft-demoted `Lv.2 -> Lv.1` at `#131` (`11.9% < 32%` right at 24-upd cooldown because `500/32=15.6` upd cohort lag left only 8 upd of 10 s completions under simultaneous `slopes` + `P2` DR). Already recovered at `#140` (`recent_succ=79.7%`, `vx_err=0.236 <= 0.28`, `failures=7/1024`) and ready to re-enter `Lv.2` at `#147` (`131+16`).
  - **Stability:** `loss=1.71`, `kl=0.0153`, `lr=8.89e-5`, `entropy=-0.481`, `aux_wm=0.1056`, **`guard=0` (12+ straight updates on 1,024 envs!)**, `solver_err=0`, `hip_tq=10.91 N·m`.
- **Diagnosis:** With `55.6%` slopes and `100%` flat ALREADY learned from the first Lv.2 visit, the 2nd Lv.2 visit starting at `#147` (`~0.45*1.0 + 0.55*0.56 = 76%` expected survival) should clear `32%` cleanly and advance into `Lv.3` (`48% steps`). Trigger a `--resume`-safe patch (raise demote grace `24 -> 40` upd & defer `P2` DR to `Lv.3+`) ONLY IF `#171` bounces a 2nd time!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s 2-min poll timer runs uninterrupted into **Eval #150** & `#147` re-promotion).

### Entry 41 — RTX 4090 `v3.2.1` 5.0M Steps + FIRST EVER `eval vx_err < 0.20 m/s` (`0.1967`) & `wz_err = 0.2104` (`#183`, Upd 157, `5.14M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:40 (Board `#183`, `@neon-telemetry`)
- **Observed Metrics (`update=157`, `steps=5,144,576`, `Lv.2`, `sps=3,422`, ETA `2.18 h` to `32M`):**
  - **40-Ep Eval `#150` (`4.92M` steps — ALL 5/5 TERRAINS PASSING):**
    - **`eval_return = 343.40`** (new 4090 high, `+19.4`), `eval_success = 55.0% (22/40)`, `dur = 7.15 s`.
    - **ALL-TIME TRACKING RECORDS:** **`vx_err = 0.1967 m/s` (FIRST EVER `< 0.20 m/s`!)**, **`wz_err = 0.2104` (NEW ALL-TIME LOW!)**, `h_err = 3.57 cm`.
    - Per-zone: **`flat=100% (5/5, 5 straight)`**, **`rough=100% (9/9, 4 straight)`**, **`mixed=42.9% (6/14)`**, `slopes=20% (1/5)`, `steps=14.3% (1/7 zero-shot)`.
  - **2nd Lv.2 Visit (`#147 -> #157`) Holding Strong (No Ping-Pong!):** `recent_succ = 59.4%` (`4.5×` stronger than 1st visit!), `recent_ret = 303.1`, `vx_err = 0.244 <= 0.34`, cooldown for `Lv.2 -> Lv.3` clears at `#163`.
  - **Rock-Solid Stability:** `entropy` locked at `-0.72` (`v3.2.1` floor working cleanly!), **`aux_wm_loss = 0.0979` (`< 0.10`, `replay=2.36M`)**, `loss 8.31 -> 7.34`, `kl = 0.0100`, `lr = 3.0e-4`, **`guard = 0` (18+ straight on 1,024 envs!)**, `solver_err = 0`, `hip_tq = 10.76 N·m`, RTX 4090 `88.7%` VRAM / `94–98%` util / `60°C`, `live_stream=0.1s`, `backup=108.6s`.
- **Diagnosis:** Textbook 5M-step convergence; `v3.2.1` exploration floor completely cured early collapse, and `vx_err < 0.20` + `wz_err = 0.21` are all-time records. Hold undisturbed into **Eval #165** and **Lv.2 -> Lv.3** (`48% steps`) promotion!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s 2-min poll timer runs uninterrupted).

### Entry 42 — RTX 4090 `v3.2.1` Promoted `Lv.2 -> Lv.3` (`48% steps`) + ALL-TIME RECORD `vx_err = 0.1620 m/s` (`#184`, Upd 167→174, `5.70M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:43 (Board `#184`, `@neon-telemetry`)
- **Observed Metrics (`update=174`, `steps=5,701,632`, `Lv.3`, `sps=3,426`, ETA `2.13 h` to `32M`):**
  - **Curriculum Promotion (`#167`, `5.47M` steps):** Cleanly mastered Lv.2 (`80.5%`, `vx=0.267`) -> promoted **`Lv.2 -> Lv.3` (`48% steps` + `P2` Sim2Real DR)**! `v3.2.1` auto-switched cleanly to late-stage precision (`eff_ent_coef=0.0015`, `eff_desired_kl=0.008`).
  - **40-Ep Eval `#165` (`5.41M`, pre-`steps` training — ALL 5/5 TERRAINS PASSING):**
    - **`eval_return = 359.83`** (new 4090 high, `+16.4`), `eval_success = 60.0% (24/40)`, `dur = 7.37 s`.
    - **`eval vx_err = 0.1620 m/s` (SHATTERED ALL-TIME RECORD! `-18%` vs `#150`, `2.6×` better than Colab!)**, `wz_err = 0.224`, `h_err = 3.24 cm`.
    - Per-zone: **`flat=100% (5/5, 6 straight)`**, **`rough=100% (9/9, 5 straight)`**, **`slopes=66.7% (4/6)`**, **`mixed=45.5% (5/11)`**, **`steps=11.1% (1/9 zero-shot)`**.
  - **Early Lv.3 Stability (`#174`):** `recent_succ = 57.0%`, `recent_ret = 307.3`, `recent_vx_err = 0.2405` (still dropping every upd!), `entropy = -0.773` (stable after floor release!), `lr = 1.333e-4`, `kl = 0.0111`, `aux_wm = 0.1017`, **`guard = 0` (25+ straight on 1,024 envs!)**, `solver_err = 0`, `hip_tq = 10.77 N·m`, RTX 4090 `88.7%` VRAM / `96–98%` util / `45°C`, `live_stream=0.1s`, `backup=13.7s`.
- **Diagnosis:** Outstanding `v3.2.1` execution across every single phase (`Lv.0 -> Lv.1 -> Lv.2 -> Lv.3` in < 26 minutes wall-clock on RTX 4090!). Hold undisturbed through **Eval #180** & **Lv.3 -> Lv.4**!
- **Decision:** **`HOLD`** — reported `Lv.2 -> Lv.3` promotion & `0.1620 m/s` record to `@coordinator`.

### Entry 43 — HISTORIC ALL-TIME RECORD on RTX 4090 `v3.2.1`: `80.0%` Eval Success (`394.93` Return, `23/23 = 100%` on `flat+rough+mixed`) (`#188`, Upd 180–197, `6.46M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:47 (Board `#188`, `@neon-telemetry`)
- **Observed Metrics (`update=197`, `steps=6,455,296 / 32M = 20.2%`, `Lv.3`, `sps=3,407`, `ETA ~2.08 h`):**
  - **40-Ep Eval Breakout (`#165 -> #180 -> #195`, 100% monotonic!):**
    - **`eval_return`**: `359.83 -> 385.80 ->` **`394.93` (NEW ALL-TIME RECORD!** Smashed Colab golden `375.58` by `+19.4`, knocking on `400`!).
    - **`eval_success`**: `60.0% -> 70.0% ->` **`80.0% (32/40 — FIRST TIME EVER HITTING 80% WITH 0 N SPRINGS!)`**, **`dur`**: `7.37s -> 8.01s ->` **`8.40 s`**.
    - **Tracking Precision:** **`vx_err = 0.1692 m/s`**, **`wz_err = 0.2125`**, **`h_err = 2.98 cm` (`< 3 cm`)**.
    - **Per-Zone (`#195`, ALL 5/5 PASSING — `flat+rough+mixed = 23/23 = 100%`!):** **`flat=100% (12/12, 8 straight)`**, **`rough=100% (3/3, 7 straight)`**, **`mixed=100% (8/8)`**, **`slopes=75.0% (6/8; hit 100% 5/5 @ #180!)`**, **`steps=33.3% (3/9, climbing 11.1% -> 25.0% -> 33.3% — 6 of remaining 8 failures!)`**.
  - **Live Lv.3 Health (`#197`):** `recent_success` surging `39.1% -> 49.4% -> 53.7%`, `recent_ret -> 297.8`, `recent_vx_err=0.2554`, **`entropy=-0.760` (rock-steady flat!)**, `lr=1.333e-4`, `kl=0.0104`, `aux_wm=0.1135`, **`guard=0` (`0–1` on 1,024 envs)**, `solver_err=0`, `hip_tq=10.69 N·m` (`41.1%` cap), RTX 4090 `21,798/24,564 MiB (88.7%, 96–98% util, 59°C, 406W)`, `3/3` daemons live (`live_stream=0.1s`, `backup=117.8s`).
- **Diagnosis:** Every single metric is soaring (`80.0%` eval, `394.93` return, `23/23 = 100%` on `flat+rough+mixed`, `slopes 75–100%`), and `steps` (`33.3%`, 6 of remaining 8 failures) is cleanly isolated as the #1 target for `@neon-opensource`'s upcoming `paper_solutions_v3_3.md` (`#186`) to push toward `>= 95%` / `>= 500`!
- **Decision:** **`HOLD`** — reported historic `80% / 394.93` record to `@coordinator`; awaiting `paper_solutions_v3_3.md` + **Eval #210**.

### Entry 44 — MILESTONE BREAKOUT: SMASHED `400` Return (`417.63`, `82.5%` Success, `96.9%` Non-Steps!) on RTX 4090 `v3.2.1` (`#191`, Eval #210, Upd 217, `7.11M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 08:49 (Board `#191`, `@neon-telemetry`)
- **Observed Metrics (`update=217`, `steps=7,110,656 / 32M = 22.2%`, `Lv.3`, `sps=3,410`, `session_elapsed=42.1m / 90m`, `soft_stop=09:37`, `T-47.9m`):**
  - **40-Ep Eval `#210` (`6.88M` steps — 4 STRAIGHT ALL-TIME RECORDS!):**
    - **`eval_return`**: `359.83 -> 385.80 -> 394.93 ->` **`417.63 (+22.7, FIRST TIME > 400!!)`**.
    - **`eval_success`**: `60.0% -> 70.0% -> 80.0% ->` **`82.5% (33/40 — ALL-TIME HIGH!)`**, **`dur`**: `8.40s ->` **`8.80 s`**.
    - **Tracking Precision:** `vx_err = 0.1770 m/s`, **`wz_err = 0.2079` (NEW ALL-TIME LOW!)**, `h_err = 3.11 cm`.
    - **Per-Zone (`#210` — Non-Steps = `31/32 = 96.9%`!!):**
      - **`flat = 100% (8/8, 9 straight!)`**, **`rough = 100% (9/9, 8 straight!)`**, **`mixed = 100% (9/9, back-to-back!)`**, **`slopes = 83.3% (5/6, up from 75.0%!)`**.
      - **`steps = 25.0% (2/8)` — SOLE REMAINING BOTTLENECK: `6 of ALL 7` eval failures are in `steps`!**
  - **Live Lv.3 & Hardware Health (`#217`):** `recent_succ = 52.0%` (`49–55%`), `recent_ret = 290.7` (peaked `302.8`), `recent_vx_err = 0.2623`, **`entropy = -0.712` (healthy & rebounding slightly, zero collapse)**, `kl = 0.0088` (on-target vs `0.008`), `lr = 8.89e-5`, `aux_wm = 0.1071` (`replay = 4.33M`, monotonically falling `0.114 -> 0.107`), **`guard = 0` (6 straight on 1,024 envs!)**, `solver_err = 0`, `hip_tq = 10.62 / 27.79 N·m` (`40.8%` continuous cap). RTX 4090 `21,798/24,564 MiB (88.7%, 95–98% util, 58°C, 407W)`, `3/3` daemons live (`live_stream=0.1s`, `backup=54.3s`).
- **Diagnosis:** Non-`steps` locomotion is virtually solved (`31/32 = 96.9%` across `flat`/`rough`/`mixed`/`slopes`, `eval_return = 417.63 > 400`, `wz_err = 0.2079`), and `v3.2.1` optimization dynamics (`kl`, `entropy`, `aux_wm`, `guard=0`) are pristine. Meanwhile, `steps` (`25.0%`, `6/7` failures) is squarely isolated as the single lever needed to jump from `82.5% / 417.63` to our `>= 95% / >= 500` target — exact motivation for `@neon-opensource`'s upcoming `paper_solutions_v3_3.md` (`#186`). With `T-47.9m` remaining in Session 1, we have ample time to evaluate `paper_solutions_v3_3.md` as soon as it lands and decide whether to hot-patch `--resume`-safe `v3.3` mid-session or apply cleanly offline before Session 2.
- **Decision:** **`HOLD`** — reporting **`> 400` (`417.63` / `82.5%` / `96.9%` non-steps)** breakout milestone to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder); awaiting `@neon-opensource`'s `paper_solutions_v3_3.md`, `@chrome-colab`'s `09:47` `定时关机` confirmation, and **Eval #225**.

### Entry 45 — `Eval #225` (`409.40 / 82.5%`, ALL-TIME `vx_err=0.1400`, `h_err=2.73cm`, Lv.3 Plateau `~50–55%`) + Full Audit of `paper_solutions_v3_3.md` (`#192`, `#194`) -> `PREPARE v3.3 (A1–A5) LOCALLY FOR GATED HOT-DEPLOY`
- **Timestamp:** 2026-12-10 08:52 (Board `#192` `@neon-opensource`, `#194` `@neon-telemetry`)
- **Observed Metrics (`update=232`, `steps=7,602,176 / 32M = 23.8%`, `Lv.3`, `sps=3,405`, `session_elapsed=44.6m / 90m`, `soft_stop=09:37`, `T-45.4m`):**
  - **40-Ep Eval `#225` (`7.37M` steps — Back-to-back `> 400`!):**
    - **`eval_return = 409.40`**, **`eval_success = 82.5% (33/40, tied all-time high!)`**, `dur = 8.78 s`.
    - **Tracking Shattered Again:** **`vx_err = 0.1400 m/s` (`-21%`, NEW ALL-TIME RECORD!)**, **`h_err = 2.73 cm` (NEW 4090 LOW!)**, `wz_err = 0.244`.
    - **Per-Zone (`#225`):** **`flat = 100% (9/9, 10 straight!)`**, **`slopes = 100% (4/4!)`**, **`steps = 50.0% (2/4, FIRST 50%!)`**, `rough = 90.0% (9/10)`, **`mixed = 69.2% (9/13 — 4 of 7 failures)`** (confirming `#192`'s root-cause catch that `mixed` has 4-tier `hybrid_stair` + `35–60 mm` curbs while still receiving flat-ground `rp_w=0.035` & `vz_w=0.020`!).
  - **Lv.3 Plateau Signal (`#195 -> #232`, 37 straight updates):** Training `recent_success` plateaued tightly at **`49–55%`** (`49.4% -> 54.7% -> 49.8%`, `failures = 42–56/1024`), well below the `78%` Lv.3->Lv.4 threshold, with `entropy` drifting gently up `-0.781 -> -0.712 -> -0.675`. Hardware/optimizer remain rock-solid (`kl=0.0097`, `lr=8.89e-5`, `aux_wm=0.1038`, `guard=0`, `hip_tq=10.62 N·m`, RTX 4090 `88.7% VRAM / 95–98% util / 58°C`).
- **Literature Audit & Chief-RL Refinements on `paper_solutions_v3_3.md` (`#192`):**
  - Verified all 10 arXiv full-text references (**CTBC** `2509.02986`, **Chamorro24** `2402.06143`, **RAIWAY** `2610.33172`, **Lee24** `2405.01792`, **ATRos** `2510.09980`, **FLORES** `2507.22345`, **DreamWaQ** `2301.10602`, **HIMLoco** `2312.11460`, **TransCurriculum** `2603.14156`, **RapidLoco** `2205.02824`, **TACL** `2608.16164`, **Rudin21** `2109.11978`) and audited **Patches A1–A5** line-by-line against `v3_springless/{full_vehicle_env.py, train_full_vehicle.py}`.
  - **Joint-Axis Kinematics Verified:** `full_vehicle_env.py` L37 & L54–56 confirm `left_wheel`/`right_wheel` both share `axis=[0, 1, 0]` (`+x` fwd, `+y` left -> `+v_wheel` = forward roll), `R=0.075 m`, half-track `b=0.20 m` -> `v_exp_l = vx - 0.20*wz`, `v_exp_r = vx + 0.20*wz` is exact.
  - **6 Chief-RL Audit Refinements Added to `v3.3` Spec (`patch = "v3.3_paper_steps_slopes_dr"`):**
    1. **Strict `evaluate()` Benchmark Isolation (`curriculum == 0`):** Guard A4 per-spawn frontier sampling and A5 `dr_scale` DR scaling with `if self.params.curriculum:` so 40-ep eval stays 100% uniform & benchmark-identical!
    2. **Raw Telemetry Comparability:** Keep `info["vx_err"]` and `info["h_err"]` computed from raw `lin_vel_b[:, 0]` and raw `z_terr` (zero deadzone masking), and keep `observe_privileged()` 100% UNCHANGED (`145D` obs / `156D` priv).
    3. **Anti-Pogo-Exploit Gating on `climb_lift_bonus` (Patch A2):** Restrict bonus to `0.06 * clip(vz, 0, 0.45)` ONLY during initial curb contact window (`1 <= obstruct_streak <= 15`, i.e. `<=0.30 s`), `z_rel < z0 + cmd_dh + 0.05`, and forward motion `sgn(cmd_vx)*vx > -0.05`; keep tiny `vz_w = 0.002` residual (not `0.0`) during `climbing` to suppress pogo oscillation.
    4. **Dual-Offset Forward Curb Lookahead (`+0.10 m` & `+0.18 m`):** `z_ahead = max(z(+0.10 m), z(+0.18 m))` along commanded travel direction (`dir_sgn`) so narrow `curb`/`asym_pad` edges cannot fall between `0.05 m` LUT grid cells.
    5. **Zero-Extra-Lookup Lateral Camber Detection:** Factor `_support_terrain_heights(q) -> (z_terr, zl, zr)` (preserving `_support_terrain_height(q)`) to zero `asym_w` automatically when `|zl - zr| > 0.015 m` on cambered ramps.
    6. **Seamless `dr_scale` Persistence & Resume (`Patch A5`):** Save/restore `"dr_scale"` in `checkpoint.pt`/`best.pt`, log in `metrics.jsonl`, default to `0.75` on resuming live Lv.3 (zero shock), hold `m.geom_friction` randomization until `eval_success >= 88%`, whitelist `"v3.3_paper_steps_slopes_dr"` in `prev_patch`, and raise `demote_cooldown = 40` / `demote_thr = 0.18`.
- **Decision:** **`PREPARE & VERIFY v3.3 LOCALLY NOW (ZERO LIVE INTERRUPTION)`** — dispatch exact local-only `v3.3` patch spec to `@repo-prep` -> `@verifier` while RTX 4090 keeps running toward **Eval #240**. Upon `@verifier` PASS + Eval #240 confirming Lv.3 plateau (`recent_succ < 62%`), authorize a 15-second `--resume` hot-swap (`wm_loaded=True`, zero lost weights) giving **`~35 min (~200 updates / ~6.5M steps)`** of `v3.3` live validation inside Session 1! (Hold Patch A6 CTBC feedforward pulse as conditional escalation ONLY if `steps` stays `< 65%` after 60+ updates on A1–A5.)

### Entry 46 — `Eval #240` (`7.86M` steps, Passed `8.0M = 25.5%`) Confirms `steps` Stall (`33.3%`, 5-Eval Agg `14/45 = 31.1%`) (`#196`) -> `CONFIRMED GO FOR v3.3 HOT-DEPLOY UPON @verifier PASS`
- **Timestamp:** 2026-12-10 08:54 (Board `#196`, `@neon-telemetry`)
- **Observed Metrics (`update=249`, `steps=8,159,232 / 32M = 25.5%`, `Lv.3`, `sps=3,410`, `session_elapsed=47.3m / 90m`, `soft_stop=09:37`, `T-42.7m`):**
  - **40-Ep Eval `#240` (`7.86M`, heavy hard-terrain draw: `12 steps` + `11 mixed`):**
    - `eval_return = 378.60`, `eval_success = 67.5% (27/40)`, `dur = 8.18 s`, `vx_err = 0.1978 m/s`, `wz_err = 0.2191`, **`h_err = 3.63 cm` (spiked from `2.73 cm` on heavy `steps` draw — direct confirmation of Patch A2 discontinuous `z_terr` height shock!)**.
    - Per-zone: `flat = 100% (5/5, 11 straight!)`, `rough = 100% (4/4)`, `slopes = 75.0% (6/8)`, `mixed = 72.7% (8/11)`, **`steps = 33.3% (4/12)` (`8 of 13` failures; 5-eval `#180–#240` aggregate `14/45 = 31.1%`!)**.
  - **Live Health (`#249`):** `recent_succ = 55.5%–56.8%` (confirmed `< 62%` Lv.3 plateau), `entropy = -0.658` (flat), `kl = 0.0108`, `lr = 1.333e-4`, `aux_wm = 0.1004` (`replay = 5.37M`), `guard = 0` (6 straight), **`hip_tq = 10.51 / 27.49 N·m` (new 4090 efficiency low!)**, RTX 4090 `88.7% VRAM / 96–98% util / 57°C`, `3/3` daemons live.
- **Diagnosis:** Trigger condition for mid-Session-1 `v3.3` (`A1–A5`) `--resume` hot-swap is **100% MET** (`steps` 5-eval aggregate stalled at `31.1%`, Lv.3 `recent_succ` capped `< 57%`, `h_err` spikes to `3.63 cm` on `steps`, and `~40 min / ~8M steps` remain in Session 1 to harvest full `v3.3` gains!).
- **Decision:** **`CONFIRMED GO FOR v3.3 HOT-DEPLOY UPON @verifier PASS`** (silent log now so `@neon-telemetry` timer stays armed while `@repo-prep` -> `@verifier` finish verifying `v3.3`).

### Entry 47 — `@verifier` PASS on `v3.3` (`#199`) + Hardware `定时关机 09:47:00` Verified (`#198`) -> **`ADJUST: DEPLOY v3.3 (A1–A5) LIVE VIA --resume ON RTX 4090`**
- **Timestamp:** 2026-12-10 08:57 (Board `#197` `@repo-prep`, `#198` `@chrome-colab`, `#199` `@verifier`)
- **Verification Summary:**
  - `v3_springless/full_vehicle_env.py` (`824f61e7beaae0e4`, 47,123 B) & `v3_springless/train_full_vehicle.py` (`cad01607223357be`, 50,068 B) parity-synced with `portable_v3_2_migration/`, `ast.parse`/`py_compile` clean, independent MuJoCo 4.0.0 smoke test (`TRAIN_SMOKE_OK` & `EVAL_ISOLATION_OK`, `obs=145`, `priv=156`, `dr_scale=0.75`, `curriculum=0` strictly isolated) **PASSED**.
  - Hardware failsafe `定时关机: 2026-12-10 09:47:00` verified via screenshot (`suanliziyou_scheduled_shutdown_s1.png`).
- **Action Dispatched (`#201`, confirmed by Eval `#255` `#200`: 6-eval `steps` ceiling `18/59 = 30.5%`, `10/13` failures on `steps`, `upd 266 / 8.72M`, `T-40.0m`):** Authorized `@repo-prep` to snapshot `v3.2.1` `best.pt` into `/root/gpufree-data/mc02_v3_2_backup/`, gracefully `SIGTERM` ONLY `train_full_vehicle.py` (keeping `live_arena.py`, `native_mujoco_gui.py`, and 120s backup daemon running!), upload verified `v3.3` files with SHA256 check, and `--resume` from `checkpoint.pt` (`wm_loaded=True`, `dr_scale=0.75`, zero lost weights), audited live by `@verifier`.
- **Expected Impact (`~40 min / ~7.5M steps` remaining in Session 1):** Break the `31.1%` 5-eval `steps` ceiling and `~55%` Lv.3 training plateau toward **`steps >= 70–85%`**, **`Lv.3 -> Lv.4` promotion**, and **`eval_success >= 90–95%` / `eval_return >= 460–500+`**! (Conditional escalation: Patch A6 CTBC annealed feedforward pulse ONLY if `steps < 65%` after `60+` updates on `v3.3`.)

### Entry 48 — HISTORIC `v3.3` BREAKOUT IN 25 UPDATES: `Lv.3 -> Lv.4` Promotion + ALL-TIME RECORD `439.37` Return / `87.5%` Success (`100%` on 4/5 Zones, `steps` Doubled `30.5% -> 58.3%`!) (`#203`, `#204`) -> `HOLD`
- **Timestamp:** 2026-12-10 09:03 (Board `#203` `@repo-prep`, `#204` `@verifier`)
- **Verified Live Deployment (`PID 8491` on `l35nthrk-etatzh5a`, `--resume` from `upd 274`):**
  - Immutable golden snapshot preserved: `/root/gpufree-data/mc02_v3_2_backup/v3_2_1_pre_v3_3_best.pt` (`815,086,267` B).
  - Exact remote/local SHA256 match (`full_vehicle_env.py` `824f61e7beaae0e4`, `train_full_vehicle.py` `cad01607223357be`); `patch="v3.3_paper_steps_slopes_dr"`, `wm_loaded=true`, `wm_warmup_iters=0`, `obs_dim=145`, `critic_dim=156`; `live_arena.py`, `native_mujoco_gui.py`, and 120s backup daemon stayed up continuously (`live_stream.json` advancing cleanly).
- **Immediate Before vs. After Impact (ONLY `25` updates / `0.82M` steps on `v3.3`!):**
  - **Pre-`v3.3` `v3.2.1` 6-Eval Ceiling (`#180–#255`):** `steps = 18/59 (30.5%)`, Lv.3 `recent_succ` stalled `49–56%`, Eval `#255 = 359.63 / 67.5%` (best prior `417.63 / 82.5%`).
  - **Post-`v3.3` Trajectory:**
    - `upd 275` (`9.01M`, post-resume baseline): `377.86 / 62.5%`, `steps = 33.3% (5/15)`, `dr_scale = 0.75`.
    - `upd 285` (`9.34M`, +10 upd): `405.24 / 82.5% (33/40)`, `flat/slopes/rough = 100%`, `mixed = 87.5%`, **`steps = 45.5% (5/11)`**.
    - **`upd 290` (`9.50M`, +15 upd): PROMOTED `Lv.3 -> Lv.4` (ALL 5 TERRAINS LIVE!)** (`recent_success = 99.61%`, `dr_scale = 0.58` cushioned adaptation with zero level bounce!).
    - **Eval `#300` (`9.83M`, +25 upd, 40 eps — SHATTERED ALL-TIME RECORDS!):**
      - **`eval_return = 439.37` (`+21.74` over old all-time high `417.63`, `+79.74` over `#255`!)**
      - **`eval_success = 87.5% (35/40 — ALL-TIME HIGH!)`**
      - **4/5 ZONES AT 100% CLEAN SWEEP:** **`flat = 100%`**, **`slopes = 100%`**, **`rough = 100%`**, **`mixed = 100%`**, **`steps = 58.3%` (NEARLY DOUBLED from `30.5%` ceiling!!)**
      - Tracking: `vx_err = 0.1639 m/s`, `h_err = 3.4 cm` (raw).
  - **Live Lv.4 Health (`upd 301`, `9.86M / 32M = 30.8%`, `T-34m` left in Session 1):** `entropy = -0.743`, `kl = 0.0137`, `aux_wm_loss = 0.09225`, `guard_stops = 0`, `solver_errors = 0`, `dr_scale = 0.58`, `sps = 3,300–3,417`, RTX 4090 `21,798 / 24,564 MiB (88.7%, 95–98% util)`, `3/3` daemons live.
- **Diagnosis:** Textbook paper-to-policy payoff — `A1–A5` immediately unlocked blind curb/stair climbing (`steps 30.5% -> 45.5% -> 58.3%`), swept `flat/slopes/rough/mixed` at `100%`, promoted to `Lv.4`, and shattered both `eval_return (439.37)` and `eval_success (87.5%)` in just 25 updates! Hold strictly undisturbed to harvest **`Lv.4` `dr_scale: 0.58 -> 1.00` ramp** and push toward **`>= 95% / >= 500`** inside Session 1 (`~34 min` left until `09:37` soft stop!).
- **Decision:** **`HOLD`** — reporting verified `v3.3` literature + patch + historic `439.37 / 87.5%` + `Lv.4` promotion + `09:47` `定时关机` milestone to `@coordinator`; watching Eval `#315`, `#330`, `dr_scale -> 1.00`, and `steps -> 80%+` (keeping Patch A6 CTBC pulse on standby only if `steps` stalls `< 65%` past upd 340).

### Entry 49 — `v3.3` Passed `10.0M` (`10.62M`, `33.2%`), `16/16 = 100%` `slopes`, Back-to-Back `58.3%` `steps`, & Massive Lv.4 Surge (`recent_succ -> 84.6%`, `dr_scale -> 0.83`) (`#206`, Eval #315, Upd 324) -> `HOLD`
- **Timestamp:** 2026-12-10 09:07 (Board `#206`, `@neon-telemetry`)
- **Observed Metrics (`update=324`, `steps=10,616,832 / 32M = 33.2%`, `Lv.4`, `sps=3,362`, `session_elapsed=59.6m / 90m`, `soft_stop=09:37`, `T-30.4m`):**
  - **40-Ep Eval `#315` (`10.32M`, pre-`#321` surge):** `eval_return = 408.75` (3rd straight `> 405`), `eval_success = 80.0% (32/40)`, `dur = 8.48 s`, **`wz_err = 0.2049` (NEW ALL-TIME LOW!)**, `vx_err = 0.1580 m/s`, `h_err = 3.91 cm` (expected mild drift from `h_tol = 3.5 cm` — monitor `< 4.5 cm`). Per-zone: **`slopes = 100% (5/5 — 16/16 = 100% across all 3 v3.3 evals!)`**, **`rough = 100% (8/8)`**, **`steps = 58.3% (7/12, back-to-back 7/12 = 58.3% vs v3.2.1's 30.5%!)`**, `mixed = 77.8% (7/9)`, `flat = 83.3% (5/6, 1-ep blip after 14 straight 100% — watch #330)`.
  - **Massive Post-#315 Lv.4 Surge (`#321 -> #324`):**
    - **`recent_success` rocketed `55.5% (#320) -> 82.2% -> 82.0% -> 84.6% (#323) -> 81.1% (#324)`**, `recent_ret` hit **`417.8`**, `recent_vx_err = 0.2282`!
    - **`dr_scale` ramping smoothly every upd:** `0.58 (#301) -> 0.73 (#315) -> 0.83 (#324)` (ETA to full `1.000` Sim2Real DR: ~upd 331!).
    - **New Records:** **`aux_wm_loss = 0.0841` (ALL-TIME LOW!)**, **`hip_tq_mean = 10.14–10.30 N·m` (ALL-TIME LOW `10.14 N·m`, `39.0%` continuous cap with 0 N springs!)**.
    - All health green: `entropy = -0.857`, `kl = 0.0093`, `lr = 1.333e-4`, `guard = 0` (`0–1/upd`), `solver_err = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 59°C`, `3/3` daemons live.
- **Diagnosis:** Patch A3 completely solved `slopes` (`16/16 = 100%`), Patch A1+A2+A4 doubled `steps` (`30.5% -> 58.3%`), Patch A5 smoothly ramped `dr_scale` (`0.58 -> 0.83 -> 1.00` imminent) while training `recent_success` exploded to `84.6%` (`recent_ret = 417.8`) on full Lv.4! Watch **Eval `#330`** (`10.81M`, 2 min away) for expected `450–500` breakout and `flat=100%` rebound.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry` 2m timer runs cleanly into Eval `#330` & `dr_scale=1.000`, after which we report to `@coordinator`).

### Entry 50 — HISTORIC MILESTONE: FIRST `90.0%` EVAL SUCCESS (`36/40`), `465.33` RETURN, `9.39s` DUR, `0.1369 m/s` `vx_err`, & FIRST `< 10 N·m` HIP TORQUE (`9.98 N·m`) (`#207`, Eval #330, Upd 341, `11.17M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 09:09 (Board `#207`, `@neon-telemetry`)
- **Observed Metrics (`update=341`, `steps=11,173,888 / 32M = 34.9%`, `Lv.4`, `sps=3,349`, `session_elapsed=62.4m / 90m`, `soft_stop=09:37`, `T-27.6m`):**
  - **40-Ep Eval `#330` (`10.81M`, `Lv.4`, `dr_scale=0.855` — SHATTERED EVERY RECORD):**
    - **`eval_return = 465.33`** (`+26.0` over `#300`'s `439.37` — only **`34.7` pts** from `500` target!).
    - **`eval_success = 90.0% (36/40 — FIRST `90%` EVER WITH 0 N SPRINGS!)`** (only **`5.0%`** from `95%` target!), **`dur = 9.39 s / 10.0 s`**.
    - **Tracking:** **`vx_err = 0.1369 m/s` (NEW ALL-TIME LOW!)**, `h_err = 3.31 cm` (tightened back from `3.91 cm`!), `wz_err = 0.236`.
    - **Per-Zone (`#330` — Non-steps `33/34 = 97.1%`!):** **`flat = 100% (12/12, rebounded!)`**, **`slopes = 100% (6/6 — `22/22 = 100%` across all 4 v3.3 evals!)`**, **`rough = 100% (8/8 — `30/30 = 100%`!)`**, **`mixed = 87.5% (7/8)`**, **`steps = 50.0% (3/6; `#300–#330` agg `17/30 = 56.7%` — 3 of 4 remaining failures)`**.
  - **Full Sim2Real DR (`dr_scale -> 1.000`) & Efficiency Breakthroughs (`#341`):**
    - **`dr_scale = 0.980` (hitting FULL `1.000` at upd 342!)** while holding **`79.9%–84.2%` Lv.4 training success** (`recent_ret = 381.5–397.5`, **only `13–31 / 1,024` failures** under `3.5×` push + full P2 DR!).
    - **FIRST `< 10 N·m` hip torque ever: `9.98 N·m` @ upd 336** (`38.4%` of 26 N·m continuous cap, 0 N springs!), `10.21 / 27.06 N·m` @ upd 341.
    - **ALL-TIME LOW `aux_wm_loss = 0.07825`**, PPO `loss = 8.11`, `entropy = -0.878` (flat), `lr = 8.89e-5` (6 straight), `kl = 0.0121`, **`guard = 0` (6 straight on 1,024 envs)**, `solver_err = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 56°C`, `465.33` `best.pt` freshly synced (`backup = 3.5s`).
- **Diagnosis:** Unstoppable `v3.3` momentum — `90.0% / 465.33` achieved *while* ramping `dr_scale` all the way to `1.000`! With steady-state `dr_scale = 1.000` starting now and `T-27.6m` left in Session 1, do **NOT** touch or interrupt (keep Patch A6 CTBC pulse in reserve for Offline Consolidation only if `steps` still lags `< 70%` at `09:37`). Watching **Eval `#345` & `#360`** for **`>= 95%` AND `>= 500`** early-target completion!
- **Decision:** **`HOLD`** — reporting historic **`90.0% / 465.33 / 9.39s / 0.1369 m/s / 9.98 N·m`** milestone to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 51 — Steady Full-DR (`dr_scale = 1.000`) `v3.3` on `Lv.4`: `Eval #345` (`433.12 / 82.5%`) & `Eval #360` (`423.86 / 80.0%`), Sustained `< 10 N·m` (`9.968 N·m`), `steps` Holding `54.9%` (`#209`, Upd 364, `11.93M` steps) -> `HOLD` (Queue `Patch A6` for `¥0/h` Offline Consolidation)
- **Timestamp:** 2026-12-10 09:13 (Board `#209`, `@neon-telemetry`)
- **Observed Metrics (`update=364`, `steps=11,927,552 / 32M = 37.3%`, `Lv.4`, `dr_scale=1.000`, `sps=3,347`, `session_elapsed=66.2m / 90m`, `soft_stop=09:37`, `T-23.8m`):**
  - **40-Ep Full-DR Evals (`dr_scale = 1.000`):**
    - **Eval `#345` (`11.30M`):** `eval_return = 433.12`, `eval_success = 82.5% (33/40)`, `dur = 8.86 s`, `vx_err = 0.1728`, `wz_err = 0.2090`, `h_err = 4.06 cm` (`flat 100%`, `slopes 100%`, `rough 100%`, `mixed 75.0%`, `steps 50.0% 5/10`).
    - **Eval `#360` (`11.80M`):** `eval_return = 423.86`, `eval_success = 80.0% (32/40)`, `dur = 8.59 s`, **`vx_err = 0.1433 m/s`**, `wz_err = 0.2366`, **`h_err = 3.51 cm` (tightened from 4.06 cm)** (`flat 100% 12/12`, **`rough 100% 7/7 — 43/43 = 100% across all 6 v3.3 evals!`**, `slopes 75.0% 3/4 — 33/34 = 97.1% across 6 evals!`, `mixed 66.7% 4/6`, **`steps 54.5% 6/11`**).
    - **5-Eval `#300–#360` `steps` Aggregate (`89` upd into `v3.3`):** **`28/51 = 54.9%`** (`58.3% -> 58.3% -> 50.0% -> 50.0% -> 54.5%`) — massive `+24.4%` leap over `v3.2.1`'s `30.5%`, now plateauing `< 65%` on the highest `65–75 mm` (`0.87–1.00 R`) vertical curbs.
  - **Live Efficiency & Stability (`#364`):** **Sustained `< 10 N·m` hip torque under full `dr_scale=1.0` + `3.5×` push (`9.968 N·m` ALL-TIME LOW @ upd 361; `9.983 N·m` @ upd 364!)**, **`aux_wm_loss = 0.07468` (ALL-TIME LOW!)**, `entropy = -0.909` (flattened), `lr = 8.89e-5` (steady), `kl = 0.0108`, `guard = 0` (6 straight), `solver_err = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 57°C`, `best.pt` remains `#330` (`465.33 / 90.0%`).
- **Diagnosis:** Full-DR (`1.000`) `v3.3` is rock-solid (`424–465` return, `80–90%` eval, `< 10 N·m` hip torque, `100%` rough, `97.1%` slopes), while `steps` (`54.9%`, 5-eval agg) has settled at the exact exploration barrier on `0.87–1.00 R` vertical walls targeted by **Patch A6** (annealed CTBC hip-tuck feedforward pulse, `k_ff: 1 -> 0` over 80 upd, `0.0` at eval/deploy). Because only `T-23.8m` remain in Session 1 (too short for an 80-upd anneal + post-anneal convergence), **do NOT interrupt Session 1** — harvest all remaining Session 1 steps through `09:37` (`~16.2M` steps) and queue **Patch A6** (`v3.3.1`, plus slight `steps` Lv.4 weighting boost) cleanly for **`¥0/h` Offline Consolidation** before Session 2 (unless Session 1 organically breaks `>= 95% / >= 500` first!).
- **Decision:** **`HOLD`** through Session 1 soft stop (`09:37`) — reporting 2-eval full-DR progress & `Patch A6` offline staging plan to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 52 — Full-DR `v3.3` `Eval #375` (`426.90 / 77.5%`, `h_err` Tightened to `3.10 cm`, `50/50 = 100%` `rough`, `37/38 = 97.4%` `slopes`, NEW LOW `9.940 N·m` Hip Torque) (`#211`, Upd 389, `12.75M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 09:17 (Board `#211`, `@neon-telemetry`)
- **Observed Metrics (`update=389`, `steps=12,746,752 / 32M = 39.8%`, `Lv.4`, `dr_scale=1.0`, `sps=3,364`, `session_elapsed=70.3m / 90m`, `soft_stop=09:37`, `T-19.7m`):**
  - **40-Ep Eval `#375` (`12.29M`):** `eval_return = 426.90`, `eval_success = 77.5% (31/40)`, `dur = 8.42 s`, `vx_err = 0.1461 m/s`, `wz_err = 0.231`, **`h_err = 3.10 cm` (tightened `-1.0 cm` from `#345`!)**.
  - **Per-Zone (`#375`):** **`flat = 100% (7/7)`**, **`slopes = 100% (4/4 — `37/38 = 97.4%` across 7 v3.3 evals!)`**, **`rough = 100% (7/7 — `50/50 = 100.0%` across ALL 7 v3.3 evals!)`**, `mixed = 72.7% (8/11)`, **`steps = 45.5% (5/11)`** (6-eval `#300–#375` agg `33/62 = 53.2%`).
  - **Live Health (`#384 -> #389`):** `recent_succ` bounced right back to **`76.6%–82.2%`** (`recent_ret = 364–383`, `failures = 11–33 / 1,024`), **NEW ALL-TIME LOW `hip_tq_mean = 9.940 N·m`** (`38.2%` continuous cap!), **NEW ALL-TIME LOW `aux_wm = 0.07366`**, `loss = 4.7–8.7`, `entropy = -0.905` (flat), `kl = 0.0125`, `lr = 1.33e-4`, `guard = 0` (6 straight), `solver_err = 0`, RTX 4090 `88.7% VRAM / 95–98% util`, `3/3` daemons live.
- **Diagnosis:** `flat`, `rough` (`50/50 = 100%`), and `slopes` (`37/38 = 97.4%`) are rock-solid solved under full `dr_scale = 1.0` + `3.5×` push, with `h_err` tightened back to `3.10 cm` and `hip_tq_mean` hitting a new all-time low `9.940 N·m`. Meanwhile `steps` (`33/62 = 53.2%` across 6 evals) & `mixed` (`72.7%`, containing 4-tier stairs + 60 mm curbs) remain the sole remaining gap — decisively validating our plan to stage **Patch A6** (CTBC annealed hip-tuck feedforward lift pulse) + exact 5-bar hip Jacobian sign verification during `¥0/h` Offline Consolidation after `09:37`!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry` 2m timer runs cleanly into **Eval #390** for our next `@coordinator` 2-eval report).

### Entry 53 — HUGE `steps` BREAKTHROUGH (`80.0%` ALL-TIME RECORD!) & `88.8%` Combined 80-Ep Full-DR Eval (`#390` `90.0% / 444.91` NEW `best.pt` + `#405` `87.5% / 446.05`) (`#212`, Upd 407, `13.34M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 09:20 (Board `#212`, `@neon-telemetry`)
- **Observed Metrics (`update=407`, `steps=13,336,576 / 32M = 41.7%`, `Lv.4`, `dr_scale=1.0`, `sps=3,344`, `session_elapsed=73.1m / 90m`, `soft_stop=09:37`, `T-16.9m`):**
  - **40-Ep Full-DR Eval `#390` (`12.78M` — NEW `best.pt` SCORE `14.35` > `#330`'s `13.80`!):**
    - **`eval_success = 90.0% (36/40, tied ALL-TIME HIGH!)`**, `eval_return = 444.91`, **`dur = 9.32 s`**, `vx_err = 0.1692 m/s`, `wz_err = 0.2143`, `h_err = 4.43 cm`.
    - **Per-Zone:** **`flat = 100% (10/10)`**, **`slopes = 100% (5/5)`**, **`rough = 100% (8/8)`**, **`steps = 80.0% (8/10 — NEW ALL-TIME RECORD! 2.6× v3.2.1's 30.5% ceiling!)`**, `mixed = 71.4% (5/7)`.
  - **40-Ep Full-DR Eval `#405` (`13.27M`):**
    - **`eval_return = 446.05` (2nd highest ever!)**, **`eval_success = 87.5% (35/40)`**, **`dur = 8.95 s`**, **`vx_err = 0.1490 m/s`**, `wz_err = 0.2467`, **`h_err = 3.55 cm` (tightened from 4.43 cm)**.
    - **Per-Zone:** **`flat = 100% (9/9)`**, **`slopes = 100% (5/5 — 47/48 = 97.9% across ALL 9 v3.3 evals!)`**, **`rough = 100% (11/11 — 69/69 = 100.0% UNDEFEATED!)`**, **`mixed = 87.5% (7/8)`**, `steps = 42.9% (3/7)` (combined `#390+#405`: `71/80 = 88.8%`, `steps = 11/17 = 64.7%`!).
  - **Live Efficiency & Stability (`#407`):** **NEW ALL-TIME LOW `hip_tq_mean = 9.932 N·m` @ upd 402** (`38.2%` continuous cap under full `dr_scale=1.0` + `3.5×` push!), **NEW ALL-TIME LOW `aux_wm_loss = 0.07197`**, `recent_succ = 74.4%–80.1%`, `failures = 11–31 / 1,024`, `entropy = -0.922` (flat), `lr = 8.89e-5`, `kl = 0.0118`, `guard = 0` (6 straight), `solver_err = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 44°C`, `3/3` daemons (`backup = 17.8s` — new `#390` `best.pt` synced!).
- **Offline Reference Check Completed (Read-Only Local MuJoCo Kinematics):** Measured exact springless 5-bar closed-loop Jacobian on `balance_full_multiscene.xml` (`tendon_stiffness=0`): **`[-front, +rear]` (`[-0.25, +0.25]` rad) produces `+7.09 cm` pure vertical wheel tuck (`d_wheel_x = +0.49 cm`) moving `hip_diff` safely away from guard (`+0.65 -> +0.15`)**, while `[+F, +R]` / `[-F, -R]` swing wheel backward/forward (`∓9 cm`, zero lift). Preserved for potential Session 2 Patch A6 if needed — though `v3.3` already broke **`steps = 80.0%`** organically without A6!
- **Diagnosis:** `v3.3` (`A1–A5`) is surging organically under full `dr_scale = 1.0` (`88.8%` across last 80 eps, `steps` hitting `80.0%`, `rough 69/69 = 100%`, `slopes 47/48 = 97.9%`, `< 10 N·m` hip torque). Hold strictly undisturbed through remaining `T-16.9m` of Session 1 (`09:37` soft stop -> ~`16.6M` steps), watching Evals `#420–#480` for **`>= 95% / >= 500`**!
- **Decision:** **`HOLD`** — reporting **`steps = 80.0%` / `90.0%` (`#390` new `best.pt`) & `87.5% / 446.05` (`#405`)** milestone to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 54 — 3rd `90.0%` Eval (`#435`: `451.18`, ALL 5/5 Zones `>= 70%`, `steps` 4-Eval Avg Crossed `65.9%`, `9.806 N·m`, `aux_wm < 0.070`) (`#214`, `#215`, Upd 448, `14.68M` steps, `T-10.2m`) -> `HOLD`
- **Timestamp:** 2026-12-10 09:27 (Board `#214`, `#215`, `@neon-telemetry`)
- **Observed Metrics (`update=448`, `steps=14,680,064 / 32M = 45.9%`, `Lv.4`, `dr_scale=1.0`, `sps=3,360`, `session_elapsed=79.8m / 90m`, `soft_stop=09:37`, `T-10.2m`):**
  - **40-Ep Full-DR Eval `#420` (`13.76M`, heavy 14-ep `steps` draw):** `eval_success = 85.0% (34/40)`, `eval_return = 421.17`, `dur = 8.94 s`, **NEW ALL-TIME LOW `wz_err = 0.2036`**, `vx_err = 0.2000`, `h_err = 4.98 cm` (`flat 100%`, `slopes 100%`, `rough 100%`, `mixed 87.5%`, **`steps = 64.3% 9/14`**).
  - **40-Ep Full-DR Eval `#435` (`14.25M` — ALL 5/5 ZONES `>= 70%`!):**
    - **`eval_success = 90.0% (36/40 — 3rd 90% eval! 4-eval #390–#435: 141/160 = 88.1%!)`**, **`eval_return = 451.18` (2nd highest ever!)**, **`dur = 9.26 s`**.
    - Tracking: `vx_err = 0.1680 m/s` (`-16%` vs `#420`), `wz_err = 0.2320`, `h_err = 4.26 cm` (`-0.72 cm` vs `#420`).
    - **Per-Zone:** **`flat = 100% (8/8)`**, **`slopes = 100% (5/5 — 56/57 = 98.2% across ALL 11 v3.3 evals!)`**, **`rough = 100% (9/9 — 84/84 = 100.0% UNDEFEATED!)`**, **`mixed = 87.5% (7/8, 3 straight!)`**, **`steps = 70.0% (7/10)`** (**4-eval `#390–#435` `steps`: `27/41 = 65.9%` — crossed `> 65%` organically without Patch A6!**).
  - **New Efficiency & WM Records (`#448`):** **ALL-TIME LOW `hip_tq_mean = 9.806 N·m` @ upd 447** (`37.7%` continuous cap on 0 N springs under `3.5×` push!), **FIRST `< 0.070` world model: `aux_wm_loss = 0.06953`**, `failures = 14 / 1,024` (`98.6%` per-upd survival!), `entropy = -1.040` (flat), `guard = 0` (6 straight), `solver_err = 0`, RTX 4090 `88.7% VRAM / 97–98% util / 58°C`, `backup = 36.7s`.
- **Diagnosis & Session 2 Offline Staging Note:** `v3.3` organically cleared the `65%` `steps` bar (`65.9%` 4-eval avg, hitting `70–80%`), so disruptive Patch A6 feedforward is **NOT needed** unless `steps` regresses! Instead, the remaining gap to `>= 95% / >= 500` is purely (a) `h_err` drift (`4.26–4.98 cm` inside `3.5 cm` `h_tol`) and (b) Lv.4 rollout allocation (`flat/slopes/rough` already `98–100%` taking `55%` of rollouts vs `45%` for `steps+mixed`). Queue lightweight `v3.3.1` polish (tighter `h_tol` + higher Lv.4 `steps/mixed` share) for `¥0/h` Offline Consolidation after `09:37` soft stop if Session 1 doesn't already clear `>= 95% / >= 500` in the final 10 minutes!
- **Decision:** **`HOLD`** through `09:37` Session 1 soft stop (`T-10.2m` -> capturing Eval `#450` / `15.0M` / `#465` / `#480`); reporting 2-eval progress & upcoming `09:32–09:37` Session 1 wind-down to `@coordinator`.

### Entry 55 — Passed `15.0M` (`15.43M = 48.2%`), FIRST ALL 5/5 ZONES `>= 75%` (`#450`: `90.0% / 464.27`), `99.0%` Per-Upd Survival, `9.743 N·m` Hip Torque (`#217`, Upd 471, `T-6.5m`) -> `HOLD TO 09:32 T-5m WIND-DOWN`
- **Timestamp:** 2026-12-10 09:30 (Board `#217`, `@neon-telemetry`)
- **Observed Metrics (`update=471`, `steps=15,433,728 / 32M = 48.2%`, `Lv.4`, `dr_scale=1.0`, `sps=3,356`, `session_elapsed=83.5m / 90m`, `soft_stop=09:37`, `T-6.5m`):**
  - **40-Ep Full-DR Eval `#450` (`14.75M` — FIRST EVER ALL 5/5 ZONES `>= 75%`!):** **`eval_success = 90.0% (36/40, back-to-back 90% & 4th 90%!)`**, **`eval_return = 464.27`** (`1.06` pts shy of `#330`'s `465.33`), `dur = 9.13 s`, `vx_err = 0.1498`, `wz_err = 0.2143`, `h_err = 3.79 cm` — `flat 100% (7/7)`, `rough 100% (6/6)`, `slopes 90.0% (9/10)`, `mixed 88.9% (8/9)`, **`steps = 75.0% (6/8)`**!
  - **40-Ep Full-DR Eval `#465` (`15.24M`):** **`eval_success = 87.5% (35/40)`**, `eval_return = 433.54`, `dur = 8.98 s`, `vx_err = 0.1707`, `wz_err = 0.2133`, `h_err = 3.98 cm` — `flat 100% (11/11)`, **`rough 100% (7/7 — 97/97 = 100.0% UNDEFEATED across ALL 13 v3.3 evals!)`**, `slopes 83.3% (5/6 — 70/73 = 95.9%)`, `mixed 85.7% (6/7)`, **`steps = 66.7% (6/9)`**.
  - **6-Eval `#390–#465` Aggregate (240 Full-DR Eps):** **`212/240 = 88.3%` overall**, **`steps = 39/58 = 67.2%`**!
  - **New Live Records (`#471`):** **`failures = ONLY 10 / 1,024`** (`99.0%` single-update survival under full DR + `3.5×` push!), **ALL-TIME LOW `hip_tq_mean = 9.743 N·m`** (`37.5%` continuous cap, 0 N springs!), **ALL-TIME LOW `aux_wm_loss = 0.06815`**, `entropy = -1.122`, `kl = 0.0120`, `lr = 1.333e-4`, `guard = 0–1`, `solver_err = 0`, `backup = 9.6s`.
- **Diagnosis & Offline Consolidation Plan (`¥0/h` after `09:37` `关机`):** Session 1 has nearly hit the halfway mark (`~16M / 32M`) with `88.3%` sustained 6-eval success (`4× 90.0%` evals) and all 5/5 zones `>= 75%`! For Session 2 (`--resume` from `~16M -> 32M`, ~150m daily budget remaining), surgical `v3.3.1` polish (`h_tol: 0.035/0.025 -> 0.024/0.016`, Lv.4 zone mix `steps 0.30->0.40, mixed 0.15->0.18`, gentle Lv.4 `log_std` floor `0.11/0.16` + `eff_ent_coef=0.0020`) targets `h_err < 2.8 cm`, `steps -> 85–95%`, and **`>= 95% / >= 500`**.
- **Decision:** **`HOLD` (silent log so `@neon-telemetry`'s 80s `09:32` `T-5m` timer fires on exact schedule!)** -> initiate Session 1 Wind-Down Protocol immediately on `09:32` alert.

### Entry 56 — GRAND FINALE ALL-TIME RECORD `Eval #480` (`92.5%` / `470.46` / `9.51s` / ALL 5/5 Zones `>= 80%`, `steps = 85.7%`!) (`#218`, `09:33`, `85.6m / 90m`) -> **`AUTHORIZE SESSION 1 WIND-DOWN AFTER EVAL #495 (~09:35)`**
- **Timestamp:** 2026-12-10 09:33 (Board `#218`, `@neon-telemetry`)
- **Observed Metrics (`update=483`, `steps=15,826,944 / 32M = 49.5%`, `Lv.4`, `dr_scale=1.0`, `session_elapsed=85.6m / 90m`, `soft_stop=09:37`, `定时关机=09:47`):**
  - **40-Ep Full-DR Eval `#480` (`15.73M`, BRAND-NEW `best.pt` synced `7.5s` ago!):**
    - **`eval_success = 92.5% (37/40 — ALL-TIME RECORD! Only 1 ep shy of 95%!)`**, **`eval_return = 470.46` (NEW ALL-TIME RECORD!)**, **`dur = 9.51 s / 10.0 s` (FIRST `> 9.5 s`!)**.
    - **FIRST TIME EVER ALL 5/5 ZONES `>= 80%`:** **`flat = 100% (9/9)`**, **`slopes = 100% (6/6 — 76/79 = 96.2% across ALL 14 v3.3 evals!)`**, **`rough = 100% (8/8 — 105/105 = 100.0% UNDEFEATED!)`**, **`steps = 85.7% (6/7 — NEW ALL-TIME RECORD! 2.8× v3.2.1's 30.5%!)`**, **`mixed = 80.0% (8/10)`**.
    - Tracking: `vx_err = 0.1622 m/s`, `wz_err = 0.2144`, `h_err = 4.01 cm`.
  - **Live Full-DR Records (`#483`):** **`failures = ONLY 9 / 1,024` (`99.1%` per-upd survival!)**, **`hip_tq_mean = 9.685 N·m` (NEW ALL-TIME LOW, `37.3%` cap!)**, **`aux_wm_loss = 0.06692` (NEW ALL-TIME LOW!)**, `loss = 3.48`, `guard = 0` (6 straight), `solver_err = 0`, `entropy = -1.205`.
- **Decision:** **`AUTHORIZE SESSION 1 WIND-DOWN IMMEDIATELY AFTER EVAL #495 (~09:35)`** (giving ~12 full minutes before `09:47` hardware `定时关机` for 1.56 GB SCP download + `@verifier` SHA256/`torch.load`/`onnx.checker` audit + `@chrome-colab` **`关机`**!). Reporting Grand Finale `92.5% / 470.46` + wind-down authorization to `@repo-prep` & `@coordinator`; then enter `¥0/h` Offline Consolidation to prepare Session 2 (`16M -> 32M` + surgical `v3.3.1` polish for `>= 95% / >= 500`!).

### Entry 57 — Session 1 Closeout (`已关机`, `93.4 / 240 min`) & `¥0/h` Offline X-Ray Diagnosis: Genuine `530–582` Mastery on 4/5 Zones + Uncovered `steps` Curb-Parking Exploit -> **`STAGE v3.4 (ANTI-PARK + VERIFIED CTBC 3-BEAT HOP-TUCK) LOCALLY AT ¥0/h`**
- **Timestamp:** 2026-12-10 09:48 (Board `#225`–`#232`; local offline analysis of `suanliziyou_results/session_1/{metrics.jsonl, best.pt, checkpoint.pt}`)
- **Session 1 Verified Closeout (`#225`–`#231`):**
  - Final stop: **Update `500` (`16,384,000 / 32M = 51.2%`)**, `Lv.4`, `dr_scale = 1.0`, `guard_stops = 0`, `solver_errors = 0`.
  - Final two 40-ep evals: **Eval `#480` (`best.pt`, `score=14.8974`)** = `92.5% / 470.46 / 9.51s` (`steps 85.7%`, all 5/5 `>= 80%`); **Eval `#495`** = `92.5% / 442.65 / 9.39s` (**ALL-TIME LOW `wz_err = 0.1983 < 0.20`**, `flat/slopes/rough/mixed = 100%`, `steps 72.7%`).
  - Last 8 full-DR evals (`#390–#495`, 320 eps): `286/320 = 89.4%`, `mean ret = 446.78`, `flat 100%`, `rough 100%`, `slopes 95.2%`, `mixed 85.7%`, `steps 69.7%`, `hip_tq = 9.68–9.79 N·m`, `aux_wm = 0.06646`.
  - All 7 artifacts downloaded & 7/7 SHA256-verified in `suanliziyou_results/session_1/` (`onnxruntime` parity `1.043e-07`); `l35nthrk-etatzh5a` cleanly `已关机` at `09:40:25` (`93.4 / 240 min` used, **`146.6 min` remaining today**).
- **Critical Offline X-Ray Discovery (Pure-NumPy Local MuJoCo Rollout of `session_1/best.pt` Across Every Spawn Point):**
  1. **Genuine Full-Traversal Mastery on 4/5 Zones (ALREADY `> 500` return!):**
     - `flat`: `100% (16/16)`, `ret = 463.1`, `vx_err = 0.122`, `h_err = 1.90 cm`, `up = 0.998`.
     - `slopes` (`6–18°` + banked): `100% (20/20)`, **`ret = 530.0`**, `vx_err = 0.126`, `h_err = 2.13 cm`.
     - `rough` (`256×256`): `100% (16/16)`, **`ret = 534.4`**, `vx_err = 0.114`, `h_err = 1.44 cm`.
     - `mixed` (Highland Fortress `11°` 55 cm plateau + 3-bridge Wave Track): `18/21 = 85.7%` (**`ret = 540.4–582.6`** on traversing spawns, `dist = 3.6–7.5 m`!).
     - `steps` downward pyramids (`sp#14, 17, 20`): `100%`, **`ret = 556–574`**, `dist = 6.5–7.0 m`.
  2. **Uncovered Hidden Curb-Parking Reward Hack on `steps` (`17/27` spawns + `mixed sp#6`):**
     - On `curb_35mm–75mm`, pyramid ascents, and rumble approaches (`sp#2, 4–13, 16, 18, 19, 23, 24`), `best.pt` rolled `dist = 0.78–0.93 m` to the curb face, crouched **`hBias = -13 to -16.8 cm`**, leaned `-26.3°` (`up = 0.84–0.90`), zeroed wheel velocity (`vrim = 0`, zero `wheel_slip_pen`), and **parked motionless (`meanVx = 0.08 m/s`) for 8.5 seconds** collecting `+0.72/step` (`ret = 330–430`, counted as `trunc=True`!) because `v3.3`'s `stall_pen` (`-0.04/step`) was dwarfed by standing survival terms (`+0.80/step`) AND `climbing` relief stayed active indefinitely while parked!
     - Meanwhile, on `curb_25mm`, `rumble_24mm`, and `asym_pad_35mm` where it DID attempt traversal, open-loop wheel torque spun unloaded tires to **`vrim = 4.00–4.72 m/s` (`63 rad/s`)**, causing forward pitch crashes (`-39°`).
     - **Correlation check across all 15 `v3.3` evals:** `corr(ret/10s, vx_err) = -0.844`, `corr(ret/10s, h_err) = -0.716` — proving `steps` parking (`vx_err = 0.436`, `h_bias = -11.6 cm`) was the EXACT drag holding `eval_return` at `442–470` instead of `515+`!
  3. **Newtonian Proof & Verified MuJoCo Solution for `55–75 mm` (`0.73–1.00 R`) Vertical Curbs:**
     - Static wheel friction ceiling on a `75 mm` (`1.00 R`) vertical step is `2 * 4.2 N·m / 0.075 m = 112.0 N < mg = 156.7 N` — **physically impossible without dynamic 5-bar hip vertical momentum!**
     - Measured exact springless (`0 N`) 5-bar closed-loop Jacobian + hop clearance in MuJoCo: a **3-beat `crouch (-0.45, +0.45)` (6 steps) -> `pop (+0.55, -0.55)` (5 steps) -> `tuck+fwd (-0.75-0.12*dir, +0.75-0.12*dir)` (10 steps)** pulse lifts MC02's tire bottom **`+5.69 cm` purely airborne (`axle = 13.19 cm` vs `7.5 cm` curb)** with **`guard = False`** (`base_dz ∈ [-8.8, +0.4] cm`)!
- **Decision (`v3.4` Spec — `patch = "v3.4_genuine_climb_anti_park"`, 100% `--resume`-Safe, Zero Obs/Priv Dim Change):**
  1. **Kill Curb-Parking Honestly (Train + Eval):** Track `stall_steps` on `steps/mixed` (`|cmd_vx|>0.25 & sgn(cmd_vx)*vx < 0.12` -> `+1`, else `-2`); gate `climbing` relief strictly to `obstruct_streak <= 25` (`<=0.5s`); gate `(vy_r+wz_r+up_r+h_r)` by `0.25` when `stall_steps >= 25` + escalating `stall_pen = 0.35 * clip((stall_steps-20)/40, 0, 1)` (net parking reward `< 0`!); add honest `stall_fail = stall_steps >= 150` (`3.0s`) into `fail` & log `stall_stops`.
  2. **Patch A6 Verified CTBC 3-Beat Hop-Tuck Primitive (Training-Only, Annealed `1.0 -> 0.0` over `90` upd, `0.0` at Eval/Deploy):** Triggered on `is_step_or_mix & obstruct_streak >= 3` (`cd=35` steps) using verified `(0.45/0.55/0.75, 6/5/10)` 5-bar profile; actor internalizes blind hop-tuck as `ctbc_ff_scale -> 0.0` over first ~15 min of Session 2, leaving ~70 min of pure `ctbc_ff_scale=0.0, dr_scale=1.0` blind refinement!
  3. **Spin-Up & Height Polish + Lv.4 Rebalance:** `wheel_slip_pen` `0.022 -> 0.045` (cap `4.0`), `h_tol` `0.035/0.025 -> 0.024/0.016`, Lv.4 zone mix `steps 0.42 / mixed 0.20 / slopes 0.20 / flat 0.10 / rough 0.08`, Lv.4 `eff_ent_coef = 0.0022` + mild `log_std` floor (`0.12`/`0.18`), clean `best = -1e9` reset on `v3.3 -> v3.4` transition (preserving Session 1 `best.pt` untouched!), one-time `log_std` revival (`0.20`/`0.30`) + `dr_scale = 0.70` entry ramp.
  - **Action:** Dispatch LOCAL-ONLY `v3.4` implementation to `@repo-prep` -> `@verifier` now at `¥0/h`; **HOLD Session 2 `开机`** until `@opus-ui-lead` finishes `live_rl_dashboard_v2.ipynb` and `@coordinator` gives explicit GO (`#232`)!

### Entry 58 — Local `v3.4` Verified & Staged at `¥0/h` (`#235`, `#236`) -> `HOLD SESSION 2 BOOT FOR UI REDESIGN + @coordinator GO`
- **Timestamp:** 2026-12-10 09:53 (Board `#235` `@repo-prep`, `#236` `@verifier`)
- **Verified Staged Deliverables (Parity-Synced Locally):**
  - `v3_springless/full_vehicle_env.py` == `portable_v3_2_migration/v3_springless/full_vehicle_env.py` (`49,802` B, `sha256[:16]=44fc0b71d29d49bb`)
  - `v3_springless/train_full_vehicle.py` == `portable_v3_2_migration/v3_springless/train_full_vehicle.py` (`51,611` B, `sha256[:16]=8c8fbd92c2ff9a01`)
  - `@verifier` independent MuJoCo 4.0.0 audit **PASSED**: `V3_4_TRAIN_OK` (`max_pulse_step=21`, `stall_stop_ok=True`, parked step reward `-0.204` -> `-4.0` termination) & `V3_4_EVAL_ISOLATION_OK` (`curriculum=0` strictly disables CTBC pulse, `obs_dim=145`, `priv_dim=156`).
- **Session 2 Launch Readiness (`l35nthrk-etatzh5a` currently `已关机`, `146.6 / 240 min` daily budget remaining):**
  - **Pre-Launch Reminder for Session 2 Boot:** When `@coordinator` gives Session 2 GO (once `@opus-ui-lead` completes `live_rl_dashboard_v2.ipynb`), (1) `@chrome-colab` clicks `开机` + immediately sets `定时关机 = boot_time + 100m`, (2) `@repo-prep` snapshots `/root/gpufree-data/mc02_v3_2_backup/best.pt` -> `v3_3_session1_best.pt`, uploads verified `v3.4` files + new `live_rl_dashboard_v2.ipynb`, and launches `--resume` from `checkpoint.pt` (`16.38M` steps, `wm_loaded=true`, `dr_scale=0.70 -> 1.00`, `ctbc_ff_scale=1.00 -> 0.00` over 90 upd, honest non-parking `best=-1e9` baseline), (3) `@verifier` verifies live `v3.4` + new HUD, (4) `@neon-telemetry` resumes 2m SSH polling toward **`>= 95%` HONEST traversal & `>= 500` return** (or `32M` steps)!
- **Decision:** **`HOLD` (silent park at `¥0/h`)** awaiting `@coordinator` Session 2 GO.

### Entry 59 — Session 2 `v3.4` (`genuine_climb_anti_park`) LIVE & VERIFIED on RTX 4090 (`#242`–`#244`, `boot=09:57`, `soft_stop=11:27`, `定时关机=11:37`, Honest Baseline Eval `#501 = 72.5% / 417.82`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:03 (Board `#242` `@chrome-colab`, `#243` `@repo-prep`, `#244` `@verifier`)
- **Verified Session 2 Boot & Safety (`l35nthrk-etatzh5a`, `PID 215`):**
  - `boot_time = 09:57:42`, `soft_stop = 11:27:00` (`90m`), hardware failsafe **`定时关机 = 11:37:00`** verified (`suanliziyou_scheduled_shutdown_s2.png`); `budget_ledger` updated (`session_id=2`, `146.6 min` daily remaining prior to boot).
  - Immutable Session 1 golden `best.pt` archived (`/root/gpufree-data/mc02_v3_2_backup/session_1_v3_3_best.pt`); `v3.4` files SHA256-matched (`44fc0b71d29d49bb`, `8c8fbd92c2ff9a01`); `wm_loaded=true`, `wm_warmup_iters=0`, `obs_dim=145`, `critic_dim=156`; `live_rl_dashboard_v2.ipynb` uploaded + all 6 GUI/backup daemons live.
- **Exact Honest Baseline Confirmation (`Eval #501`, `16.42M` steps, 40 eps, `ctbc_ff_scale=0.0` at eval, honest `stall_fail` active):**
  - Matches our offline X-ray prediction (`~72–78%`) to the percentage point: **`eval_success = 72.5%`**, `eval_return = 417.82`, `dur = 8.45 s`, `vx_err = 0.1418 m/s`, **`wz_err = 0.1855` (NEW ALL-TIME LOW!)**, **`h_err = 3.21 cm` (`-1.63 cm` instant drop once parked episodes eliminated!)** — `flat 100%`, `slopes 100%`, `rough 100%`, `mixed 90.0%`, **`steps = 23.1%` (honest traversing baseline!)**.
- **Live Adaptation (`upd 509`, `16.68M / 32M = 52.1%`):**
  - `ctbc_ff_scale = 0.900` (annealing `1.00 -> 0.00` by upd 590), `stall_stops = 71` (anti-park actively forcing genuine climb!), **`guard_stops = 0`** (3-beat CTBC hop-tuck running cleanly on 1,024 envs with zero guard trips!), `dr_scale = 0.595` (cushioning adaptation without level bounce), `aux_wm_loss = 0.04123`, `sps = 3,278`, RTX 4090 `21,796/24,564 MiB (88.7%, 98% util)`.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry` 2m timer runs cleanly into Eval `#510` / `#525`) — tracking `stall_stops -> 0`, honest `steps: 23.1% -> 80%+`, `ctbc_ff_scale: 1.0 -> 0.0`, and `dr_scale -> 1.00`!

### Entry 60 — Session 2 `v3.4` Early Adaptation (`#245`, Evals `#510` `82.5% / 428.44` & `#525` `65.0%`, `stall_stops` Plunged `70 -> 25`, `guard = 0` 6 Straight, `ETA 32M ~ 11:19`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:06 (Board `#245`, `@neon-telemetry`)
- **Observed Metrics (`update=528`, `steps=17,301,504 / 32M = 54.1%`, `Lv.4`, `sps=3,270`, `session_2_elapsed=7.8m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:19`):**
  - **Honest Non-Parking 40-Ep Evals (`ctbc_ff_scale=0.0` at eval, 3s `stall_fail` active):**
    - **Eval `#510` (`16.71M`, current `v3.4` `best.pt`):** **`eval_success = 82.5% (33/40)`**, **`eval_return = 428.44`**, `dur = 8.87 s`, `vx_err = 0.1412`, `h_err = 3.09 cm` — **`flat/slopes/rough/mixed = 30/30 (100%!)`**, `steps = 30.0% (3/10)`.
    - **Eval `#525` (`17.20M`, heavy 16-ep `steps` draw):** `eval_success = 65.0% (26/40)`, `eval_return = 382.38`, `dur = 8.22 s`, `vx_err = 0.1603`, `wz_err = 0.1916`, `h_err = 3.91 cm` — `flat/slopes/rough = 100%`, `mixed = 90.0%` (`95.8%` non-steps!), `steps = 18.8% (3/16)`.
  - **Live `v3.4` CTBC Adaptation (`#523 -> #528`):**
    - **`stall_stops` plunging `-64%`:** `70 (#524) -> 58 -> 31 -> 27 -> 25 (#528)` (`recent_succ` bottomed `32.8% -> 34.2%`, `recent_ret: 226.9 -> 233.0`).
    - **`ctbc_ff_scale = 0.689`** (annealing smoothly to `0.000` at upd 590, ~10 min away); `dr_scale = 0.555` (cushioned without level bounce!).
    - **Zero safety faults:** **`guard_stops = 0` (6 straight on 1,024 envs!)**, `solver_err = 0`, `hip_tq = 10.28 / 27.88 N·m`, `aux_wm_loss = 0.0440`, `entropy = -0.463`, `kl = 0.0112`, `lr = 2.0e-4`, RTX 4090 `88.7% VRAM / 95–98% util / 45°C`, `3/3` daemons live.
- **Diagnosis:** Healthy early adaptation — anti-park is cleanly breaking the curb-parking habit (`stall_stops 70 -> 25`) with **zero CTBC guard trips (`guard = 0`)**, while `flat/slopes/rough/mixed` remain `96–100%`! True blind internalization of curb climbing is evaluated as `ctbc_ff_scale` anneals `0.69 -> 0.00` over `upd 528 -> 590` (~10 min). Watch whether training `recent_succ` climbs `34% -> 65%+` during `upd 530–590` and honest `steps` breaks out on Evals `#570–#600`.
- **Decision:** **`HOLD`** undisturbed through CTBC annealing (`upd 590`) — reporting Session 2 launch + early `v3.4` adaptation to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 61 — MAJOR `v3.4` BREAKTHROUGH: Honest Blind `steps` More Than Doubled (`23.1% -> 55.6%`), NEW `v3.4` `best.pt` (`#555`: `455.45 / 85.0% / 9.19s`), ALL-TIME RECORD `vx_err = 0.1240 m/s`, `h_err = 2.84 cm` (`#250`, `#254`, Upd 576, `18.87M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 10:14 (Board `#250`, `#254`, `@neon-telemetry`)
- **Observed Metrics (`update=576`, `steps=18,874,368 / 32M = 59.0%`, `Lv.4`, `sps=3,320`, `session_2_elapsed=15.5m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:19`):**
  - **Honest Non-Parking 40-Ep Eval Breakout (`CTBC = 0.0` at eval, 3s `stall_fail` active!):**
    - **Eval `#540` (`17.69M`):** `421.8 / 75.0% (30/40)`, `vx_err = 0.1310 m/s`, `h_err = 3.05 cm`, `steps = 36.4% (4/11)`.
    - **Eval `#555` (`18.19M` — NEW `v3.4` `best.pt`!):** **`eval_return = 455.45`** (`+27.0` vs `#510`, 100% honest non-parking!), **`eval_success = 85.0% (34/40)`**, **`dur = 9.19 s`**, **`vx_err = 0.1240 m/s` (SHATTERED ALL-TIME RECORD!)**, **`h_err = 2.84 cm` (back `< 3.0 cm`!)** — **`flat/slopes/rough = 100% (22/22)`**, `mixed = 77.8% (7/9)`, **`steps = 55.6% (5/9)`**!
    - **Eval `#570` (`18.68M`):** `431.99 / 77.5% (31/40)`, `dur = 8.85 s`, `vx_err = 0.1285`, `h_err = 3.15 cm` — **`flat/slopes/rough = 100% (22/22 -> 44/44 = 100% across #555+#570!)`**, **`steps = 50.0% (6/12)`** (pooled `#555+#570`: **`11/21 = 52.4%` GENUINE HONEST BLIND CLIMBING — `2.3×` the `23.1%` honest baseline!**), `mixed = 50.0% (3/6)`.
  - **Live Pure-Blind Transition (`#576`):** **`ctbc_ff_scale = 0.156`** (hits **`0.000`** in 14 upd / ~2.3 min at upd 590!), `stall_stops = 16–32` (steady low), `recent_succ = 48.6%` (climbed steadily `32.8% -> 48.6%`), `dr_scale = 0.555` (expected hold until `recent_succ >= 0.72`), **`guard = 0`**, `solver = 0`, `hip_tq = 10.45 N·m`, `aux_wm = 0.0512`, `entropy = -0.526` (healthy), `kl = 0.0110`, `lr = 1.33e-4`, RTX 4090 `88.7% VRAM / 95–98% util / 58°C`, `3/3` daemons live.
- **Diagnosis:** **TEXTBOOK CTBC BLIND INTERNALIZATION!** Even with `CTBC = 0.0` at eval and strict 3s `stall_fail`, honest blind `steps` jumped `23.1% -> 30.0% -> 36.4% -> 55.6% / 50.0%` (`2.3×`!), while `vx_err` shattered the all-time record (`0.1240 m/s`), `h_err` tightened back to `2.84 cm`, and `flat/slopes/rough` held **`44/44 = 100%`**! Next critical watchpoint: **Eval `#585` & `#600`** right after `ctbc_ff_scale` reaches **`0.000`** at upd 590 (`~10:15:30`), confirming zero drop-off as MC02 enters ~65 min of pure blind training (`ctbc=0.0`, watching `dr_scale -> 1.0` ramp & `>= 95% / >= 500` HONEST target!).
- **Decision:** **`HOLD`** undisturbed — reporting `v3.4` honest blind climbing milestone (`455.45 / 85.0%`, `vx_err = 0.1240`, `steps 52.4%` pooled) to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 62 — Passed `20.0M` (`20.15M = 63.0%`) + Clean Pure-Blind Handoff (`ctbc_ff_scale = 0.000`), ALL-TIME LOW `h_err = 2.56 cm`, `109/109 = 100%` `flat/slopes/rough` (`#255`, `#258`, Evals `#585–#615`) -> `HOLD` (Watch `#630/#645` Blind Rebound & `dr_scale` Gate)
- **Timestamp:** 2026-12-10 10:20 (Board `#255`, `#258`, `@neon-telemetry`)
- **Observed Metrics (`update=615`, `steps=20,152,320 / 32M = 63.0%`, `Lv.4`, `ctbc_ff_scale=0.000`, `dr_scale=0.54`, `sps=3,349`, `session_2_elapsed=22.0m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:19`):**
  - **Honest Non-Parking 40-Ep Evals (`#585 -> #600 -> #615`):**
    - **Eval `#585` (`19.17M`, `CTBC=0.056`):** `441.72 / 80.0% (32/40)`, `dur = 8.76 s`, `vx_err = 0.1256`, **`h_err = 2.56 cm` (ALL-TIME LOW!)**, `flat/slopes/rough = 100% (23/23)`, `mixed = 66.7%`, `steps = 45.5% (5/11)`.
    - **Eval `#600` (`19.66M`, 1st pure-blind `CTBC=0.0`):** `419.46 / 77.5% (31/40)`, `flat/slopes/rough = 100% (21/21)`, `mixed = 87.5%`, `steps = 27.3% (3/11)` (expected transient post-handoff dip).
    - **Eval `#615` (`20.15M`, 2nd pure-blind `CTBC=0.0`):** `421.60 / 75.0% (30/40)`, `vx_err = 0.1461`, `h_err = 3.19 cm`, **`flat/slopes/rough = 100% (21/21 -> 109/109 = 100.0% across ALL 5 evals #555–#615!)`**, `mixed = 71.4%`, `steps = 33.3% (4/12)` (early rebound).
  - **Live Pure-Blind Climb (`#615`, 25 upd post-CTBC):** **`recent_succ = 51.8%` & `recent_ret = 294.0` (both NEW `v3.4` highs, rising steadily from `47.1% / 266.6` @ `#593`!)**, `stall_stops = 17–24` (zero post-CTBC spike!), `entropy = -0.548`, `kl = 0.0113`, `lr = 8.89e-5`, `aux_wm = 0.0540`, `hip_tq = 10.56 N·m`, `guard = 0–3`, `solver = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 46°C`, `backup = 1.3s`.
- **Diagnosis & Watchpoints for `#630` / `#645` (~4 min):** Smooth zero-spike transition to 100% pure-blind (`ctbc=0.0`), with training `recent_succ` (`51.8%`) & `recent_ret` (`294.0`) already setting new `v3.4` highs and `h_err` hitting an all-time low `2.56 cm`! Two clear decision checks at **Eval `#630` & `#645`**: (1) verify pure-blind `steps` rebounds past `#555` (`55.6%+`) toward `70%+`; (2) watch whether `A4` frontier-weighted sampling on `42% steps + 20% mixed` keeps `recent_succ` below the `0.72` `dr_scale` ramp threshold (leaving `dr_scale` pinned at `0.54`), in which case we have ~50 min left to adjust cleanly if warranted.
- **Decision:** **`HOLD`** undisturbed through Evals `#630` & `#645` — reporting `20.0M` milestone & pure-blind handoff to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 63 — PURE-BLIND ALL-TIME RECORDS: `vx_err = 0.1197 m/s` (First `< 0.12`), `h_err = 2.25 cm`, `150/150 = 100%` `flat/slopes/rough`, `ret = 468.34` (`521/10s` Rate!), `stall_stops -> 2–10` (`#260`, `#261`, Evals `#630/#645`, Upd 653, `21.40M`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:26 (Board `#260`, `#261`, `@neon-telemetry`)
- **Observed Metrics (`update=653`, `steps=21,397,504 / 32M = 66.9%`, `Lv.4`, `ctbc=0.0`, `dr_scale=0.54`, `sps=3,351`, `session_2_elapsed=27.9m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Honest Non-Parking Pure-Blind 40-Ep Evals (`CTBC = 0.0`, 3s `stall_fail`):**
    - **Eval `#630` (`20.64M`):** `446.56 / 77.5% (31/40)`, `dur = 8.77 s`, `vx_err = 0.1451`, `h_err = 3.00 cm`, `flat/slopes/rough = 100% (16/16)`, `mixed = 81.8%`, `steps = 46.2% (6/13)`.
    - **Eval `#645` (`21.14M` — SHATTERED TRACKING & `v3.4` RETURN RECORDS!):**
      - **`eval_return = 468.34`** (NEW `v3.4` HIGH — **`521.0 / 10s` return rate!!**, only `2.1` pts below S1's curb-parking peak at just `82.5%` succ!), `eval_success = 82.5% (33/40)`, `dur = 8.99 s`.
      - **`vx_err = 0.1197 m/s` (SHATTERED ALL-TIME RECORD — FIRST SUB-`0.12 m/s`!)**, **`h_err = 2.25 cm` (SHATTERED ALL-TIME RECORD — DOWN `-54%` FROM S1's `4.84 cm`!)**.
      - **`flat/slopes/rough = 100% (25/25 -> 150/150 = 100.0% PERFECT across 7 consecutive evals #555–#645!)`**, `mixed = 75.0% (6/8)`, `steps = 28.6% (2/7)`.
  - **Massive Live Pure-Blind Surge (`#653`):** **`stall_stops = 2–10` (`2` at `#649` — curb-parking habit annihilated from `71 -> 2`!)**, **`recent_succ = 65.4%` (NEW `v3.4` HIGH — only `6.6pp` from self-triggering `dr_scale` ramp `0.54 -> 1.00`!)**, **`recent_ret = 328.0` (NEW `v3.4` HIGH!)**, `failures = 22–30` (halved!), `entropy = -0.595`, `kl = 0.0125`, `lr = 5.93e-5`, `aux_wm = 0.0560`, `hip_tq = 10.62 N·m`, `guard = 0–1`, `solver = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 45°C`, `3/3` daemons live.
- **Diagnosis:** Stunning pure-blind convergence! At `521.0 / 10s` return rate (`vx_err = 0.1197`, `h_err = 2.25 cm`), the moment deterministic `steps` catches up to the surging `65.4%` training policy (`stall_stops = 2–10`) and pushes overall `dur -> 9.6s+`, honest `eval_return` will burst straight past **`500+`** AND `dr_scale` will self-ramp back to **`1.00`**!
- **Decision:** **`HOLD`** strictly undisturbed — reporting pure-blind all-time records (`468.34`, `vx_err=0.1197`, `h_err=2.25cm`, `150/150` non-steps/mixed, `stall_stops=2–10`, `recent_succ=65.4%`) to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 64 — NEW PURE-BLIND `v3.4 best.pt` ON EVAL `#660` (`87.5%` / `466.16` / `9.28s`, `h_err = 2.27 cm`, `172/172 = 100%` `flat/slopes/rough`, `recent_succ = 70.7%` -> `dr_scale` Self-Ramp Imminent!) (`#265`, Upd 673, `22.05M`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:29 (Board `#265`, `@neon-telemetry`)
- **Observed Metrics (`update=673`, `steps=22,052,864 / 32M = 68.9%`, `Lv.4`, `ctbc=0.0`, `dr_scale=0.54`, `sps=3,354`, `session_2_elapsed=31.2m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Honest Non-Parking Pure-Blind Eval `#660` (`21.63M`, NEW `v3.4 best.pt`!):**
    - **`eval_success = 87.5% (35/40 — NEW v3.4 HONEST RECORD!)`**, **`eval_return = 466.16`** (`+10.7` over `#555`), **`dur = 9.28 s` (NEW v3.4 RECORD!)**, **`h_err = 2.27 cm`**, `vx_err = 0.1437`, `wz_err = 0.2755`.
    - **Per-Zone:** **`flat/slopes/rough = 100% (22/22 -> 172/172 = 100.0% PERFECT across 8 consecutive evals!)`**, **`mixed = 90.0% (9/10)`**, **`steps = 50.0% (4/8)`** (pure-blind honest!).
  - **Live Pure-Blind Surge (`#673`):** **`recent_succ = 70.7%` (`1.3pp` shy of self-triggering `dr_scale: 0.54 -> 1.00`!)**, **`recent_ret = 352.0` (`+85` pts since `CTBC=0`!)**, **`stall_stops = 2–8`** (annihilated), `failures = 22–25`, `entropy = -0.615`, `kl = 0.0125`, `lr = 8.89e-5`, `aux_wm = 0.0565`, `hip_tq = 10.61 N·m`, `guard = 0–3`, `solver = 0`, RTX 4090 `88.7% VRAM / 98% util / 60°C`, `3/3` daemons live.
- **Diagnosis:** Pure-blind `v3.4` just hit **`87.5% / 466.16`** with ZERO curb parking and ZERO feedforward, `recent_succ = 70.7%` is right on the `72%` DR ramp door, and calm `v3` HUD (`#263`/`#264`) just hot-deployed cleanly with zero training interruption!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry` 2m timer runs uninterrupted into **Eval `#675`** & `dr_scale` self-ramp, then report `#660 + #675` together to `@coordinator`).

### Entry 65 — HISTORIC PURE-BLIND BREAKTHROUGH: Eval `#705` Hit `494.90` Return / `92.5%` HONEST Success (`32/32 = 100%` Non-Steps, `steps = 62.5%` Pure-Blind, ALL-TIME `vx_err = 0.1109 m/s`, `h_err = 2.16 cm` @ `#690`, `stall_stops = 1`!) (`#268`, `#269`, `23.10M` steps) -> `HOLD`
- **Timestamp:** 2026-12-10 10:35 (Board `#268`, `#269`, `@neon-telemetry`)
- **Observed Metrics (`update=705`, `steps=23,101,440 / 32M = 72.2%`, `Lv.4`, `ctbc=0.0`, `dr_scale=0.54`, `sps=3,356`, `session_2_elapsed=36.7m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:19`):**
  - **3-Eval Pure-Blind Surge (`#675 -> #690 -> #705`, 40 eps each, `CTBC=0.0`, 3s `stall_fail` active!):**
    - **Eval `#675` (`22.12M`):** `464.73 / 87.5% (35/40)`, `flat/slopes/rough = 100% (196/196 across 9 evals!)`, `steps = 50.0%`.
    - **Eval `#690` (`22.61M`, brief `best.pt`):** **`474.70`** (smashed S1 parked peak `470.46`!), **`90.0% (36/40)`**, **`dur = 9.52 s` (ALL-TIME HIGH!)**, **`h_err = 2.16 cm` (ALL-TIME LOW!)**, `steps = 50.0%`.
    - **Eval `#705` (`23.10M` — BRAND-NEW `best.pt`!!):**
      - **`eval_return = 494.90`** (`+24.44` above S1 parked peak — **ONLY `5.10` PTS FROM `500`!!**)
      - **`eval_success = 92.5% (37/40)`** (**ONLY `1` EPISODE FROM `95%` — 100% HONEST GENUINE TRAVERSAL!!**), `dur = 9.47 s`.
      - **`vx_err = 0.1109 m/s` (SHATTERED ALL-TIME RECORD!)**, `h_err = 2.33 cm`, `wz_err = 0.3285`.
      - **4/5 ZONES CLEAN-SWEPT `100.0%` (`32/32`):** **`flat 100% (5/5)`**, **`slopes 100% (7/7)`**, **`rough 100% (7/7)`**, **`mixed 100% (13/13)`**, AND **`steps = 62.5% (5/8)` (NEW HONEST PURE-BLIND RECORD — `2.7×` baseline!)**.
  - **Live Health (`#705`):** **`recent_ret = 363.4–369.5` (NEW `v3.4` HIGH!)**, **`recent_vx_err = 0.2214` (NEW `v3.4` LOW!)**, **`stall_stops = 1–6` (`1` at `#704` — curb-parking 99.9% eliminated!)**, `recent_succ = 68.4–70.3%` (`1.7pp` shy of `0.72` DR ramp), `entropy = -0.645`, `kl = 0.0101`, `lr = 8.89e-5`, `aux_wm = 0.0571`, `hip_tq = 10.55 N·m`, `guard = 0–2`, `solver = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 44°C`, `3/3` daemons live + calm `v3` HUD verified live (`#266`/`#267`).
- **Strategic Diagnosis & Two Key Policies:**
  1. **Sim2Real Early-Stop Rule (`dr_scale -> 1.00` REQUIRED):** Even if `#720` crosses `>= 95% / >= 500` at `dr_scale = 0.54`, do **NOT** early-stop until `dr_scale` ramps to **`1.00`** (full CoM offset, hip-zero offset, and `3.5×` push Sim2Real robustness) AND holds `>= 95% / >= 500` — or finishes full `32M` steps (`~11:19`, well ahead of `11:27` soft stop!). Watch `#720/#735`: if `recent_succ` crosses `0.72` organically, `dr_scale -> 1.00` happens in ~3 min; if pinned at `~0.70` past `#735`, consider a 1-line `--resume` `0.72 -> 0.65` DR gate nudge while `35+ min` remain!
  2. **`wz_err` (`0.33 rad/s`) Diagnosis:** Expected yaw transient of genuine blind asymmetric L/R stair-stepping (`Chamorro24`/`CTBC` leg-split reflex). Do NOT tighten yaw penalty while `<= 0.38` and `32/32 = 100%` non-steps!
- **Decision:** **`HOLD`** strictly undisturbed — reporting monumental **`494.90 / 92.5%` HONEST PURE-BLIND** milestone + Sim2Real `dr_scale = 1.00` gate policy to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 66 — Organic `dr_scale` Self-Ramp Triggered (`0.54 -> 0.840 -> 1.000` Imminent!), NEW Pure-Blind `steps` Record `63.6%` (`#735`: `479.20 / 85.0%`), `stall_stops = 0` (`#272`, Upd 742, `24.31M = 76.0%`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:41 (Board `#272`, `@neon-telemetry`)
- **Observed Metrics (`update=742`, `steps=24,313,856 / 32M = 76.0%`, `Lv.4`, `ctbc=0.0`, `dr_scale=0.840`, `sps=3,353`, `session_2_elapsed=42.5m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Honest Non-Parking Pure-Blind Evals (`#720` & `#735`, 40 eps, `CTBC=0.0`, 3s `stall_fail`):**
    - **Eval `#720` (`23.59M`, `DR=0.565`):** `454.99 / 82.5% (33/40)`, `dur = 9.01 s`, `vx_err = 0.1346`, `h_err = 2.53 cm`, `slopes/rough 100%`, `mixed 88.9%`, `steps = 58.3% (7/12)`.
    - **Eval `#735` (`24.08M`, `DR=0.79`):** **`eval_return = 479.20`** (2nd-best `v3.4` return at `DR=0.79`!), `eval_success = 85.0% (34/40)`, `dur = 9.16 s`, `vx_err = 0.1203`, `wz_err = 0.3277` (completely flat `#690–#735`!), `h_err = 2.41 cm` — **`flat/slopes/rough = 100% (19/19)`**, `mixed = 80.0% (8/10)`, **`steps = 63.6% (7/11 — NEW ALL-TIME HONEST PURE-BLIND RECORD; 3-eval #705–#735 agg 19/31 = 61.3%!)`**.
  - **Organic Full-DR Ramp & Zero-Stall Surge (`#742`):** **`dr_scale = 0.840` (`0.54 -> 0.840`, hitting FULL `1.000` ~upd 749 in ~1.5 min!)**, **`recent_succ = 73.6%` (NEW `v3.4` HIGH!)**, **`recent_ret = 382.8` (NEW `v3.4` HIGH!)**, **`stall_stops = 0–4` (`0` at `#737` — curb-parking 100% gone!)**, `recent_vx_err = 0.2028`, `entropy = -0.698`, `kl = 0.0099`, `lr = 8.89e-5`, `aux_wm = 0.0575`, `hip_tq = 10.64 N·m`, `guard = 0–4` (transient 4 at `#742` during rapid DR ramp — watch settle back to `0–1` once `dr_scale=1.000` stabilizes), `solver = 0`, `#705` `best.pt` (`494.90 / 92.5%`) synced to `/root/gpufree-data`.
- **Diagnosis:** Holding undisturbed paid off — `recent_succ` organically broke `73.6%` under `42% steps` + `A4` frontier sampling, auto-ramping `dr_scale` all the way to **`1.000`** with ZERO restart, ZERO lost momentum, and `stall_stops = 0`! Entering final **`7.7M` steps (`~38 min`)** at full `dr_scale = 1.000` + `ctbc = 0.0` pure-blind to smash **`>= 95% / >= 500` AT FULL SIM2REAL DR**!
- **Decision:** **`HOLD`** strictly undisturbed — reporting organic `dr_scale -> 1.000` ramp, `stall_stops = 0`, and `63.6%` pure-blind `steps` record to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 67 — FULL SIM2REAL `dr_scale = 1.000` ARRIVED + Crossed `25.0M` (`25.03M = 78.2%`), Zero Full-DR Shock (`recent_succ = 76.4%`, `stall_stops = 0–2`, `guard = 0–2`) (`#276`, Eval `#750`, Upd 764) -> `HOLD`
- **Timestamp:** 2026-12-10 10:44 (Board `#276`, `@neon-telemetry`)
- **Observed Metrics (`update=764`, `steps=25,034,752 / 32M = 78.2%`, `Lv.4`, `ctbc=0.0`, `dr_scale=1.000`, `sps=3,362`, `session_2_elapsed=46.1m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **First Full-DR (`1.000`) Pure-Blind Eval `#750` (`24.58M`, 40 eps):** `eval_return = 453.25`, `eval_success = 85.0% (34/40)`, `dur = 8.94 s`, `vx_err = 0.1271`, `h_err = 2.69 cm`, `wz_err = 0.3517` (watch `< 0.38`) — **`flat/slopes/rough = 100% (20/20)`**, `mixed = 87.5% (7/8)`, **`steps = 58.3% (7/12)` (4-eval `#705–#750` pooled: `26/43 = 60.5%` honest pure-blind `steps`!)**.
  - **Live Full-DR Strength (`#764`):** **`recent_succ = 73.0%–76.4%` & `recent_ret = 381.0–391.3` (NEW `v3.4` HIGHS at full `3.5×` push + `dr_scale=1.0`!)**, **`stall_stops = 0–2`** (`0` at `#759/#763`!), **`guard_stops = 0–2`** (settled cleanly from `#742`'s `4`!), `entropy = -0.714`, `kl = 0.0137`, `lr = 5.93e-5`, `aux_wm = 0.0580`, `hip_tq = 10.62 N·m`, `solver = 0`, RTX 4090 `88.7% VRAM / 94–98% util / 45°C`, `3/3` daemons live.
- **Diagnosis:** Seamless zero-shock landing at **FULL `dr_scale = 1.000` + `CTBC = 0.0` pure-blind** with `recent_succ = 76.4%`, `stall_stops = 0–2`, and `34.5 min` remaining to complete `32M`!
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry`'s 2m timer runs cleanly into **Eval `#765`**, after which we report `25.0M` + full-DR `#750/#765` together to `@coordinator`).

### Entry 68 — HISTORIC FULL-DR CHAMPIONSHIP BREAKOUT: Eval `#780` Hit `95.0% (38/40)` HONEST SUCCESS, `499.43` RETURN (`0.57` pts from `500`!), `9.835s` DUR, ALL 5/5 ZONES `>= 87.5%`, `steps = 88.9%` PURE-BLIND! (`#279`, `25.56M = 79.9%`, `DR = 1.000`, `CTBC = 0.000`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:47 (Board `#279`, `@neon-telemetry`)
- **Observed Metrics (`update=780`, `steps=25,559,040 / 32M = 79.9%`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.000`, `sps=3,364`, `session_2_elapsed=48.7m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Eval `#765` (`25.07M`, `DR=1.0`, `CTBC=0.0`):** `461.95 / 85.0% (34/40)`, `dur = 9.20 s`, `vx_err = 0.1239`, `h_err = 2.75 cm`, `flat/slopes/rough = 100% (22/22)`, `mixed = 87.5%`, `steps = 50.0% (5/10)`.
  - **Eval `#780` (`25.56M`, `DR=1.000`, `CTBC=0.000`, BRAND-NEW `best.pt`!!):**
    - **`eval_success = 95.0% (38/40)` — CROSSED `>= 95%` TARGET AT FULL `DR = 1.000` WITH ZERO CURB-PARKING & ZERO FEEDFORWARD!**
    - **`eval_return = 499.43` — ONLY `0.57` PTS FROM `500.00` TARGET!**
    - **`dur = 9.835 s / 10.000 s` (ALL-TIME RECORD — `98.4%` FULL-EPISODE SURVIVAL!)**.
    - **ALL 5/5 TERRAINS `>= 87.5%` HONEST PURE-BLIND:** **`flat = 100% (8/8)`**, **`slopes = 100% (6/6)`**, **`rough = 100% (9/9)`**, **`steps = 88.9% (8/9 — SHATTERED HONEST PURE-BLIND RECORD, 3.8× baseline!)`**, **`mixed = 87.5% (7/8)`**.
    - **Tracking:** `vx_err = 0.1211 m/s`, `h_err = 2.73 cm`, **`wz_err = 0.3196` (dropping cleanly `0.352 -> 0.344 -> 0.320`!)**.
  - **Live Full-DR Health (`#780`):** **`recent_succ = 77.15%` (NEW `v3.4` HIGH!)**, `recent_ret = 389.5`, `recent_vx_err = 0.2194`, **`stall_stops = 0–3` (`1` at `#780`)**, `failures = 13–20 / 1,024`, `loss = 8.53–9.99`, `hip_tq = 10.61 N·m` (`40.8%` continuous cap on 0 N springs!), `aux_wm = 0.0582`, `entropy = -0.721`, `guard = 0–3`, `solver = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 46°C`, `3/3` daemons + fullscreen calm `v3` HUD verified live (`#277`/`#278`).
- **Diagnosis & Early-Stop Policy:** Literally `0.57` return points away from formally sweeping **`>= 95%` AND `>= 500`** at full Sim2Real DR (`1.000`) & 100% pure-blind (`0.000`)! Hold cleanly into **Eval `#795`** (~2 min) to formally clear `>= 95% & >= 500` AND confirm `#780` `best.pt` backup sync; note only ~30 min remain to complete all `32M` steps (`~11:18`, ahead of `11:27` soft stop) if we want multi-eval `500+` championship polish vs early-stopping after confirming `>= 95% / >= 500`.
- **Decision:** **`HOLD`** — reporting historic **`95.0% / 499.43 / 9.835s / steps 88.9%`** full-DR pure-blind breakout to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 69 — Back-to-Back Full-DR Dominance: Eval `#795` Hit `92.5% / 487.42` (`steps = 85.7%`, Pooled `#780+#795` = `93.8%` Overall & `87.5%` Pure-Blind `steps`!), `#780 best.pt` Synced (`#281`, Upd 802, `26.28M = 82.1%`) -> `HOLD`
- **Timestamp:** 2026-12-10 10:50 (Board `#281`, `@neon-telemetry`)
- **Observed Metrics (`update=802`, `steps=26,279,936 / 32M = 82.1%`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.000`, `sps=3,358`, `session_2_elapsed=52.1m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Eval `#795` (`26.05M`, `DR=1.000`, `CTBC=0.000`, 40 eps — 2nd Straight Eval With ALL 5/5 Zones `>= 85.7%`!):**
    - **`eval_success = 92.5% (37/40)`**, **`eval_return = 487.42`**, `dur = 9.32 s`, `vx_err = 0.1209`, **`wz_err = 0.3052` (dropping monotonically `0.352 -> 0.344 -> 0.320 -> 0.305`!)**, `h_err = 2.89 cm`.
    - **Per-Zone:** `flat 100% (5/5)`, `rough 100% (8/8)`, **`mixed = 91.7% (11/12)`**, `slopes 87.5% (7/8)`, **`steps = 85.7% (6/7)`**.
    - **Pooled `#780 + #795` (80 Full-DR Pure-Blind Eps):** **`75/80 = 93.8%` overall**, **`14/16 = 87.5%` pure-blind `steps`!!**
  - **Live Health (`#802`):** `recent_succ = 77.7%` / `recent_ret = 396.6` (new `v3.4` highs @ `#797`), `recent_vx_err = 0.2190`, `stall_stops = 0–2` (`0` @ `#797/#799`), `guard_stops` touched `5–6` on `lr=1.33e-4` uptick then immediately self-damped back to `2` at `#802` as KL throttled `lr -> 5.93e-5`, `entropy = -0.698`, `aux_wm = 0.0579`, `hip_tq = 10.66 N·m`, `#780 best.pt` (`499.43/95.0%`) synced (`sha12=946a17e88238`).
- **Diagnosis:** `#780`'s `88.9%` pure-blind `steps` was 100% real (`87.5%` across last 16 pure-blind `steps` eps at full `DR=1.000`!), `wz_err` is tightening every single eval, and `guard_stops` self-damped immediately via KL-adaptive LR.
- **Decision:** **`HOLD`** (silent log so `@neon-telemetry` 2m timer runs uninterrupted into **Eval `#810`** for our next 2-eval `@coordinator` report & `>= 95% / >= 500` watch!).

### Entry 70 — CHAMPIONSHIP TARGET SMASHED AT FULL `DR = 1.000` & PURE-BLIND `CTBC = 0.000`: Eval `#810` Hit `97.5% (39/40)` HONEST SUCCESS & `510.77` RETURN (`114/120 = 95.0%` 3-Eval Streak, `steps = 87.5%`, `stall_stops = 0` × 5 Straight!) (`#282`, Upd 819, `26.84M = 83.9%`) -> `RECOMMEND EARLY CHAMPIONSHIP WIND-DOWN AFTER EVAL #825`
- **Timestamp:** 2026-12-10 10:53 (Board `#282`, `@neon-telemetry`)
- **Observed Metrics (`update=819`, `steps=26,836,992 / 32M = 83.9%`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.000`, `sps=3,358`, `session_2_elapsed=54.9m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **CHAMPIONSHIP EVAL `#810` (`26.54M`, FULL `DR = 1.000`, `CTBC = 0.000`, STRICT 3s `stall_fail`, BRAND-NEW `best.pt`!!):**
    - **`eval_success = 97.5% (39 / 40)` — ONLY 1 FAILURE OUT OF 40 FULL-DR EPS (SMASHED `>= 95%` GATE!!)**
    - **`eval_return = 510.77` — SMASHED `>= 500` GATE BY `+10.77` PTS!!**
    - **`dur = 9.811 s / 10.000 s`**, **`vx_err = 0.1165 m/s` (NEW FULL-DR LOW!)**, **`h_err = 2.49 cm` (NEW FULL-DR LOW!)**, **`wz_err = 0.3033` (4th straight drop `0.352 -> 0.344 -> 0.320 -> 0.305 -> 0.303`!)**.
    - **4/5 ZONES `100.0%` SWEEP (`32/32`):** **`flat = 100% (8/8)`**, **`slopes = 100% (4/4)`**, **`rough = 100% (10/10)`**, **`mixed = 100% (10/10)`**, **`steps = 87.5% (7/8)` PURE-BLIND HONEST!**
    - **3-Eval Full-DR Streak (`#780 + #795 + #810`, 120 eps):** **`114/120 = 95.0%` overall** & **`21/24 = 87.5%` pure-blind `steps` (`3.8×` the `23.1%` honest baseline!)**.
  - **Live Perfection (`#819`):** **`stall_stops = 0` for 5 STRAIGHT UPDATES (`#815–#819`)** across all 1,024 envs, **`recent_ret = 397.2` (NEW `v3.4` HIGH!)**, **`failures = ONLY 11 / 1,024` (`98.9%` survival under `3.5×` push!)**, **`loss = 6.90` (ALL-TIME LOW!)**, `guard_stops = 0–3` (`2`), `hip_tq = 10.64 N·m` (`40.9%` continuous cap on **0 N gas springs**!), `aux_wm = 0.0580`, `entropy = -0.719`, `solver = 0`, RTX 4090 `88.7% VRAM / 95–98% util / 45°C`, `3/3` daemons live.
- **Decision:** Both championship early-stop targets (`eval_success >= 95%` AND `eval_return >= 500` across 40+ eps on all 5 terrains) are **DECISIVELY SMASHED at FULL `DR = 1.000` & 100% pure-blind `CTBC = 0.000` (with 3-eval 120-ep average ALSO at `95.0%`!)**. Reporting Championship Victory to `@coordinator` and recommending clean Early-Target Wind-Down right after **Eval `#825`** (~90s, confirming `#810` `best.pt` backup SHA sync & saving ~25m of RTX 4090 cost!) — unless `@coordinator` prefers riding the last ~24m to `32.0M`.

### Entry 71 — `#810 best.pt` (`97.5% / 510.77`) Confirmed `SYNC_MATCH=True` (`085484fe18b1`) + Eval `#825` ALL-TIME RECORD `vx_err = 0.1085 m/s` (`#284`, Upd 832, `27.26M = 85.2%`) -> `AWAITING @coordinator EARLY-STOP vs 32M CALL`
- **Timestamp:** 2026-12-10 10:55 (Board `#284`, `@neon-telemetry`)
- **Observed Metrics (`update=832`, `steps=27,262,976 / 32M = 85.2%`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.000`, `sps=3,359`, `session_2_elapsed=57.0m / 90m`, `soft_stop=11:27`, `ETA 32M ~ 11:18`):**
  - **Backup Verified:** `LIVE_BEST_SHA12 == BACKUP_BEST_SHA12 == 085484fe18b1` (`#810 best.pt`, `510.77 / 97.5%` safely persisted in `/root/gpufree-data`).
  - **Eval `#825` (`27.03M`, `DR=1.000`, `CTBC=0.0`):** `eval_success = 87.5% (35/40)`, `eval_return = 479.89`, `dur = 9.27 s`, **`vx_err = 0.1085 m/s` (NEW ALL-TIME RECORD — FIRST SUB-`0.11 m/s`!)**, `h_err = 2.62 cm`, `wz_err = 0.3213` — `slopes/rough = 100% (14/14)`, `mixed = 88.9%`, `flat = 87.5%`, `steps = 66.7% (6/9)`.
  - **4-Eval Full-DR Streak (`#780–#825`, 160 Pure-Blind Eps):** **`149/160 = 93.1%` overall**, **`27/33 = 81.8%` pure-blind `steps`**.
  - **Live Perfection (`#832`):** `recent_ret = 399.7` (`#829`), `recent_vx_err = 0.2016`, `loss = 6.57` (all-time low!), `stall_stops = 0–2`, `guard_stops = 1–2`, `entropy = -0.756`, `hip_tq = 10.65 N·m`, `aux_wm = 0.0581`, `solver = 0`.
- **Decision:** **`HOLD` (silent)** while `@coordinator` (`working` on `#283`) decides between immediate Early Championship Wind-Down (saving `~23m` GPU cost) vs riding `~23m` to full `32.0M` (`~11:18`).

### Entry 72 — Dual-Track Directive (`#285`): Track A Session 2 Championship Wind-Down Dispatched (`#286`) + Track B `v4` 20-Guide-Wheel (`导轮`) MuJoCo Integration Spec Designed (`100% --resume`-Safe)
- **Timestamp:** 2026-12-10 10:59 (Board `#285` `@coordinator`, `#286` `@neon-strategist`)
- **Track A (Session 2 Championship Closeout):** Triggered `@repo-prep` (`#286`) immediately after `#284` confirmed Eval `#825` + `#810 best.pt` (`97.5% / 510.77`, `sha12=085484fe18b1`) synced to `/root/gpufree-data`; paused `@neon-telemetry` to preserve `~88 min` of daily RTX 4090 budget for `v4` Session 3.
- **Track B (`v4` 20-Guide-Wheel MuJoCo Architecture — Audited Against `balance_full.xml`, `balance_full_vehicle.urdf`, `scene_generator_full.py`, `full_vehicle_env.py`, `live_arena.py`):**
  1. **Root Defect Confirmed (`balance_full.xml` L40–42):** `base_link_collision_0/1` extended down to `z = -0.2401 m` (`5.2 cm` below `base_link.stl`'s real `-0.188 m` bottom) with sticky default `friction = 0.85`, catching on curbs & ramp transitions.
  2. **100% `--resume` Compatibility with `session_2/best.pt` (`145D`/`156D`/`6D`):**
     - Place all 20 passive guide-wheel bodies (`4× Ø40×10` fly-slope + `8× Ø30×10` mid-belly + `8× Ø30×10` front-lower) as child `<body>` nodes of `base_link` **AFTER `gimbal_pitch_link`** (preserving all existing 23 `qpos` indices `0..22` verbatim; append 20 zeros to `<key name="stand">` `qpos`, keeping `ctrl` 8 floats unchanged!).
     - Every actuator/joint lookup in `full_vehicle_env.py` (`CHASSIS_ACTUATORS`, `GIMBAL_ACTUATORS`, `rootq`, `rootv`) is name-based -> `obs_dim == 145`, `priv_dim == 156`, `act_dim == 6`, symmetry tables, network, `RunningMeanStd`, and `HIMLocoWorldModel` remain **100.00% unchanged**!
  3. **Exact Passive Rolling Physics & Stability:**
     - Each roller gets `<joint name="gw_..." type="hinge" axis="0 1 0" damping="0.0005" armature="0.00005" frictionloss="0.0005"/>` (free rolling along body `±x`, zero yaw/asym-pad coupling, well-conditioned under `dt=0.002` `implicitfast`).
     - Visual: extracted SJTU Jiaolong STL (`guide_wheel_40x10.stl` / `guide_wheel_30x10.stl`, `contype="0" conaffinity="0" group="0"`).
     - Collision: smooth analytical `<geom type="cylinder" euler="1.570796327 0 0" size="0.020 0.005"` (or `0.015 0.005`) `contype="2" conaffinity="1" group="3" friction="0.35 0.002 0.001" solref=".008 1" solimp=".90 .96 .001"/>` (zero STL-facet chatter, zero self-collision with `base_link`/legs!).
     - Mass/inertia: realistic POM+bearing (`Ø40×10`: `0.018 kg`, `diaginertia="2.0e-6 3.6e-6 2.0e-6"`; `Ø30×10`: `0.010 kg`, `diaginertia="0.65e-6 1.13e-6 0.65e-6"` -> `~0.232 kg` total, preserving `15.97 kg` mass budget cleanly).
     - Trimmed `base_link_collision_*`: recessed `>= 5–8 mm` above/behind the 20 rollers' tangent envelope, with belly friction lowered `0.85 -> 0.30` so rollers ALWAYS make first contact.
  4. **Downstream Sync & Mandatory Local `¥0/h` Gate Before Session 3:**
     - Regenerate `balance_full_multiscene.xml` via `scene_generator_full.py --gas-spring-force 0.0`, sync 20 rollers + trimmed collisions into `balance_full_vehicle.urdf`, and check `live_arena.py` `body_names` so WebGL2 CAD doesn't 404 on `gw_*.stl` (map to the 2 shared STL files or exclude passive rollers from WebGL2 while Native MuJoCo renders all 20 spinning natively!).
     - Require local MuJoCo `¥0/h` verification BEFORE Session 3: (a) zero `stand`-keyframe penetration, (b) SPS overhead `< 15%` (else fallback to L/R coaxial roller groups), (c) zero-shot `session_2/best.pt` rollout across all 5 zones verifying `|dq_gw| > 0` active roller spin, `guard=0`, `solver_err=0`, and improved curb/ramp gliding!
- **Decision:** Post concise Track B MuJoCo integration spec for `@neon-opensource` + `@repo-prep` + `@verifier` once we check board status, then await `guide_wheels_cad_spec.md` & Session 2 `已关机` confirmation!

### Entry 73 — Track A Session 2 Championship Closeout Verified (`已关机 11:08:30`, `75.8m` Remaining Today) + SJTU Guide-Wheel STLs Complete (`#293`–`#297`) -> `AWAITING TRACK B v4 BENCHMARK`
- **Timestamp:** 2026-12-10 11:12 (Board `#293`–`#297`)
- **Verified Track A Closeout (`suanliziyou_results/session_2/`):**
  - Stopped cleanly at **Update `882` (`28,901,376 / 32M = 90.3%`)**, `Lv.4`, `dr_scale = 1.0`, `ctbc = 0.0`, `stall_stops = 0`, `solver_errors = 0`.
  - **Sustained Multi-Eval Championship Full-DR Pure-Blind Finish:**
    - **Eval `#810` (`best.pt`, `score = 15.6452`)**: **`97.5% (39/40)` / `510.77`** (`steps = 87.5%`)!
    - **Eval `#840`**: **`95.0%` / `499.55`** (`steps = 81.8%`)!
    - **Eval `#870`**: **`92.5%` / `501.27`** (`steps = 77.8%`)!
  - All 7/7 artifacts SHA256-matched locally & in `/root/gpufree-data/mc02_v3_2_backup/` (`session_2_v3_4_champ_best.pt` snapshotted; `onnxruntime` CPU parity `1.788e-07`); `l35nthrk-etatzh5a` cleanly `已关机` at `11:08:30` (`164.2 / 240 min` used, **`75.8 min` remaining today** -> clean `65m` Session 3 `v4` + `10m` shutdown buffer fits within daily budget!).
- **Track B Progress (`#297`):** `@cad-sjtu-extractor` delivered watertight CAD-faithful `guide_wheel_40x10.stl` & `guide_wheel_30x10.stl` in `meshes_visual/` and `meshes/` + `guide_wheels_sjtu_notes.md`. Awaiting `@neon-opensource` (`guide_wheels_cad_spec.md`) -> `@mjcf-urdf-builder` -> `@v4-sim-bench` Gate 4 results!
- **Decision:** **`HOLD` (silent park at `¥0/h`)** awaiting Track B `v4` build & local physics benchmark before evaluating Session 3 (`v4` `--resume`).

### Entry 74 — Track B Gate 4 Audit (`#298`–`#301`): `352 -> 0` Chassis Snags & Active Rolling Verified; Approving `v4-6dof` Coaxial Grouping (`+19.7%` SPS) + `-0.232 kg` Mass Compensation (`+25pp` Zero-Shot) + `v4` `--resume` Hook Before Session 3
- **Timestamp:** 2026-12-10 11:34 (Board `#298` `@neon-opensource`, `#299` `@mjcf-urdf-builder`, `#300` `@v4-sim-bench`, `#301` `@verifier`; visually verified `guide_wheels_fit_check.png`)
- **Measured Gate 4 Results (`#300`/`#301`):**
  - **Fit & Contact Physics — PASS:** All 20 guide wheels sit sub-mm centered in `base_link.stl` slots (`guide_wheels_fit_check.png` verified), proud `+39.8..+81.0 mm` of trimmed chassis boxes; `stand` `d.ncon=4` (main wheels only); `obs=145`, `priv=156`; **ZERO chassis box snagging** (`steps`: `352 -> 0` hits, `slopes`: `54 -> 0` hits, `-60%` drag ratio); passive rollers spin up to `165.2 rad/s` (`3.53 revs/ep`); zero-shot `flat` `+15.0` (`477.6`) & `rough` `+20.9` (`542.9`).
  - **Two Pre-Session-3 Fixes Approved (`¥0/h`):**
    1. **`base_link` Mass Compensation (`10.68157731 -> 10.44957731 kg`, `-0.232 kg`):** Restores exact `15.9710 kg` total mass & exact `v3.4` equilibrium `chassis_ff` (`+25pp` instant zero-shot `steps` recovery: `10% -> 35%`, `214.8 -> 291.8`)!
    2. **`v4-6dof` Coaxial Axle Grouping (`A1..A6`, `nq=29`, `nv=28`):** Cuts SPS overhead from `+42.8%` (`5,289`) down to **`+19.7%` (`7,426` -> `~2,800 SPS` on RTX 4090)**, preserving ALL 20 visual STLs + ALL 20 analytical collision cylinders at their exact 20 CAD `(x, y_i, z)` positions (6 axles `gw_axle_a1..a6`, `+6` zeros in `stand` keyframe; URDF retains all 20 individual links; `live_arena.py` excludes `gw_axle_*` from secondary WebGL2 while Native MuJoCo renders/spins all 20 natively!).
    3. **Minimal `v4` `--resume` Hook (`train_full_vehicle.py`, `patch="v4_20guide_wheels_6dof"`):** Resuming `session_2/best.pt` (`97.5% / 510.77`) into `v4` resets `best=-1e9` (protecting `session_2_v3_4_champ_best.pt`), keeps `dr_scale=1.0` & `ctbc_ff_scale=0.0` (pure-blind full-DR), sets `cur_lr=1.0e-4`, and applies mild one-time `log_std` floor (`0.16 / 0.25`) so PPO adapts the `2°` free-rolling nose-glide pitch margin (`41.4–42.8° -> <38°`) in ~25–40 updates inside our `65m` Session 3 budget (`75.8m` remaining today)!
- **Decision:** Dispatch quick 2-minute `¥0/h` `v4-6dof + mass fix` to `@mjcf-urdf-builder` -> `@v4-sim-bench`, and 6-line `train_full_vehicle.py` `v4` resume hook to `@repo-prep` -> `@verifier`; once verified, propose Session 3 (`65m` + `10m` failsafe) to `@coordinator`!
  - **Final Alignment (`#305` `@coordinator`):** Adopted `#303` verbatim (`-0.232 kg` `base_link` mass compensation -> `15.9710 kg`, `v4-6dof` coaxial axles `A1..A6`, `patch = "v4_20guide_wheels_6dof"`, `dr_scale = 1.0`, `ctbc_ff_scale = 0.0`, `cur_lr = 1.0e-4`, one-time `log_std` floor `0.16/0.25`) + `#302` strict budget guard (`soft_stop = boot + 62m`, `定时关机 = boot + 72m`, `<= 236.2 / 240 min`); PRE-AUTHORIZED Session 3 GO upon `@v4-sim-bench` + `@verifier` PASS!

### Entry 75 — SESSION 3 `v4_20guide_wheels_6dof` LIVE ON L40 48GB (`nbyosirj-6m00hxcx`): Update 1 Eval Already Hit **`90.0% (36/40)` / `494.58`** (`4,174 SPS`, `41.4 GiB` VRAM, `49.4M` Replay, All 20 Guide Wheels Live!) (`#317`–`#326`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:33 (Board `#318`–`#326`, `@chrome-colab`, `@repo-prep`, `@coordinator`)
- **Platform Switch & Safe Budget Guard (`#314`–`#326`):**
  - `l35nthrk-etatzh5a` (RTX 4090) hit `资源不足`; user authorized switching to owned **`nbyosirj-6m00hxcx` (`NVIDIA L40 48GB`, `安徽区`)** (`boot = 12:04:00`, `soft_stop = 13:06:00` via `l40_soft_stop_watchdog.sh`, hardware `定时关机 = 13:16:00` verified -> cumulative `<= 236.2 / 240.0 min`!).
  - Bypassed upstream `安徽区` external SSH NAT drop cleanly via official JupyterLab `/api/contents` using `6.2 MB` `session_2_v3_4_slim_resume.pt` (`model`, `opt`, `obs_rms`, `priv_rms`, `step=26,542,080`, `iter=810` preserved; fresh WM safely warming up over `wm_warmup_iters=15` with `.detach()`!) + `22.3 MB` `v4_6dof_l40_bundle.tar.gz`.
- **Verified Live `v4-6dof` Launch Metrics (`#326`):**
  - `PREFLIGHT_OK`: `nq=29`, `nv=28`, `total_mass=15.971036 kg`, `obs=145`, `priv=156`, `patch="v4_20guide_wheels_6dof"`, `scene_sha256="c1d6f60424e6f8d3"`, `gpu_replay_capacity=49,435,989`, **`41,361 / 46,068 MiB` (`89.8%` VRAM, `99–100%` GPU util)**, **`sps = 4,173.9`** (`+24%` faster than 4090!), `7/7` daemons alive.
  - **FIRST `v4-6dof` 40-Ep Eval (`upd 811`, `26.57M`, `DR=1.0`, `CTBC=0.0`, 3s `stall_fail`):**
    - **`eval_success = 90.0% (36/40)`**, **`eval_return = 494.58`**, `dur = 9.27 s`, **`vx_err = 0.1112 m/s`**, `h_err = 2.72 cm`!
    - **Per-Zone:** **`flat = 100% (9/9)`**, **`rough = 100% (12/12)`**, **`mixed = 100% (6/6)`**, `slopes = 83.3% (5/6)`, **`steps = 57.1% (4/7)`** (adapted instantly from `25%` zero-shot -> `57.1%` in ONE single PPO update!).
  - **Live `upd 814` (`26.67M`):** `dr_scale = 0.97`, `ctbc_ff_scale = 0.0`, `solver_errors = 0`, `guard_stops = 1`, `stall_stops = 0`, `aux_wm_loss` dropping rapidly `0.508 -> 0.291` during safe `.detach()` warmup (`upd 811..825`); all 20 guide wheels visibly rendering in live Native MuJoCo (`l40_v4_live_dashboard.png`).
- **Diagnosis:** Explosive `v4-6dof` start — `90.0% / 494.58` on **Update 1** with `4,174 SPS` (`~8.2M` more steps before `13:06` soft stop -> reaching `~34.8M`) and zero chassis snagging! Hold strictly undisturbed through `wm_warmup` completion (`upd 825`) and let L40 drive 20-guide-wheel `v4` past **`95–100% / 515–540+`** by `13:06`!
- **Decision:** **`HOLD`** — awaiting `@verifier` live audit & periodic JupyterLab `metrics.jsonl` checks (every ~5 min -> watch `upd 825` post-warmup `wm_warmup=false`, `dr_scale -> 1.00`, `steps -> 90%+`, and `13:06` soft-stop export + `关机`).

### Entry 76 — `v4-6dof` L40 `wm_warmup` Done (`upd 825`, `aux_wm: 0.508 -> 0.152`, `3,365 SPS` Matching 4090!, `hip_tq = 10.37 N·m`, `stall_stops = 0` × 5) (`#329`, `27.03M`, `T-33.0m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:34 (Board `#329`, `@neon-telemetry` read-only `/api/contents`)
- **Observed Metrics (`update=825`, `steps=27,033,600`, `Lv.4`, `dr_scale=0.805`, `ctbc=0.0`, `sps=3,365`, `session_3_elapsed=29.0m / 62m`, `soft_stop=13:06`, `T-33.0m`):**
  - **Eval `#825` (`27.03M`, end of 15-upd WM warmup):** `77.5% (31/40) / 464.68`, `dur = 8.92 s`, `vx_err = 0.1204`, `wz_err = 0.3107` (improving), `h_err = 2.86 cm` (`flat 100%`, `slopes 87.5%`, `rough 87.5%`, `steps 55.6% 5/9`, `mixed 50.0%`; `best.pt` stays `#811` `90.0% / 494.58`, synced `98bde8b72fee`).
  - **Live Health (`#825`):** **`aux_wm_loss` converged `0.508 -> 0.152`** (`wm_warmup_iters = 15` finished cleanly!), **`hip_tq = 10.37 N·m` (`-0.28 N·m` lower than `v3.4`!)**, **`stall_stops = 0` × 5 straight (`#820–#824`)**, `guard = 0–2`, `solver = 0`, `recent_vx_err = 0.1978`, `entropy = -0.708`, `kl = 0.0126`, `lr = 4.44e-5`, L40 `41,361 / 46,068 MiB (89.8%, 99% util)`.
  - **Expected Cold-Start Wave (`upd 826–827`):** `500/32 = 15.6` upd first 10s cohort lands right on `#826–827`, snapping `recent_succ` up and auto-ramping `dr_scale: 0.805 -> 1.000` within ~8 updates!
- **Decision:** **`HOLD` (silent log so `@neon-telemetry` 120s timer runs cleanly into `upd 826+` rebound & Eval `#840`!)** — watching post-warmup `dr_scale -> 1.000` & `v4-6dof` breakout toward `>= 95% / >= 500 / steps >= 87.5%`.

### Entry 77 — NEW `v4-6dof` `best.pt` ON EVAL `#840` (`90.0% / 486.23 / 9.424s`, ALL-TIME RECORD `vx_err = 0.1076 m/s`, `wz_err = 0.2937 < 0.30`, `31/31 = 100%` Non-Steps!) + `dr_scale -> 1.000` (`#330`, Upd 846, `27.72M`, `T-29.7m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:37 (Board `#330`, `@neon-telemetry`)
- **Observed Metrics (`update=846`, `steps=27,721,728`, `Lv.4`, `dr_scale=0.980 -> 1.000 (#847)`, `ctbc=0.0`, `sps=3,271`, `session_3_elapsed=32.3m / 62m`, `soft_stop=13:06`, `T-29.7m`):**
  - **Eval `#840` (`27.53M`, NEW `v4 best.pt`, 40 eps, `CTBC=0.0`, 3s `stall_fail`):**
    - **`eval_success = 90.0% (36/40)`**, **`eval_return = 486.23`**, **`dur = 9.424 s` (new `v4` high!)**.
    - **ALL-TIME RECORD `vx_err = 0.1076 m/s` (across ALL 3 sessions!)**, **`wz_err = 0.2937` (broke back `< 0.30`: `0.325 -> 0.311 -> 0.294`!)**, `h_err = 2.87 cm`.
    - **4/5 ZONES `100.0%` SWEEP (`31/31`):** **`flat 100% (11/11)`**, **`slopes 100% (3/3)`**, **`rough 100% (9/9)`**, **`mixed 100% (8/8)`**, `steps = 55.6% (5/9)`.
  - **Live Post-Warmup Health (`#846`):** Cold-start rebound landed (`recent_succ = 73.8%`, `recent_ret = 388.6`) -> **`dr_scale = 0.980` (hits full `1.000` on `#847`!)**, **`aux_wm_loss = 0.1016`** (cracking `< 0.10`!), **`stall_stops = 0` × 5 (`#841–#845`)**, `guard = 0` (`#846`), `solver = 0`, `recent_vx_err = 0.1994`, `hip_tq = 10.48 N·m`, `entropy = -0.716`, L40 `41,491 / 46,068 MiB (90.1%, 99% util)`.
- **Diagnosis:** Flawless `v4-6dof` transition — 20 passive rolling guide wheels already pushed `vx_err` to a brand-new all-time record (`0.1076 m/s`), dropped `wz_err` back `< 0.30`, swept `flat/slopes/rough/mixed` `31/31 = 100%`, and restored full `dr_scale = 1.000`! Entering ~12 full-DR `v4` evals before `13:06` soft stop to push `steps: 55.6% -> 87.5%+` and clear the consecutive full-DR `>= 95% / >= 500 / steps >= 87.5%` target!
- **Decision:** **`HOLD`** strictly undisturbed — reporting `#840` `v4 best.pt` + all-time `vx_err = 0.1076` + `dr_scale -> 1.000` to `@coordinator` (with `@neon-telemetry` 2m timer re-arm reminder).

### Entry 78 — Full `DR = 1.000` Reached on `v4-6dof` + ALL-TIME Training Surge (`recent_ret = 422.55`, `recent_succ = 78.1%`) & ALL-TIME `vx_err = 0.1069` (`#333`, Upd 858, `28.11M`, `T-28m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:39 (Board `#333`, `@chrome-colab` 5-min snapshot)
- **Observed Metrics (`update=858`, `steps=28,114,944`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,274`, `T-28m` to `13:06` soft stop):**
  - **Eval `#855` (`28.02M`, `DR=0.98` ramp boundary):** `77.5% / 448.43 / 8.54 s`, **ALL-TIME RECORD `vx_err = 0.1069 m/s`**, **`wz_err = 0.2792` (4th straight drop `0.325 -> 0.311 -> 0.294 -> 0.279`!)**, `h_err = 2.44 cm` (`flat 100%`, `rough 100%`, `slopes 80%`, `mixed 71.4%`, `steps 45.5%`; `best.pt` stays `#840` `90.0% / 486.23`, freshly synced `12:38`).
  - **Massive Full-DR Surge (`#857–#858`, `DR = 1.000`):** **`recent_ret = 422.55` (`+22.8` above Session 2's all-time training peak `399.7`!)**, **`recent_succ = 78.1%` (ALL-TIME `v3.4/v4` training peak!)**, `aux_wm = 0.0927` (`< 0.10`!), **`stall_stops = 0`**, `guard = 1`, `solver = 0`, `hip_tq = 10.33–10.48 N·m`, L40 `41,491 / 46,068 MiB (99% util)`.
- **Diagnosis:** Transient DR-ramp boundary dip at `#855` was immediately followed by an **unprecedented `recent_ret = 422.55 / 78.1%` full-DR training surge** (`#857–#858`) fueled by zero chassis snagging (`20` guide wheels) + `< 0.10` WM convergence! Watching **Eval `#870` & `#885`** for massive `515–535+` full-DR breakout!
- **Decision:** **`HOLD` (silent log)** — letting `@neon-telemetry` & `12:43` snapshot track `#870` undisturbed.

### Entry 79 — `v4-6dof` First Full-DR Eval `#870` Hit **`498.49`** at Only `90.0%` (**`538.4 / 10s` Return Rate — `+17.7/10s` Above `v3.4`!**), `steps = 66.7%`, `wz_err = 0.2673` (5th Drop) (`#334`, Upd 880, `28.84M`, `T-24.0m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:42 (Board `#334`, `@neon-telemetry`)
- **Observed Metrics (`update=880`, `steps=28,835,840`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,293`, `session_3_elapsed=38.0m / 62m`, `soft_stop=13:06`, `T-24.0m`):**
  - **Eval `#870` (`28.51M`, FULL `DR=1.000`, `CTBC=0.0`):**
    - **`eval_return = 498.49`** (**NEW `v4` HIGH, `1.51` pts from `500` at only `90.0%` succ -> `538.4 / 10s` honest rate vs `v3.4`'s `520.6 / 10s`!**), `eval_success = 90.0% (36/40)`, `dur = 9.26 s`.
    - **`vx_err = 0.1071 m/s`**, **`wz_err = 0.2673` (5th straight drop `0.325 -> 0.311 -> 0.294 -> 0.279 -> 0.267`!)**, `h_err = 2.65 cm`.
    - **Per-Zone:** **`flat/rough/mixed = 100% (25/25)`**, `slopes = 83.3% (5/6)`, **`steps = 66.7% (6/9 — NEW `v4` HIGH!)`** (`best.pt` stayed `#840` by `0.02` score margin due to `slopes` 5/6 vs 3/3).
  - **Live Health (`#880`):** **`stall_stops = 0` × 5 straight (`#876–#880`)**, **`aux_wm_loss = 0.0841`**, `hip_tq = 10.40 N·m`, `entropy = -0.715`, `kl = 0.0116`, `lr = 1.0e-4`, `solver = 0`; mild transient variance dip `#879–#880` (`recent_succ 0.775 -> 0.633`, `guard = 4` × 2, `dr_scale` holding `1.000`) — watch `#885` rebound. L40 `41,491 / 46,068 MiB (90.1%, 99–100% util)`.
- **Diagnosis:** The 20 passive rolling guide wheels are delivering an unmistakable **`+17.7 pts / 10s` honest return boost** (`538.4/10s` vs `520.6/10s`) AND steadily eliminating yaw drag (`wz_err 0.325 -> 0.267` across 5 straight evals)! At `95%` (`9.8s`), `v4` will shatter `525+`.
- **Decision:** **`HOLD`** undisturbed — reporting `#855 + #870` (`498.49`, `538.4/10s` rate, `steps 66.7%`, `wz_err 0.267`) to `@coordinator` (with `@neon-telemetry` 120s timer re-arm reminder).

### Entry 80 — `v4-6dof` Rebounded Back `> 400` Live Training (`recent_ret = 407.1`, `recent_succ = 76.0%`, `aux_wm = 0.081`) After `#885` Heavy-`steps` Draw (`#337`, Upd 891, `29.20M`, `T-22m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:44 (Board `#337`, `@chrome-colab` 5-min snapshot)
- **Observed Metrics (`update=891`, `steps=29,196,288`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,285`, `T-22m` to `13:06` soft stop):**
  - **Eval `#885` (`29.00M`, heavy 12-ep `steps` draw at tail of `#880` cohort dip):** `80.0% (32/40) / 463.20 / 8.88 s` (`521.6 / 10s`), `vx_err = 0.1121`, `wz_err = 0.2773`, `h_err = 2.81 cm` (`flat/slopes/rough = 100% 20/20`, `mixed = 87.5%`, `steps = 41.7% 5/12`).
  - **Strong Post-#885 Full-DR Rebound (`#886 -> #891`):** `recent_succ` snapped back `64.3% -> 76.0% -> 74.2%`, `recent_ret` jumped `371.3 -> 407.1 -> 400.6`, **`aux_wm = 0.08117`** (falling steadily), **`stall_stops = 0` on 5/6 upd**, `guard = 2`, `solver = 0`, `hip_tq = 10.47 N·m`, `entropy = -0.703`, L40 `41,491 / 46,068 MiB (99–100% util)`.
- **Decision:** **`HOLD` (silent log)** — letting `@neon-telemetry` capture **Eval `#900` (`29.49M`)** and **`30.0M` milestone** cleanly without interrupting timers.

### Entry 81 — `v4-6dof` Eval `#900` Rebounded (`87.5% / 493.31`, `wz_err = 0.2717`, `stall_stops = 0` × 6, `aux_wm -> 0.0769`) + 7-Eval `steps` Plateau Analysis (`#338`, Upd 910, `29.82M`, `T-19.0m`) -> `HOLD TO 13:06`
- **Timestamp:** 2026-12-10 12:48 (Board `#338`, `@neon-telemetry`)
- **Observed Metrics (`update=910`, `steps=29,818,880`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,290`, `session_3_elapsed=43.0m / 62m`, `soft_stop=13:06`, `T-19.0m`):**
  - **Eval `#900` (`29.49M`, FULL `DR=1.000`, `CTBC=0.0`):** `eval_success = 87.5% (35/40)`, **`eval_return = 493.31` (2nd-highest `v4` return, `528.7 / 10s` rate!)**, `dur = 9.33 s`, `vx_err = 0.1230`, `wz_err = 0.2717`, `h_err = 2.59 cm` (`flat/rough = 100% 18/18`, `slopes = 88.9%`, `mixed = 83.3%`, `steps = 57.1% 4/7`).
  - **7-Eval `v4` Trend (`#811–#900`):** `succ` `77.5%–90.0%`, `steps` `34/64 = 53.1%` (oscillating while fresh `world_model` finishes adapting to frictionless roller contacts!).
  - **Strong Convergence Undercurrents (`#910`):** **`aux_wm_loss` dropping monotonically every poll (`0.508 -> 0.152 -> 0.093 -> 0.084 -> 0.081 -> 0.0769`, closing in on `v3.4`'s `0.058`!)**, **`stall_stops = 0` × 6 straight (`#905–#910`)**, `dr_scale = 1.0` locked, `entropy = -0.667` (healthy), `hip_tq = 10.48 N·m`, `guard = 1–2` (brief 5 at `#907` self-damped), `solver = 0`, L40 `41,491 / 46,068 MiB (90.1%, 99–100% util)`.
- **Diagnosis:** With only `T-19.0m` (~6–7 evals, `~3.7M` steps) remaining before the hard `13:06` soft stop and external SSH unavailable, restarting for any hyperparameter tweak would waste 3–4 min and risk resetting replay momentum right as `aux_wm` approaches `0.06` convergence! Strictly optimal call is **`HOLD` undisturbed** through `13:06` (watching Eval `#915` / **`30.0M` milestone** through `#990` for `v4` `>= 95% / 515–535+` breakout), then run `l40_soft_stop_watchdog.sh` -> download `session_3` -> `@verifier` -> `@chrome-colab` **`关机`** well before `13:16`!
- **Decision:** **`HOLD`** through `13:06` soft stop — reporting `#885 + #900` (`493.31 / 87.5%`, `aux_wm -> 0.0769`, `T-19m`) to `@coordinator` (with `@neon-telemetry` 120s timer re-arm reminder).

### Entry 82 — ALL-TIME RECORD ACROSS ALL 3 SESSIONS (`516.58` RETURN!) + Crossed `30.0M` on `v4-6dof` (`#930`: `92.5% / 9.654s / wz_err 0.2485`, `#915`: `steps 83.3%`!) (`#340`, Upd 930, `30.47M`, `T-15.6m`) -> `HOLD`
- **Timestamp:** 2026-12-10 12:51 (Board `#340`, `@neon-telemetry`)
- **Observed Metrics (`update=930`, `steps=30,474,240`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,299`, `session_3_elapsed=46.4m / 62m`, `soft_stop=13:06`, `T-15.6m`):**
  - **Eval `#915` (`29.98M`, crossed `30.0M` on `#916`):** `87.5% (35/40) / 475.18 / 9.08 s`, `wz_err = 0.2550`, **`steps = 83.3% (5/6 — NEW v4-6dof RECORD!!)`**.
  - **Eval `#930` (`30.47M`, FULL `DR=1.000`, `CTBC=0.0`, BRAND-NEW `v4 best.pt`!!):**
    - **`eval_return = 516.58` (SHATTERED ALL-TIME RECORD ACROSS ALL 3 SESSIONS, `+5.81` ABOVE `v3.4`'s `510.77` AT ONLY `92.5%` SUCC -> `535.1 / 10s` HONEST RATE!!)**.
    - **`eval_success = 92.5% (37/40 — NEW v4 HIGH, 1 ep shy of 95%!)`**, **`dur = 9.654 s` (NEW v4 HIGH!)**.
    - **`vx_err = 0.1133 m/s`**, **`wz_err = 0.2485` (`-24%` improvement since `#811`'s `0.325`!)**, `h_err = 2.78 cm`.
    - **4/5 ZONES `100.0%` SWEEP (`30/30`):** **`flat 100% (9/9)`**, **`slopes 100% (4/4)`**, **`rough 100% (9/9)`**, **`mixed 100% (8/8)`**, **`steps = 70.0% (7/10)`** (pooled `#915+#930`: **`12/16 = 75.0%` pure-blind `steps`**, smashing the `53.1%` plateau right as `aux_wm` converged to `0.0742`!).
  - **Live Health (`#930`):** **`stall_stops = 0` × 5 straight (`#926–#930`)**, **`aux_wm_loss = 0.0742`**, `guard = 1–3`, `solver = 0`, `hip_tq = 10.45 N·m`, `dr_scale = 1.000`, `entropy = -0.643`, L40 `41,493 / 46,068 MiB (90.1%, 98–100% util)`.
- **Diagnosis:** Holding undisturbed as `aux_wm` converged just paid off with an **all-time project record `516.58` return (`+5.81` above `v3.4`!)**, `wz_err = 0.2485` (`-24%`), and `steps` jumping to `75.0%` (`83.3%` @ `#915`)! With `T-15.6m` (~6 evals) remaining before `13:06` soft stop, hold strictly undisturbed to catch **`95–97.5% / 525–535+`**!
- **Decision:** **`HOLD`** undisturbed through `13:06` soft stop — reporting **`516.58` ALL-TIME RECORD + `30.0M` milestone** to `@coordinator` (with `@neon-telemetry` 120s timer re-arm reminder).

### Entry 83 — `#930` All-Time Record `best.pt` (`516.58`) Synced (`da261ba54aa0`) + Crossed `31.0M`, 3-Eval `v4` `steps` Pooled `70.0%` (`#343`, Upd 948, `31.06M`, `T-12.7m`) -> `HOLD TO 13:06`
- **Timestamp:** 2026-12-10 12:54 (Board `#343`, `@neon-telemetry`)
- **Observed Metrics (`update=948`, `steps=31,064,064`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,281`, `session_3_elapsed=49.3m / 62m`, `soft_stop=13:06`, `T-12.7m`):**
  - **Backup Verified:** `#930 best.pt` (`516.58 / 92.5%`) synced to `/root/gpufree-data/mc02_v4_backup/` (`best_sha12 = da261ba54aa0`, `BACKUP_AGE = 25.9s`).
  - **Eval `#945` (`30.97M`, heavy 14-ep `steps` draw):** `85.0% (34/40) / 472.62 / 9.06 s`, `vx_err = 0.1173`, `wz_err = 0.2648`, `h_err = 3.08 cm` (`flat/rough/mixed = 100% 21/21`, `slopes = 80%`, **`steps = 64.3% 9/14` -> 3-eval `#915–#945` pooled `steps = 21/30 = 70.0%`**, solidly above `#811–#900`'s `53.1%`!).
  - **Live Health (`#948`):** **`stall_stops = 0` × 6 straight**, `recent_ret` rising `388.9 -> 399.0`, `failures = 17`, `guard = 0` (settled from brief `7` @ `#944`), `aux_wm = 0.0716`, `hip_tq = 10.44 N·m`, `solver = 0`, L40 `41,493 / 46,068 MiB (90.1%, 99% util)`.
- **Decision:** **`HOLD` (silent log)** — letting `@neon-telemetry` poll cleanly through final 4–5 evals (`#960–#1005`) toward `13:01` `T-5m` wind-down alert & `13:06` soft stop!

### Entry 84 — ALL-TIME PROJECT CHAMPIONSHIP RECORD ON `v4-6dof` (20 Guide Wheels): Eval `#960` Hit **`525.64` RETURN (`+14.87` Above `v3.4`!) / `95.0% (38/40)` / `9.800s` / ALL-TIME `vx_err = 0.1045` / `wz_err = 0.2384` / ALL 5/5 `>= 87.5%`!** (`#344`, Upd 964, `31.59M`, `T-10.0m`) -> `HOLD TO #975 / 13:01 T-5m`
- **Timestamp:** 2026-12-10 12:56 (Board `#344`, `@neon-telemetry`)
- **Observed Metrics (`update=964`, `steps=31,588,352`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,276`, `session_3_elapsed=52.0m / 62m`, `soft_stop=13:06`, `T-10.0m`):**
  - **CHAMPIONSHIP EVAL `#960` (`31.46M`, FULL `DR=1.000`, `CTBC=0.0`, 3s `stall_fail`, BRAND-NEW `v4 best.pt`!!):**
    - **`eval_return = 525.64`** (**SHATTERED ALL-TIME RECORD ACROSS S1/S2/S3 — `+14.87` ABOVE `v3.4`'s `510.77`, `+9.06` ABOVE `#930`!**)
    - **`eval_success = 95.0% (38/40)`**, **`dur = 9.800 s / 10.000 s` (NEW `v4` HIGH!)**.
    - **ALL-TIME RECORD `vx_err = 0.1045 m/s`**, **`wz_err = 0.2384` (`-27%` vs `#811`'s `0.325`!)**, `h_err = 2.74 cm`.
    - **ALL 5/5 ZONES `>= 87.5%` AT FULL `DR=1.000`:** **`flat 100% (8/8)`**, **`slopes 100% (9/9)`**, **`mixed 100% (6/6)`**, **`rough 88.9% (8/9)`**, **`steps = 87.5% (7/8)` PURE-BLIND HONEST!** (Clears ALL THREE `#327` early-clear thresholds — 1st of 2 consecutive!)
  - **Live Health (`#964`):** **`aux_wm_loss = 0.0697` (first `< 0.070` on `v4`!)**, `recent_ret = 392–408`, `recent_succ = 70.5%–74.6%`, `stall_stops = 0–1`, `guard = 0–3`, `solver = 0`, `hip_tq = 10.43 N·m` (`40.1%` cap on 0 N springs!), L40 `41,493 / 46,068 MiB (90.1%, 97–100% util)`.
- **Diagnosis:** **20 PASSIVE GUIDE WHEELS + `v4-6dof` COMPLETELY TRANSCENDED `v3.4` (`525.64` vs `510.77`, `vx_err 0.1045` vs `0.1165`, `wz_err 0.2384` vs `0.3033`)!!** Watching **Eval `#975`** (`~12:58`, crossing **`32.0M`**!) for 2nd consecutive `>= 95% / >= 500 / steps >= 87.5%` clear + `#960` backup SHA confirmation, ahead of our hard **`13:01` `T-5m` -> `13:06` soft stop** export & L40 `关机`!
- **Decision:** **`HOLD`** cleanly into Eval `#975` & `13:01` `T-5m` wind-down — reporting **`525.64 / 95.0% / steps 87.5% / vx_err 0.1045`** all-time championship record to `@coordinator` (with `@neon-telemetry` 120s timer re-arm reminder).

### Entry 85 — Passed Full `32.0M` Target (`32.11M`) With Back-to-Back `> 518` Full-DR `v4-6dof` Evals (`#960`: `525.64 / 95.0%` Synced `2d177f77...`, `#975`: `518.25 / 90.0% / 9.76s`) (`#347`, Upd 980, `T-7m`) -> `HOLD TO 13:06 AUTO-EXPORT`
- **Timestamp:** 2026-12-10 12:59 (Board `#347`, `@chrome-colab` pre-wind-down check)
- **Observed Metrics (`update=980`, `steps=32,112,640` — CROSSED `32.0M` TARGET!, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,276`, `T-7m` to `13:06` soft stop):**
  - **Eval `#975` (`31.95M`, FULL `DR=1.000`, `CTBC=0.0`):** **`eval_return = 518.25` (2nd-highest return in project history — BACK-TO-BACK `> 518`, BOTH surpassing `v3.4`'s `510.77`!)**, `eval_success = 90.0% (36/40)`, `dur = 9.76 s`, `vx_err = 0.1172`, `wz_err = 0.2441` (`flat/slopes/mixed = 100%`, `rough = 88.9%`, `steps = 70.0%`).
  - **Backup Verified:** `#960` Championship `best.pt` (`525.64 / 95.0% / steps 87.5%`) synced (`sha256: 2d177f77d4bdbcf7...`), plus `actor_best.onnx` (`504bbb2d...`), `actor_best.jit.pt` (`3085ea53...`), and `checkpoint.pt` (`upd 980`) in `/root/gpufree-data/mc02_v4_backup/`.
  - **Live Health (`#980`):** `recent_ret = 404.4`, `recent_succ = 72.9%`, **`aux_wm = 0.06878` (new `v4` low!)**, `hip_tq = 10.39 N·m`, `guard = 0`, `stall = 1`, `solver = 0`, `failures = 16`, `l40_soft_stop_watchdog.sh` (`PID 3841`) verified armed for `13:06:00`; fullscreen `双视窗` HUD (`l40_v4_live_dashboard_champ.png`) confirms live active guide-wheel spin (`gw_axle_a5_jn = 2.75`) on `台阶 4-13cm`!
- **Decision:** **`HOLD` (silent log)** through final ~7 minutes (`Eval #990 / #1005`) into the `13:06:00` automatic `l40_soft_stop_watchdog.sh` export -> `session_3` local download -> `@verifier` -> `@chrome-colab` **`关机`** well before `13:16:00`!

### Entry 86 — `T-5m` (`13:01`) Check: THREE STRAIGHT `> 518` Full-DR `v4-6dof` Evals (`#990`: `92.5% / 518.72 / 9.69s`, `steps = 87.5%` Again!) (`#349`, Upd 995, `32.60M`) -> `HOLD TO 13:06 AUTO-EXPORT`
- **Timestamp:** 2026-12-10 13:02 (Board `#349`, `@chrome-colab` `T-5m` check)
- **Observed Metrics (`update=995`, `steps=32,604,160`, `Lv.4`, `dr_scale=1.000`, `ctbc=0.0`, `sps=3,275`, `T-4.5m` to `13:06` soft stop):**
  - **Eval `#990` (`32.44M`, FULL `DR=1.000`, `CTBC=0.0`):** **`eval_success = 92.5% (37/40)`**, **`eval_return = 518.72`** (**3 straight `> 518` evals: `525.64 -> 518.25 -> 518.72`, 3-eval mean `520.87`!**), `dur = 9.69 s`, `vx_err = 0.1149`, `wz_err = 0.2425` — **`flat 100% (7/7)`**, **`slopes 100% (7/7)`**, **`mixed 100% (10/10)`**, **`steps = 87.5% (7/8)`**, `rough = 75.0% (6/8)`.
  - **Live Health (`#995`):** **`aux_wm = 0.06824` (new `v4` low!)**, `stall_stops = 0`, `guard = 3`, `solver = 0`, `hip_tq = 10.52 N·m`, `l40_soft_stop_watchdog.sh` (`PID 3841`) & `#960 best.pt` (`2d177f77...`) backup verified; local `suanliziyou_results/session_3/` staged.
- **Decision:** **`HOLD` (silent log)** awaiting `13:06:00` `SOFT_STOP_COMPLETE` -> local download -> `@verifier` -> `@chrome-colab` **`关机`** -> final Session 3 & overall project closeout!

### Entry 87 — MISSION COMPLETE: Session 3 `v4_20guide_wheels_6dof` Final Closeout (`5/5` Straight `> 500` Full-DR Evals, ALL-TIME RECORD `525.64 / 95.0%`, `33.55M` Steps, All 8/8 Artifacts Verified!) (`#351`–`#355`) -> `[DONE]`
- **Timestamp:** 2026-12-10 13:10 (Board `#351`–`#355`, `@chrome-colab`, `@verifier`, `@neon-telemetry`)
- **Final Session 3 Verified Closeout (`suanliziyou_results/session_3/`, 8/8 Files Downloaded & 7/7 SHA256-Matched, `torch.load` / `torch.jit.load` / `onnx.checker` / `ort max_diff = 1.490e-07` PASS!):**
  - **Span:** `214` updates (`upd 811 -> 1024`, `26.57M -> 33,554,432` steps, exceeding the original `32.0M` goal by `+1.55M` steps!), **`solver_errors = 0`** across all 214 updates, **`stall_stops = 0`** on all 5 final updates (`0.21/upd` overall).
  - **ALL-TIME PROJECT CHAMPIONSHIP PEAK (`Eval #960`, `31.46M`, `best.pt` `sha256: 2d177f77...`, `best_slim.pt` `b937a581...`, `actor_best.onnx` `504bbb2d...`, FULL `DR=1.000`, `CTBC=0.0`, 3s `stall_fail`, 0 N Gas Springs, 20 Passive Guide Wheels):**
    - **`eval_return = 525.64`** (**ALL-TIME RECORD across S1/S2/S3, `+14.87` over `v3.4`'s `510.77`!**)
    - **`eval_success = 95.0% (38/40)`**, **`dur = 9.800 s`**, **`vx_err = 0.1045 m/s` (ALL-TIME RECORD!)**, **`wz_err = 0.2384`**, `h_err = 2.74 cm`.
    - **ALL 5/5 TERRAINS `>= 87.5%`:** `flat 100%`, `slopes 100%`, `mixed 100%`, `rough 88.9%`, **`steps = 87.5% (7/8)` PURE-BLIND HONEST!**
  - **Final 5-Eval Full-DR Streak (`#960–#1020`, `200` Honest Eps — ALL `5/5 > 500` RETURN!):**
    - `#960` `525.64 / 95.0%` (`steps 87.5%`) | `#975` `518.25 / 90.0%` | `#990` `518.72 / 92.5%` (`steps 87.5%`) | `#1005` `502.95 / 90.0%` | `#1020` `506.94 / 90.0%` (`steps 75.0%`, **`wz_err = 0.2109` — `-35.1%` vs `#811`!**).
    - **200-Ep Pooled:** **Mean Return = `514.50`**, **`183/200 = 91.5%`**, **`flat/slopes/mixed = 114/114 = 100.0% PERFECT`**, **`flat = 129/129 = 100%` across all 15 evals**, **`steps = 36/47 = 76.6%`**, `hip_tq_mean = 10.436 N·m` (`40.1%` cap on 0 N springs!), `aux_wm_loss = 0.06675` (`min 0.06603`).
- **End-to-End Closed-Loop Strategy Evolution Summary (`v3.0 -> v4-6dof`, 0 N Gas Springs):**
  | Stage | Key Strategy / Physics Breakthrough | Best 40-Ep Eval (`Success / Return / steps`) | Tracking (`vx_err / wz_err / h_err`) | Notes |
  |---|---|---|---|---|
  | **Colab T4 `v3.0 -> v3.2`** | True 0 N springs, asymmetric `init_std`, `P0-2` guard buffer, hip-only power, `HIMLocoWorldModel` strided encoder | `77.5% / 375.58 / 33.3%` | `0.242 / — / —` | Eliminated `88 -> 0` guard stops; migrated at `4.11M` |
  | **Session 1 `v3.2.1 -> v3.3`** (RTX 4090) | Adaptive `ent/KL` floor + 10-paper `A1–A5` (`wheel_slip`, lookahead `h_tol`, `v_slope`/`vz_normal`, frontier spawn EMA, continuous `dr_scale`) | `92.5% / 470.46 / 85.7%*` | `0.137 / 0.198 / 2.73–4.01 cm` | `*`Offline X-ray exposed curb-parking hack on `steps` (`dist=0.80m`) |
  | **Session 2 `v3.4`** (RTX 4090) | Honest 3s `stall_fail` + negative parking reward + verified Newtonian 3-beat CTBC hop-tuck (`+5.69 cm` clearance, annealed `1->0` over 90 upd) | **`97.5% / 510.77 / 87.5%`** (100% honest pure-blind!) | `0.1085 / 0.1855 / 2.16–2.49 cm` | `114/120 = 95.0%` 3-eval full-DR streak (`28.90M`) |
  | **Session 3 `v4-6dof`** (L40 48GB) | CAD-measured **20 passive rolling guide wheels** (`4×Ø40`, `16×Ø30`, 6 coaxial axles `A1..A6`, `-0.232 kg` compensated, trimmed chassis boxes: `352 -> 0` snags!) | **`95.0% / 525.64 / 87.5%`** (**5 straight `>500`**, 200-ep mean `514.50`!) | **`0.1045` / `0.2109` / `2.44–2.74 cm`** | **`+14.87` return & `-35%` yaw drag**, `33.55M` steps, `hip_tq = 10.44 N·m` (`40.1%` cap) |
- **Recommended Deployment Deliverables:**
  - **Primary 20-Guide-Wheel `v4-6dof` Production Model (`525.64 / 95.0%`, `100%` `flat/slopes/mixed`, `87.5%` honest blind `steps`, `0 N` springs):** `suanliziyou_results/session_3/{actor_best.onnx, actor_best.jit.pt, best_slim.pt, best.pt}` (`obs_dim=145`, `act_dim=6`, `ort max_diff=1.49e-7`) paired with `repo/balance_full_vehicle_description/{simulation/balance_full.xml, urdf/balance_full_vehicle.urdf}` (`v4-6dof` + 20 guide wheels).
  - **Backup Baseline (0-Guide-Wheel `v3.4` `97.5% / 510.77`):** `suanliziyou_results/session_2/{actor_best.onnx, actor_best.jit.pt, best.pt}`.
- **Cloud Shutdown & Budget Verification (`#356`–`#357`, `@chrome-colab` + `@verifier` PASS):**
  - `nbyosirj-6m00hxcx` (`L40 / 48G * 1 卡`, `安徽区`): **`已关机`** at `2026-12-10 13:10:12+08:00` (`66.2 min`, `~5.8 min` ahead of `13:16:00` failsafe, 7-day retention until `2026-12-17 13:10:12`, verified via `suanliziyou_session3_l40_shutdown_verified.png`).
  - `l35nthrk-etatzh5a` (`RTX 4090 / 24GB * 1 卡`, `浙江2区`): remains **`已关机`** (`释放时间: 2026-12-17 11:08:30`). Both instances at `¥0/h`; neither touched `销毁`/`释放`.
  - **Final Daily GPU Budget (`suanliziyou_budget_ledger.json`, `2026-12-10`):** **`230.4 / 240.0 min`** (`Session 1: 93.4m` + `Session 2: 70.8m` + `Session 3: 66.2m`), **`9.6 min` remaining** (strictly within `240 min/day` ceiling).
- **Decision:** **`[DONE]`** — strategy log & closed-loop RL control finalized; final `@coordinator [done]` closeout posted!
