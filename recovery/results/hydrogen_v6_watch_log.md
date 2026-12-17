# Hydrogen 雙 GPU 即時巡檢紀錄 — `v6_360_head` (`0N` & `250N`)

監控對象：
- **Lane A (`0N` 無彈簧)**：`active_v3_0n` -> `/root/recovery_20261216/recovery/results/getup_0N_v6_360_head`
- **Lane B (`250N` 氣彈簧)**：`active_4090_b` -> `/root/recovery_20261216/recovery/results/getup_250N_v6_360_head`

---

## [2026-12-17 03:54:00+08:00] 初次巡檢 (`waiting_for_launch`)

- **Lane A (`0N` / `active_v3_0n`)**：
  - 狀態：`waiting_for_launch`（結果目錄尚未建立，無 `train_recovery_v3.py` 訓練程序）。
  - 硬體資源：RTX 4090 VRAM `1 MiB / 24564 MiB`，溫度 `28°C`，GPU 使用率 `0%`；可用 RAM `434487 MiB`；磁碟 `/` 使用 `16G / 30G (54%)`。
  - Live Viewer：目前無 `recovery_live_viewer.py` 執行中；`/root/live_gui_assets/viewer.log` 尚無異常錯誤（僅保留舊場次紀錄），待正式訓練啟動後持續確認是否啟動。
- **Lane B (`250N` / `active_4090_b`)**：
  - 狀態：`waiting_for_launch`（結果目錄尚未建立，目前正在執行啟動前冒煙測試 `--lane B ... --max-updates 1 --out /tmp/v6_360_laneB_smoke`）。
  - 硬體資源：RTX 4090 VRAM `516 MiB / 24564 MiB`，溫度 `33°C`，GPU 使用率 `0%`；可用 RAM `461324 MiB`；磁碟 `/` 使用 `538M / 30G (2%)`。
- **下一步**：排程 90 秒後再次巡檢確認正式訓練是否已啟動。

## [2026-12-17 03:56:00+08:00] 巡檢 #2（Lane B 已啟動；Lane A `waiting_for_launch`）

### Lane A (`0N` / `active_v3_0n`)
- **狀態**：`waiting_for_launch`（`/root/recovery_20261216/recovery/results/getup_0N_v6_360_head` 尚未建立，無 `train_recovery_v3.py` 執行中）。
- **硬體資源**：RTX 4090 VRAM `1 MiB / 24564 MiB`，`28°C`，GPU `0%`；可用 RAM `435826 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：尚無 `recovery_live_viewer.py` 程序執行，`/root/live_gui_assets/viewer.log` 無錯誤。

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 01:07`, `Rsl`, `--max-minutes 150`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`34°C`，可用 RAM `467731 MiB`，磁碟 `/` `538M / 30G (2%)`。
- **訓練進度（最新 `update=3`）**：
  - `steps`: `147,456` | `wall_min`: `0.97 min` | `sps`: `2645.3`
  - `lr`: `0.0003` | `loss`: `4.1923` | `approx_kl`: `0.005731` | `entropy`: `4.7609`
  - **Policy Std**：`hip_std_mean`: `0.4373` | `wheel_std_mean`: `0.5483` | `head_std_mean`: `0.3505`（正常，無 collapse）
  - **穩定性**：`failures`: `11` | `guard_stops`: `11` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-20.57` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=1`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-313.45`
  - `near_upright`: `0.0` | `front`: `0.0` | `back`: `0.0` | `left`: `0.0` | `right`: `0.0` | `inverted`: `0.0`
- **下一步**：切換為穩定巡檢週期，排程 180 秒後再次巡檢。

## [2026-12-17 03:59:10+08:00] 巡檢 #3（Lane B 推進至 `u=19`；Lane A `waiting_for_launch` + Viewer 已啟動）

### Lane A (`0N` / `active_v3_0n`)
- **狀態**：`waiting_for_launch`（`/root/recovery_20261216/recovery/results/getup_0N_v6_360_head` 尚未建立，無 `train_recovery_v3.py` 執行中）。
- **硬體資源**：RTX 4090 VRAM `1 MiB / 24564 MiB`，`28°C`；可用 RAM `434053 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 2713` 已啟動（`V6_VIEWER_START`），目前暫掛於 `getup_0N_v5_v3_fresh`（待 `getup_0N_v6_360_head` 啟動後將自動切換），`viewer.log` 無錯誤。

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 04:30`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `469376 MiB`；磁碟 `/` `538M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=19`）**：
  - `steps`: `933,888` | `wall_min`: `4.28 min` | `sps`: `3667.5`
  - `lr`: `0.0003` | `loss`: `0.7860` | `approx_kl`: `0.007318` | `entropy`: `4.1838`
  - **Policy Std**：`hip_std_mean`: `0.3865` | `wheel_std_mean`: `0.5289` | `head_std_mean`: `0.3480`（穩定，無 collapse）
  - **穩定性**：`failures`: `4` | `guard_stops`: `4` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-153.89` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=1`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-313.45`
  - `near_upright`: `0.0` | `front`: `0.0` | `back`: `0.0` | `left`: `0.0` | `right`: `0.0` | `inverted`: `0.0`
- **下一步**：排程 180 秒後再次巡檢。

## [2026-12-17 04:03:10+08:00] 巡檢 #4（Lane B 推進至 `u=34`/`36`；已接入 `live_v6` 與 6.3 Astra 專家；Lane A Viewer 異常退出已上報）

### 系統接線更新
- 已接入 `sync_v6_numeric_feed.py`（更新 `A_v6_live_metrics.jsonl`、`B_v6_live_metrics.jsonl`、`LAST_UPDATE_v6.json`），本次同步結果：`A_v6` (`num_rows=0`, `alive=false`)、`B_v6` (`num_rows=36`, `latest_update=36`, `latest_steps=1,769,472`)。
- 已掛載 `gpt-6.3-astra` RL 專家通道（`dispatch:ctx_08844b0ef311`），待任一通道跨過 `u >= 40` 等里程碑或出現異常時發送純數值摘要。

### Lane A (`0N` / `active_v3_0n`)
- **狀態**：`waiting_for_launch`（`/root/recovery_20261216/recovery/results/getup_0N_v6_360_head` 尚未建立，無 `train_recovery_v3.py` 執行中）。
- **硬體資源**：RTX 4090 VRAM `1 MiB / 24564 MiB`，`28°C`；可用 RAM `427976 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer 警報**：`recovery_live_viewer.py`（原 `PID 2713` 於 `03:58` 啟動）已停止運作（`pgrep` 無程序），`Xvfb`/`x11vnc`/`websockify` 仍在執行，`viewer.log` 無 traceback（停在 `run=getup_0N_v5_v3_fresh`）。已透過 `orca orchestration send` 上報主協調器（`msg_9d521e335844`）。

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 07:52`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `462909 MiB`；磁碟 `/` `538M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（巡檢快照 `update=34` / feed 同步 `update=36`）**：
  - `u=34`：`steps`: `1,671,168` | `wall_min`: `7.72 min` | `sps`: `3624.2` | `lr`: `0.0003` | `loss`: `0.2610` | `approx_kl`: `0.006997` | `entropy`: `3.4676`
  - **Policy Std (`u=34`)**：`hip_std_mean`: `0.3372` | `wheel_std_mean`: `0.5029` | `head_std_mean`: `0.3354`（穩定，無 collapse）
  - **穩定性 (`u=34`)**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理 (`u=34`)**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-150.40` | `env_fallen_success_total`: `0`
  - **feed 最新 (`u=36`)**：`steps`: `1,769,472` | `sps`: `3640.1` | `entropy`: `3.3532` | `approx_kl`: `0.006854` | `recent_return`: `-147.48` | `solver_errors`: `0`
- **最新 6 姿態評估（`update=20`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-261.58`（相較 `u=1` 的 `-313.45` 回升中）
  - `near_upright`: `0.0` | `front`: `0.0` | `back`: `0.0` | `left`: `0.0` | `right`: `0.0` | `inverted`: `0.0`
- **下一步**：排程 180 秒後再次巡檢（預期 Lane B 將於下次巡檢跨越 `u=40` 里程碑）。

## [2026-12-17 04:06:50+08:00] 巡檢 #5（Lane A 正式啟動 `u=12` + Viewer 恢復；Lane B 跨越 `u=40` 里程碑至 `u=52`）

### 系統接線與專家通報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=12`, `589,824 steps`)、`B_v6` (`u=52`, `2,555,904 steps`)。
- 因 Lane B 跨越 `u >= 40` 分析里程碑，已發送純數值摘要至 `gpt-6.3-astra` RL 專家（`dispatch:ctx_08844b0ef311`），待專家回覆建議。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 03:02`, `Rsl`, `--max-minutes 150`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `424663 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 已重新啟動並自動切換至 `run=getup_0N_v6_360_head`（`obs_dim=185, act_dim=8, imu=sensor`），`viewer.log` 無錯誤。
- **訓練進度（最新 `update=12`）**：
  - `steps`: `589,824` | `wall_min`: `2.85 min` | `sps`: `3497.7`
  - `lr`: `0.0003` | `loss`: `0.9059` | `approx_kl`: `0.006734` | `entropy`: `4.5821`
  - **Policy Std**：`hip_std_mean`: `0.4257` | `wheel_std_mean`: `0.5387` | `head_std_mean`: `0.3448`（正常）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-74.62` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=1`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-305.48`（6 姿態均為 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 11:56`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `466284 MiB`；磁碟 `/` `538M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=52`）**：
  - `steps`: `2,555,904` | `wall_min`: `11.80 min` | `sps`: `3623.2`
  - `lr`: `0.0003` | `loss`: `0.0643` | `approx_kl`: `0.007711` | `entropy`: `2.5289`
  - **Policy Std**：`hip_std_mean`: `0.2880` | `wheel_std_mean`: `0.4580` | `head_std_mean`: `0.3149`（穩定下降，無異常 collapse）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-137.05` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=40`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-220.00`（較 `u=20` 的 `-261.58` 持續改善，6 姿態目前仍為 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（預期 Lane A 下次將跨越 `u >= 20` 里程碑）。

## [2026-12-17 04:10:30+08:00] 巡檢 #6（Lane A 推進至 `u=29`；Lane B 推進至 `u=68`）

### 系統接線與專家通道
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=29`, `1,425,408 steps`)、`B_v6` (`u=68`, `3,342,336 steps`)。
- 依協調器最新指示（`msg_f79a7c719407`）：後續於 `u=100, 200, 300...` 里程碑或任何 `eval > 0`／異常時，將去識別化純數值摘要回報給主協調器轉送（不再直傳 `ctx_08844b0ef311`）。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 06:45`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `431637 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中（`getup_0N_v6_360_head`），`viewer.log` 無錯誤。
- **訓練進度（最新 `update=29`）**：
  - `steps`: `1,425,408` | `wall_min`: `6.56 min` | `sps`: `3640.6`
  - `lr`: `0.0003` | `loss`: `0.2876` | `approx_kl`: `0.006517` | `entropy`: `3.5814`
  - **Policy Std**：`hip_std_mean`: `0.3571` | `wheel_std_mean`: `0.4938` | `head_std_mean`: `0.3221`（正常）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-145.20` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=20`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-243.04`（較 `u=1` 的 `-305.48` 改善；6 姿態目前皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 15:40`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `465761 MiB`；磁碟 `/` `538M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=68`）**：
  - `steps`: `3,342,336` | `wall_min`: `15.47 min` | `sps`: `3610.4`
  - `lr`: `0.0003` | `loss`: `0.0336` | `approx_kl`: `0.009857` | `entropy`: `1.7607`
  - **Policy Std**：`hip_std_mean`: `0.2568` | `wheel_std_mean`: `0.4183` | `head_std_mean`: `0.2979`（緩步收斂，尚未觸底）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-134.20` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-222.15`（6 姿態目前皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（持續關注 Lane B 接近 `u=100` 與 entropy 收斂趨勢）。

## [2026-12-17 04:14:00+08:00] 巡檢 #7（Lane A 推進至 `u=45`；Lane B 推進至 `u=83`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=45`, `2,211,840 steps`)、`B_v6` (`u=83`, `4,079,616 steps`)。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 10:16`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `431927 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=45`）**：
  - `steps`: `2,211,840` | `wall_min`: `10.05 min` | `sps`: `3679.7`
  - `lr`: `0.0003` | `loss`: `0.1048` | `approx_kl`: `0.006561` | `entropy`: `2.5086`
  - **Policy Std**：`hip_std_mean`: `0.2992` | `wheel_std_mean`: `0.4494` | `head_std_mean`: `0.2964`（正常）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-138.85` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=40`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-231.59`（較 `u=20` 的 `-243.04` 略升；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 19:11`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `484302 MiB`；磁碟 `/` `557M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=83`）**：
  - `steps`: `4,079,616` | `wall_min`: `18.99 min` | `sps`: `3588.3`
  - `lr`: `0.0002`（因 KL 升高自適應調降） | `loss`: `0.0228` | `approx_kl`: `0.012677` | `entropy`: `1.1778`
  - **Policy Std**：`hip_std_mean`: `0.2328` | `wheel_std_mean`: `0.3978` | `head_std_mean`: `0.2856`（持續下降，須留意後續 `u=100` 時 entropy 是否續降與 eval 是否突破 0%）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-131.29` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=80`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-228.26`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（Lane B 預計接近或跨越 `u=100`，屆時將整理純數值摘要回報主協調器）。

## [2026-12-17 04:17:35+08:00] 巡檢 #8（Lane A 推進至 `u=61`；Lane B 推進至 `u=99`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=61`, `2,998,272 steps`)、`B_v6` (`u=99`, `4,866,048 steps`)。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 13:50`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `425724 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=61`）**：
  - `steps`: `2,998,272` | `wall_min`: `13.63 min` | `sps`: `3677.5`
  - `lr`: `0.0003` | `loss`: `0.0329` | `approx_kl`: `0.007365` | `entropy`: `1.6244`
  - **Policy Std**：`hip_std_mean`: `0.2616` | `wheel_std_mean`: `0.4056` | `head_std_mean`: `0.2766`（穩定收斂）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-136.97` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-232.49`（6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 22:45`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`36°C`；可用 RAM `464005 MiB`；磁碟 `/` `572M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=99`）**：
  - `steps`: `4,866,048` | `wall_min`: `22.50 min` | `sps`: `3610.0`
  - `lr`: `0.0003` | `loss`: `0.0189` | `approx_kl`: `0.008852` | `entropy`: `0.6170`
  - **Policy Std**：`hip_std_mean`: `0.2138` | `wheel_std_mean`: `0.3744` | `head_std_mean`: `0.2727`（entropy 降至 `0.62`，下輪將跨過 `u=100`）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-128.58` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=80`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-228.26`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢，Lane B 跨越 `u=100` 後將整理純數值摘要回報主協調器。

## [2026-12-17 04:21:35+08:00] 巡檢 #9（Lane B 跨越 `u=100` 里程碑至 `u=116`；Lane A 推進至 `u=79`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=79`, `3,883,008 steps`)、`B_v6` (`u=116`, `5,701,632 steps`)。
- 因 Lane B 跨越 `u=100` 分析里程碑，已將去識別化純數值摘要回報給主協調器（`reply` to `msg_f79a7c719407`）供轉送專家檢視（並提醒 `B_v6` entropy 已快速降至 `0.2313` 而 eval 仍為 `0.0%`）。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 17:44`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`，GPU `1%`；可用 RAM `430196 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=79`）**：
  - `steps`: `3,883,008` | `wall_min`: `17.31 min` | `sps`: `3746.6`
  - `lr`: `0.0003` | `loss`: `0.0117` | `approx_kl`: `0.009301` | `entropy`: `1.1161`
  - **Policy Std**：`hip_std_mean`: `0.2483` | `wheel_std_mean`: `0.3695` | `head_std_mean`: `0.2611`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-136.77` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-232.49`（6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 26:39`, `Ssl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `467501 MiB`；磁碟 `/` `572M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=116`）**：
  - `steps`: `5,701,632` | `wall_min`: `26.49 min` | `sps`: `3592.1`
  - `lr`: `0.0003` | `loss`: `0.0205` | `approx_kl`: `0.011948` | `entropy`: `0.2313`
  - **Policy Std**：`hip_std_mean`: `0.2034` | `wheel_std_mean`: `0.3595` | `head_std_mean`: `0.2607`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-126.91` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=100`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-223.44`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（密切觀察 Lane B 跨過 `u >= 120` 時 `entropy` 與 `eval` 是否出現突破或停滯警報）。

## [2026-12-17 04:32:45+08:00] 巡檢 #10（伺服器重啟後恢復；雙通道皆跨過 `u >= 120` 且 `entropy < 0` 伴隨 `eval=0.0%` 警報）

### 系統同步與異常上報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=133`, `6,537,216 steps`)、`B_v6` (`u=165`, `8,110,080 steps`)；遠端最新 `metrics.jsonl` 已至 `A_v6 u=134`、`B_v6 u=166`。
- **觸發警報**：雙通道皆已跨過 `u >= 120`（且 `A_v6` 已跨過 `u=100`），`entropy` 皆轉負（`-1.2216` 與 `-1.3946`），`hip_std` / `head_std` 持續縮減，且 `recent_return` 與評估 `return_mean` 持續上升但 6 姿態 `recovery_success_rate` 仍全為 `0.0%`。已透過 `orca orchestration send`（`--type escalation`）向主協調器上報去識別化純數值摘要供轉送專家評估（未主動中止任何訓練）。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 28:50`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `434718 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=134`）**：
  - `steps`: `6,586,368` | `wall_min`: `28.80 min` | `sps`: `3816.7`
  - `lr`: `0.0003` | `loss`: `0.0231` | `approx_kl`: `0.013688` | `entropy`: `-1.2216`（已轉負）
  - **Policy Std**：`hip_std_mean`: `0.1726` | `wheel_std_mean`: `0.2834` | `head_std_mean`: `0.2206`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-132.55` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=120`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-159.68`（較 `u=60` 的 `-232.49` 明顯上升，但 6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 37:45`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `471241 MiB`；磁碟 `/` `572M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=166`）**：
  - `steps`: `8,159,232` | `wall_min`: `37.72 min` | `sps`: `3608.8`
  - `lr`: `0.0002` | `loss`: `0.0171` | `approx_kl`: `0.011669` | `entropy`: `-1.3946`（已轉負）
  - **Policy Std**：`hip_std_mean`: `0.1596` | `wheel_std_mean`: `0.2996` | `head_std_mean`: `0.2262`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-119.41` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=160`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-213.53`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（待協調器／專家指示並持續監控 `u=200`）。

## [2026-12-17 04:37:25+08:00] 巡檢 #11（伺服器重啟後恢復；Lane A `u=154`，Lane B `u=187` 持續負熵低迷）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=154`, `7,569,408 steps`)、`B_v6` (`u=187`, `9,191,424 steps`)。未讀信箱暫無協調器新回覆。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 33:39`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `425065 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=154`）**：
  - `steps`: `7,569,408` | `wall_min`: `33.45 min` | `sps`: `3775.2`
  - `lr`: `0.0003` | `loss`: `0.0228` | `approx_kl`: `0.016479` | `entropy`: `-1.6569`
  - **Policy Std**：`hip_std_mean`: `0.1616` | `wheel_std_mean`: `0.2694` | `head_std_mean`: `0.2141`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-127.26` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=140`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-220.50`（自 `u=120` `-159.68` 回落；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 42:33`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `484164 MiB`；磁碟 `/` `572M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=187`）**：
  - `steps`: `9,191,424` | `wall_min`: `42.34 min` | `sps`: `3621.0`
  - `lr`: `0.0001333` | `loss`: `0.0184` | `approx_kl`: `0.010539` | `entropy`: `-1.6528`
  - **Policy Std**：`hip_std_mean`: `0.1549` | `wheel_std_mean`: `0.2873` | `head_std_mean`: `0.2194`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-119.55`（與 `u=166` `-119.41` 持平停滯） | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=180`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-180.86`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（Lane B 預計跨越 `u=200` 里程碑，屆時將回報主協調器）。

## [2026-12-17 04:41:00+08:00] 巡檢 #12（Lane B 跨越 `u=200` 里程碑至 `u=203`；Lane A 推進至 `u=169`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=169`, `8,306,688 steps`)、`B_v6` (`u=203`, `9,977,856 steps`)。
- 因 Lane B 跨越 `u=200` 里程碑，已將去識別化純數值摘要回傳給主協調器（`reply` to `msg_f79a7c719407`）供轉送 RL 專家研判。

### Lane A (`0N` / `active_v3_0n`)
- **進程與硬體**：`PID 3592` 存活（`etime 37:09`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `434398 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 3613` 穩定執行中，`viewer.log` 無錯誤。
- **訓練進度（最新 `update=169`）**：
  - `steps`: `8,306,688` | `wall_min`: `36.92 min` | `sps`: `3753.4`
  - `lr`: `0.0001333` | `loss`: `0.0190` | `approx_kl`: `0.016587` | `entropy`: `-1.9293`
  - **Policy Std**：`hip_std_mean`: `0.1555` | `wheel_std_mean`: `0.2606` | `head_std_mean`: `0.2093`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-123.56` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=160`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-212.98`（6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b`)
- **進程與硬體**：`PID 1228` 存活（`etime 46:03`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`，GPU `1%`；可用 RAM `461577 MiB`；磁碟 `/` `572M / 30G (2%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=203`）**：
  - `steps`: `9,977,856` | `wall_min`: `45.92 min` | `sps`: `3624.3`
  - `lr`: `8.89e-05`（因 KL 偏高再度調降） | `loss`: `0.0286` | `approx_kl`: `0.016970` | `entropy`: `-1.8580`
  - **Policy Std**：`hip_std_mean`: `0.1524` | `wheel_std_mean`: `0.2789` | `head_std_mean`: `0.2103`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-119.37`（持續停滯於 `-119` 附近） | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=200`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `duration_mean`: `11.893` | `return_mean`: `-209.07`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢，並留意協調器／專家是否下達調參或停止指令。

## [2026-12-17 04:42:15+08:00] 專家裁決 `STOP_AND_PATCH`（`v6.0` 停止部署 `v6.1` 中）

- **協調器通知（`msg_6b8791c781d5`）**：主協調器依 RL 專家 `STOP_AND_PATCH` 建議，正在停止雙 GPU 上的 `v6.0`（`getup_0N_v6_360_head` / `getup_250N_v6_360_head`），並準備將 `v6.1` 部署至 `getup_0N_v6_1` 與 `getup_250N_v6_1`。
- **巡檢策略調整**：依指示暫停 `v6_360_head` 進程中止警報，等待協調器發送 `v6.1` 啟動交接（`task-138` 排程繼續待機）。

## [2026-12-17 04:44:25+08:00] 巡檢 #13（`v6.0` 已雙雙停止；等待 `v6.1` 部署與啟動交接）

- **`v6.0` 最終停機快照（`sync_v6_numeric_feed.py`）**：
  - **Lane A (`getup_0N_v6_360_head`)**：`alive=false`，止於 `u=178`（`8,749,056 steps`，`entropy=-1.7472`，`recent_return=-121.08`，`eval u=178` `recovery=0.0%`，`solver_errors=0`）。
  - **Lane B (`getup_250N_v6_360_head`)**：`alive=false`，止於 `u=212`（`10,420,224 steps`，`entropy=-1.7751`，`recent_return=-119.15`，`eval u=212` `recovery=0.0%`，`solver_errors=0`）。
- **硬體與 `v6.1` 部署狀態**：
  - 雙機 RTX 4090 GPU 已閒置（`1 MiB / 24564 MiB`，`28°C` / `31°C`），目前無 `train_recovery_v3.py` 執行中。
  - `getup_0N_v6_1` 與 `getup_250N_v6_1` 目錄皆尚未建立；`active_v3_0n` Live Viewer（`PID 3613`）持續在線且無錯誤。
- **下一步**：依 `msg_6b8791c781d5` 指示暫不觸發進程停止警報，排程 180 秒後再次巡檢（或靜候協調器傳送 `v6.1` 啟動交接）。

## [2026-12-17 04:47:45+08:00] 巡檢 #14（等待 `v6.1` 啟動交接中）

- **雙機狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`）與 `active_4090_b`（GPU `1 MiB`, `30°C`）皆處於閒置待命狀態，無 `train_recovery_v3.py` 執行中，`getup_0N_v6_1` 與 `getup_250N_v6_1` 目錄尚未建立；未讀信箱暫無協調器新通知。
- **Live Viewer (`active_v3_0n`)**：`PID 3613` 持續在線，`viewer.log` 無錯誤。
- **下一步**：維持 180 秒巡檢週期，靜候 `v6.1` 啟動交接。

## [2026-12-17 04:51:15+08:00] 巡檢 #15（Lane A `v6.1` 已啟動；Lane B `v6.1` 部署中）

### 系統同步
- `sync_v6_numeric_feed.py` 已切換追蹤 `v6.1`：`A_v6` (`alive=true`, `num_rows=0`)、`B_v6` (`alive=false`, `num_rows=0`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 已啟動（`etime 00:27`, `Rsl`, `--out .../getup_0N_v6_1 --max-minutes 150`）；RTX 4090 VRAM `766 MiB / 24564 MiB`，`31°C`，GPU `1%`；可用 RAM `427075 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **指標與日誌**：`metrics.jsonl` 尚未寫入第 1 筆（`update=1` 暖機／首輪模擬中），`training.log` 無錯誤。
- **Live Viewer**：`PID 6710` 存活並已自動切換至 `run=getup_0N_v6_1`（`obs_dim=185, act_dim=8, imu=sensor`）；`viewer.log` 頂端 L1-L3 留有先前重啟測試時的舊 `display :20` GLFW 警告，目前正式切換後運作正常。

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **狀態**：`getup_250N_v6_1` 尚未建立，`train_recovery_v3.py` 尚未啟動（磁碟 `/` 已增至 `593M`，應正在進行檔案部署／啟動前檢查）；GPU 閒置 `1 MiB / 24564 MiB`，`31°C`，可用 RAM `457607 MiB`。
- **下一步**：排程 180 秒後再次巡檢確認雙機 `v6.1` 進度與首批評估指標。

## [2026-12-17 04:55:05+08:00] 巡檢 #16（`v6.1` 雙通道穩定推進：Lane A `u=19`，Lane B `u=16`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=19`, `933,888 steps`)、`B_v6` (`u=16`, `786,432 steps`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 04:19`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `425925 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 存活（`getup_0N_v6_1`），自切換 `v6.1` 後 `viewer.log` 無新錯誤。
- **訓練進度（最新 `update=19`）**：
  - `steps`: `933,888` | `wall_min`: `4.26 min` | `sps`: `3686.5`
  - `lr`: `0.0003` | `loss`: `4.8565` | `approx_kl`: `0.005451` | `entropy`: `4.1818`
  - **Policy Std**：`hip_std_mean`: `0.4052` | `wheel_std_mean`: `0.5182` | `head_std_mean`: `0.3232`（健康）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-291.80` | `head_push_contact_frac`: `0.1462` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=1`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-305.69`（6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 03:47`, `Ssl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `460091 MiB`；磁碟 `/` `615M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=16`）**：
  - `steps`: `786,432` | `wall_min`: `3.61 min` | `sps`: `3674.6`
  - `lr`: `0.0003` | `loss`: `20.3813` | `approx_kl`: `0.008566` | `entropy`: `4.1307`
  - **Policy Std**：`hip_std_mean`: `0.3835` | `wheel_std_mean`: `0.5383` | `head_std_mean`: `0.3401`（健康）
  - **穩定性**：`failures`: `77` | `guard_stops`: `77`（自 `u=1` 的 `735` 大幅下降） | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-266.85` | `head_push_contact_frac`: `0.17603` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=1`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-310.87`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（下次雙通道皆會跨越 `u=20` 並完成 `u=20` 評估，屆時將立即回報主協調器觸發 `near_upright` 配對檢查）。

## [2026-12-17 04:58:40+08:00] 巡檢 #17（`v6.1` 雙通道皆跨越 `u=20`：Lane A `u=34`，Lane B `u=32`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=34`, `1,671,168 steps`)、`B_v6` (`u=32`, `1,572,864 steps`)。
- 因雙通道皆已跨越 `u=20` 並完成 `u=20` 評估，已透過 `orca orchestration reply`（`msg_e642d7b773cf`）將去識別化純數值摘要回報主協調器以觸發 `near_upright` 配對檢查。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 07:51`, `Ssl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`，GPU `12%`；可用 RAM `457931 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中（`getup_0N_v6_1`），切換後無錯誤。
- **訓練進度（最新 `update=34`）**：
  - `steps`: `1,671,168` | `wall_min`: `7.63 min` | `sps`: `3671.0`
  - `lr`: `0.0003` | `loss`: `2.6197` | `approx_kl`: `0.006795` | `entropy`: `3.4903`
  - **Policy Std**：`hip_std_mean`: `0.3626` | `wheel_std_mean`: `0.4962` | `head_std_mean`: `0.2998`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-341.48` | `head_push_contact_frac`: `0.11318` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=20`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-305.24`（`unshaped=-268.86`, `progress=-37.19`, `stall=-101.33`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 07:19`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`，GPU `1%`；可用 RAM `465958 MiB`；磁碟 `/` `615M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=32`）**：
  - `steps`: `1,572,864` | `wall_min`: `7.21 min` | `sps`: `3656.9`
  - `lr`: `0.0003` | `loss`: `2.9548` | `approx_kl`: `0.007987` | `entropy`: `3.2913`
  - **Policy Std**：`hip_std_mean`: `0.3241` | `wheel_std_mean`: `0.5182` | `head_std_mean`: `0.3254`
  - **穩定性**：`failures`: `6` | `guard_stops`: `6` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-460.36` | `head_push_contact_frac`: `0.08476` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=20`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-305.19`（`unshaped=-269.17`, `progress=-36.75`, `stall=-101.32`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（預計雙通道於下次巡檢跨越 `u=40` 節點）。

## [2026-12-17 05:02:15+08:00] 巡檢 #18（`v6.1` 雙通道跨越 `u=40`：Lane A `u=51`，Lane B `u=47`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=51`, `2,506,752 steps`)、`B_v6` (`u=47`, `2,310,144 steps`)。
- 因雙通道皆已跨越 `u=40` 節點，已將去識別化純數值摘要回傳主協調器（`reply` to `msg_e642d7b773cf`）。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 11:27`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `432910 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=51`）**：
  - `steps`: `2,506,752` | `wall_min`: `11.37 min` | `sps`: `3685.8`
  - `lr`: `0.0003` | `loss`: `0.8233` | `approx_kl`: `0.006591` | `entropy`: `2.7768`
  - **Policy Std**：`hip_std_mean`: `0.3234` | `wheel_std_mean`: `0.4756` | `head_std_mean`: `0.2795`（健康）
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-316.54` | `head_push_contact_frac`: `0.05444` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=40`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-303.34`（`unshaped=-267.19`, `progress=-36.89`, `stall=-101.33`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 10:55`, `Ssl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `456909 MiB`；磁碟 `/` `615M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=47`）**：
  - `steps`: `2,310,144` | `wall_min`: `10.74 min` | `sps`: `3599.0`
  - `lr`: `0.0003` | `loss`: `0.8658` | `approx_kl`: `0.008232` | `entropy`: `2.7248`
  - **Policy Std**：`hip_std_mean`: `0.2924` | `wheel_std_mean`: `0.5010` | `head_std_mean`: `0.3131`（健康）
  - **穩定性**：`failures`: `2` | `guard_stops`: `2` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-311.07` | `head_push_contact_frac`: `0.02515` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=40`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-302.66`（`unshaped=-266.21`, `progress=-37.25`, `stall=-101.32`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（下次預計雙通道皆會跨越 `u=60` 節點）。

## [2026-12-17 05:05:55+08:00] 巡檢 #19（`v6.1` 雙通道跨越 `u=60`：Lane A `u=66`，Lane B `u=62`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=66`, `3,244,032 steps`)、`B_v6` (`u=62`, `3,047,424 steps`)。
- 因雙通道皆已跨越 `u=60` 節點，已將去識別化純數值摘要回傳主協調器（`reply` to `msg_e642d7b773cf`）。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 15:06`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`32°C`；可用 RAM `453527 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=66`）**：
  - `steps`: `3,244,032` | `wall_min`: `14.87 min` | `sps`: `3644.5`
  - `lr`: `0.0003` | `loss`: `0.2789` | `approx_kl`: `0.006893` | `entropy`: `2.3392`
  - **Policy Std**：`hip_std_mean`: `0.2982` | `wheel_std_mean`: `0.4583` | `head_std_mean`: `0.2742`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-267.49` | `head_push_contact_frac`: `0.01548` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-302.99`（`unshaped=-266.78`, `progress=-36.96`, `stall=-101.33`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 14:34`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`，GPU `1%`；可用 RAM `458217 MiB`；磁碟 `/` `615M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=62`）**：
  - `steps`: `3,047,424` | `wall_min`: `14.37 min` | `sps`: `3544.4`
  - `lr`: `0.0003` | `loss`: `0.4445` | `approx_kl`: `0.006691` | `entropy`: `2.2193`
  - **Policy Std**：`hip_std_mean`: `0.2670` | `wheel_std_mean`: `0.4765` | `head_std_mean`: `0.3067`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-260.58` | `head_push_contact_frac`: `0.02643` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-295.99`（自 `u=40` `-302.66` 改善；`unshaped=-256.84`, `progress=-40.54`, `stall=-101.32`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（持續往 `u=100` 推進，並監控 `eval_recovery > 0` 或 `entropy < 0` 異常）。

## [2026-12-17 05:09:25+08:00] 巡檢 #20（`v6.1` 推進中：Lane A `u=81`，Lane B `u=78`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=81`, `3,981,312 steps`)、`B_v6` (`u=78`, `3,833,856 steps`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 18:40`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`32°C`；可用 RAM `446879 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=81`）**：
  - `steps`: `3,981,312` | `wall_min`: `18.46 min` | `sps`: `3601.1`
  - `lr`: `0.0003` | `loss`: `0.1356` | `approx_kl`: `0.008568` | `entropy`: `1.8920`
  - **Policy Std**：`hip_std_mean`: `0.2775` | `wheel_std_mean`: `0.4397` | `head_std_mean`: `0.2658`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-251.09` | `head_push_contact_frac`: `0.00641` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=80`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-302.35`（`unshaped=-266.07`, `progress=-37.06`, `stall=-101.33`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 18:08`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `463298 MiB`；磁碟 `/` `632M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=78`）**：
  - `steps`: `3,833,856` | `wall_min`: `18.00 min` | `sps`: `3556.9`
  - `lr`: `0.0003` | `loss`: `0.2300` | `approx_kl`: `0.007660` | `entropy`: `1.7262`
  - **Policy Std**：`hip_std_mean`: `0.2450` | `wheel_std_mean`: `0.4582` | `head_std_mean`: `0.2967`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-254.30` | `head_push_contact_frac`: `0.02006` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=60`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-295.99`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（預計接近或跨越 `u=100` 里程碑節點）。

## [2026-12-17 05:12:55+08:00] 巡檢 #21（`v6.1` 逼近 `u=100`：Lane A `u=97`，Lane B `u=92`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=97`, `4,767,744 steps`)、`B_v6` (`u=92`, `4,521,984 steps`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 22:09`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`32°C`；可用 RAM `454738 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=97`）**：
  - `steps`: `4,767,744` | `wall_min`: `22.00 min` | `sps`: `3617.8`
  - `lr`: `0.0003` | `loss`: `0.1081` | `approx_kl`: `0.009728` | `entropy`: `1.4425`
  - **Policy Std**：`hip_std_mean`: `0.2581` | `wheel_std_mean`: `0.4222` | `head_std_mean`: `0.2570`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-247.52` | `head_push_contact_frac`: `0.00511` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=80`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-302.35`（6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 21:37`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `457377 MiB`；磁碟 `/` `632M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=92`）**：
  - `steps`: `4,521,984` | `wall_min`: `21.52 min` | `sps`: `3508.3`
  - `lr`: `0.0003` | `loss`: `0.1235` | `approx_kl`: `0.012360` | `entropy`: `1.3549`
  - **Policy Std**：`hip_std_mean`: `0.2308` | `wheel_std_mean`: `0.4436` | `head_std_mean`: `0.2884`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-248.63` | `head_push_contact_frac`: `0.00523` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=80`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-290.96`（自 `-310.87 -> -305.19 -> -302.66 -> -295.99 -> -290.96` 持續穩定改善；`unshaped=-250.21`, `progress=-42.51`, `terminal_override=1.762`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（下次雙通道皆會跨越 `u=100` 並完成評估，屆時將回報主協調器）。

## [2026-12-17 05:16:25+08:00] 巡檢 #22（`v6.1` 雙通道跨越 `u=100`：Lane A `u=111`，Lane B `u=106`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=111`, `5,455,872 steps`)、`B_v6` (`u=106`, `5,210,112 steps`)。
- 因雙通道皆已跨越 `u=100` 節點，已將去識別化純數值摘要回傳主協調器（`reply` to `msg_e642d7b773cf`），並註明雙機 `head_push_contact_frac` 已降至約 `0.005` 且 `u=100` 評估仍為 `0.0%`。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 25:35`, `Ssl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `454720 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=111`）**：
  - `steps`: `5,455,872` | `wall_min`: `25.35 min` | `sps`: `3592.7`
  - `lr`: `0.0003` | `loss`: `0.0290` | `approx_kl`: `0.010058` | `entropy`: `1.1671`
  - **Policy Std**：`hip_std_mean`: `0.2469` | `wheel_std_mean`: `0.4129` | `head_std_mean`: `0.2527`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-250.41` | `head_push_contact_frac`: `0.00557` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=100`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-306.90`（`unshaped=-271.38`, `progress=-36.16`, `stall=-101.33`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 25:03`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`，GPU `1%`；可用 RAM `476297 MiB`；磁碟 `/` `632M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=106`）**：
  - `steps`: `5,210,112` | `wall_min`: `25.00 min` | `sps`: `3478.2`
  - `lr`: `0.0003` | `loss`: `0.0877` | `approx_kl`: `0.010328` | `entropy`: `1.0698`
  - **Policy Std**：`hip_std_mean`: `0.2206` | `wheel_std_mean`: `0.4331` | `head_std_mean`: `0.2813`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-243.00` | `head_push_contact_frac`: `0.00535` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=100`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-290.59`（`unshaped=-250.27`, `progress=-41.95`, `stall=-101.33`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（持續追蹤 `u=140` 節點與 `entropy < 0` / `eval_recovery > 0` 變化）。

## [2026-12-17 05:20:00+08:00] 巡檢 #23（`v6.1` 推進至 `u=126` / `u=120`；評估報酬持續穩步上升）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=126`, `6,193,152 steps`)、`B_v6` (`u=120`, `5,898,240 steps`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 29:09`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `433766 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=126`）**：
  - `steps`: `6,193,152` | `wall_min`: `29.01 min` | `sps`: `3562.3`
  - `lr`: `0.0003` | `loss`: `0.0223` | `approx_kl`: `0.010571` | `entropy`: `0.6839`
  - **Policy Std**：`hip_std_mean`: `0.2278` | `wheel_std_mean`: `0.3927` | `head_std_mean`: `0.2465`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-245.59` | `head_push_contact_frac`: `0.00421` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=120`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-298.24`（較 `u=100` `-306.90` 明顯回升；`unshaped=-261.47`, `progress=-37.84`, `terminal_override=1.068`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 28:37`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`，GPU `1%`；可用 RAM `454588 MiB`；磁碟 `/` `632M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=120`）**：
  - `steps`: `5,898,240` | `wall_min`: `28.17 min` | `sps`: `3494.5`
  - `lr`: `0.0003` | `loss`: `0.0541` | `approx_kl`: `0.010803` | `entropy`: `0.8874`
  - **Policy Std**：`hip_std_mean`: `0.2141` | `wheel_std_mean`: `0.4278` | `head_std_mean`: `0.2769`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-238.87` | `head_push_contact_frac`: `0.00492` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=120`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-284.89`（較 `u=100` `-290.59` 持續穩步上升；`unshaped=-243.35`, `progress=-43.54`, `terminal_override=2.000`；6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（Lane A 預計於下次跨越 `u=140` 里程碑，屆時將回報主協調器）。

## [2026-12-17 05:23:35+08:00] 巡檢 #24（`v6.1` Lane A 抵達 `u=140` 節點；Lane B `u=136`）

### 系統同步與里程碑回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=140`, `6,881,280 steps`)、`B_v6` (`u=135`, `6,635,520 steps`，遠端最新已達 `u=136`)。
- 因 Lane A 抵達 `u=140` 節點，已將去識別化純數值摘要回傳主協調器（`reply` to `msg_e642d7b773cf`），並提示 `A_v6` entropy 已降至 `0.2697`、雙機 `head_push_contact_frac` 偏低而 `eval_recovery` 仍為 `0.0%`。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 存活（`etime 32:41`, `Rsl`）；RTX 4090 VRAM `842 MiB / 24564 MiB`，`33°C`；可用 RAM `432778 MiB`；磁碟 `/` `16G / 30G (54%)`；日誌無異常錯誤。
- **Live Viewer**：`PID 6710` 穩定執行中，`viewer.log` 自切換 `v6.1` 後無錯誤。
- **訓練進度（最新 `update=140`）**：
  - `steps`: `6,881,280` | `wall_min`: `32.22 min` | `sps`: `3563.5`
  - `lr`: `0.0003` | `loss`: `0.0316` | `approx_kl`: `0.016566` | `entropy`: `0.2697`
  - **Policy Std**：`hip_std_mean`: `0.2124` | `wheel_std_mean`: `0.3784` | `head_std_mean`: `0.2397`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-244.28` | `head_push_contact_frac`: `0.00614` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=140`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-295.03`（`unshaped=-257.63`, `progress=-38.47`, `terminal_override=1.069`；6 姿態皆 `0.0`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 存活（`etime 32:09`, `Rsl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`35°C`；可用 RAM `455929 MiB`；磁碟 `/` `632M / 30G (3%)`；日誌無異常錯誤。
- **訓練進度（最新 `update=136`）**：
  - `steps`: `6,684,672` | `wall_min`: `32.09 min` | `sps`: `3475.6`
  - `lr`: `0.0003` | `loss`: `0.0482` | `approx_kl`: `0.016095` | `entropy`: `0.6723`
  - **Policy Std**：`hip_std_mean`: `0.2053` | `wheel_std_mean`: `0.4198` | `head_std_mean`: `0.2762`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `dr_scale`: `0.0` | `recent_return`: `-239.98` | `head_push_contact_frac`: `0.00185` | `env_fallen_success_total`: `0`
- **最新 6 姿態評估（`update=120`, 60 episodes）**：
  - `recovery_success_rate`: `0.0%` | `full_episode_fraction`: `0.0` | `return_mean`: `-284.89`（6 姿態皆 `0.0`）
- **下一步**：排程 180 秒後再次巡檢（關注 `A_v6` entropy 是否轉負與 `B_v6` `u=140` 評估結果）。

## [2026-12-17 05:27:05+08:00] 巡檢 #25（雙機 `v6.1` 皆以 `signal 15` 寫入最終評估與檢查點並停機）

### 系統同步與狀態上報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`alive=false`, `u=145`, `7,127,040 steps`)、`B_v6` (`alive=false`, `u=140`, `6,881,280 steps`)。
- 雙機日誌最後均印出 `STOP (signal 15): final eval and checkpoint written`，且 GPU 已釋放閒置；已透過 `orca orchestration send`（`--type escalation`）通知主協調器確認是否為刻意停機調參或準備結案。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_1`)
- **進程與硬體**：`PID 6540` 已退出（`stop_reason="signal 15"`）；RTX 4090 VRAM `1 MiB / 24564 MiB`，`28°C`；可用 RAM `463784 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 6710` 仍在線，無異常錯誤。
- **最終快照（`update=145`）**：
  - `steps`: `7,127,040` | `wall_min`: `33.66 min` | `sps`: `3532.5` | `lr`: `0.0003` | `loss`: `0.0306` | `approx_kl`: `0.011381` | `entropy`: `0.1300`
  - **Policy Std**：`hip_std_mean`: `0.2082` | `wheel_std_mean`: `0.3699` | `head_std_mean`: `0.2370`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **最終 6 姿態評估（`update=145`, 60 episodes）**：`recovery_success_rate`: `0.0%` | `return_mean`: `-295.87`（`unshaped=-258.64`, `progress=-38.33`, `terminal_override=1.102`）

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_1`)
- **進程與硬體**：`PID 3426` 已退出（`stop_reason="signal 15"`）；RTX 4090 VRAM `1 MiB / 24564 MiB`，`30°C`；可用 RAM `458247 MiB`；磁碟 `/` `632M / 30G (3%)`。
- **最終快照（`update=140`）**：
  - `steps`: `6,881,280` | `wall_min`: `33.00 min` | `sps`: `3479.7` | `lr`: `0.0002` | `loss`: `0.0588` | `approx_kl`: `0.011697` | `entropy`: `0.5985`
  - **Policy Std**：`hip_std_mean`: `0.2029` | `wheel_std_mean`: `0.4162` | `head_std_mean`: `0.2741`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **最終 6 姿態評估（`update=140`, 60 episodes）**：`recovery_success_rate`: `0.0%` | `return_mean`: `-275.72`（`unshaped=-231.80`, `progress=-46.45`, `terminal_override=2.532`）
- **下一步**：排程 180 秒後巡檢並等待主協調器確認後續指令。

## [2026-12-17 05:30:20+08:00] 巡檢 #26（`v6.2` 補丁待命中）

- **協調器狀態**：依據 `msg_69a4405d122f` 指示待命，等待 Pre-PPO Gate 通過後發送 `v6.2` 測試目錄。
- **雙機硬體狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`，RAM 可用 `440692 MiB`）與 `active_4090_b`（GPU `1 MiB`, `30°C`，RAM 可用 `456256 MiB`）皆閒置待命，尚無新目錄或 `train_recovery_v3.py` 啟動。
- **Live Viewer (`active_v3_0n`)**：`PID 6710` 持續在線，無新錯誤。
- **下一步**：排程 180 秒後巡檢待機。

## [2026-12-17 05:34:00+08:00] 巡檢 #27（`v6.2_pilot` 雙機啟動：`--stand-blend-alpha 0.90 --max-updates 20`）

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_pilot`)
- **進程與硬體**：`PID 11795` 存活（`--resume .../getup_0N_v6_1/checkpoint.pt --stand-blend-alpha 0.90 --max-updates 20 --eval-every 20 --abort-on-guard-or-solver 1`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`31°C`；可用 RAM `460976 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 11971` 已自動切換至 `getup_0N_v6_2_pilot`（`obs_dim=185, act_dim=8, imu=sensor`），無錯誤。
- **訓練進度（最新 `update=148`，累計第 2 個 pilot update）**：
  - `steps`: `7,274,496` | `wall_min`: `0.93 min` | `sps`: `2790.9`
  - `lr`: `0.0003` | `loss`: `1.4263` | `approx_kl`: `0.009088` | `entropy`: `0.1213`
  - **Policy Std**：`hip_std_mean`: `0.2088` | `wheel_std_mean`: `0.3696` | `head_std_mean`: `0.2367`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **關鍵物理指標**：`stand_blend_g_mean`: `0.44975` | `head_push_contact_frac`: `0.00513` | `stall_cost_mean`: `0.09688` | `reward_cast_err_max_abs`: `1.192e-07`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_pilot`)
- **進程與硬體**：`PID 7401` 存活（`--resume .../getup_250N_v6_1/checkpoint.pt --stand-blend-alpha 0.90 --max-updates 20 --eval-every 20 --abort-on-guard-or-solver 1`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`34°C`；可用 RAM `456694 MiB`；磁碟 `/` `654M / 30G (3%)`。
- **訓練進度（最新 `update=143`，累計第 2 個 pilot update）**：
  - `steps`: `7,028,736` | `wall_min`: `0.98 min` | `sps`: `2644.6`
  - `lr`: `0.000225` | `loss`: `1.4234` | `approx_kl`: `0.008901` | `entropy`: `0.5837`
  - **Policy Std**：`hip_std_mean`: `0.2029` | `wheel_std_mean`: `0.4164` | `head_std_mean`: `0.2735`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **關鍵物理指標**：`stand_blend_g_mean`: `0.48177` | `head_push_contact_frac`: `0.01644` | `stall_cost_mean`: `0.09114` | `reward_cast_err_max_abs`: `1.187e-07`
- **下一步**：排程 180 秒後再次巡檢（預計兩組 20-update pilot 將於下次巡檢前後完成並產出評估）。

## [2026-12-17 05:37:20+08:00] 巡檢 #28（`v6.2_pilot` 雙機突破：`near_upright=1.0`、課程解鎖 `[1,2,2,2,2,1]`、零停機零錯誤）

### 系統同步與突破回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=162`, `17/20 rows`)、`B_v6` (`u=158`, `18/20 rows`)。
- **重大突破**：雙通道皆已解鎖課程 `env_unlocked_bins=[1, 2, 2, 2, 2, 1]`，評估 `near_upright` 達成 `1.0` (`full_episode_fraction=0.1667`)，`fallen_success_total` 分別達 `390` / `472`，且全程 `guard_stops=0`、`solver_errors=0`！已透過 `orca orchestration reply`（`msg_7bc60cf1a697`）回報去識別化數值摘要。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_pilot`)
- **進程與硬體**：`PID 11795` 存活（`etime 04:26`, `Ssl`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`33°C`；可用 RAM `433800 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 11971` 穩定執行中，`viewer.log` 自切換 `v6.2_pilot` 後無錯誤。
- **訓練進度（最新 `update=162`，`17/20`）**：
  - `steps`: `7,962,624` | `wall_min`: `4.24 min` | `sps`: `3318.7` | `lr`: `0.0003` | `loss`: `1.1821` | `approx_kl`: `0.014731` | `entropy`: `0.1824`
  - **Policy Std**：`hip_std_mean`: `0.2110` | `wheel_std_mean`: `0.3727` | `head_std_mean`: `0.2401`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `dr_scale`: `0.0` | `recent_success`: `1.0` | `recent_return`: `+85.19` | `stand_blend_g_mean`: `0.00492` | `head_push_contact_frac`: `0.01748` | `env_fallen_success_total`: `390`
- **最新 6 姿態評估（`update=160`, 60 episodes）**：
  - `near_upright`: `1.0` | `front/back/left/right/inverted`: `0.0` | `full_episode_fraction`: `0.1667` | `recovery_success_rate`: `0.0%` | `return_mean`: `-244.44`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_pilot`)
- **進程與硬體**：`PID 7401` 存活（`etime 04:27`, `Rsl`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`35°C`；可用 RAM `458784 MiB`；磁碟 `/` `654M / 30G (3%)`。
- **訓練進度（最新 `update=158`，`18/20`）**：
  - `steps`: `7,766,016` | `wall_min`: `4.28 min` | `sps`: `3483.8` | `lr`: `0.0002` | `loss`: `0.6542` | `approx_kl`: `0.014807` | `entropy`: `0.5819`
  - **Policy Std**：`hip_std_mean`: `0.2015` | `wheel_std_mean`: `0.4229` | `head_std_mean`: `0.2738`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `dr_scale`: `0.0` | `recent_success`: `1.0` | `recent_return`: `+75.06` | `stand_blend_g_mean`: `0.00802` | `head_push_contact_frac`: `0.00364` | `env_fallen_success_total`: `472`
- **最新 6 姿態評估（`update=141`, 60 episodes）**：
  - `near_upright`: `1.0` | `front/back/left/right/inverted`: `0.0` | `full_episode_fraction`: `0.1667` | `recovery_success_rate`: `0.0%` | `return_mean`: `-225.56`
- **下一步**：排程 60 秒後確認雙機 `max-updates`（`u=165` / `u=160`）結案狀態與最終評估。

## [2026-12-17 05:38:55+08:00] 巡檢 #29（`v6.2_pilot` 雙機完成 20-update 試跑：`stop_reason="max-updates"`，全程 0 guard / 0 solver error）

### 系統同步與結案回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`alive=false`, `20/20 rows`, `u=165`, `8,110,080 steps`)、`B_v6` (`alive=false`, `20/20 rows`, `u=160`, `7,864,320 steps`)。
- 雙機皆以 `stop_reason="max-updates"` 乾淨退出且全程 `max_guard_stops=0`、`max_solver_errors=0`，已透過 `orca orchestration reply`（`msg_7bc60cf1a697`）回報完整去識別化數值摘要，並特別註記最後 2 個 update `stand_blend_g_mean` 回升及 `env_unlocked_bins` 退回 `[1,1,1,1,1,1]` 的現象。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_pilot`)
- **進程與硬體**：`PID 11795` 已完成退出（`stop_reason="max-updates"`）；RTX 4090 VRAM `1 MiB / 24564 MiB`，`29°C`；可用 RAM `434553 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 11971` 仍在線無錯誤。
- **最終快照（`update=165`，`20/20`）**：
  - `steps`: `8,110,080` | `wall_min`: `4.89 min` | `sps`: `3385.1` | `lr`: `0.0001333` | `loss`: `1.0255` | `approx_kl`: `0.007960` | `entropy`: `0.2153`
  - **Policy Std**：`hip_std_mean`: `0.2123` | `wheel_std_mean`: `0.3716` | `head_std_mean`: `0.2401`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `stand_blend_g_mean`: `0.27158` | `recent_success`: `0.00195` | `recent_return`: `-263.03` | `env_fallen_success_total`: `391`
  - **最終 6 姿態評估（`update=165`, 60 episodes）**：`near_upright`: `1.0` | `其餘 5 姿態`: `0.0` | `full_episode_fraction`: `0.1667` | `recovery_success_rate`: `0.0%` | `duration_mean`: `10.370` | `return_mean`: `-246.95`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_pilot`)
- **進程與硬體**：`PID 7401` 已完成退出（`stop_reason="max-updates"`）；RTX 4090 VRAM `1 MiB / 24564 MiB`，`31°C`；可用 RAM `475105 MiB`；磁碟 `/` `654M / 30G (3%)`。
- **最終快照（`update=160`，`20/20`）**：
  - `steps`: `7,864,320` | `wall_min`: `4.72 min` | `sps`: `3505.2` | `lr`: `0.0002` | `loss`: `1.1851` | `approx_kl`: `0.011593` | `entropy`: `0.6002`
  - **Policy Std**：`hip_std_mean`: `0.2013` | `wheel_std_mean`: `0.4234` | `head_std_mean`: `0.2751`
  - **穩定性**：`failures`: `0` | `guard_stops`: `0` | `stall_stops`: `0` | `solver_errors`: `0`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 1, 1, 1]` | `stand_blend_g_mean`: `0.23953` | `recent_success`: `0.00391` | `recent_return`: `-248.98` | `env_fallen_success_total`: `477`
  - **最終 6 姿態評估（`update=160`, 60 episodes）**：`near_upright`: `1.0` | `其餘 5 姿態`: `0.0` | `full_episode_fraction`: `0.1667` | `recovery_success_rate`: `0.0%` | `duration_mean`: `10.363` | `return_mean`: `-227.42`
- **下一步**：排程 180 秒後巡檢待機，靜候主協調器決定是否開啟正式長跑或調整參數。

## [2026-12-17 05:42:15+08:00] 巡檢 #30（`v6.2_pilot` 後續待機中）

- **雙機硬體狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`，RAM 可用 `446812 MiB`）與 `active_4090_b`（GPU `1 MiB`, `30°C`，RAM 可用 `477789 MiB`）維持閒置待命，尚無新訓練程序或新結果目錄；未讀信箱暫無協調器新通知。
- **Live Viewer (`active_v3_0n`)**：`PID 11971` 持續在線，無新錯誤。
- **下一步**：排程 180 秒後巡檢待機。

## [2026-12-17 05:45:40+08:00] 巡檢 #31（`v6.2_pilot` 後續待機中）

- **雙機硬體狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`，RAM 可用 `434778 MiB`）與 `active_4090_b`（GPU `1 MiB`, `30°C`，RAM 可用 `461148 MiB`）維持閒置待命，尚無新訓練程序或新結果目錄；未讀信箱暫無協調器新通知。
- **Live Viewer (`active_v3_0n`)**：`PID 11971` 持續在線，無新錯誤。
- **下一步**：排程 180 秒後巡檢待機。

## [2026-12-17 05:49:10+08:00] 巡檢 #32（`v6.2 +60 extensions` 穩定推進：Lane A `u=177`，Lane B `u=172`）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=177`, `12/60 rows`, `8,699,904 steps`)、`B_v6` (`u=171`, `11/60 rows`, `8,404,992 steps`，遠端最新已至 `u=172`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_ext`)
- **進程與硬體**：`PID 13024` 存活（`etime 02:57`, `Rsl`, 目標閘門 `A205` / 上限 `A225`）；RTX 4090 VRAM `844 MiB / 24564 MiB`，`32°C`；可用 RAM `438529 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 13198` 已自動切換至 `getup_0N_v6_2_ext`（`obs_dim=185, act_dim=8, imu=sensor`），切換後無錯誤。
- **訓練進度（最新 `update=177`，`12/60`）**：
  - `steps`: `8,699,904` | `wall_min`: `2.86 min` | `sps`: `3500.7` | `lr`: `0.0003` | `loss`: `3.7398` | `approx_kl`: `0.005837`（`max_kl=0.011186`） | `entropy`: `0.2722`
  - **Policy Std**：`hip_std_mean`: `0.2158` | `wheel_std_mean`: `0.3729` | `head_std_mean`: `0.2399`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `recent_success`: `1.0` | `recent_return`: `+80.94` | `stand_blend_g_mean`: `0.0255` | `head_push_contact_frac`: `0.02165` | `env_fallen_success_total`: `334`
- **最新評估（`update=166`）**：`near_upright=1.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-246.36`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_ext`)
- **進程與硬體**：`PID 8245` 存活（`etime 02:56`, `Rsl`, 目標閘門 `B200` / 上限 `B220`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`36°C`，GPU `24%`；可用 RAM `475663 MiB`；磁碟 `/` `675M / 30G (3%)`。
- **訓練進度（最新 `update=172`，`12/60`）**：
  - `steps`: `8,454,144` | `wall_min`: `2.91 min` | `sps`: `3433.6` | `lr`: `0.0003` | `loss`: `14.0199` | `approx_kl`: `0.008918`（`max_kl=0.009504`） | `entropy`: `0.5294`
  - **Policy Std**：`hip_std_mean`: `0.2001` | `wheel_std_mean`: `0.4201` | `head_std_mean`: `0.2699`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `recent_success`: `1.0` | `recent_return`: `+79.82` | `stand_blend_g_mean`: `0.05639` | `head_push_contact_frac`: `0.00618` | `env_fallen_success_total`: `439`
- **最新評估（`update=161`）**：`near_upright=1.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-225.14`
- **下一步**：排程 180 秒後再次巡檢（持續追蹤安全閥值與 `A205 / B200` +40 閘門）。

## [2026-12-17 05:52:45+08:00] 巡檢 #33（`v6.2 +60` 推進至 `u=192` / `u=187`，下輪將抵達 `A205/B200` +40 閘門）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`u=192`, `27/60 rows`, `9,437,184 steps`)、`B_v6` (`u=187`, `27/60 rows`, `9,191,424 steps`)。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_ext`)
- **進程與硬體**：`PID 13024` 存活（`etime 06:34`, `Rsl`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`33°C`；可用 RAM `427900 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 13198` 穩定執行中，`viewer.log` 自切換 `v6.2_ext` 後無錯誤。
- **訓練進度（最新 `update=192`，`27/60`）**：
  - `steps`: `9,437,184` | `wall_min`: `6.37 min` | `sps`: `3500.4` | `lr`: `0.0003` | `loss`: `23.3621` | `approx_kl`: `0.009777`（`max_kl=0.015062`） | `entropy`: `0.4363`
  - **Policy Std**：`hip_std_mean`: `0.2178` | `wheel_std_mean`: `0.3887` | `head_std_mean`: `0.2427`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `recent_success`: `0.5176` | `recent_return`: `-90.75` | `stand_blend_g_mean`: `0.22602` | `head_push_contact_frac`: `0.01636` | `env_fallen_success_total`: `578`
- **最新評估（`update=180`）**：`near_upright=1.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-247.60`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_ext`)
- **進程與硬體**：`PID 8245` 存活（`etime 06:34`, `Rsl`）；RTX 4090 VRAM `848 MiB / 24564 MiB`，`35°C`；可用 RAM `457877 MiB`；磁碟 `/` `675M / 30G (3%)`。
- **訓練進度（最新 `update=187`，`27/60`）**：
  - `steps`: `9,191,424` | `wall_min`: `6.45 min` | `sps`: `3453.1` | `lr`: `0.0003` | `loss`: `23.4090` | `approx_kl`: `0.011083`（`max_kl=0.012765`） | `entropy`: `0.5878`
  - **Policy Std**：`hip_std_mean`: `0.2008` | `wheel_std_mean`: `0.4255` | `head_std_mean`: `0.2731`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 2, 2, 1]` | `recent_success`: `0.4590` | `recent_return`: `-97.63` | `stand_blend_g_mean`: `0.28798` | `head_push_contact_frac`: `0.0108` | `env_fallen_success_total`: `727`
- **最新評估（`update=180`）**：`near_upright=1.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-239.93`
- **下一步**：排程 180 秒後巡檢，雙機預計跨越 `A205 / B200`（+40 閘門），屆時將立即上報主協調器執行 CPU 閘門檢查。

## [2026-12-17 05:56:35+08:00] 巡檢 #34（重大進展與警報：Lane A 通過 `A205` +40 閘門至 `u=208`；Lane B 於 `u=192` 達成 `40%` 起身率突破並觸發 `guard-or-solver-abort`）

### 系統同步與緊急上報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`alive=true`, `u=208`, `43/60 rows`, `10,223,616 steps`)、`B_v6` (`alive=false`, `u=192`, `32/60 rows`, `9,437,184 steps`, `eval_recovery=0.4`)。
- 已透過 `orca orchestration send`（`--type escalation`）向主協調器同時通報：
  1. Lane B 於 `u=192` 因 `guard_stops=1`（`solver_errors=0`）觸發 `--abort-on-guard-or-solver 1` 寫入最終評估後結束，且評估達成 **40% `recovery_success_rate`（`left=1.0, right=1.0, near_upright=1.0`）** 重大突破！
  2. Lane A 已跨越 `A205` +40 閘門（現 `u=208`），`guard_stops=0`、`solver_errors=0`、`max_kl=0.01753 < 0.025`，可供協調器執行非阻塞快照 CPU 閘門檢查。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_ext`)
- **進程與硬體**：`PID 13024` 存活（`etime 10:15`, `Rsl`, 續跑往 `A225`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`33°C`；可用 RAM `427396 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 13198` 穩定執行中，`viewer.log` 自切換 `v6.2_ext` 後無錯誤。
- **訓練進度（最新 `update=208`，`43/60`）**：
  - `steps`: `10,223,616` | `wall_min`: `10.16 min` | `sps`: `3485.2` | `lr`: `0.0003` | `loss`: `23.0211` | `approx_kl`: `0.008909`（`max_kl=0.017531`） | `entropy`: `0.5324`
  - **Policy Std**：`hip_std_mean`: `0.2211` | `wheel_std_mean`: `0.3909` | `head_std_mean`: `0.2453`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 2, 1, 1, 1]` | `recent_success`: `0.2949` | `recent_return`: `-156.85` | `stand_blend_g_mean`: `0.25359` | `env_fallen_success_total`: `886`
- **最新評估（`update=200`, 60 episodes）**：`near_upright=1.0`, `其餘 5 姿態=0.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-243.69`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_ext`)
- **進程與硬體**：`PID 8245` 已退出（`stop_reason="guard-or-solver-abort"`，因 `u=192` 出現 `guard_stops=1`, `failures=1`, `solver_errors=0`）；GPU 已釋放閒置（`1 MiB / 24564 MiB`, `30°C`）；可用 RAM `462599 MiB`。
- **最終快照（`update=192`，`32/60`）**：
  - `steps`: `9,437,184` | `wall_min`: `7.54 min` | `sps`: `3498.5` | `lr`: `0.0003` | `loss`: `22.7562` | `approx_kl`: `0.009071`（`max_kl=0.012765`） | `entropy`: `0.5861`
  - **Policy Std**：`hip_std_mean`: `0.2014` | `wheel_std_mean`: `0.4221` | `head_std_mean`: `0.2729`
  - **穩定性**：`max_guard_stops`: `1`（發生於 `u=192`） | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 2, 2, 3, 4, 1]` | `recent_success`: `0.7559` | `recent_return`: `-10.17` | `stand_blend_g_mean`: `0.22193` | `env_fallen_success_total`: `1036`
- **最終 6 姿態評估（`update=192`, 60 episodes）**：
  - `near_upright`: **`1.0`** | `left`: **`1.0`** | `right`: **`1.0`** | `front`: `0.0` | `back`: `0.0` | `inverted`: `0.0`
  - `recovery_success_rate`: **`40.0%` (`0.40`)** | `full_episode_fraction`: **`50.0%` (`0.50`)** | `duration_mean`: `7.898` | `return_mean`: `-132.34`（`unshaped=-150.73`, `progress=-26.78`, `terminal_override=+45.17`）
- **下一步**：排程 180 秒後巡檢 Lane A 邁向 `A225` 進度並靜候主協調器對 Lane B 之指示。

## [2026-12-17 06:00:10+08:00] 巡檢 #35（Lane A 推進至 `u=223`，距 `A225` +60 上限僅剩 2 輪；Lane B 維持停機待機）

### 系統同步
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`alive=true`, `u=223`, `58/60 rows`, `10,960,896 steps`)、`B_v6` (`alive=false`, `u=192`, `32/60 rows`, `eval_recovery=0.4`)。未讀信箱暫無協調器新指令。

### Lane A (`0N` / `active_v3_0n` -> `getup_0N_v6_2_ext`)
- **進程與硬體**：`PID 13024` 存活（`etime 13:56`, `Rsl`）；RTX 4090 VRAM `846 MiB / 24564 MiB`，`34°C`；可用 RAM `444385 MiB`；磁碟 `/` `16G / 30G (54%)`。
- **Live Viewer**：`PID 13198` 穩定執行中，`viewer.log` 無新錯誤。
- **訓練進度（最新 `update=223`，`58/60`）**：
  - `steps`: `10,960,896` | `wall_min`: `13.69 min` | `sps`: `3482.7` | `lr`: `0.0003` | `loss`: `2.9806` | `approx_kl`: `0.012427`（`max_kl=0.017531`） | `entropy`: `0.4323`
  - **Policy Std**：`hip_std_mean`: `0.2216` | `wheel_std_mean`: `0.3760` | `head_std_mean`: `0.2425`
  - **穩定性**：`max_guard_stops`: `0` | `max_solver_errors`: `0` | `nonfinite_rows`: `[]`
  - **課程與物理**：`env_unlocked_bins`: `[1, 1, 1, 2, 2, 1]` | `recent_success`: `0.4121` | `recent_return`: `-118.37` | `stand_blend_g_mean`: `0.11567` | `env_fallen_success_total`: `1400`
- **最新評估（`update=220`, 60 episodes）**：`near_upright=1.0`, `其餘 5 姿態=0.0`, `full_episode_fraction=0.1667`, `recovery_success_rate=0.0%`, `return_mean=-245.32`

### Lane B (`250N` / `active_4090_b` -> `getup_250N_v6_2_ext`)
- 維持已停機狀態（`u=192`, `stop_reason="guard-or-solver-abort"`, `recovery_success_rate=40.0%`），GPU 閒置 `1 MiB`。
- **下一步**：排程 60 秒後確認 Lane A 抵達 `A225`（`max-updates`）最終評估結果並回報主協調器。

## [2026-12-17 06:01:45+08:00] 巡檢 #36（Lane A 抵達 `A225` +60 上限乾淨完賽；雙機 `v6.2_ext` 皆已結案待命）

### 系統同步與結案回報
- `sync_v6_numeric_feed.py` 同步完成：`A_v6` (`alive=false`, `60/60 rows`, `u=225`, `11,059,200 steps`)、`B_v6` (`alive=false`, `32/60 rows`, `u=192`, `9,437,184 steps`)。
- 已透過 `orca orchestration reply`（`msg_6286578d7200`）向主協調器回報 Lane A 抵達 `A225`（`stop_reason="max-updates"`）完整數據，並詢問是否現在以 `worker_done` 結案或繼續待命至 `06:15`。

### `v6.2 +60 extensions` 雙機最終總表

| 通道 | 目錄 | 最終 Update | 總 Steps | 停機原因 | Max Guard / Solver Err | Max KL | 解鎖進度 (`env_unlocked_bins`) | Fallen Success 累計 | `near_upright` | `left` | `right` | `front/back/inv` | `recovery_success_rate` | `full_ep` | `return_mean` |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lane A (`0N`)** | `getup_0N_v6_2_ext` | `u=225` (`60/60`) | `11,059,200` | `max-updates` | `0 / 0` | `0.01753` | `[1, 1, 1, 2, 1, 1]` | `1420` | `1.0` | `0.0` | `0.0` | `0.0` | `0.0%` | `16.67%` | `-240.84` |
| **Lane B (`250N`)** | `getup_250N_v6_2_ext` | `u=192` (`32/60`) | `9,437,184` | `guard-or-solver-abort` | `1 / 0` | `0.01277` | `[1, 2, 2, 3, 4, 1]` | `1036` | `1.0` | `1.0` | `1.0` | `0.0` | **`40.0%`** | **`50.0%`** | **`-132.34`** |

- **硬體與 Live Viewer**：雙機 RTX 4090 GPU 現均閒置（`1 MiB / 24564 MiB`，`29°C` / `30°C`）；`active_v3_0n` Live Viewer（`PID 13198`）仍在線無錯誤。
- **下一步**：排程 180 秒後巡檢待機，等待協調器確認是否結束監控（`worker_done`）或啟動後續實驗。

## [2026-12-17 06:05:15+08:00] 巡檢 #37（結案待命中）

- **雙機硬體狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`，RAM 可用 `433760 MiB`）與 `active_4090_b`（GPU `1 MiB`, `30°C`，RAM 可用 `449439 MiB`）維持閒置待命，尚無新訓練啟動；未讀信箱暫無協調器新回覆。
- **Live Viewer (`active_v3_0n`)**：`PID 13198` 持續在線，無新錯誤。
- **下一步**：排程 180 秒後繼續巡檢待機，靜候協調器指示結案或後續啟動。

## [2026-12-17 06:08:40+08:00] 巡檢 #38（結案待命中）

- **雙機硬體狀態**：`active_v3_0n`（GPU `1 MiB`, `28°C`，RAM 可用 `427412 MiB`）與 `active_4090_b`（GPU `1 MiB`, `30°C`，RAM 可用 `455701 MiB`）維持閒置待命，尚無新訓練啟動；未讀信箱暫無協調器新回覆。
- **Live Viewer (`active_v3_0n`)**：`PID 13198` 持續在線，無新錯誤。
- **下一步**：排程 180 秒後繼續巡檢待機。

## [2026-12-17 06:11:00+08:00] 正式結案（收到協調器 `msg_7486ab6c455b` 結案指示）

- **協調器確認**：`v6.2 +60` 雙通道皆已乾淨結束（Lane A `0N` `u=225` `max-updates`，Lane B `250N` `u=192` `guard-or-solver-abort`），最終指標同步、CPU 閘門、去識別化專家轉送及四組 `v6.2` 結果目錄本地 SHA256 驗證均已完成（於 `06:30` 關機前完成歸檔）。
- **監控任務週期總覽**：全程完成 `v6.0` (`getup_0N_v6_360_head` / `getup_250N_v6_360_head`) -> `v6.1` (`getup_0N_v6_1` / `getup_250N_v6_1`) -> `v6.2_pilot` (`+20`) -> `v6.2_ext` (`+60`) 共 38 次巡檢、即時數值同步 (`sync_v6_numeric_feed.py`) 與 GPU #1 Live Viewer (`recovery_live_viewer.py`) 健康監測，零憑證外洩、未干預遠端訓練進程。
- **結案動作**：取消剩餘排程計時器並發送 `worker_done` 回報主協調器。
