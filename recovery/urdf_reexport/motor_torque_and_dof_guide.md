# RoboMaster 輪腿機器人（DM-J4310 Yaw + HTDW-4438 Pitch）17 連桿完整模型、電機扭矩與可動自由度說明

> 本文件由協調者將 6.3 Astra 在完全盲化隔離沙盒（`TASK-03_KINEMATIC_BINDING`）輸出的 `actuator_and_dof_spec.md` 與對應實體硬體映射整合而成，並經由獨立 MuJoCo / URDF / Trimesh 自動化腳本驗證通過。

---

## 一、模型總覽與座標／自由度結構

- **總質量**：URDF 與 MuJoCo 總重均為 `16.339980 kg`（`16.339980 kg`）完全守恆（17 個剛體連桿；拆出 `gimbal_yaw_link = 0.768673 kg` 與 `gimbal_pitch_link = 1.150971 kg`，剩餘純底盤 `base_link = 10.270406 kg`）。
- **拓撲結構**：單樹根 `base_link` 下掛 16 個鉸鏈關節（8 個主動驅動 + 8 個四連桿閉鏈被動從動關節）：
  - **主動關節（8 DOF）**：
    1. 四個腿部髖關節：`left_rear_hip` / `left_front_hip` / `right_rear_hip` / `right_front_hip`（全繞 `+Y` 軸，`[-0.8, +0.8] rad`）
    2. 兩個輪轂電機：`left_wheel` / `right_wheel`（繞 `+Y` 軸連續旋轉，`0.075 m` 半徑 × `0.033 m` 寬度 6 吋輪胎碰撞體）
    3. **Yaw 雲台軸 `gimbal_yaw`**（`base_link -> gimbal_yaw_link`，原點 `[0.0, 0.0, 0.05118] m`，繞 `+Z` 軸 `continuous` 無限滑環旋轉）
    4. **Pitch 雲台軸 `gimbal_pitch`**（`gimbal_yaw_link -> gimbal_pitch_link`，原點 `[0.00437, 0.00050, 0.10700] m`，繞 `+Y` 軸 `[-0.38, +0.48] rad`；CAD 零位自帶 `+15.99° = 0.27908 rad` 仰角，`+q` 依右手定則繞 `+Y` **向前低頭**，實際仰角 `0.27908 - q`）
  - **閉鏈約束與氣彈簧**：
    - 4 個點對點閉鏈銷釘約束：`left_C_pin`、`left_Q_pin`、`right_C_pin`、`right_Q_pin`（消去 8 個局部平面自由度，使整車於浮動基下具 14 獨立自由度）。
    - 2 支 `15-6-250` 氣彈簧：`left_gas_spring` 與 `right_gas_spring`（`0.165 ~ 0.250 m` 行程、`damping = 12.0`、`gear = 1`，`250 N` 版本於站姿在 `left_shin_joint`/`right_shin_joint` 實測貢獻 **`[11.1223, 11.1203]` N·m** 正向支撐扭矩；`0 N` 版本為 `0.0 N·m`）。

---

## 二、電機配置、減速比、關節輸出扭矩與轉速全表

| 部位 / 控制通道 | 實際電機型號 | 數量 | 內部減速比 | 外部傳動比 | 傳動效率 | 電機額定/峰值扭矩 | 關節端連續/峰值扭矩 | 電機額定/空載轉速 | 關節端最大轉速 | URDF `effort` / MJCF `ctrlrange` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **腿部 4 髖關節**<br>`left/right_front/rear_hip` | **小米鐵蛋初代** (Quasi-DD) | 4 | `9:1` | `1:1` 鏈輪 | `1.00` | `12.0 / 32.0 N·m` (輸出端標定) | `12.0 / 32.0 N·m` | `— / 220 rpm` | `23.04 rad/s` | URDF `26.0` / MJCF `[-32, 32]` |
| **雙側驅動輪**<br>`left/right_wheel` | **DJI M3508 + 港科行星 (HKUST26)** | 2 | `15.8:1` | `1:1` 直連 | `0.85` | `0.31 N·m` 轉子上限 | `4.1633 N·m` (軟限 `4.2`) | `— / 61.35 rad/s` | `61.35 rad/s` | URDF `4.1633` / MJCF `[-4.2, 4.2]` |
| **小 Yaw 雲台軸**<br>`gimbal_yaw` | **達妙 DM-J4310-2EC V1.1** | 1 | `10:1` | `1:1` 同步帶 (`r=28.07mm`) | `0.95` | `3.0 / 7.0 N·m` | **`2.85 / 6.65 N·m`** | `120 / 200 rpm @24V` | `20.94 rad/s` | URDF `7.0` / MJCF `[-6.65, 6.65]` |
| **Pitch 雲台軸**<br>`gimbal_pitch` | **高擎 HTDW-4530-02-CNE (4438)** | 1 | `30:1` | **平面四連桿** (`r_D ≈ -0.6333`) | `0.95` | `2.0 / 6.5 N·m` (堵轉 `13 N·m`) | **`1.20 / 3.91 N·m`** (`3.48~3.98`) | `40 / 155 rpm` | `25.63 rad/s` | URDF `3.91` / MJCF `[-3.91, 3.91]` |
| **腿部氣彈簧** (`left_gas_spring / right_gas_spring`) | `15-6-250` 氣彈簧 | 2 | `—` | 連桿力臂 | `—` | `0 N` 或 `250 N` 恆力 | 站姿 `≈ +11.12 N·m` @膝關節 | `—` | `damping = 12 N·s/m` | `ctrlrange` `"0 0"` / `"250 250"` |

---

## 三、`HTDW-4438` Pitch 平面四連桿幾何與全域傳動曲線

實測 4438 雲台 STEP 裝配圓柱孔中心得平面四連桿尺寸（位於 `gimbal_yaw_link` XZ 平面）：
- 機架距 `L_ground = 112.08 mm`（`4438` 馬達軸 `(-76.95, 81.05)` 至 Pitch 主軸 `(+4.37, 158.18)` mm）；
- 曲柄 `L_input (4438主动曲柄) = 60.00 mm`，連桿 `L_link (pitch新连杆) = 55.00 mm`，從動搖桿 `L_output (小耳朵) = 38.00 mm`。
- 此機構將馬達轉角以 **`r_D = dθ_motor / dq_pitch ≈ -0.6333`**（負號表示馬達與 Pitch 俯仰連桿 `gimbal_pitch_link` 反向、增速放大行程，行程中全無死點奇異，`|r_D|` 範圍 `0.5636 ~ 0.6444`）傳遞至 Pitch 軸：

The planar linkage has L_ground = 112.08 mm, L_input = 60.00 mm, L_link = 55.00 mm and L_output = 38.00 mm. The two fixed pivots are separated by L_ground. The moving ends of L_input and L_output remain L_link apart. If their planar positions are u(theta) and v(q), closure requires (u - v) dot (u - v) = L_link^2. Differentiation gives r_D(q) = dtheta/dq = ((u - v) dot dv/dq) / ((u - v) dot du/dtheta) in the chosen signed coordinates.

gimbal_pitch rotates gimbal_pitch_link about +Y of gimbal_yaw_link. At q = 0 the CAD elevation is +15.99 deg (0.27908 rad). Positive q rotates the forward direction downward, so elevation in rad is 0.27908 - q. The mesh already includes the zero elevation. The joint origin has zero additional rotation. gimbal_yaw independently rotates gimbal_yaw_link about +Z.

The supplied branch has negative r_D throughout the sampled stroke. Positive q requires decreasing shaft angle. For forward power flow, shaft speed is r_D times joint speed and joint torque is 0.95 times r_D times shaft torque. Use absolute values for capacity. At zero, 2 x 0.95 x 0.6333 gives about 1.20 N*m. The quoted magnitude envelope is 0.56 to 0.65. The fixed simulation limit remains 3.91 N*m in either direction.

Use the following samples for the specified assembly branch. Interpolate between adjacent rows within the stroke and use zero shaft displacement and r_D = -0.6333 at q = 0. The sampled torque capacities describe the linkage before the fixed simulation cap.

| q (rad) | Shaft delta (rad) | r_D (rad/rad) | Continuous (N*m) | Peak (N*m) |
| --- | --- | --- | --- | --- |
| -0.3800 | 0.2325 | -0.5636 | 1.0709 | 3.4804 |
| -0.3083 | 0.1911 | -0.5904 | 1.1218 | 3.6459 |
| -0.2367 | 0.1481 | -0.6098 | 1.1586 | 3.7655 |
| -0.1650 | 0.1039 | -0.6226 | 1.1829 | 3.8444 |
| -0.0933 | 0.0590 | -0.6299 | 1.1968 | 3.8896 |
| -0.0217 | 0.0137 | -0.6330 | 1.2027 | 3.9087 |
| 0.0500 | -0.0317 | -0.6331 | 1.2029 | 3.9096 |
| 0.1217 | -0.0770 | -0.6316 | 1.2001 | 3.9003 |
| 0.1933 | -0.1222 | -0.6297 | 1.1965 | 3.8887 |
| 0.2650 | -0.1673 | -0.6287 | 1.1946 | 3.8824 |
| 0.3367 | -0.2124 | -0.6298 | 1.1967 | 3.8893 |
| 0.4083 | -0.2576 | -0.6345 | 1.2056 | 3.9181 |
| 0.4800 | -0.3034 | -0.6444 | 1.2244 | 3.9794 |

---

## 四、獨立自動化驗證摘要（`deanonymize_and_verify.py` + 6.3 Astra `verification_report.json`）

- **URDF & 片段完整性**：[balance_4310_4438_full_v3.urdf](file:///D:/zhuo/MC02-Infantry-RL/recovery/urdf_reexport/balance_4310_4438_full_v3.urdf)（17 連桿 / 16 關節 / 零殘留匿名符）、4 份模組化 XML 與 17 份重命名 STL（均 `<= 131,869` 面）全部解析通過，17 連桿均正定且滿足三角不等式。
- **MuJoCo 雙模型物理驗證**：
  - `recovery_0N_v3.xml`：站姿閉鏈殘差 max `2.25e-13 m`，0 自碰撞，氣彈簧力矩 `[0.0, 0.0]`，500 步站姿穩定 (`max_pin=0.000161 m`)。
  - `recovery_250N_v3.xml`：站姿閉鏈殘差 max `2.25e-13 m`，0 自碰撞，氣彈簧於膝關節產生 **`[11.1223, 11.1203] N·m`**，500 步站姿穩定 (`max_pin=0.00012 m`)。
  - **8 馬達正力矩符號全掃描通過 (`dq_rad > 0`)**：`gimbal_yaw` (+3 Nm -> `0.11546 rad`)、`gimbal_pitch` (+2 Nm -> `0.150481 rad`) 等全部 8 個驅動軸均呈正確方向響應。

---

## 五、接入新版 RL 訓練與 MuJoCo 模擬注意事項

- **維度與控制通道順序變化（相較舊 15 連桿模型）**：`recovery_0N_v3.xml` / `recovery_250N_v3.xml` 具有 `nq = 23`、`nv = 22`、`nu = 10`。`data.ctrl` 順序依序為 `[left_front_hip, left_rear_hip, right_front_hip, right_rear_hip, left_wheel, right_wheel, gimbal_yaw, gimbal_pitch, left_spring_force, right_spring_force]`（兩支氣彈簧通道從舊版 `nu = 8` 模型的索引 `6, 7` 移至索引 `8, 9`）。
- **MuJoCo 4.0 等端點 `ctrlrange="250 250"` 行為**：在啟用 `autolimits` 的 MuJoCo 4.0 中，上下限相等（例如 `ctrlrange="250 250"` 或 `"0 0"`）會被視為 `ctrllimited = false`，模擬器**不會**自動將 `data.ctrl` 鉗位至 `250 N`；每次 reset 及每個模擬 step 都必須顯式維持 `data.ctrl[8:10] = 250.0`（250 N 版本）或 `0.0`（0 N 版本）。
