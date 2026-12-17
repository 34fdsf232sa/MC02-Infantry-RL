# RoboMaster 輪腿機器人 RL 控制、系統辨識與 Sim2Real 實戰知識庫

> **定位與範圍**：本文件彙整並深度解析 RoboMaster 社區（`bbs.robomaster.com`）2023–2027 賽季輪腿／平衡步兵之 **強化學習（RL）運動控制、閉鏈與氣彈簧建模、Real2Sim 系統辨識（SysID）、延遲域隨機化，以及 Sim2Sim / Sim2Real 部署踩坑經驗**，並直接對接本專案 **MC02 輪腿步兵（4× 準直驅髖關節 + 2× 減速輪 + `DM-J4310` 同步帶 Yaw + `HTDW-4438` 四連桿 Pitch + `250N` 氣彈簧 / `0N` 無氣彈簧構型、`DM-MC02` + `RDK X5`）** 之工程落地需求。
>
> **資料可信度聲明**：本文件所有引用之 RMbbs 文章與 GitHub/Gitee 開源倉庫均已透過實機提取與原始碼核驗，完整原文與倉庫檔存檔於 [raw_rl/](raw_rl/) 與 [articles_extracted.json](raw_rl/articles_extracted.json)。

---

## 1. 總覽與核心技術路線對比

RoboMaster 賽場自 RM2025 取消傳統平衡類別限制、RM2026 進一步提升台階與飛坡地形複雜度後，輪腿（Wheel-legged）控制在頂尖戰隊間已從傳統「LQR + VMC + 多層狀態機」逐步演進至 **「GPU 大規模並行 RL 訓練 + 高保真閉鏈 SysID + Sim2Sim/Sim2Real 一體化部署」**。

### 1.1 兩大標竿 RL 技術路線比較（復旦星云 EGA vs. 華南理工華南虎）

| 面向 | 復旦大學 星云 EGA 戰隊 (`1940342` / `1941627`) | 華南理工大學 華南虎戰隊 (`1942489`) | 本專案 MC02 實車對照 (`v3/v4-6dof`) |
| --- | --- | --- | --- |
| **訓練平台與底座** | **Isaac Gym Preview 4**，基於 `clearlab-sustech/Wheel-Legged-Gym`（`legged_gym` + `rsl_rl`） | **Isaac Sim 4.5/5.1 + Isaac Lab 2.1/2.3** 自研框架（參考 `robot_lab`、`tron1-rl-isaaclab`、`tita_rl`） | **MuJoCo 3.4/4.0** 閉鏈物理引擎 + 自研 GPU PPO + 世界模型輔助訓練 |
| **閉鏈與氣彈簧處理** | 訓練採用 **樹狀 URDF（串聯簡化）**；實車／MuJoCo 用 **解析雅可比映射** 轉為並聯力矩，並顯式疊加氣彈簧虛擬力補償 | 訓練直接保留 **USD 並聯閉鏈與氣彈簧**（500 Hz 降步長防脫鏈），端到端學習，**部署端不做額外補償** | MJCF 原生 `<equality><connect>` 四連桿閉鏈 + `spatial` tendon 氣彈簧（`250N` 或 `0N`） |
| **策略架構與觀測維度** | 單幀 **25D**（含 4 髖角、6 關節速）；**5 幀歷史（125D）** 經 MLP Encoder 壓為 **3D latent** 拼接進 Actor | 實測 GRU、FrameStack5、HIMLite、RMA 後，國賽實車採用 **無歷史幀 35D MLP**（含 7D `ctrl_mode_obs`），性價比與定點表現最佳 | 單幀 **29D**（含雙軸雲台角/速），堆疊 **5 幀（145D）** $\to$ Encoder（32D latent）+ World Model；對稱增強 `2×` |
| **多任務組織方式** | **4 個專用 ONNX 策略切換**：`Stable` / `Upstairs`（含起身、下台階）/ `Pin`（小陀螺）/ `Jump` | **單一策略（Single Policy）端到端**：透過 `ctrl_mode_obs`（7D one-hot/標誌）與指令條件切換平地、小陀螺、過坎 | 主移動策略（五地形盲走）+ 獨立倒地起身恢復（`recovery/`） |
| **動作空間與底層驅動** | 4 髖位置 PD（`pos_scale=0.5`）+ 2 輪速度 PD（`vel_scale=10.0`），依策略切換 `Kp/Kd` | 4 腿位置 PD（`scale=0.5`, `Kp=60, Kd=2`）+ 2 輪速度 PD（`scale=10.0`, `Kd=0.2`） | 4 髖位置 PD（`Kp=80, Kd=2.6`）+ 重力靜態前饋 `chassis_ff` + 2 輪力矩控制（`±4.2 N·m`） |
| **車載推理與控制頻率** | **STM32H7（妙板）+ CubeAI** 板載推理（單次 **0.6 ms**），**500 Hz 執行 / 100 Hz RL 推理** | 賽季初用上位機串口（2M baud, 500 Hz），國賽改 **STM32H7 + CubeAI** 降低延遲；開源部署為 **ROS 2 + ONNX Runtime（500 Hz 執行 / 50 Hz 推理）** | `RDK X5` 跑 `actor_best.onnx` 推理（**50 Hz**，`control_dt=0.02 s`）+ `DM-MC02`（STM32H7）底層高速閉環 |
| **硬體代表規格** | 4× 達妙 `DM8009P` + 2× `M3508`（16.33:1）+ 300N 氣彈簧 + 港科超電 + 固態繼電器 | `DM8009P` + `M3508`（268/17 ≈ 15.76:1）+ 氣彈簧（650→450 N 行程） | 4× 準直驅髖關節 + 2× `M3508`（15.8:1）+ `DM-J4310` 同步帶 Yaw + `HTDW-4438` 四連桿 Pitch + `250N` 氣彈簧 |

### 1.2 核心參考來源索引（皆已驗證）

- **RL 訓練與部署**：
  - 復旦大學 星云 EGA 訓練篇：`https://bbs.robomaster.com/article/1940342`（倉庫：`https://github.com/yly-true/fudan_rl_wheel_leg`）
  - 復旦大學 星云 EGA 部署篇：`https://bbs.robomaster.com/article/1941627`（倉庫：`https://github.com/chushanxiaodaoshi/XYEGA_RM2026_WheelLeg_Infatry_RLdeploy`）
  - 華南理工大學 華南虎開源：`https://bbs.robomaster.com/article/1942489`（訓練：`https://github.com/scutrobotlab/wheeled-legged_RL`；部署：`https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim`）
  - 南科大 ClearLab 底座：`https://github.com/clearlab-sustech/Wheel-Legged-Gym`
- **閉鏈建模與匯出工具**：
  - COD 戰隊高保真 MJCF & USD：`https://bbs.robomaster.com/article/1315669`（倉庫：`https://github.com/GrassFanWang/COD-2026RoboMaster-Balance-Simulation_File`）
  - SolidWorks 一鍵匯出閉鏈插件 `swDescribe`：`https://bbs.robomaster.com/article/1972650`（倉庫：`https://gitee.com/hrg_vex_project/sw-describe`）
- **系統辨識（SysID）、功率控制與實車工程**：
  - 北科大 Reborn 戰隊 RM2027 系統辨識：`https://bbs.robomaster.com/article/2262661`（倉庫：`https://github.com/LYHrmer/gimbal-lqr-eso`）
  - 香港科技大學 ENTERPRIZE 功率控制（含輪腿與 RLS 自動調參）：`https://bbs.robomaster.com/article/54121`（倉庫：`https://github.com/hkustenterprize/RM2024-PowerModule`）與超電開源 `https://bbs.robomaster.com/article/761385`
  - 浙江大學 HelloWorld 串聯腿建模與控制（卡爾曼速度估計、IMU 桿臂補償、狀態機）：`https://bbs.robomaster.com/article/1946523`（倉庫：`https://github.com/Particlela/WBR_simulation`）
  - 南京航空航天大學金城學院 Born Of Fire 偏置並聯腿（動態卡爾曼打滑檢測、質心補償、CAN 分線）：`https://bbs.robomaster.com/article/1883510`
  - 港大 HerKules 質心偏移建模：`https://bbs.robomaster.com/article/1448924`、`https://bbs.robomaster.com/article/54291`
  - 中山學院 RoboBraver 柳幸之（PSO 調參、卡爾曼打滑抑制、KNN 離地檢測）：`https://bbs.robomaster.com/article/22843`
  - 中國石油大學（北京）SPR 輪腿開源（氣彈簧解算、跳躍前偏置、離地/蹭台階）：`https://bbs.robomaster.com/article/1884251`
  - 桌面低成本串聯輪腿調試平台（合工大蒼穹 `DM4310`+`DM6215`）：`https://bbs.robomaster.com/article/815703`

---

## 2. RL 觀測空間、動作空間、獎勵函數與課程設計

### 2.1 觀測空間（Observation）與歷史編碼對比

從復旦 EGA 與華南虎的實戰經驗中，觀測設計有三大鐵律：**僅放入實車可低延遲取得且無嚴重大漂移的量、嚴格對齊座標系與縮放因子、徹底隔離雲台／指令縮放避免雙重縮放**。

#### A. 復旦星云 EGA 25D 觀測 + 5 幀歷史 Encoder（`XYEGA_RM2026_WheelLeg_Infatry_RLdeploy`）
- **單幀 25 維組成**（與 `Wheel-Legged-Gym` 一脈相承）：
  1. `0:3`：機體角速度 `gyro`（`× 0.25`）
  2. `3:6`：機體座標系下投影重力向量 $g_{\text{body}} = R^T [0, 0, -1]^T$（`× 1.0`）
  3. `6:9`：運動指令 `[vx, yaw_rate, height]`（由呼叫端依策略表乘以 `cmd_scale` **僅縮放一次**，例如 `[3.0, 0.25, 5.0]` 或 Spin `[2.0, 0.25, 5.0]`）
  4. `9:13`：4 個腿關節（串聯等效角度：`lf0, lf1, rf0, rf1`）相對於 `obs_dof_pos` 中位的偏差（`× 1.0`）
  5. `13:19`：6 個關節角速度（含左右輪，進入策略前輪速取負對齊座標系，`× 0.05`）
  6. `19:25`：上一步未延遲前的 6 維策略輸出 `last_actions`（`× 1.0`）
- **歷史架構**：將 `[t-4, t-3, t-2, t-1, t]` 共 5 幀（`125D`）循環左移堆疊送入 MLP Encoder（`[128, 64] -> 3D latent`），再與當前 `25D` 拼接後送入 Actor（`[128, 64, 32] -> 6D`）。Critic 額外吃特權觀測（真實線速度、地形高度矩陣 `7×11`、接觸力等，共 `25 + 77 + 3 + 30 + 3 + 3 = 141D`）。
- **工程關鍵細節**：策略切換時（如 `Stable -> Jump`）**必須立刻歸零 125D 歷史緩存與 `last_actions`**，否則舊策略的時序殘留會觸發劇烈震盪。

#### B. 華南理工華南虎 35D Normal-Only 契約（`wheelbipe_ros2_sim2sim/PARAMETERS.md`）
華南虎在公開部署版採用嚴格的 `obs float32[1,35] -> actions float32[1,6]` 契約：
- `0:4`：指令 `[vx (×1.0), vy=0, wz (×1.0), height_target (×5.0)]`
- `4:7`：機體角速度 `root_ang_vel_b`（`× 0.5`）
- `7:10`：投影重力 `projected_gravity_b`（`× 1.0`）
- `10:14`：4 腿驅動關節位置相對於 `default_dof_pos`（`× 1.0`）
- `14:16`：2 輪位置槽（**強制填 `0.0`**，`mute_wheel_pos_obs = True`，避免輪子多圈旋轉編碼器造成分布漂移）
- `16:22`：6 關節速度（4 腿 + 2 輪，各 `× 0.1`）
- `22:28`：上週期 6D 動作（`× 1.0`）
- `28:35`：7D 策略模式控制塊 `[normal, stair, slope, recover, jump, height_target, state_time]`（Normal 部署恆為 `[1, 0, 0, 0, 0, 0, 0]`）。
- **網路架構對比實驗結論（華南虎 `1942489`）**：控制其餘超參數完全一致下對比了 4 種結構：
  - `Exp059` (`ActorCriticResidualGRU`：`35D + 64D GRU = 99D`)
  - `Exp060` (`FrameStack5`：`175D` MLP)
  - `Exp063` (`HIMLiteResponse`：`35D + 6D response + 16D latent = 57D`)
  - `Exp064` (`RMAPrivLatent`：`35D + 16D latent = 51D`)
  - **最終實車結論**：考慮訓練時間、推論延遲與實測穩定性，**無歷史幀的純 MLP** 在絕大多數任務中性價比最高，且搭配 STM32H7 板載推論大幅降低了延遲帶來的定點漂移問題；反之若追求未知地形盲適應與速度估計，則如 MC02 `v3/v4` 採用 `HIMLoco + DreamWaQ` 混合世界模型（且須注意必須以 `encoder(obs)` 輸出對接世界模型並保證獨立梯度不與 PPO 互相扯皮，詳見 `opensource_rl_benchmarks.md`）。

### 2.2 動作空間與 PD 執行參數（跨戰隊實戰表）

RM 輪腿界目前已形成高度共識：**腿部關節用位置目標 PD（絕對或相對於 `default_dof_pos` 的偏移），輪子用速度目標 PD（`Kp=0`）或純力矩控制**。

| 戰隊 / 專案 | 腿部控制模式 | 腿部 `pos_scale` | 腿部 `Kp` / `Kd` | 輪部控制模式 | 輪部 `vel_scale` / `Kd` | 輸出限幅 |
| --- | --- | --- | --- | --- | --- | --- |
| **復旦 EGA (`Stable/Upstairs`)** | 串聯虛擬腿位置 PD + 解析雅可比轉並聯 | `0.5 rad` | `15.0 / 1.0` | 速度 PD (`Kp=0`) | `10.0` / `Kd=1.0` (部署表) / `0.1` (Sim2Sim) | 關節 `±35 N·m`，輪 `±5 N·m` |
| **復旦 EGA (`Spin`)** | 同上（另加 1 週期動作延遲對齊實車） | `0.5 rad` | `10.0 / 1.0` | 速度 PD (`Kp=0`) | `10.0` / `Kd=1.0` | 關節 `±35 N·m`，輪 `±5 N·m` |
| **復旦 EGA (`Jump`)** | 同上（`default_dof_pos` 改為 `[0.2, 0.4]` 下蹲預備） | `0.5 rad` | `6.0 / 0.5` | 速度 PD (`Kp=0`) | `10.0` / `Kd=0.2` | 關節 `±35 N·m`，輪 `±4 N·m` |
| **華南虎 (`V14`)** | 並聯驅動關節位置 PD（直接作用於 `front1`/`rear1`） | `0.5 rad` | `60.0 / 2.0` (`PREPARE` 為 `80 / 2`) | 速度 PD (`Kp=0`) | `10.0` / `Kd=0.2` | 腿 `±50.9 N·m`，輪 `±9.99 N·m` (M3508 曲線約 `5.5 N·m`) |
| **ClearLab `WLG`** | 串聯 PD / 極座標 VMC `(θ₀, L₀)` | `0.5 rad` | `40.0 / 1.0` (PD)；VMC `kp_θ=50, kp_L=900` | 速度 PD (`Kp=0`) | `10.0` / `Kd=0.5` | 依機器人規格 |
| **MC02 (`v3/v4 0N` / `250N`)** | 4 髖位置 PD + 重力靜態前饋 `chassis_ff` | `0.35~0.45 rad` (`tanh`) | `80.0 / 2.6` (v2 為 `52 / 1.6`) | 純力矩控制 | `scale = 4.2 N·m` + 反電勢截斷 | 髖 `±26 N·m`（峰值 32），輪 `±4.2 N·m` |

> [!TIP]
> **四髖對稱高剛度設計陷阱（對齊 MC02）**：當 `hip_kp` 提高到 `60~80 N·m/rad` 時，若探索標準差 `init_noise_std` 仍維持 `0.4~0.5` 且 `action_scale=0.45`，單個 $1\sigma$ 隨機探索就會產生 $80 \times 0.45 \times 0.4 \approx 14.4\text{ N}\cdot\text{m}$ 的力矩衝擊，疊加無氣彈簧靜態重力力矩（後髖約 `9~10.4 N·m`）極易在初期就打滿 `26 N·m` 限幅而引發關節抖動。實戰驗證（如 `Gary-KU/wheelleg-rl` 與 MC02 v3/v4）應對 **髖關節與輪子使用非對稱初始化雜訊**（髖小、輪大），並將 `hip_span` 收斂至實際工作行程（`0.35 rad` 已涵蓋 `z ∈ [0.35, 0.50] m`）。

### 2.3 獎勵函數設計與課程學習的「黃金經驗與反例」

1. **「施加輔助力再退火（Assist-Force Annealing）」為什麼會失敗？（華南虎實戰血淚 `1942489` + `CurriculumCfgV14`）**
   - 華南虎曾在 `CurriculumCfgV14` 中實作 `BaseVerticalAssistForceProgression`（初始對 `base_link` 施加 `160 N -> 80 N -> 0 N` 向上輔助拉力，試圖幫助跳躍／站立學習）。
   - **失敗根因**：在 PPO 策略梯度視角下，早期輔助外力大時，策略只要輸出很小的 `action` 就能拿到高回報；隨著課程推進、輔助外力衰減，策略即使把 `action` 加大，實際高度／回報仍比早期更低！PPO 會誤以為「增大 `action` 導致回報變差」而學會 **縮回動作甚至躺平**。
   - **正確解法**：放棄稀疏最高點獎勵與外力退火，改用 **目標參考軌跡追蹤（Dense Trajectory Tracking）**。只要給定明確且連續的參考軌跡，PPO 便能在每一步獲得稠密且方向一致的梯度。
2. **核函數「先鬆後緊」兩階段成型（Desmos 視覺化調權法）**
   - 華南虎團隊建議用 [Desmos](https://www.desmos.com/calculator?lang=zh-CN) 直接畫出高斯核 $\exp(-e^2/\sigma)$ 與平方懲罰的收斂區間。
   - 先用寬核（如 `track_height_exp_soft`）進行「定性」預訓練，讓策略在距離目標較遠時也有明顯梯度；學會基礎動作後再切換或提高窄核（`track_height_exp_tight`, `height_sigma = 0.025`）做「定量」精準追蹤。
3. **靜止偏置與力矩懲罰拆分（無氣彈簧／高負載必看）**
   - 不能只重罰 $\sum \tau^2$，否則策略會學會「蹲低卡限位」來逃避重力維持力矩；應像 MC02 v3 與 `HIMLoco` 一樣，改以 **機械功率懲罰 $|\tau \cdot \dot{q}|$**（靜止撐住重力時 $\dot{q}=0$ 懲罰為零）搭配 **力矩飽和裕度懲罰**（如超過額定上限 75% 後才施加二次懲罰）與 **二階動作平順度（Action Jerk）**（對腿部強懲罰、對輪端輕懲罰，避免壓抑倒立擺高頻救平衡反應）。
4. **多樣化重置與分階段課程（避免 OOD 發散）**
   - 華南虎 (`1942489`) 指出：即使訓練中沒有一條完整包含「過坎 + 下二級台階」的連續長鏈，只要在訓練環境中透過多樣化重置（`predefined_reset_ground`、`predefined_reset_air` 涵蓋不同離地高度、姿態角、腿長與速度）讓策略看過個別片段，單一 Policy 在遇見二級連階時就能自然泛化。
   - 小陀螺（`Spin`）與高速衝坡（`Dash`）應設計為獨立 `special_modes` 指令採樣桶（如 `WheelbipeV14FlatEnvCfg_v2` 中 `spin_low` 10%、`spin_mid` 10%、`dash` 20%、`gimbal_spin_translate` 20%），確保策略不會因為「正常行走樣本過多」而在高速自旋平動時出現離心傾覆。

---

## 3. 閉鏈機構與氣彈簧物理建模（Isaac Lab / MuJoCo）

輪腿機器人常見的「五連桿並聯腿」或「四連桿推桿 Pitch」皆屬於 **運動學閉鏈（Closed-loop Kinematic Chain）**。而現代主流物理引擎（Isaac Sim PhysX Articulation、MuJoCo generalized coordinates）的本質都是 **樹狀結構（Tree）**，處理閉鏈必須額外引入迴路約束。

### 3.1 兩大主流閉鏈方案對比

#### 方案一：樹狀簡化訓練 + 解析雅可比力矩映射（復旦星云 EGA 方案）
- **作法**：在 Isaac Gym 中以 **開鏈串聯等效模型**（大腿 `lf0` + 虛擬小腿 `lf1` + 輪子 `l_wheel`）進行極速訓練；在 MuJoCo 閉鏈驗證與實車部署時，執行兩層映射：
  1. **五連桿正運動學**：由實測電機角度 $(\phi_1, \phi_4)$ 解出虛擬腿長 $l_0$、擺角 $\phi_0$ 及從動桿角度 $\phi_2, \phi_3$（詳見 `fudan_deploy_math_core.cpp` 的 `solveLegGeometry()`）。
  2. **串聯力矩 $\to$ 並聯電機力矩雅可比映射**：早期的數值有限差分求偏導會產生尖刺，改用 **解析雅可比**（`solveJaccobian()`）後力矩尖刺顯著消失：
     $$\tau_{\text{thigh,act}} = \tau_{\text{virtual},0} + \tau_{\text{virtual},1} \cdot \frac{\partial \phi_{3,\text{rel}}}{\partial \phi_4}, \qquad \tau_{\text{shank,act}} = \tau_{\text{virtual},1} \cdot \frac{\partial \phi_{3,\text{rel}}}{\partial \phi_1}$$
- **優點**：Isaac Gym 訓練極快（8192 envs）、不會發生求解器脫鏈。
- **缺點／風險**：串聯等效模型的連桿慣量分布與真實並聯五連桿有差異，且無法在訓練期直接讓策略感知並聯奇異點附近的力矩衰減與氣彈簧非線性。

#### 方案二：原生閉鏈訓練與高頻求解（華南虎 / COD / swDescribe / MC02 方案）
- **作法**：在 USD（Isaac Sim）或 MJCF（MuJoCo `<equality><connect>`）中保留完整閉鏈連桿與氣彈簧元件，由物理求解器迭代閉合。
- **核心痛點——劇烈運動「脫鏈（Loop Break）」**：
  - 華南虎 (`1942489`) 實測指出：閉鏈約束依賴迭代求解器施加約束力拉住兩端。若求解後殘留相對速度誤差 $dv$，單步積分會累積位置誤差 $ds \approx dv \cdot dt$。
  - **提高位置/速度迭代次數 vs. 縮短積分步長 $dt$**：實測顯示 **將仿真物理頻率從 200 Hz 提升至 $\ge 500\text{ Hz}$（即 $dt \le 0.002\text{ s}$）**，對抑制起跳、落地、撞台階時的閉鏈脫鏈效果遠勝單純堆高迭代次數！
  - 在 Isaac Sim / `Wheelbipe_V14_2_CFG` 中，同時將 `solver_position_iteration_count` 設為 `12`、`solver_velocity_iteration_count` 設為 `6`；在 MuJoCo（如本專案 `recovery_250N.xml`）則採用 `timestep="0.002"`（500 Hz）、`integrator="implicitfast"`、`solver="Newton"`、`iterations="40"`、`tolerance="1e-8"`，配合 `equality` 參數 `solref=".004 1"`、`solimp=".96 .995 .0002"`。
- **工具鏈建議**：
  - SolidWorks 一鍵匯出 MJCF／ROS2 閉鏈可使用哈爾濱工程大學系開源插件 `swDescribe`（`1972650`），其透過「LinkCard + 連接點機構圖」自動生成 `equality/connect` 與 `weld` 約束，並支援 STL 面數上限與 QEM 精簡、破面修復，省去手算空 Link 與座標變換的錯誤率。
  - 亦可用 COD 戰隊開源的 `COD-2026RoboMaster-Balance-Simulation_File`（`1315669`）作為 USD/MJCF 閉鏈對照基準。

### 3.2 MuJoCo 閉鏈兩大已知地雷（倒地起身與轉彎必讀）

1. **大衝擊後的「雙分支翻轉（Branch Flip）」警告（復旦 EGA `1940342`）**：
   - MuJoCo 的 `equality/connect` 是以軟彈簧阻尼約束把兩端拉在一起。當車輛遭遇高空墜落、撞台階或倒地翻滾的劇烈衝擊時，五連桿／四連桿閉鏈可能被瞬時壓穿奇異線，並 **收斂到幾何對稱的另一個非物理分支（反折解）**！
   - **對策**：在倒地起身訓練或實車仿真重置後，必須檢查閉鏈節點距離殘差與連桿夾角符號（branch check），若發生反折必須強制重置或修正構型，切勿讓策略從錯誤分支學起。
2. **純剛性閉鏈導致的轉向異常**：
   - 復旦在 `1940342` 提到在特定 MJCF 閉鏈配置下出現過「加了閉鏈就無法正常轉彎」的現象（通常源於輪軸或連桿約束過約束／橫向剛度鎖死）。驗證時需檢查輪端與地面 `condim`、`friction` 及左右對稱軸是否引入了非預期的 Z 軸扭轉寄生約束。

### 3.3 氣彈簧（Gas Spring）建模與補償數學

RM 輪腿常見 `250 N`～`370 N` 壓縮氣彈簧，其在仿真與實車中有兩種對齊方式：
1. **端到端保留物理氣彈簧（華南虎 & MC02 `250N` 方案）**：
   - 在 MuJoCo 中以 `<tendon><spatial limited="true" range="0.165 0.250">` 掛接大小腿錨點（`*_gas_spring_top` 與 `*_gas_spring_bot`），再用 `<motor tendon="..._gas_spring" ctrlrange="250 250">` 或線性行程力模型（如華南虎 `V14`：`600 N` 最大壓縮力至 `400 N` 最小壓縮力，行程 `0.07 m`，阻尼 `300~800 N/(m/s)` 域隨機化）直接模擬氣彈簧推力與伸縮阻尼。
   - **嚴重要命 Bug 提醒（來自 MC02 `v3_research_and_design.md`）**：若切換為 **無氣彈簧（0 N）** 訓練時，僅把彈簧力或 `stiffness` 設為 0 而不歸零 `tendon_damping`（或仍沿用 `250N` 構型的 `key_ctrl` 靜態前饋），會導致腿部在低增益下下沉塌陷甚至俯仰失穩；有/無氣彈簧切換時必須同步重置靜態前饋 `chassis_ff`。
2. **訓練無氣彈簧、實車有氣彈簧的虛擬力補償（復旦 EGA 方案）**：
   - 復旦在展開並聯力矩計算後，透過 VMC 力映射將電機力矩轉為足端虛擬力 $(F, T_p)$，再扣除氣彈簧等效支撐力（注意左右腿座標定義符號相反！）：
     $$\text{左腿：} F_{\text{ftp}} \leftarrow F_{\text{ftp}} - k_{\text{gas,L}} \cdot l_0, \qquad \text{右腿：} F_{\text{ftp}} \leftarrow F_{\text{ftp}} + k_{\text{gas,R}} \cdot l_0$$
   - 再由 `force_torque_map` 映射回實際大腿／小腿目標力矩。復旦實測 `Stable/Upstairs/Jump` 需依氣彈簧實測壓力調整（其 300N 氣彈簧補償參數為 `370.1`，`Spin` 模式則降至左 `270.1` / 右 `300.1` 以減輕高速旋轉時腿長抖動）。

---

## 4. Real2Sim 系統辨識（SysID）與馬達非理想特性對齊

華南虎在 `1942489` 中直指：**「RM 輪腿結構複雜（鏈傳動、閉鏈、氣彈簧、減速箱、線束與電量衰減），單關節拆下來辨識往往不準，因為大部分 Sim2Real Gap 來自並聯耦合與真實電機 FOC 動態。」**

### 4.1 輪腿雙層 SysID 實務架構

1. **輪端驅動（如 `M3508 + C620 + 15.8:1` 減速箱）**：
   - **靜摩擦與黏滯阻尼辨識**：架空輪子做多組正反轉恆速與斜坡掃描，辨識庫倫靜摩擦 $F_c$ 與黏滯阻尼 $B$（參考華南虎 `V14` 隨機化範圍：輪關節 `static_friction ∈ [0.05, 0.25]`、`viscous ∈ [0.0, 0.01]`）。
   - **轉矩—轉速外包絡（Torque-Speed Envelope）建模**：`M3508 + C620` 在高轉速下受反電動勢與母線電壓（24V）限制，力矩會急劇跌落！華南虎 (`m3508_actuator.py`) 直接實測了 `m3508_c620_current_closed_loop` 稠密轉矩-轉速曲線 CSV，經減速比 $N = 268/17 \approx 15.76$ 換算輪端上限，於每個步長依當前輪速線性插值動態截斷力矩（`output_stall_torque = 5.5 N·m`，MC02 採 `15.8:1` 與 `±4.2 N·m` 截斷 + 反電勢曲線）。若訓練時用理想恆定力矩上限，實車在高速衝坡或小陀螺收斂時必出現輪端力矩不足導致翻車。
2. **耦合腿部關節（架起整機 Real2Sim 軌跡回放）**：
   - **方法（華南虎 `1942489`）**：將實車架在調試架上（輪子離地），令四個腿關節追蹤預設多頻正弦／階躍軌跡並錄製資料（bag/CSV）；隨後在 MuJoCo 中餵入完全相同的目標軌跡，透過最佳化（如 CMA-ES、貝葉斯最佳化或最小二乘）調整仿真中關節的 **`armature`（轉子等效慣量 $I_{\text{rotor}} N^2$，例如 `DM8009P` $1.95\times 10^{-4} \times 9^2 = 0.0158\text{ kg}\cdot\text{m}^2$）、`frictionloss`（靜／庫倫摩擦）與 `damping`（黏滯阻尼）**，使仿真位置／速度／力矩響應曲線貼合實車錄製曲線。
   - **極限負載下的 FOC 隱藏 Gap**：華南虎特別警告，上述線性關節參數在平緩工況下已足夠準確，但在跳躍、落地等關節負載拉滿的極限工況下，真實電機 FOC 會暴露出三個額外非理想特性：**力矩響應滯後、力矩跟隨超調、高負載力矩輸出抖動**（對應 `actuator` 時間常數與二階動態，如華南虎在 MuJoCo 執行器模型中引入 `0.014 s` 一階時間常數、自然頻率 `50 Hz`、阻尼比 `0.10`、力矩變化率上限 `1500 N·m/s` 與高速衰減斜率）。

### 4.2 雲台與單軸關節三階段精準辨識（北科大 Reborn `2262661` & `dm4310_identification.md`）

針對我們的 **`DM-J4310` 同步帶 Yaw** 與 **`HTDW-4438` 四連桿 Pitch**，直接套用傳統單精度逐拍 RLS 極易踩坑（Reborn 實測速度積分項比角速度差小 70 倍，20 秒內 `RLS` 的阻尼 $B$ 根本不收斂；手撥搖桿激勵低頻會被庫倫摩擦帶偏 +76%，且時域擬合優度 $\text{VAF} = 99.79\%$ 仍可能隱藏了嚴重錯誤的負阻尼！）。Reborn 的 **三階段 PRBS-ISID 方案** 提供標準工業級範本：

1. **Stage 1 — 反碼重複 PRBS 激勵（零直流不撞限位）**：
   - 7 級 $m$-序列（127 拍）後接反碼 127 拍拼成 **254 拍週期**（每拍 `40 ms`，連跑 2 週期共 `20.32 s`，頭尾各加 `0.4 s` 斜坡），確保直流分量嚴格為 0，不會把 Pitch 推撞機械限位。
   - **重要前置條件**：辨識期間 **必須關閉 ESO/LESO 擾動補償**（否則噪聲被 $J\omega_0^3$ 放大灌入力矩），且使用 **未經控制低通濾波的原始陀螺儀 `INS.Gyro`**（否則測出的是「機構 + 濾波器」混合延遲），並只取限幅後的實際下發 CAN 力矩。
2. **Stage 2 — 非參數頻響與相干度體檢（先診斷再擬合）**：
   - 在 1 kHz 迴圈中以雙槽 50% 重疊 Hann 窗計算 `0.40 ~ 5.80 Hz` 8 個頻點之間接閉環頻響 $\hat{G}(j\omega) = \hat{S}_{r\omega} / \hat{S}_{r\tau}$ 與相干度 $\gamma^2_{r\omega}$。
   - **陀螺 vs. 編碼器自檢**：比對 40 ms 窗內 $\int \omega_{\text{gyro}}\,dt$ 與 $\Delta\theta_{\text{enc}}$ 的線性回歸比例 $\alpha$ 與相關係數 $\text{corr}$。若 $|\alpha| < 1$，說明陀螺儀被過度濾波，算出的 $J$ 會虛高 $1/|\alpha|$ 倍；若 $J < 0$，八成是力矩正方向與陀螺儀正方向定義相反！
3. **Stage 3 — 積分形式雙精度批量最小二乘（ISID）+ 頻域交叉核驗**：
   - 將動力學方程在 40 ms 窗口 $[t_k, t_k + T]$ 上做梯形積分，避免對帶噪角速度直接求微分：
     $$\int_{t_k}^{t_k+T} \tau\,dt = J\Delta\omega_k + B\int_{t_k}^{t_k+T}\omega\,dt + C\int_{t_k}^{t_k+T}\tanh\!\left(\frac{\omega}{\varepsilon}\right)dt + g_c\int \cos\theta_g\,dt + g_s\int \sin\theta_g\,dt + d\cdot T_k$$
   - 以三參模型 $(J, B, d)$ 正式發布，四參的庫倫摩擦 $C$ 僅作參考（避免共線性把 $B$ 擬負），並反查與 Stage 2 非參數 Bode 圖的複數相對誤差 `frf_match_err_pct`。
4. **`DM4310` MIT 模式力矩標度陷阱（`dm4310_identification.md`）**：
   - **千萬別把 MIT 迴傳幀的轉矩欄位 `feedback.torque_nm` 當作真實軸端力矩感測器讀數！** 該值是驅動器內部電流模型的估計值且經過未知韌體濾波。
   - **協議 `TMAX`、電機物理能力、實驗安全限額是三個獨立的量**。若真實力矩標度 $a_u$ 未經「已知重物與力臂多點靜態校核」，辨識出的 $(J/a_u, B/a_u)$ 僅為命令空間的有效模型，切勿直接當成物理慣量填入 URDF/MJCF！
   - 同步帶／四連桿傳動（如 `DM-J4310` 帶傳動 Yaw 與 `HTDW-4438` 四連桿 Pitch）必須將角度與力矩依幾何傳動比 $r$（含符號）配對換算到同一座標系（$\omega_q = r\,\omega_m,\ \tau_q = \tau_m / r$），Pitch 的四連桿有效重力臂會隨角度變化，需以多姿態靜態往返先標定 $(g_c, g_s)$ 與摩擦滯回。

---

## 5. 系統延遲、域隨機化與車載推論架構

### 5.1 「隱藏延遲」的真實來源與量測方法

- **上位機串口方案的延遲黑洞（華南虎 `1942489` & 復旦 `1941627`）**：
  - 華南虎指出：在 Linux 非即時作業系統下，即便串口開到 `2,000,000 baud`、`500 Hz` 收發，**「串口迴環延遲」並不等於真實系統延遲**！真實閉環延遲還包含：
    1. 感測器（IMU / 編碼器 CAN 回讀）到下位機的 **Observation Delay**
    2. 下位機 $\leftrightarrow$ 上位機串口／虛擬串口序列化與 OS 排程抖動
    3. 策略推理耗時（樹莓派 Python 延遲極大，復旦第一版因此嚴重溜車！）
    4. 下位機下發 CAN 到馬達電流環建立力矩的 **Action Delay**
  - **如何測準總延遲？**：利用 Real2Sim！錄製實車追蹤階躍／弦波指令的 bag，在理想無延遲的 MuJoCo 中回放相同指令，比對響應相位差即可反推出總「迴環 + Action Delay」。
- **延遲域隨機化基準值**：
  - 華南虎實車最終在訓練中配置 **Observation Delay $\approx 20\text{ ms}$ + Action Delay $\approx 20\text{ ms}$**（`obs_delay_cfg: [1, 4]` steps、 `act_delay_cfg: [1, 3]` steps @ 50 Hz `dt=0.02s`，且特別註明 Isaac Sim 原生不提供 observation delay，必須自行撰寫環形歷史 buffer 實作）。
  - 本專案 MC02（`training_strategy_log.md`）亦採用 `obs_delay_steps=1, action_delay_steps=1, delay_jitter=1`（涵蓋 `20~40 ms` 隨機化）。

### 5.2 車載推理與計算架構的三代演進

復旦星云 EGA (`1941627`) 與華南虎 (`1942489`) 均經歷了極具參考價值的架構迭代：
1. **初代（上位機做全部解算 + Python 推論 $\to$ 淘汰）**：延遲大、通訊不穩，實車嚴重溜車。
2. **二代（下位機 MCU 構建觀測 & 算 PD/雅可比，上位機僅跑純 C++/ONNX Runtime 推論）**：
   - 如復旦 2026.2 區域賽版本，及華南虎開源的 `wheelbipe_ros2_sim2sim`（500 Hz `ros2_control` + 50 Hz `ONNX Runtime CPU` + 單串口 2M baud CRC-16 雙向幀）。
   - **關鍵原則**：高頻 PD（500–1000 Hz）與保護看門狗必須留在實時 MCU（`DM-MC02`），上位機（如 `RDK X5`）僅透過鎖頻發送目標動作或接收壓縮觀測；同時避免單幀異常資料或 `>100 ms` 斷連失控。
3. **三代（純下位機 `STM32H7 + CubeAI` 板載推理）**：
   - 復旦（妙板 H7 預設 1MB Flash 可存 5 個 ONNX 模型、開 Time 優化後單次推理僅 **0.6 ms**）與華南虎國賽版本雙雙驗證：當策略不依賴視覺輸入（純本體盲走）且網路規模適中時，移至 STM32H7 板載推理可徹底消滅上下位機串口抖動，讓 **0 速定點表現明顯改善**。
   - 若本專案 `RDK X5` 需保留與視覺／導航耦合的能力或較大的 `encoder + actor` 網路，則應嚴格遵守「二代原則」：**`RDK X5` 專職 C++/ONNX Runtime 推論（`50 Hz`），下位機 `DM-MC02` 執行高頻（`500 Hz ~ 1 kHz`）PD、閉鏈安全限幅與通信看門狗**。

### 5.3 定點漂移（Zero-Velocity Station-Keeping）的本質 Trade-off

華南虎在 `1942489` 第 4.8 節精闢指出：**RL 沒有積分項（Integrator），對 0 速定點與消除 Roll 軸靜差天然吃虧**；且「延遲域隨機化幅度越大 + 無歷史幀 MLP」，模型為了抵抗延遲震盪會學出更保守的阻尼感，反而更容易在 0 速度指令時緩慢溜車。
- **解法**：
  1. 降低控制迴路實體延遲（縮小實車延遲才能在訓練中縮小延遲隨機化上限）；
  2. 在 Reward 中顯式加入 `stand_still_deadzone`（當指令低於死區如 `|cmd| < 0.05~0.1` 時，懲罰輪速與殘餘線速度）；
  3. 實車質心若存在系統性偏移（如彈艙或云台後置），可借鑑南航金城 Born Of Fire (`1883510`) 或港大 HerKules (`1448924`) 的經驗，在部署前先標定物理平衡點偏置角 $\theta_{\text{eq}}$ 並修正 `leg_theta_ref`／觀測零點。

---

## 6. Sim2Sim / Sim2Real 常見失效模式與社群實戰解法

| 類別 | 具體失效模式 | 社群實測案例與成因 | 驗證解法 |
| --- | --- | --- | --- |
| **觀測與座標系** | 四元數序 (`wxyz` vs `xyzw`)、投影重力符號反、指令雙重縮放 | 華南虎 `1942489` 首要排查清單；復旦 `math_core.cpp` 特別註記 `cmd_scale` 僅在呼叫端乘一次，且兩輪速進策略前須依定義取負 | 撰寫單元比對腳本：把實機 1 幀原始感測器資料餵給仿真環境的觀測函數，逐維度核對誤差 `< 1e-4` |
| **電機零點失配** | 實車電機編碼器零位與 URDF/MJCF 策略零位不一致 | 復旦 `fudan_deploy_readme` 踩坑第 5 條：車體直接倒地或單腿反折 | 規定統一「硬體標定基準姿態」（如中間導輪著地、兩腿後側觸地限位），在 SolidWorks 精確量出該姿態到策略零位的角度偏置（如 `±0.2569 / ±0.767 rad`），在 `readSensors()` 入口統一轉換並 `wrapToPi` |
| **硬體欠壓與電源** | 跳躍、落地或強對抗時髖電機頻繁進入欠壓保護／掉線 | 復旦 `1941627` 實戰問題：`DM8009P` V4 默認欠壓保護門檻過高，劇烈回灌或瞬時大電流拉低母線電壓觸發鎖死 | 髖關節供電串接 **固態繼電器 + 超級電容 + 大容值電解電容** 吸收瞬間電流尖峰；下位機上位機檢查並調低驅動器欠壓保護閾值 |
| **功率限制與超功率** | 全速前進或飛坡時觸發裁判系統 70W 超功率扣血，或超電斷開後失控 | 南航金城 `1883510` 指出沒對速度整合功率控制只能「點按 W 鍵」；復旦指出 RL 不易區分「維持平衡的力」與「向前加速的力」 | 改編港科 `RM2024-PowerModule` (`54121`)：利用 **RLS 線上辨識輪電機損耗參數 $(k_1, k_2)$**，不改變 RL 姿態力矩分配，而是**在可用功率不足時直接安全 Clip 輪子力矩**，並對遙控器 `cmd.vx` 依剩餘功率做線性降速插值 |
| **打滑與彈丸幹擾** | 輪子踩到場地彈丸或低附著磁磚瞬間空轉飛車，導致速度估計突變引發姿態發散 | 南航金城 `1883510`、柳幸之 `22843`、中石大 SPR `1884251` 共同痛點 | 1. RL 策略訓練必須將輪位置槽置零（不依賴輪里程計）；2. 若使用外部速度估計器，導入三條件打滑判定（角速度差 + 輪速車速差 + 輪加減速 vs IMU $a_x$），觸發打滑時動態切換卡爾曼 $Q/R$ 矩陣改信 IMU 積分；3. 實車限制輪端輸出並收斂姿態 |
| **下二級台階與碰撞** | 導輪在高速下二級台階衝擊下裂開；連桿螺絲震鬆斷裂 | 復旦 `1941627` 幾乎每天裂導輪；南航金城 `1883510` 實賽連桿震斷 | 增加碳板厚度、強化導輪軸與減速箱耐衝擊結構（港科 `760969` 單深溝球軸承抗衝擊設計）；全部軸系緊固件必打螺絲膠（合工大 `815703`）；RL 訓練加入大衝擊降落重啟條件 |
| **STM32 CubeAI 嵌入式坑** | `fpu_error` 中斷死機、DMA 發送資料與 D-Cache 不同步（UI/通訊異常）、時鐘樹被改 | 復旦 `fudan_deploy_readme` 實戰總結 | 若跑板載 CubeAI：關閉 `fpu_error`、關閉 CubeMX 自動修復時鐘、重命名 `syscalls.c`，且所有 DMA 發送前必須呼叫 `SCB_CleanDCache_by_Addr()` 清理 32-byte 對齊緩存行 |
| **倒地自救狀態機** | 策略遇到大角度傾倒後持續輸出暴力力矩「大風車」或單腿自旋卡死 | 復旦 `main_loop_design.cpp`、南航金城 `1883510`、中石大 `1884251` | 當 `|pitch|` 超閾值（如 `> 1.2 ~ 1.4 rad`）或離線時，500 Hz 安全仲裁層立即接管：**切斷或覆蓋 RL 輸出**，切入分級安全狀態機（Stop 清零或 `LargeRecover` 單雙腿依序擺腿支撐回正 $\to$ 姿態穩定後重置 RL 歷史再切回） |
