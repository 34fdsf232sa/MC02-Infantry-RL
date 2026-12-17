# RoboMaster 輪腿機器人進階控制與狀態估計知識庫：MPC、LESO、WBC 與卡爾曼融合

本知識庫彙整 RoboMaster 社區（`bbs.robomaster.com`）在 RM2024–RM2026 賽季關於輪腿/輪足機器人的**模型預測控制（MPC）、線性擴張狀態觀測器（LESO）、全身控制（WBC）與硬體算力權衡、底盤速度卡爾曼融合（KF/EKF）、IMU 桿臂補償、打滑檢測與自適應 $Q/R$ 調度**之開源實戰方案與實測參數。

---

## 1. 簡化與質心模型預測控制（Simplified & Centroidal MPC）

傳統 VMC+LQR 僅能針對當前時刻狀態誤差給出靜態最優反饋，面臨**大台階、側身下階、執行器硬約束、坡道模型失配**時極易觸發輪轂飽和或雙側腿長 PID 互相排斥。社區目前發展出三條主要 MPC 工程路線：

### 1.1 腿長與橫滾（Roll）軸耦合輕量化線性 MPC（山東理工齊奇 [1938235](https://bbs.robomaster.com/article/1938235)）

#### 問題根源：為何放棄串級 PID？
齊奇戰隊實測發現：當雙側腿長各自獨立閉環時，因為「左右腿長一旦確定，車身 Roll 角即唯一確定」，Roll 軸補償 PID 與單側腿長 PID 的控制目標在幾何上**天然互斥**，導致斜坡行走偏差累積、受側向衝擊後要麼偏軟、要麼劇烈震盪。

#### 質心高度與 Roll 耦合動力學建模
放棄獨立控制左右腿長 $l_l, l_r$，改取**車身中軸線相對地面高度 $H$** 與 **Roll 角 $\alpha$** 為廣義座標：
- **狀態向量與輸入**：$\mathbf{x} = [\alpha, \dot{\alpha}, H, \dot{H}]^T \in \mathbb{R}^4$，$\mathbf{u} = [F_{Nl}, F_{Nr}]^T \in \mathbb{R}^2$（左右腿等效支撐力）。
- **簡化動力學方程**：
  $$M \ddot{H} = (F_{Nl} + F_{Nr})\cos\alpha - b \dot{H} - M g, \qquad I \ddot{\alpha} = (F_{Nr} - F_{Nl}) R$$
- **齊奇實車標定參數**（空載 $26\text{ kg}$ 步兵）：
  $$M = 26\text{ kg}, \quad I = 0.64\text{ kg}\cdot\text{m}^2, \quad R = 0.16\text{ m (腿間距半長)}, \quad b = 8\text{ N}\cdot\text{s/m}$$
- **平衡點線性化**（$\bar{\alpha}=0, \bar{H}=0.1\text{ m}, \bar{F}_{Nl}=\bar{F}_{Nr}=Mg/2$）：
  $$A = \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & -0.307 \end{bmatrix}, \quad B = \begin{bmatrix} 0 & 0 \\ -0.25 & 0.25 \\ 0 & 0 \\ 0.03846 & 0.03846 \end{bmatrix}$$

#### 預測週期與時域選型（關鍵權衡：100 Hz vs. 1000 Hz）
| 指標 | $T_s = 0.001\text{ s}$ ($1000\text{ Hz}$) | $T_s = 0.01\text{ s}$ ($100\text{ Hz}$，**實車採用**) |
| :--- | :--- | :--- |
| 預測窗口 $N=15$ 總覆蓋時長 | $0.015\text{ s}$ | **$0.15\text{ s}$**（可覆蓋約 $0.1\text{–}0.3\text{ s}$ 的跳躍與下台階完整過程） |
| 地形預判能力 | 過短，無法覆蓋大多數外部擾動 | 能夠提前計算接觸力並抑制翻滾 |
| 離散化與計算負荷 | 極快但易算力瓶頸 | 零階保持 $A_d \approx I + A T_s$，Orange Pi `qpOASES` **$< 1\text{ ms}$** 求解 |

#### QP 轉化、約束與實測表現
將未來 $N=15$ 步狀態寫成 $\mathbf{X}_k = M\mathbf{x}_k + C\mathbf{U}_k$，整理成標準二次規劃 $\min_{\mathbf{U}_k} \frac{1}{2}\mathbf{U}_k^T H \mathbf{U}_k + \mathbf{f}^T \mathbf{U}_k$（$H = 2(C^T \bar{Q} C + \bar{R}),\; \mathbf{f} = 2 C^T \bar{Q}(M\mathbf{x}_k - \mathbf{x}_{\text{ref}})$），並加入兩組線性不等式約束 $G\mathbf{U}_k \le \mathbf{h}$：
- **支撐力限幅**：$20\text{ N} \le F_{Nl}, F_{Nr} \le 150\text{ N}$（防止觸發離地保護或馬達過載）。
- **力變化率約束**：$|\Delta F| \le 30\text{ N/step}$（抑制台階落地瞬間高頻震盪）。
- **實測指標**：側身下 $200\text{ mm}$ 台階時單側懸空腿於 $< 100\text{ ms}$ 主動伸出，Roll 最大偏差僅 **$0.023\text{ rad}$ ($1.37^\circ$)**；受大外力衝擊最大偏移 $0.167\text{ rad}$ ($9.16^\circ$)，於 $1\text{ s}$ 內收斂至 $< 5^\circ$。

---

### 1.2 嵌入式單片機端無約束增量式 MPC（山海 [810688](https://bbs.robomaster.com/article/810688) & 柳幸之 [22843](https://bbs.robomaster.com/article/22843)）

對於沒有搭載 Linux 上位機、僅使用 STM32F405/F446 單片機的隊伍，完整 QP 求解器與帶功率耦合約束的 MPC 難以即時執行。兩隊提出了極輕量化的**解析增量式 MPC + LQR 串聯方案**：
- **設計動機**：實車姿態發散往往源於 LQR 同時拉大「輪向力矩」與「關節擺矩」，但輪轂馬達先達到峰值扭矩飽和，導致車體無法追回重心。
- **核心作法**（參考山海 `LQR串联MPC.pdf` [810688](https://bbs.robomaster.com/article/810688)）：
  1. 將離散狀態方程 $\mathbf{x}(k+1)=A\mathbf{x}(k)+B\mathbf{u}(k)$ 改寫為增量形式 $\Delta \mathbf{x}(k+1) = A \Delta\mathbf{x}(k) + B \Delta\mathbf{u}(k)$ 並擴張輸出 $\mathbf{y}(k)$。
  2. 構造無約束二次代價函數 $J = \sum \|\mathbf{E}_k\|_Q^2 + \Delta\mathbf{U}_k^T \bar{R} \Delta\mathbf{U}_k$（山海取 6 維模型 $n_x=6, n_u=2$、預測域 $N_p=3$），**直接對 $\Delta \mathbf{U}_k$ 求導令梯度為零，得閉式解析解**（免除 QP 迭代求解器）。
  3. **與 LQR 串聯方式**：將增量式 MPC 算出的修正量**僅反向疊加至 LQR 對應關節/腿部通道**（適度削弱關節力矩需求，使輪轂力矩保留充足餘量以加速姿態收斂，代價是犧牲少許加減速性能）。
  4. **算力耗時**：柳幸之 ([22843](https://bbs.robomaster.com/article/22843)) 藉由略去高階微小項簡化求導矩陣，將單次 `Cal_Task` 在 STM32F405RGT6 上的運算時間壓縮至 **$1\text{ ms}$ 以內**。

### 1.3 非最小相位系統與 LPV-FDDP MPC（浙大 HelloWorld [1938205](https://bbs.robomaster.com/article/1938205)）

在輪腿哨兵全自動導航與跨地形追蹤中，由於輪腿倒立擺在加速前必須先「後擺/下壓（反向運動）」才能前移，其縱向速度響應本質上是**非最小相位系統（Non-minimum Phase）**。ZJU HelloWorld 導航框架 `HWSentryNav26` ([1938205](https://bbs.robomaster.com/article/1938205)) 採用：
- 以真實底盤錄包數據離線辨識**以底盤高度為調度變數的線性變參數（LPV）隱狀態模型**；
- 線上觀測不可直接量測的隱狀態（如等效腿擺相位），搭配自研 **FDDP（Feasibility-driven DDP）求解器**執行 MPC 滾動優化，配合管式輔助環抑制模型誤差，使縱向軌跡追蹤平滑過渡。

---

## 2. LESO 動態總擾動觀測器（SDUT 齊奇 [1938235](https://bbs.robomaster.com/article/1938235)）

### 2.1 工程背景：解決斜坡失速與未建模摩擦/背隙
即使經過離線參數辨識，實車依然存在關節減速器靜摩擦、齒輪背隙、彈丸負載變化、以及地面彈性形變等未建模動態。僅依賴純 LQR 時，機器人在衝上較陡梯形斜坡時常因 **Pitch 角收斂過慢而失控向前衝（失速）**。

### 2.2 離散 8 維 LESO 推導與極點配置設計
以哈工程 6 維單腿模型離散系統 $\mathbf{x}_{k+1} = A \mathbf{x}_k + B \mathbf{u}_k$ 為基礎（狀態 $n=6$，輸入 $m=2$）：
1. **擴張總擾動狀態**：將未建模動態與外力擾動打包為輸入等效總擾動 $\mathbf{d}_k \in \mathbb{R}^2$，在慢變假設 $\mathbf{d}_{k+1} \approx \mathbf{d}_k$ 下構造 8 維擴張向量 $\mathbf{X}_k = [\mathbf{x}_k;\; \mathbf{d}_k] \in \mathbb{R}^8$：
   $$A_e = \begin{bmatrix} A & B \\ \mathbf{0}_{2\times 6} & I_2 \end{bmatrix}_{8\times 8}, \quad B_e = \begin{bmatrix} B \\ \mathbf{0}_{2\times 2} \end{bmatrix}_{8\times 2}, \quad C_e = \begin{bmatrix} I_6 & \mathbf{0}_{6\times 2} \end{bmatrix}_{6\times 8}$$
2. **離散觀測器更新方程**（$1000\text{ Hz}$ 同步執行）：
   $$\hat{\mathbf{X}}_{k+1} = A_e \hat{\mathbf{X}}_k + B_e \mathbf{u}_k + L_e (\mathbf{y}_k - C_e \hat{\mathbf{X}}_k)$$
3. **極點配置與變腿長多項式擬合**（出自齊奇 `LQR_calc.m` [1938235](https://bbs.robomaster.com/article/1938235)）：
   利用對偶系統 $(A_e^T, C_e^T)$ 呼叫 MATLAB `place()` 求解觀測器增益 $L_e \in \mathbb{R}^{8\times 6}$：
   ```matlab
   sys_poles = eig(A_e);
   fast_factor = 0.4;
   obs_poles_mod = max(abs(sys_poles) * fast_factor, 0.2); % 系統狀態觀測極點加速至 0.4 倍
   obs_poles_mod(end-1:end) = 0.985;                       % 兩個總擾動擴張狀態極點
   L_obs = place(A_e', C_e', obs_poles_mod)';
   ```
   並對每個不同腿長 $L_0 \in [0.10, 0.35]\text{ m}$ 算出的 $A_e(L_0), B_e(L_0), L_e(L_0)$ 做 **3 階多項式擬合** 導出給實車即時計算。
4. **主動抗擾補償律與實測效果**：
   將觀測出的擾動分量 $\hat{\mathbf{d}}_k = \hat{\mathbf{X}}_k[6:7]$ 直接前饋抵消：
   $$\mathbf{u}_{\text{final}} = -K(L_0)\,\mathbf{x}_k - \hat{\mathbf{d}}_k$$
   **實車測試數據**（$H=0.28\text{ m}$，$3\text{ m/s}$ 階躍速度跟隨）：未加 LESO 時 Pitch 最大波動為 $0.0533\text{ rad}$ ($3.05^\circ$)，加入 LESO 後降至 **$0.0274\text{ rad}$ ($1.56^\circ$)**，**波動抑制率達 50%**。

---

## 3. WBC 任務分層與即時部署算力權衡（STM32 vs. Linux 上位機）

在 RoboMaster 中是否要上完整全身動力學控制（WBC）與非線性 MPC（NMPC），取決於機載算力、總線頻寬與功耗/重量預算。

### 3.1 各控制層級實測算力與部署平台對照

| 控制架構層級 | 典型求解方法 | 實測計算週期 / 延遲 | 推薦部署平台 | 社區實戰評價與取捨（出自 [1938235](https://bbs.robomaster.com/article/1938235), [56166](https://bbs.robomaster.com/article/56166), [22843](https://bbs.robomaster.com/article/22843), [17668](https://bbs.robomaster.com/article/17668)） |
| :--- | :--- | :--- | :--- | :--- |
| **LQR 查表 + VMC + 2/3 階 KF** | `poly33` / 3 階多項式查表 + 解析雅可比 | $0.2\text{–}0.6\text{ ms}$ ($1\text{ kHz}$ 穩跑) | STM32F405 / F446 / H723 | 下位機工業級黃金標準；抗單點故障能力強，但 F405 若同時跑逆解/裁判/IMU 易接近算力極限。 |
| **LQR + 解析無約束增量 MPC** | 手工求導閉式解 | $< 1.0\text{ ms}$ ($1\text{ kHz}$) | STM32F405 / F446 | 無須依賴第三方 QP 庫即可強化抗飽和能力，但無法顯式處理不等式力矩/位置硬約束。 |
| **輕量化線性 MPC (腿長/Roll) + LQR+LESO** | 異構雙頻：`qpOASES` (100 Hz) + LQR+LESO (1000 Hz) | MPC $< 1\text{ ms}$；LQR $< 0.3\text{ ms}$ | **Orange Pi / RDK / NUC + STM32** | **目前性能/算力比最佳解**：上位機 100 Hz 預判未來 $0.15\text{ s}$ 接觸力約束，下位機 1 kHz 兜底平衡與總線安全。 |
| **力位耦合 NMPC / 完整 WBC** | SQP / CasADi 內點法 / OSQP 全身 QP | $20\text{–}50\text{ ms}$（極端 $100\text{ ms}$） | 高階 x86 MiniPC (i5/i7 NUC) | 齊奇實測 NMPC 在香橙派無法即時部署；此外在 RM 會搶占自瞄視覺與 SLAM 算力，且輪腿負載隨發彈動態改變易導致模型誤差 ([56166](https://bbs.robomaster.com/article/56166))。 |

### 3.2 雙輪足等價 WBC 任務分層與下位機通訊優化

即便未在單片機上解算完整浮動基座標系 WBC（$\tau = (S_a^T)^{-1}(M \ddot{q} + h - J_c^T f_c)$），社區成熟車隊（ZJU [1946523](https://bbs.robomaster.com/article/1946523)、Born Of Fire [1883510](https://bbs.robomaster.com/article/1883510)、齊奇 [1938235](https://bbs.robomaster.com/article/1938235)）實際上皆採用了與 WBC **等價的嚴格優先級任務分層架構**：

1. **最高優先級（安全與物理邊界層）**：掉線/急停強制歸零 $\rightarrow$ 防側翻 $(v\omega)_{\text{lim}}$ 與 `LTR` 裁減 $\rightarrow$ 速度層功率降額 $\lambda$。
2. **中優先級（質心平衡與接觸約束層）**：離地/過坎掩碼切換 $\rightarrow$ MPC/LQR+LESO 計算輪力矩與腿擺矩（或 GRF $F_{Nl}, F_{Nr}$ 約束分配）。
3. **低優先級（運動學姿態與協調層）**：$\tan\gamma$ 橫滾調平 $\rightarrow$ 防劈叉 PD $\rightarrow$ 腿長伸縮與彈簧補償 $\rightarrow$ 關節力矩最終硬限幅（如 $\pm 40\text{ N}\cdot\text{m}$）。

> [!IMPORTANT]
> **嵌入式高頻即時部署必看優化（避免算力與總線瓶頸）**：
> - **多路 CAN 隔離**：DM8009 / 3508 / 超電 / 板間通訊應至少拆分 **2–3 條獨立 CAN 匯流排**（如 Born Of Fire [1883510](https://bbs.robomaster.com/article/1883510) 將 4 顆 DM8009 兩兩分掛於 CAN1 與 CAN2，避免信箱堵塞）。
> - **RS485 雙 DMA 半雙工**：使用宇樹 A1 / GO-M8010 關節馬達時，採用雙路 UART + DMA + HAL 回調交錯發收，可將 4 顆關節通訊總耗時壓縮至 **$0.32\text{ ms}$**，為 1 kHz 控制任務騰出算力（Reborn [17668](https://bbs.robomaster.com/article/17668)）。
> - **算力卸載**：STM32F405 主控若負載過高，可將 BMI088 姿態解算或裁判系統解包/UI 發送卸載至獨立輔助板，避免壓低核心控制迴路頻率（柳幸之 [22843](https://bbs.robomaster.com/article/22843)）；上位機（NUC/Orange Pi）與 STM32 之間優先採用 **C 板 USB 虛擬串口**（高頻寬、低丟包，[1883510](https://bbs.robomaster.com/article/1883510)）。

---

## 4. 底盤速度融合（Kalman / EKF）與 IMU 桿臂補償

### 4.1 輪心速度運動學正確算法（極易漏掉連桿旋轉項！）

在五連桿與串聯腿上，輪轂馬達固定在小腿/後連桿末端而非大地上，因此**直接取輪編碼器轉速乘以輪半徑 $\dot{\theta}_w R_w$ 是錯誤的**！必須疊加後連桿絕對角速度（由連桿轉速與機體俯仰角速度組成）並扣除腿擺動與伸縮引起的虛擬腿速度分量：

- **浙大 HelloWorld 串聯腿公式** ([1946523](https://bbs.robomaster.com/article/1946523) 式 76–77)：
  $$\dot{s}_i = \left(\dot{\theta}_{w,i} + \dot{\alpha}_{4,i} + \dot{\theta}_b\right)\frac{D_w}{2}$$
  並可進一步扣除腿長伸縮/擺動與機體俯仰得到**腿末端純對地速度**（供過坎檢測用）：
  $$\dot{s}_{e,i} = \dot{s}_i - \dot{l}_i \sin\theta_{l,i} - l_i \dot{\theta}_{l,i}\cos\theta_{l,i} - \dot{\theta}_b h_c \cos\theta_b$$
- **山海機甲 / 北科大 Reborn 五連桿公式**（源自哈工大/哈工程《輪腿倒立擺機器人運動速度估計》，見 `MotionEstimation.c` [810688](https://bbs.robomaster.com/article/810688) 與 `chassis.cpp` [17668](https://bbs.robomaster.com/article/17668)）：
  $$\omega_{\text{wheel},i} = \omega_{\text{ecd},i} - \dot{\theta}_b - \dot{\phi}_{0,i} \quad (\text{Reborn 取 } \omega_{\text{ecd}} + \dot{\phi}_2 - \dot{\theta}_b)$$
  $$v_{\text{body},i} = \omega_{\text{wheel},i} R_w + L_0 \dot{\theta}_i \cos\theta_i + \dot{L}_0 \sin\theta_i, \qquad v_{\text{measure}} = \frac{v_{\text{body},l} + v_{\text{body},r}}{2}$$

### 4.2 IMU 桿臂補償（Lever-Arm Compensation）與世界系投影

當底盤 IMU 安裝位置與機體質心之間存在偏置向量 $\mathbf{d}$ 時（尤其雲台旋轉時，因雲台/供彈重心偏移會使底盤 IMU 相對整車質心的向量 $\mathbf{d}$ 隨 Yaw 週期性變化），ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 第 10.3–10.4 節) 指出小陀螺時必須執行剛體運動學桿臂補償：
$$\mathbf{a}_{\text{com}} = \mathbf{a}_{\text{imu}} + \boldsymbol{\alpha} \times \mathbf{d} + \boldsymbol{\omega} \times (\boldsymbol{\omega} \times \mathbf{d}) + 2\boldsymbol{\omega} \times \dot{\mathbf{d}} + \ddot{\mathbf{d}}$$
其中 $\boldsymbol{\alpha}$ 由角速度一階差分低通濾波求得，$\dot{\mathbf{d}}, \ddot{\mathbf{d}}$ 由桿臂向量差分求得。**若不做此補償，小陀螺高速旋轉時向心加速度 $\boldsymbol{\omega}\times(\boldsymbol{\omega}\times\mathbf{d})$ 會直接灌入前向加速度觀測量，導致卡爾曼濾波速度發散與導航里程計飄移！**

隨後將補償後機體坐標系加速度 $(a_x^b, a_y^b, a_z^b)$ 利用機體 Pitch/Roll 歐拉角（或四元數）投影至近似世界系並去除重力：
$$a_x = c_p a_x^b + s_p s_r a_y^b + s_p c_r a_z^b, \qquad a_z = -s_p a_x^b + c_p s_r a_y^b + c_p c_r a_z^b - g$$
*(註：姿態解算主流採用 BMI088 + 四元數 EKF（`QuaternionEKF.c` [810688](https://bbs.robomaster.com/article/810688)）或 Mahony 互補濾波（ZJU `k_p=0.2, k_i=0`）；且南航金城 [1883510](https://bbs.robomaster.com/article/1883510) 實測板載 IST8310 磁力計受馬達強電磁干擾嚴重，建議**直接關閉 9 軸磁力計補償**，僅用 6 軸 IMU。)*

### 4.3 二階 vs. 三階速度卡爾曼濾波器（含零偏估計與空中退化）

輪速無低頻漂移但打滑/齒隙雜訊大，IMU 加速度高頻乾淨但低頻零偏漂移，兩者正好在頻域互補：

#### A. 經典 2 維卡爾曼濾波（Reborn [17668](https://bbs.robomaster.com/article/17668)、山海 [810688](https://bbs.robomaster.com/article/810688)）
- 狀態 $\mathbf{x} = [v, a]^T$，量測 $\mathbf{z} = [v_{\text{wheel}}, a_x]^T$，轉移矩陣 $F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, H = I_2$。
- 山海實車參數（$\Delta t = 0.002\text{ s}$）：$Q = \operatorname{diag}(0.1, 0.1)$，$R = \operatorname{diag}(100, 10^6)$（注意參數隨單位與加速度計雜訊差異極大，調高 $R_v$ 則更信任加速度積分以抗打滑）。
- Reborn 在雙腿離地時令 $v_m = 0$ 或調大觀測雜訊；但直接將 $v_m$ 置零會誤把速度往零拉扯。

#### B. 進階 3 維卡爾曼濾波：在線估計加速度計零偏 + 無縫空中切換（ZJU [1946523](https://bbs.robomaster.com/article/1946523) 第 10.5 節）
為徹底解決 2 維 KF 在長期運行時加速度計零偏引起的穩態速度誤差，ZJU 將加速度計零偏 $b$ 納入狀態向量：
$$\mathbf{x}_{\text{kf}} = \begin{bmatrix} \dot{s} \\ a \\ b \end{bmatrix}, \quad F = \begin{bmatrix} 1 & \Delta t & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \quad H = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 1 \end{bmatrix}$$
- **過程與量測協方差實車參數**（$\Delta t = 1\text{ ms}$, $q=3000, q_b=0.1$）：
  $$Q = \begin{bmatrix} \frac{\Delta t^4}{4}q & \frac{\Delta t^3}{2}q & 0 \\ \frac{\Delta t^3}{2}q & \Delta t^2 q & 0 \\ 0 & 0 & \Delta t q_b \end{bmatrix} = \begin{bmatrix} 7.5\times 10^{-10} & 1.5\times 10^{-6} & 0 \\ 1.5\times 10^{-6} & 3.0\times 10^{-3} & 0 \\ 0 & 0 & 1.0\times 10^{-4} \end{bmatrix}, \quad R = \operatorname{diag}(10, 3)$$
  由於 $q_b \ll q$ 且 $H$ 第二行耦合 $(a+b)$，濾波器自動將低頻緩變誤差歸因於 $b$，高頻真實加速度歸因於 $a$。
- **騰空條件切換（無協方差跳變技巧）**：當機器人處於 `Flight`、上台階或 `Jump` 收腿/空中階段時，人為構造與預測一致的虛擬輪速觀測量：
  $$\dot{s}_{\text{wheel}} \leftarrow \hat{\dot{s}}(k) + \hat{a}(k)\Delta t$$
  使觀測殘差恆為零，濾波器無縫退化為純慣性推算；著地後恢復真實輪速，狀態平滑收斂。`Dead` 時將 $\mathbf{x}_{\text{kf}}$ 與 $P$ 復位清零以防靜止長時間漂移。

---

## 5. 打滑檢測與動態（偽）卡爾曼自適應 $Q/R$ 調度

南航金城 Born Of Fire ([1883510](https://bbs.robomaster.com/article/1883510)) 在實戰中發現：對於質心偏置大、弱穩定的偏置並聯腿，**固定 $Q/R$ 參數的二階卡爾曼濾波器無法兩全**——參數保守則正常加減速滯後嚴重；參數激進則在真實踩彈丸打滑或濕滑瓷磚上，濾波輸出仍會隨時間趨近於異常飆升的輪速。

### 5.1 三條件聯立打滑檢測判據（含框限與退出機制）

Born Of Fire ([1883510](https://bbs.robomaster.com/article/1883510) 第 4.1.1 節) 設計了兼具靈敏度與可靠退出機制的組合判據：
$$\text{Slip} = \Big(\underbrace{|\omega_{\text{est}} - \omega_{\text{imu}}| \ge \theta_{\text{yaw}}}_{\text{條件 A：偏航角速度偏差}} \;\lor\; \underbrace{|v_{\text{wheel}}| - |v_{\text{body}}| \ge \theta_{\text{vel}}}_{\text{條件 B：輪速與估計車速差}}\Big) \;\land\; \underbrace{\left(|\Delta v_{\text{wheel}}| - \left|\int a_x\,dt\right| \ge \theta_{\text{acc}}\right)}_{\text{條件 C：輪速變化率與 IMU 積分偏差}}$$

- **核心機理**：輪子打滑瞬間最直接的物理特徵是輪速突變加速度遠超車體實際加速度（條件 C）；但**若僅依賴條件 C，系統在持續高速空轉時無法判斷何時已退出打滑**。因此必須將條件 A（差速估計的偏航角速度 vs. IMU 實測 Yaw 角速度）與條件 B（輪速與濾波車速差）作為「框限條件」，唯有偏航異常或輪車速差仍存在時才採信條件 C。

### 5.2 自適應 $Q/R$ 矩陣切換與異常脫困聯動

1. **動態協方差切換**：一旦 `Slip` 置位，立即切換至「高預測信任度」的備用 $Q/R$ 參數（大幅提高輪速量測雜訊 $R_{v}$ 並降低模型預測過程雜訊 $Q$），在劇烈打滑期間直接採信狀態預測速度 $\hat{v}_{k|k-1}$ 作為回饋，徹底切除輪速尖峰對 LQR 位置/速度通道的污染。
2. **執行器防打滑協同動作**：配合「模式自適應 LQR」，檢測打滑時主動降低輪轂輸出電流/目標輪速、適度縮腿增大車輪正向壓力以提升抓地摩擦力，並暫時抑制 Yaw 差速增益防止打滑甩尾。

---

## 6. 底盤功率控制與狀態估計/控制層的聯動

輪腿底盘因自重高（$20\text{–}29\text{ kg}$）、急加速與跳躍落地峰值電流巨大，無法沿用傳統麥輪/全向輪的「輪力矩等比例縮放」做法——**ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 第 12 節) 與山海 ([696393](https://bbs.robomaster.com/article/696393) 第 4.9 節) 均證實：直接對 LQR 輸出的輪向力矩進行限幅或縮放，等價於人為改壞狀態回饋矩陣 $K$，極易導致車體無法支撐平衡而直接仰翻！**

目前社區經賽場驗證的解決方案主要有兩大路線：
1. **速度指令層二次方程降額（ZJU HelloWorld [1946523](https://bbs.robomaster.com/article/1946523)）**：
   利用超級電容兜底起步/落地高頻尖峰，將功率控制上移至穩態速度指令層。先以 12 項整車電功率模型在賽場地膠上辨識出穩態 6 項係數：
   $$P_{\text{pred}} = c_0 + c_5|v| + c_6|\omega| + c_7 v^2 + c_8 \omega^2 + c_{11}|v\omega|$$
   *(ZJU 實測辨識值：$c_0=0.218,\; c_5=13.085,\; c_6=3.756,\; c_7=7.724,\; c_8=0.288,\; c_{11}=4.723$，$R^2=0.915$。)*
   當 $P_{\text{pred}} > P_{\max}$（$P_{\max} = \operatorname{clamp}(P_{\text{referee}} + k_{\text{slope}}(E_{\text{remain}} - E_{\text{conv}}),\; 0.7 P_{\text{referee}},\; P_{\text{referee}} + \Delta P)$，其中小陀螺 $\Delta P = +70\text{ W}$、常規 $+100\text{ W}$、加速 $+150\text{ W}$，$E_{\text{conv}}=50\%$）時，求解一元二次方程 $A\lambda^2 + B\lambda + C = 0$ 得縮放係數 $\lambda \in [0, 1]$，**對 $(v, \omega)$ 指令同比例縮放**；且**僅在姿態穩定時啟用**，姿態危險時優先保命站穩。
2. **RLS 線上自動辨識電機功率模型（HKUST ENTERPRIZE [54121](https://bbs.robomaster.com/article/54121)）**：
   透過遞迴最小二乘法（RLS）在線更新各電機銅損 $k_1 \tau^2$ 與鐵損/機械損係數 $k_2 \omega^2$（適配不同地膠摩擦與輪胎阻力變化），不依賴裁判系統高頻回饋即可達成極高能量利用率與穩定飛坡；結合「優先保證平衡所需底層扭矩、僅對運動分量或上層速度斜坡限幅」策略移植至輪腿平台。

---

## 7. 參考開源文獻與代碼倉庫索引

所有引用均經實際抓取與內容核驗：
- **浙江大學 HelloWorld 戰隊**：[【RM2026-串联腿机器人建模与控制开源】](https://bbs.robomaster.com/article/1946523)（GitHub: `https://github.com/Particlela/WBR_simulation.git`）與 [【RM2026-轮腿哨兵导航算法开源】](https://bbs.robomaster.com/article/1938205)（GitHub: `https://github.com/Polyacetone/HWSentryNav26`）
- **山東理工大學 齊奇戰隊**：[【RM 2026 轮足机器人控制开源--基于MPC的腿长控制和LESO动态扰动观测】](https://bbs.robomaster.com/article/1938235)（GitHub: `https://github.com/Ultra-Mann/MATLAB-CODE`）
- **南京航空航天大學金城學院 Born Of Fire 戰隊**：[[RM2026 偏置并联腿(整车)电控开源]](https://bbs.robomaster.com/article/1883510)
- **電子科技大學中山學院 RoboBraver 柳幸之**：[【RM AWARD 2024】部分技术成果说明](https://bbs.robomaster.com/article/22843)
- **香港大學 HerKules 戰隊**：[【RM2026-考虑质心偏移的轮腿型机器人建模开源】](https://bbs.robomaster.com/article/1448924)（GitHub: `https://github.com/HKUAstar/Balance-Model-2026`）與 [【RM2024-轮腿平衡电控代码、建模开源】](https://bbs.robomaster.com/article/54291)
- **北京科技大學 Reborn 戰隊**：[【RM2024-轮腿步兵机器人嵌入式开源】](https://bbs.robomaster.com/article/17668)（GitHub: `https://github.com/JerryGong0911/RM2024_Reborn_LegWheel_Chassis.git`）
- **山海機甲戰隊**：[【RM2025 个人开源】山海机甲平衡步兵完全开源](https://bbs.robomaster.com/article/810688) 與 [完整形态技术文档软件设计开源](https://bbs.robomaster.com/article/696393)
- **中國石油大學（北京）SPR 戰隊**：[【RM2026 轮腿代码开源】SPR轮腿步兵代码开源](https://bbs.robomaster.com/article/1884251)
- **上海交通大學 交龍戰隊**：[【RM2023-平衡步兵控制系统开源】](https://bbs.robomaster.com/article/9430)、[【RM2025-串联腿步兵机器人机械结构开源】](https://bbs.robomaster.com/article/803691)
- **香港科技大學 ENTERPRIZE 戰隊**：[【RM2024-功率控制算法开源（含舵轮，轮腿，全自动调参）】](https://bbs.robomaster.com/article/54121)、[【RM2024-轮腿平衡步兵结构开源】](https://bbs.robomaster.com/article/20424)、[【RM2025-串联腿步兵机械开源】](https://bbs.robomaster.com/article/764738)
- **華南理工大學 華南虎戰隊**：[【RM2025-轮足步兵机器人机械结构开源】](https://bbs.robomaster.com/article/803656)
- **四足與算力討論 / 系統辨識基礎**：[关于在ROBOMASTER赛场上进行四足机器人构型的机器人设计的讨论](https://bbs.robomaster.com/article/56166)、[【分享帖】官方开源教程-系统辨识基础教程](https://bbs.robomaster.com/article/3559)
