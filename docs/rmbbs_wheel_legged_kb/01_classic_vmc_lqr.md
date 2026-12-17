# RoboMaster 輪腿機器人經典控制知識庫：VMC、LQR 與實車調參工程指南

本知識庫彙整 RoboMaster 社區（`bbs.robomaster.com`）與各高校戰隊開源代碼、技術報告及實測參數（涵蓋 RM2022–RM2026 賽季），系統性整理輪腿機器人在**運動學構型、VMC 虛擬模型控制、LQR 建模與多項式擬合、前饋與姿態補償、跳躍/過坎/離地狀態機，以及小陀螺與高速轉向解耦**的完整工程落地細節與實車調參方法。

---

## 1. 輪腿機構構型與運動學建模

RoboMaster 賽場上的輪腿構型依關節布置與傳動拓撲，主要分為**對稱五連桿**、**偏置並聯腿**與**相似連桿（串聯腿）**三大類。

### 1.1 三大主流構型對比與機械參數

| 構型類別 | 代表戰隊與開源文獻 | 典型連桿尺寸與馬達選型 | 核心優點 | 實戰工程痛點 |
| :--- | :--- | :--- | :--- | :--- |
| **對稱五連桿** | 上海交大雲漢交龍 ([9430](https://bbs.robomaster.com/article/9430), [9470](https://bbs.robomaster.com/article/9470))<br>北科大 Reborn ([17668](https://bbs.robomaster.com/article/17668))<br>港大 HerKules ([54291](https://bbs.robomaster.com/article/54291))<br>山海機甲 ([810688](https://bbs.robomaster.com/article/810688), [696393](https://bbs.robomaster.com/article/696393))<br>港科大 ENTERPRIZE ([20424](https://bbs.robomaster.com/article/20424)) | Reborn: $l_1=l_4=0.15\text{ m}$, $l_2=l_3=0.25\text{ m}$, $l_5=0.14\text{ m}$ (Unitree A1 + MF9025)<br>山海: $l_1=0.15\text{ m}$, $l_2=0.27\text{ m}$, $l_5=0.15\text{ m}$ (DM8009P + MF9025)<br>HKUST RM24: $150/270/150\text{ mm}$ (HT-04 + M1505B, 拉簧重力補償) | 結構對稱、腿部質心接近虛擬腿軸線、靜態自平衡特性好、理論資料最豐富 | 無法 360° 旋轉倒地自起；過二級台階易干涉；對稱安裝限制底盤內部彈艙寬度 |
| **偏置並聯腿** | 南航金城 Born Of Fire ([1883510](https://bbs.robomaster.com/article/1883510)) | DM8009 ×4 + DJI 3508/輪組，整車空載 $29.0\text{ kg}$，腿長上限 $0.37\text{ m}$ | 動能轉化效率高、結構緊湊、易讓出大空間給後置彈艙或大 Yaw 小電腦 | 屬開鏈受力特性，受側向/開鏈方向衝擊易姿態發散；腿與車體質心偏置大，對速度觀測器誤差極度敏感 |
| **相似連桿（串聯腿）** | 上海交大交龍 ([803691](https://bbs.robomaster.com/article/803691))<br>浙大 HelloWorld ([1946523](https://bbs.robomaster.com/article/1946523))<br>港科大 ENTERPRIZE ([764738](https://bbs.robomaster.com/article/764738))<br>華南虎 SCUT ([803656](https://bbs.robomaster.com/article/803656))<br>中石油華東 RPS ([776744](https://bbs.robomaster.com/article/776744))<br>合工大蒼穹桌面平台 ([815703](https://bbs.robomaster.com/article/815703)) | ZJU: 腿長 $[0.11, 0.33]\text{ m}$, $R_w=0.06\text{ m}$, $R_l=0.221\text{ m}$, 機體 $m_b=20\text{ kg}$<br>HKUST RM25: 總重 $24.1\text{ kg}$, LK 8016E-i36 + 3508 減速箱 ($3542/238$) | 兩關節馬達同軸/同側布置（等效 $l_5=0$ 相似五連桿），支持力與扭轉力均攤；髖關節可 360° 旋轉實現任意姿態倒地自救與「碰撞-收腿」上台階 | 低腿長時腿部質心橫向偏移極大（HKU [1448924](https://bbs.robomaster.com/article/1448924) 實測 $0.2\text{ m}$ 腿長時質心夾角達 $45^\circ$）；鏈條/同步帶需精準張緊；輪編碼器需補償後連桿轉速 |

> [!TIP]
> **機械與軸系設計實務要點**：
> - 關節軸系強烈建議採用預緊角接觸軸承或「自行車碗組軸承」替代單個深溝球軸承，可大幅減小連桿「外八」與軸向框量（參考東莞理工 ACE 軸系專題 [54960](https://bbs.robomaster.com/article/54960)、交龍 [803691](https://bbs.robomaster.com/article/803691)）。
> - 大腿長度應略小於小腿長度（SJTU [803691](https://bbs.robomaster.com/article/803691)），一方面防止下蹲時膝關節觸地，另一方面可增大跳躍行程中馬達轉角並降低靜態支持力力臂；同時須設置物理限位（如 TPU 95A 緩衝塊，HKUST [20424](https://bbs.robomaster.com/article/20424)），避免小腿完全豎直進入五連桿奇異點或拉壞氮氣彈簧。

---

### 1.2 五連桿 / 相似五連桿正逆運動學

以對稱五連桿為基準（五根連桿長度分別為大腿 $l_1, l_4$、小腿 $l_2, l_3$、基座關節軸距 $l_5$；若為交龍/浙大式相似連桿串聯腿，則相當於兩髖關節共軸 $l_5 = 0$，並代入相似放大後的大腿 $OH$ 與小腿 $HI$ 長度，參考 [1946523](https://bbs.robomaster.com/article/1946523) 第 10.1 節）。

#### 正運動學（關節角 $\phi_1, \phi_4 \rightarrow$ 虛擬腿長 $L_0$ 與擺角 $\phi_0$）

取基座中心（對稱五連桿原點在 $A, E$ 中點或取 $A=(0,0), E=(l_5,0)$），以 Reborn `vmc.cpp` ([17668](https://bbs.robomaster.com/article/17668)) 與山海 `Check1.m` ([810688](https://bbs.robomaster.com/article/810688)) 為例：

1. 膝關節座標 $B(x_B, y_B)$ 與 $D(x_D, y_D)$：
   $$x_B = l_1 \cos\phi_1, \quad y_B = l_1 \sin\phi_1$$
   $$x_D = l_5 + l_4 \cos\phi_4, \quad y_D = l_4 \sin\phi_4$$
2. 求解小腿角 $\phi_2$（餘弦定理／萬能公式法）：
   $$\overline{BD}^2 = (x_D - x_B)^2 + (y_D - y_B)^2$$
   $$A_0 = 2 l_2 (x_D - x_B), \quad B_0 = 2 l_2 (y_D - y_B), \quad C_0 = l_2^2 + \overline{BD}^2 - l_3^2$$
   $$\phi_2 = 2 \operatorname{atan2}\!\left(B_0 + \sqrt{A_0^2 + B_0^2 - C_0^2},\; A_0 + C_0\right)$$
   *(註：部分實作令 $C_0$ 以 $l_2^2 - l_3^2 + \overline{BD}^2$ 帶入，取上/下膝蓋構型對應符號分支。)*
3. 輪心座標 $C(x_C, y_C)$ 與虛擬腿 $(L_0, \phi_0)$：
   $$x_C = x_B + l_2 \cos\phi_2, \quad y_C = y_B + l_2 \sin\phi_2$$
   $$L_0 = \sqrt{\left(x_C - \frac{l_5}{2}\right)^2 + y_C^2}, \quad \phi_0 = \operatorname{atan2}\!\left(y_C,\; x_C - \frac{l_5}{2}\right)$$
   $$\phi_3 = \operatorname{atan2}(y_C - y_D,\; x_C - x_D)$$
4. 虛擬腿相對豎直方向傾角 $\theta$（結合機體俯仰角 $\theta_b$ / `pitch`）：
   $$\theta = \phi_0 - \frac{\pi}{2} - \theta_b$$

#### 偏置並聯腿的等效四連桿特化解算

南航金城 Born Of Fire ([1883510](https://bbs.robomaster.com/article/1883510)) 指出，偏置並聯腿雖為五桿閉鏈，但若兩主動關節位於同一基座中心 $O$（大腿 $OA = OE = L_{\text{thigh}}$、小腿 $AC = EC = L_{\text{calf}}$），可直接等效為四連桿幾何：令 $\beta$ 為小腿 $AC$ 與虛擬腿 $OC$ 的夾角，直接以 $L_0$ 與 $\phi_0$ 的幾何對稱性解析求解，可省去大量冗餘三角函數與根號運算，顯著降低 STM32 主控的單週期解算耗時。

#### 逆運動學（目標 $(L_0, \phi_0) \rightarrow$ 目標關節角 $\phi_1, \phi_4$）

主要用於**倒地自起**、**一階倒立擺收腿**或**離線軌跡規劃**（山海 `Leg_Controller.c` [810688](https://bbs.robomaster.com/article/810688)）：
$$X_C = \frac{l_5}{2} + L_0 \cos\phi_0, \quad Y_C = L_0 \sin\phi_0$$
利用 $\overline{AC}$ 與 $\overline{EC}$ 距離約束分別對 $\phi_1, \phi_4$ 列半角正切方程求解并篩選有效角度區間（注意將 $\phi_1$ 歸一化至 $[0, 2\pi)$、$\phi_4$ 歸一化至 $[-\pi, \pi]$）。

---

## 2. VMC 虛擬模型控制與雅可比映射

VMC（Virtual Model Control）將上層平衡控制器輸出的**沿虛擬腿軸向推力 $F$** 與**垂直虛擬腿的髖關節等效擺矩 $T_p$**，透過靜力等效虛功原理映射到左右兩個關節馬達力矩 $\tau = [\tau_1, \tau_2]^T$。

### 2.1 雅可比矩陣 $J^T F = \tau$ 推導

定義虛擬空間廣義位移 $\mathbf{x}_v = [L_0, \phi_0]^T$、虛擬廣義力 $\mathbf{F}_v = [F, T_p]^T$，以及關節空間 $\mathbf{q} = [\phi_1, \phi_4]^T$、關節力矩 $\boldsymbol{\tau} = [T_1, T_2]^T$。由虛功原理：
$$\boldsymbol{\tau}^T \delta \mathbf{q} = \mathbf{F}_v^T \delta \mathbf{x}_v \implies \boldsymbol{\tau} = \mathbf{J}^T \mathbf{F}_v$$

為避免對正運動學直接求偏導產生過長公式，社區標準做法（源自哈工程開源與山海 `696393`、Reborn `vmc.cpp` [17668](https://bbs.robomaster.com/article/17668)）係先將末端速度 $\dot{x}_C, \dot{y}_C$ 對 $\dot{\phi}_1, \dot{\phi}_4$ 寫出閉鏈速度約束 $\dot{\phi}_2, \dot{\phi}_3$ 消元，再透過極座標旋轉矩陣轉換為 $[F, T_p]^T$：

```cpp
// USTB Reborn (article/17668) user/algorithm/src/vmc.cpp 實測公式
float phi32 = arm_sin_f32(phi3_ - phi2_);
float phi03 = phi0_ - phi3_;
float phi02 = phi0_ - phi2_;

j_[0] = k_thigh_len * arm_sin_f32(phi03) * arm_sin_f32(phi1_ - phi2_) / phi32;
j_[1] = k_thigh_len * arm_cos_f32(phi03) * arm_sin_f32(phi1_ - phi2_) / (l0_ * phi32);
j_[2] = k_thigh_len * arm_sin_f32(phi02) * arm_sin_f32(phi3_ - phi4_) / phi32;
j_[3] = k_thigh_len * arm_cos_f32(phi02) * arm_sin_f32(phi3_ - phi4_) / (l0_ * phi32);

T1_ = j_[0] * F_ + j_[1] * Tp_;
T2_ = j_[2] * F_ + j_[3] * Tp_;
```

> [!WARNING]
> **極性與方向對齊陷阱（極易導致車體發散）**：
> 在山海 `696393` 與 HKU `54291` 中均有明確警告：LQR 建模時定義的 $T_{bl}$ 正方向（通常為順時針驅動擺桿、反作用力矩驅動車體）與 VMC 正運動學定義的 $T_p$ 正方向**往往相反**！實務上必須在 LQR 輸出端或 VMC 輸入端對 $T_p$（以及右腿馬達正反號）做嚴格符號對齊；若調試時出現「往一側倒能收斂、往另一側倒卻加速飛出」，90% 是某個狀態量或 $T_p$ 的極性相反。

### 2.2 微分量 $\dot{L}_0, \dot{\phi}_0, \ddot{L}_0, \ddot{\theta}$ 的數值處理

觀測支持力與腿長 PD 均需要 $\dot{L}_0, \dot{\theta}$ 及二階導數，社區主要有兩種寫法：
1. **解析雅可比映射（推薦）**：直接利用 $\dot{\mathbf{x}}_v = \mathbf{J} \dot{\mathbf{q}}$ 由編碼器角速度 $\dot{\phi}_1, \dot{\phi}_4$ 解析計算 $\dot{L}_0, \dot{\phi}_0$。山海機甲 ([696393](https://bbs.robomaster.com/article/696393)) 實測波形證實，解析求導比直接對 $L_0$ 差分**顯著更平滑連續**；而 $\ddot{L}_0, \ddot{\theta}$ 再使用差分 + 一階低通濾波（如 $\alpha = \frac{dt}{dt + 0.008\text{ s}}$，見 Reborn `vmc.cpp`）。
2. **前向微擾差分法**：如 Reborn `vmc.cpp` 取微小時間步 $\Delta t = 0.0001\text{ s}$，計算 $\phi_{1,\text{pred}} = \phi_1 + \dot{\phi}_1 \Delta t$ 與 $\phi_{4,\text{pred}} = \phi_4 + \dot{\phi}_4 \Delta t$，重算一次正運動學得到 $L_{0,\text{pred}}, \phi_{0,\text{pred}}$ 後除以 $\Delta t$。優點是程式極簡且完全與正運動學一致，缺點是多算一次 `sqrt/atan2`。

### 2.3 機械輔助彈簧（拉簧/氣彈簧）與 VMC 耦合處理

- **為何加彈簧**：HKUST ENTERPRIZE ([20424](https://bbs.robomaster.com/article/20424)) 實測 $25\text{ kg}$ 級五連桿靜止站立時，關節馬達需持續輸出 $6\text{–}7\text{ N}\cdot\text{m}$ 導致嚴重發熱與掉壓。加裝 $k=4000\text{ N/m}$ 拉簧（鉤點距關節 $22\text{ mm}$、與大腿夾角 $68^\circ$）可大幅抵消靜態重力力矩。串聯腿（如 HKUST [764738](https://bbs.robomaster.com/article/764738) 使用 $300\text{ N}$ 氣彈簧、SPR [1884251](https://bbs.robomaster.com/article/1884251)）亦普遍加裝氣彈簧。
- **電控扣除/補償要點**：
  - 浙大 HelloWorld ([1946523](https://bbs.robomaster.com/article/1946523)) 指出，彈簧視為**執行器層的附加擾動**，不寫入 LQR 動力學模型；而是將彈簧彈力與行程擬合為二次/三次函數，由力-力臂關係算出對兩關節的等效補償力矩，**在馬達最終力矩指令上扣除彈簧提供的正向助推力矩**（並於支持力逆解 $F_N$ 前先把馬達實測力矩加回彈簧力矩，否則離地檢測會因算出的支持力偏低而誤觸發！）。

---

## 3. LQR 線性化狀態空間與增益多項式擬合 $K(L_0)$

### 3.1 單腿 6 維模型 vs. 整車耦合 10 維模型

| 建模維度 | 狀態向量 $X$ 與輸入 $U$ | 適用與優缺點 | 代表開源 |
| :--- | :--- | :--- | :--- |
| **單腿 6 維二階倒立擺模型** | $X = [\theta, \dot{\theta}, x, \dot{x}, \phi, \dot{\phi}]^T$<br>$U = [T, T_p]^T$<br>(此處 $\phi$ 為機體俯仰角 $\theta_b$) | 推導經典、計算量極小；兩條腿各套用一組 $2\times 6$ 矩陣 $K(L_0)$，再外掛雙腿協調與 Yaw PID 耦合。無法描述左右腿不等長與轉向動力學耦合。 | 山海 ([810688](https://bbs.robomaster.com/article/810688), [696393](https://bbs.robomaster.com/article/696393))<br>SDUT 齊奇 ([1938235](https://bbs.robomaster.com/article/1938235))<br>北科大 Reborn ([17668](https://bbs.robomaster.com/article/17668))<br>SPR ([1884251](https://bbs.robomaster.com/article/1884251)) |
| **整車耦合 10 維模型** | $X = [s, \dot{s}, \phi, \dot{\phi}, \theta_{l,l}, \dot{\theta}_{l,l}, \theta_{l,r}, \dot{\theta}_{l,r}, \theta_b, \dot{\theta}_b]^T$<br>$U = [T_{wl}, T_{wr}, T_{bl}, T_{br}]^T$<br>(此處 $\phi$ 為底盤 Yaw 角) | **目前頂尖強隊主流**：原生將航向角 $\phi$、左右腿擺動與機體俯仰統一進牛頓-歐拉方程，支援左右腿獨立變長 $(h_l, h_r)$ 與前後/腿部質心偏置建模；需加支持力閉合假設 $F_{wh,l} = F_{wh,r}$。 | 上海交大 ([9430](https://bbs.robomaster.com/article/9430))<br>港大 HerKules ([54291](https://bbs.robomaster.com/article/54291), [1448924](https://bbs.robomaster.com/article/1448924))<br>浙大 HelloWorld ([1946523](https://bbs.robomaster.com/article/1946523))<br>Webots 仿真 ([43592](https://bbs.robomaster.com/article/43592)) |

### 3.2 離線掃描與變腿長增益擬合 $K(L_0)$ / $K(h_l, h_r)$

由於虛擬腿長 $L_0$ 進入轉動慣量與力臂項（高度非線性），直接將 $L_0$ 當作線性時變狀態會破壞 LQR 計算。工程標準作法為**將腿長當作調度參數（Gain Scheduling）**：
1. **1D 單腿長擬合（6 維模型）**：
   - 以步長 $0.01\text{ m}$ 掃描 $L_0 \in [0.10, 0.35]\text{ m}$，每點線性化並用 `c2d(A, B, 0.001)` + `dlqr(G, H, Q, R)`（或連續 `lqr`）求解 $K(L_0) \in \mathbb{R}^{2\times 6}$。
   - 對每個元素 $K_{ij}(L_0)$ 進行 **2 階或 3 階多項式擬合**：
     $$K_{ij}(L_0) = p_3 L_0^3 + p_2 L_0^2 + p_1 L_0 + p_0$$
     *(Reborn `lqr.cpp` [17668](https://bbs.robomaster.com/article/17668) 使用 2 階多項式 `k[12][3]`；SDUT `LQR_calc.m` [1938235](https://bbs.robomaster.com/article/1938235) 使用 3 階多項式。)*
2. **2D 左右腿長網格曲面擬合（10 維模型）**：
   - 浙大 HelloWorld ([1946523](https://bbs.robomaster.com/article/1946523)) 與港大 HerKules ([54291](https://bbs.robomaster.com/article/54291)) 將 $h_l, h_r \in [0.11, 0.33]\text{ m}$ 按 $0.01\text{ m}$ 步長展開成 $23 \times 23$ 網格，同時對實測慣量/質心偏移 $l_b(l), l_w(l), I_{\text{leg}}(l)$ 做 1D `poly3` 擬合，再對 $K(h_l, h_r) \in \mathbb{R}^{4\times 10}$、靜態平衡前饋 $U_d(h_l, h_r) \in \mathbb{R}^{4}$ 及線上系統矩陣 $A_L, B_L$ 做 **2D 三次多項式曲面擬合 `poly33`**（每元素僅 10 個係數，STM32 每 1 ms 查表耗時可忽略）；Webots 開源 ([43592](https://bbs.robomaster.com/article/43592)) 則提供 2D 二次曲面 `[1, l_l, l_r, l_l^2, l_l l_r, l_r^2]` 導出 C++ 陣列的自動化腳本。

### 3.3 實車 $Q, R$ 權重矩陣對照與調參直覺

以下整理自四個開源倉庫的實測參數（可作為新車基準初值）：

| 戰隊 / 專案 | 狀態維度與順序 | 控制週期 | $Q$ 對角矩陣權重 | $R$ 對角矩陣權重 | 備註 / 最佳化手法 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **浙大 HelloWorld** ([1946523](https://bbs.robomaster.com/article/1946523)) | 10 維: $[s, \dot{s}, \phi, \dot{\phi}, \theta_{ll}, \dot{\theta}_{ll}, \theta_{lr}, \dot{\theta}_{lr}, \theta_b, \dot{\theta}_b]$ | $1\text{ kHz}$ ($1\text{ ms}$) | `[600, 1000, 5000, 80, 15, 2, 15, 2, 90000, 500]` | `[50, 50, 1, 1]` | 輪力矩權重 $50 \gg$ 髖力矩 $1$，強迫系統優先擺腿與壓低機體俯仰 |
| **港大 HerKules** ([54291](https://bbs.robomaster.com/article/54291)) | 10 維: $[s, \dot{s}, \phi, \dot{\phi}, \theta_{ll}, \dot{\theta}_{ll}, \theta_{lr}, \dot{\theta}_{lr}, \theta_b, \dot{\theta}_b]$ | $500\text{ Hz}$ ($2\text{ ms}$) | `[1, 2, 12000, 200, 1000, 1, 1000, 1, 20000, 1]` | `[0.25, 0.25, 1.5, 1.5]` | 較重視腿擺角回正與航向快速響應，輪力矩代價低 |
| **山海機甲** ([810688](https://bbs.robomaster.com/article/810688)) | 6 維: $[\theta, \dot{\theta}, x, \dot{x}, \phi, \dot{\phi}]$ | $500\text{ Hz}$ ($2\text{ ms}$) | `[1, 1, 20, 5, 50, 1]` | `[1, 0.25]` | 偏重抑制機體俯仰角 $\phi$ 與位移漂移 |
| **山東理工齊奇** ([1938235](https://bbs.robomaster.com/article/1938235)) | 6 維: $[\theta, \dot{\theta}, x, \dot{x}, \phi, \dot{\phi}]$ | $1\text{ kHz}$ ($1\text{ ms}$) | `[1000, 10, 100, 200, 12000, 200]` | `[2.5, 15]` | 搭配離散 `dlqr` 與 LESO 總擾動補償 |
| **電子科大中山柳幸之** ([22843](https://bbs.robomaster.com/article/22843)) | 6 維（單腿模型） | $1\text{ kHz}$ | 固定基準 $Q$ | `diag([2.75, 0.25])` | 利用 Python **PSO 粒子群演算法**最小化「0 加速至極速所需最大輪力矩」，從 `diag([2.7, 0.33])` 微調而得 |

#### 核心調參直覺（實車經驗總結）
1. **機體俯仰角 $\theta_b$（或 6 維中的 $\phi$）**：權重必須是所有姿態量中最高之一（確保雲台自瞄基準穩定且不後仰翻倒）；若加速/減速時機體大幅點頭，應**調大 $\theta_b$ 權重並適當調小腿擺角 $\theta_l$ 權重**，允許腿部擺出較大角度以取代機體俯仰代償（[1946523](https://bbs.robomaster.com/article/1946523) 第 8 節）。
2. **位移 $s$ 與速度 $\dot{s}$**：
   - 原地靜止抗推力、防止慢漂移需要較大的 $s$ 權重；但移動中若指令與實測位移差距累積，會導致撞牆後發散。
   - **實車技巧**：Reborn (`chassis.cpp` [17668](https://bbs.robomaster.com/article/17668)) 僅在 $|\dot{s}| < 0.1\text{ m/s}$ 時積分 $s$，移動時將 $s$ 清零；ZJU (`1946523`) 則僅在 $|s_{\text{ref}} - s| < 1.0\text{ m}$ 時積分位置參考，避免卡牆積分飽和（Windup）。
3. **輸入權重 $R$ 的分配原則**：
   - 輪向電機（如 3508 減速箱 / MF9025）在高速時反電動勢大、峰值扭矩受限且直接影響功率消耗；關節電機（如 DM8009P / A1）瞬間扭矩大。如柳幸之 ([22843](https://bbs.robomaster.com/article/22843)) 與 ZJU ([1946523](https://bbs.robomaster.com/article/1946523)) 所示，適當增大輪向 $R_{T_w}$、減小關節 $R_{T_b}$，可降低輪轂飽和風險，但過度依賴關節擺動在長腿時易產生振盪。

---

## 4. 前饋補償系統（重力、質心偏移、防劈叉、Roll 調平與擺腿）

單純的零點 LQR 無法處理機械重力偏置、非對稱質心以及高速加減速動態需求，必須建立完整的前饋與局部閉環補償鏈：

### 4.1 重力前饋與靜態平衡前饋 $U_d$

1. **軸向支撐力重力前饋**：
   $$F_{\text{ffd}, i} = \frac{\left(\frac{1}{2} m_b + m_{\text{leg}} + m_{\text{wheel}}\right) g}{\max(\cos\theta_{l,i},\; 0.5)}$$
   *(ZJU [1946523](https://bbs.robomaster.com/article/1946523) 式 159：分母對 $\cos\theta_{l,i}$ 設下限 $0.5$，防止大擺角接近 $90^\circ$ 時前饋無窮大。)*
2. **考慮質心偏置的靜態平衡前饋 $U_d$**：
   當機體或腿部質心不在正上方時（如串聯腿、後置彈艙），零角度平衡點存在非零靜態力矩需求 $B_{\text{offset}}$。ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 第 6 節) 對過定矩陣方程 $B_u U_d + B_{\text{offset}} = 0$（$B_u \in \mathbb{R}^{5\times 4}$）使用 **Moore–Penrose 偽逆最小二乘解**：
   $$U_d = (B_u^T B_u)^{-1} B_u^T (-B_{\text{offset}})$$
   並將控制器改寫為增量形式 $u = U - U_d = -K (X - X_{\text{ref}})$。
3. **欠定系統的平衡點轉移警示**：
   HKU HerKules ([1448924](https://bbs.robomaster.com/article/1448924)) 嚴格證明：輪腿有 5 個廣義加速度自由度但僅 4 個致動器（欠驅動）。若機體質心本身存在俯仰偏移角 $\theta_b^0$，任何前饋都**無法**讓車體在 $\theta_b = 0$ 處同時維持零速度與零加速度；唯一正解是透過牛頓-歐拉方程精確求出真實平衡點位置，將系統控制零點平移至真實平衡點。

### 4.2 質心偏移（CoM Offset）在線補償

- **線性擬合修正 `leg_theta_ref`**（Born Of Fire [1883510](https://bbs.robomaster.com/article/1883510)）：針對腿長變化、彈艙餘彈、雲台 Pitch 與相對底盤 Yaw 角造成的動態重心偏移，在多工況下採集能原地穩停的腿擺角偏置，於 MATLAB `cftool` 擬合線性方程後即時疊加至 `leg_theta_ref`。
- **極慢速雙層靜態配平積分器**（ZJU [1946523](https://bbs.robomaster.com/article/1946523) 第 15.3 節）：
  $$\theta_{\text{trim}}(k) = \operatorname{clamp}\!\left(\theta_{\text{trim}}(k-1) + k_{i,\text{trim}} (s_{\text{ref}} - s)\Delta t,\; -5^\circ,\; +5^\circ\right), \quad k_{i,\text{trim}} = 0.07$$
  時間常數約 $10\text{ s}$，完全不影響高頻平衡環；將配平加在**腿擺角 $\theta_l$** 而非機體俯仰 $\theta_b$ 上，因為單位擺角移動質心的效率（$0.122\text{ m/rad}$）約為機體俯仰（$0.065\text{ m/rad}$）的 **1.9 倍**，且不會破壞雲台自瞄水平基準。

### 4.3 防劈叉（Anti-Split）與雙腿協調

對於獨立建模的左右腿，若左腿前擺 $+\Delta\theta$、右腿後擺 $-\Delta\theta$，平均位移看似無變化但車體會劇烈劈叉。標準做法為加入一組作用於左右腿角度差的 PD 控制器，輸出以相反符號疊加至左右髖關節等效扭矩 $T_p$：
- Reborn ([17668](https://bbs.robomaster.com/article/17668)): 對 $\phi_{0,l} - \phi_{0,r}$ 使用 $k_p = 8.0, k_d = 2.0$，輸出限幅 $\pm 10\text{ N}\cdot\text{m}$。
- 山海 ([810688](https://bbs.robomaster.com/article/810688)): 對 $\theta_l - \theta_r$ 採用微分先行 PD，$k_p = 100$，限幅 $\pm 10\text{ N}\cdot\text{m}$。
*(註：ZJU `1946523` 10 維耦合模型雖已含 $\theta_{l,l}, \theta_{l,r}$ 狀態，仍在 Mature 狀態保留此防劈叉補償 PD 以提升抗衝擊同步性。)*

### 4.4 橫滾（Roll）調平與雙參數腿長 PID

1. **Roll 角幾何線性化補償**：
   - 傳統直接對 `Roll` 角度 $\gamma$ 做 PID 在大傾角時存在幾何非線性。ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 式 155–156) 直接對 $\tan\gamma = \frac{h_l - h_r}{W}$ 做 PID：
     $$\Delta h_{\text{roll}} = \operatorname{clamp}\!\left(\text{PID}_{\text{roll}}(0 - \tan\gamma),\; -0.12,\; +0.12\right)\text{ m}, \quad k_p = 0.5,\; k_i = 2\times 10^{-4},\; k_d = 2.0$$
   - 山海 ([810688](https://bbs.robomaster.com/article/810688), `Locomotion_Controller.c`) 則結合了**幾何腿長差** $\Delta L_0 = \pm R_l \tan\delta$（使兩輪連線貼合地面坡角）與 **Roll 力前饋補償 PD**（$k_p = 500, k_d = 25$，限幅 $\pm 50\text{ N}$），兼顧單邊橋與高速轉向。
2. **最終腿長參考投影**：$l_{\text{ref}, i} = \frac{h_f + \Delta h_{\text{air}} \pm \Delta h_{\text{roll}}}{\cos\theta_{l,i}}$，將垂直高度換算回沿虛擬腿軸向長度。
3. **伸/收腿雙參數組 PID**：ZJU 實測收腿時因順應重力且阻尼與伸腿時对抗重力不同，單組 $k_d$ 易在收腿時發生高頻抖動，故依 $l_{\text{ref}, i} - l_i$ 符號切換參數（未乘 $dt$ 係數）：
   - 伸腿：$k_p = 1300, k_i = 0.5, k_d = 150000$，限幅 $[-100, 400]\text{ N}$
   - 收腿：$k_p = 1200, k_i = 0.5, k_d = 120000$，限幅 $[-100, 400]\text{ N}$
   - 過坎快收：$k_p = 3000, k_i = 0, k_d = 80000$，限幅 $[-200, 180]\text{ N}$

### 4.5 準靜態擺腿前饋（Swing-Leg Feedforward）

當步兵需要高機動加減速時，質心必須相對接地點前移以平衡慣性力矩（$M g x_{\text{cog}} = M a z_{\text{cog}}$）。ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 第 8 節與 15.2 節) 給出完整線上架構：
1. **準靜態線性增益 + 離線標定表**：$\theta^* = k_l(h) a_{\text{cmd}}$，其中 $k_l(h) = \frac{H_{\text{cog}}(l) M}{g m_{\text{swing}} l} \cdot \text{LUT}(h)$，$\text{LUT}(h) \in \{0.5704, 0.4612, 0.3688, 0.2507\}$ 對應 $h \in \{0.12, 0.18, 0.24, 0.32\}\text{ m}$。
2. **需求滯回閘門**：僅在速度追蹤誤差 $d = |\dot{s}_{\text{cmd}} - \dot{s}|$ 夠大時開啟（上升沿 $0.20\text{ m/s}$ 開門、下降沿 $0.15\text{ m/s}$ 關門），避免巡航微調時多餘擺腿。
3. **腿長排程濾波器與解析微分**：
   $$\theta_{\text{ffd}}(k) = \theta_{\text{ffd}}(k-1) + \frac{\Delta t}{\tau(h)}\left(\operatorname{clamp}(\theta^*, \pm\theta_{\max}) - \theta_{\text{ffd}}(k-1)\right), \quad \dot{\theta}_{\text{ffd}} = \frac{\theta^* - \theta_{\text{ffd}}}{\tau(h)}$$
   時間常數 $\tau(h)$ 隨腿長線性插值由 $0.058\text{ s}$ 增至 $0.200\text{ s}$。**嚴禁對濾波後角度做數值差分當作 $\dot{\theta}_{\text{ref}}$**：因 LQR 腿擺角速度通道阻尼增益高達 $\sim 5.19$，差分雜訊或相位不同步會與擺腿動作直接對抗引發劇烈震盪。

---

## 5. 離地檢測、跳躍/落地與過坎狀態機

### 5.1 輪端支持力估計與離地/觸地檢測

輪腿離地時地面摩擦力 $f_l, f_r = 0$，若仍維持輪速/位移閉環與重力前饋 $F_{\text{ffd}}$，腿會瞬間伸至機械極限並使車體空中翻轉。

1. **經典力學支持力估計**（源自哈工程開源，見 Reborn [17668](https://bbs.robomaster.com/article/17668)、山海 [696393](https://bbs.robomaster.com/article/696393)、ZJU [1946523](https://bbs.robomaster.com/article/1946523)）：
   先透過 $\mathbf{J}^{-T}$ 由關節馬達實測力矩反算出實測虛擬推力 $F_{\text{mea}}$ 與擺矩 $T_{p,\text{mea}}$（**若有機械彈簧須先加回彈簧力矩**），計算腿對輪軸的豎直壓力 $P$：
   $$P = F_{\text{mea}} \cos\theta + \frac{T_{p,\text{mea}} \sin\theta}{L_0}$$
   結合輪子豎直加速度 $\ddot{z}_w$（由機體世界系豎直加速度 $\ddot{z}_M$ 與腿長/擺角二階導數經坐標變換推得）：
   $$\ddot{z}_w = \ddot{z}_M - \ddot{L}_0 \cos\theta + 2\dot{L}_0 \dot{\theta}\sin\theta + L_0 \ddot{\theta}\cos\theta + L_0 \dot{\theta}^2 \sin\theta$$
   $$F_N = P + m_w (g + \ddot{z}_w)$$
   - **離地判據**：Reborn / 山海取 $F_N < 20.0\text{ N}$；ZJU 取 $F_{N,i} < 0.2 F_{N,0}$（$F_{N,0}$ 為單腿靜態承載），且要求連續成立時間**一般模式 $20\text{ ms}$、小陀螺模式放寬至 $100\text{ ms}$**（避免離心載荷轉移造成誤判）。
2. **雙分支觸地檢測**（ZJU [1946523](https://bbs.robomaster.com/article/1946523) 式 93）：
   不使用易誤判的支持力回升，改為兩條並聯判據持續 $10\text{ ms}$：
   - **判據 A（腿伸到位落地壓縮）**：$\dot{l}_i < -0.05\text{ m/s}$
   - **判據 B（空中主動伸腿過程觸地）**：$(l_i < l_{\max} - 0.03) \land (\dot{l}_i^{\text{peak}} > 0.10) \land (\dot{l}_i^{\text{peak}} - \dot{l}_i > 0.15)$（偵測伸展速度自峰值明顯被地面壓制回落）。
3. **輕量化機器學習替代方案（KNN 二分類）**：
   電子科大中山柳幸之 ([22843](https://bbs.robomaster.com/article/22843)) 在 STM32F405RGT6 因逆解運算吃緊（關節控制率掉至 $<300\text{ Hz}$）時，改採 **KNN 最近鄰二分類**，以 8 維直接觀測量 $[\text{pitch}, \dot{\text{pitch}}, \theta, \dot{\theta}, x, \dot{x}, F, T_p]$ 計算距離度量，置信度 $>0.75$ 判定離地，區域賽實現零誤觸發；中石油 SPR ([1884251](https://bbs.robomaster.com/article/1884251)) 亦將 KNN 用於離地與蹭台階檢測。

### 5.2 三層狀態機、異常鎖定與 LQR 增益掩碼調度

ZJU HelloWorld ([1946523](https://bbs.robomaster.com/article/1946523) 第 13 節) 的三層架構徹底解決了多動作搶奪執行器的問題：
- **每拍（1 ms）單向流程**：數據更新 $\rightarrow$ 電源狀態 $\rightarrow$ 檢測更新 $\rightarrow$ **事件生成並凍結** $\rightarrow$ **優先級仲裁**（急停 > 異常鎖定 > 跳躍 > 飛行 > 上台階 > 常規 `Mature`） $\rightarrow$ 原子動作鎖檢查 $\rightarrow$ 執行分支。
- **異常分級滯環計數器**：對可挽救異常集 $A_1$（如 $a_z < 0.1g$、$|\theta_{l,i}| > 55^\circ$、劈叉 $> 60^\circ$、輸出飽和、高重心+大傾角組合）與嚴重異常集 $A_2$ 使用「成立 $+1$、不成立 $-1$」的滯環計數器，實現輕微擾動 $0.2\text{–}0.3\text{ s}$ 升級、劇烈事故 $30\text{–}50\text{ ms}$ 立即切斷或進入 `Recovery`。
- **LQR 10 維增益掩碼調度**：$U = -K [m \odot \operatorname{clamp}(X - X_{\text{ref}})] + U_d$，以逐元素掩碼 $m$（按 $[s, \dot{s}, \phi, \dot{\phi}, \theta_{ll}, \dot{\theta}_{ll}, \theta_{lr}, \dot{\theta}_{lr}, \theta_b, \dot{\theta}_b]$ 排列）切換控制通道：
  - `Mature`（正常平衡）：`[1 1 1 1 1 1 1 1 1 1]`
  - `Flight`（空中調姿）：`[0 0 0 0 1 1 1 1 0 0]`（僅保留腿擺角與角速度；懸空側輪力矩置零，懸空腿恆定下推 $80\text{ N}$ 快速找地）
  - `Jump`（起跳過程）：`[0 0 1 1 1 1 1 1 1 1]`（屏蔽位移速度，保留航向防空中轉體）
  - `Warn`（警告狀態）：`[0 1 0 0 1 1 1 1 1 1]`（保留速度與姿態通道輔助脫困）
  - `Land`（落地緩衝 300 ms）：`[0 1 1 1 1 1 1 1 1 1]`（屏蔽位置漂移）

> [!NOTE]
> 南航金城 Born Of Fire ([1883510](https://bbs.robomaster.com/article/1883510)) 針對偏置並聯腿亦採用「**模式自適應 LQR + 卡腿保護**」：透過單腿桿位置與輪端輸出偏差判斷碰撞後擺卡腿，一旦觸發即主動降輪速、收腿增大正向抓地力、關閉 Yaw 增益防止機構掰斷。

### 5.3 跳躍、飛坡與 5cm 過坎實戰參數

| 動作類型 | 階段拆解與核心控制動作 | 實車關鍵參數與避坑建議 |
| :--- | :--- | :--- |
| **主動跳躍**<br>(ZJU [1946523](https://bbs.robomaster.com/article/1946523), Reborn [17668](https://bbs.robomaster.com/article/17668), 山海 [810688](https://bbs.robomaster.com/article/810688)) | 1. **PreCompress**：壓至最短腿長（$0.10\text{ m}$）並保持完整 LQR，須加超時保護（ZJU: $0.2\text{ s}$）。<br>2. **Jump 起跳**：關節改為**開環力矩**對稱推伸（比閉環 PID 更好控制母線電流防欠壓）。<br>3. **Recovery 空中快收**：輪力矩歸零，腿擺角轉至 $\frac{\pi}{2} - \theta_b$ 保持相對世界豎直，並疊加負重力前饋 $-(m_{\text{leg}}+m_{\text{wheel}})g$ 快速縮腿。<br>4. **Air & Return**：觸地後同步參考值並設跳躍冷卻時間保護電容。 | - ZJU 跳躍力矩：跳坎 $13\text{ N}\cdot\text{m}$、台階 $20\text{ N}\cdot\text{m}$、反飛坡 $30\text{ N}\cdot\text{m}$；$200\text{ ms}$ 內按 $2.5\text{ m/s}$ 收腿至 $0.105\text{ m}$。<br>- ZJU 雙測距跳躍窗口：$d_{\text{up}}(v)=0.58v+0.30$，$d_{\text{low}}(v)=0.40v+0.10$，限 $|\dot{s}| > 1.0\text{ m/s}$ 且雙頭一致 $|d_1-d_2|<0.30\text{ m}$。<br>- Reborn：`k_jump_force=220 N` ($0.2\text{ s}$)，`k_retract_force=-120 N` ($0.1\text{ s}$)。 |
| **5cm 過坎**<br>(ZJU [1946523](https://bbs.robomaster.com/article/1946523)) | 單腿獨立偵測與快速抬腳，不打斷整體行進：<br>主判據 $K_i$: $(|\dot{\theta}_{l,i}| > 2.2\text{ rad/s}) \land (|\ddot{\theta}_{l,i}| > 75\text{ rad/s}^2) \land (|\ddot{p}_{e,i}| > 37\text{ m/s}^2)$；輔判據 $B$: $|\theta_b| > 8^\circ$；消抖 $10\text{ ms}$，同腿冷卻 $800\text{ ms}$。 | - 觸坎後該腿強制覆寫腿長為 $0.13\text{–}0.15\text{ m}$（高壓快收 PID $3000/0/80000$，只減腿自重），輪力矩疊加 $+2.0\text{ N}\cdot\text{m}$ 助爬。<br>- 整車俯仰參考給予 $\pm 2.0^\circ$（依行進方向，限斜率 $120^\circ/\text{s}$）順應下俯；$0.12\text{ s}$ 超時退出。<br>- **操作建議**：以 $15^\circ\text{–}30^\circ$ 斜角、等速或減速過坎成功率最高。 |
| **倒地自救 / 上台階**<br>(ZJU [1946523](https://bbs.robomaster.com/article/1946523), 交龍 [803691](https://bbs.robomaster.com/article/803691)) | **串聯腿自救**：判斷原始 IMU $a_z > 0.4g$ 是否朝上 $\rightarrow$ `TurnOver`（兩腿同步伸長掃掠翻身，遇 UWB 支架卡死 $|\dot{\alpha}_i|<35^\circ/\text{s}$ 滿 $600\text{ ms}$ 反轉方向） $\rightarrow$ `YawFront`（雲台歸正） $\rightarrow$ `Swing`（卡死時縮至 $0.11\text{ m}$ 上翻脫困） $\rightarrow$ `DrawBack`（縮至 $0.10\text{ m}$ 站起）。 | **上台階（Onestep）**：後擺預備角 $1.45\text{ rad}$ 搭配 $0.23\text{ m}$ 中長腿頂上台階，隨後快速以 $270^\circ/\text{s}$ 轉至豎直並 $1.8\text{ m/s}$ 收腿至 $0.10\text{ m}$ 讓輪子滾上台階。 |

---

## 6. 小陀螺與高速轉向解耦及離心力補償

平衡步兵的小陀螺與高速轉彎最大的殺手是**橫向離心力引發的內側輪卸載與外側翻車**，以及旋轉對 IMU 與質心帶來的耦合擾動：

1. **高速轉向 / 小陀螺側翻邊界與功率聯動縮放**（ZJU [1946523](https://bbs.robomaster.com/article/1946523) 第 13.13 節）：
   - 令內側輪支持力 $N_{\text{in}} = \frac{Mg}{2} - \frac{M v \omega H_{\text{cog}}}{W} \ge \frac{M}{2} k g$（取安全係數 $k=0.5$，即允許內側輪卸載至靜載一半），直接反解出 $(v\omega)$ 乘積硬上限：
     $$(v\omega)_{\text{raw}} = \frac{g W (1 - k)}{2 H_{\text{cog}}}$$
   - 扣除偏航角加速度在縱向質心偏置 $\bar{x}_{\text{cog}}$ 產生的額外傾覆力矩，乘以模型誤差餘量 $0.75$，並在平均腿擺角超過 $25^\circ$ 後線性降額（至 $50^\circ$ 收緊到 $0.2$ 倍），最後再以雙腿實測載荷轉移率 $\text{LTR} = \frac{F_{N,l} - F_{N,r}}{F_{N,l} + F_{N,r}}$（$>0.75$ 介入）進行兜底縮放。
   - **超限縮放分配**：小陀螺模式只縮放平移速度（$v_{\text{scale}} = \text{ratio}, \omega_{\text{scale}} = 1$）維持高速自旋；跟隨/分離模式採指數分配 $v_{\text{scale}} = \text{ratio}^{0.7}, \omega_{\text{scale}} = \text{ratio}^{0.3}$，將絕大多數降額壓在平移上以維持轉向手感。
2. **離心載荷轉移前饋與主動降高**：
   - ZJU ([1946523](https://bbs.robomaster.com/article/1946523) 式 154, 161)：高速轉向（$|\omega_z| > 3.0\text{ rad/s}$ 或 $\dot{s} > 2.0\text{ m/s}$）時主動降高 $\Delta h_{\text{turn}} = 0.01 |\dot{\phi}\dot{s}|$ 降低重心；同時在虛擬腿推力上疊加反號離心載荷轉移前饋：
     $$\Delta F_{\text{rot}, i} = \operatorname{clamp}\!\left(s_i \frac{\left(\frac{m_b}{2} + 0.5 m_{\text{leg}}\right) h_i}{W} \dot{\phi} \dot{s},\; -35,\; +35\right)\text{ N} \quad (s_L=-1,\; s_R=+1)$$
     對抗離心力使外側輪承重增加、內側輪卸載引發的 Roll 傾側。
3. **小陀螺轉向雙環 LQR 與質心對中**：
   - 山海 ([696393](https://bbs.robomaster.com/article/696393)) 將單環 Yaw PD 改為雙環 LQR（外環角度 $K_1=4.4721$、內環角速度 $K_2=6.3246$），並對外環輸出施加受 $v\omega$ 與啟動功率峰值約束的 $w_{\text{Limit}}$。
   - **IMU 桿臂補償**：當底盤 IMU 未與整車瞬時旋轉中心/質心重合，或雲台旋轉導致質心相對底盤 IMU 週期性變化時，小陀螺會使 IMU 量到巨大的向心加速度 $\boldsymbol{\omega}\times(\boldsymbol{\omega}\times\mathbf{d})$，直接污染速度卡爾曼濾波器（詳見 `02_mpc_wbc_state_est.md` 第 4 節）。
   - **模式切換無跳變**：Depart / Follow / Gyro 切換時，必須統一處理絕對航向（IMU 展開角）與相對航向（Yaw 編碼器角）基準，避免基準瞬間跳變引發 LQR 抽搐翻車。

---

## 7. 實車從零調試順序清單（Best Practice）

綜合港大 HerKules ([54291](https://bbs.robomaster.com/article/54291))、南航金城 ([1883510](https://bbs.robomaster.com/article/1883510)) 與山海 ([696393](https://bbs.robomaster.com/article/696393)) 的踩坑總結，建議嚴格依照以下順序逐層解鎖：

1. **硬體與通訊驗收**：完成關節馬達（DM8009 / A1 / HT04）零點校準；核對 C 板/DM-02 的 IMU 安裝方向與三軸極性；規劃 CAN 匯流排負載（如 4 關節拆兩條 CAN 或獨立 485 雙 DMA，避免信箱堵塞）。
2. **全觀測器極性檢查**：在車架懸空狀態下手動擺動車身與關節，利用波形圖驗證 $\theta_b, \dot{\theta}_b, L_0, \dot{L}_0, \theta_l, \dot{\theta}_l, \dot{s}_{\text{wheel}}$ 與 VMC 正負號完全符合建模右手系。
3. **「小板凳」固定腿長僅輪轂平衡**：暫時鎖死關節馬達在最短腿長（僅輸出 $T_{wl}, T_{wr}$），驗證輪向 LQR 增益極性與加減速阻尼方向正確。
4. **定腿長站立 + 腿長 PD**：加入固定腿長下的 $\theta_l, \dot{\theta}_l$ 與重力前饋 $F_{\text{ffd}}$，驗證雙腿在無劈叉狀況下能穩定站立與抗輕推。
5. **防劈叉 PD 與速度卡爾曼融合**：解鎖防劈叉 PD 與 2/3 階 KF 速度估計，驗證過小彈丸不打滑、靜止不漂移（必要時加入慢速 $\theta_{\text{trim}}$ 配平）。
6. **變腿長 $K(L_0)$ / `poly33` 與 Roll 調平**：切換至多項式線上插值增益，依序解鎖伸/收腿長控制、$\tan\gamma$ 橫滾補償與斜坡/單邊橋測試。
7. **離地保護與高機動功能**：最後才開啟支持力估計與 `Flight` 掩碼、小陀螺抗側翻縮放、5cm 過坎檢測與主動跳躍狀態機（切忌一次全開，否則發散極難定位根因）。
