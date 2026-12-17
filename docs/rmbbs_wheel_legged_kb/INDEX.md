# RoboMaster 輪腿機器人控制與調車知識庫總索引（RMbbs Wheel-Legged KB）

> 本知識庫由雙 `Hydrogen` Swarm 代理自 RoboMaster 社區（`bbs.robomaster.com`）與高校戰隊開源倉庫以低記憶體直連提取並彙整，涵蓋**經典控制（VMC / LQR / MPC / LESO / 卡爾曼融合）**與**強化學習（RL / Sim2Real / PRBS-ISID / 實車 Bring-Up）**全流程，留作本專案 **MC02 輪腿步兵（17 連桿完整模型：`4× 準直驅髖 + 2× M3508 驅動輪 + DM-J4310 同步帶 Yaw + HTDW-4438 四連桿 Pitch + 250N / 0N 氣彈簧`）** 後續調車、系統辨識與控制架構設計參考。

---

## 一、核心技術手冊總覽

| 手冊 | 檔案與規模 | 定位與適用場景 | 核心涵蓋內容 |
| :--- | :--- | :--- | :--- |
| **01. 經典控制基石** | [01_classic_vmc_lqr.md](01_classic_vmc_lqr.md)<br>（275 行 / 37,658 B） | **傳統底盤平衡與基礎調車** | • 對稱五連桿 / 偏置並聯腿 / 相似串聯腿構型比較與機械限位要點<br>• VMC 正逆運動學、雅可比 $J^T$ 力矩映射與氣彈簧補償<br>• 6 狀態 / 10 狀態 LQR 建模、$K(L_0)$ 多項式擬合與實測 $Q/R$ 參數<br>• 重力／質心偏移／防劈叉／Roll 調平／擺腿前饋補償<br>• 離地檢測、跳躍／過坎狀態機與小陀螺解耦、離心力補償 |
| **02. 進階控制與狀態估計** | [02_mpc_wbc_state_est.md](02_mpc_wbc_state_est.md)<br>（208 行 / 26,348 B） | **動態擾動抑制、速度融合與抗打滑** | • 100 Hz `qpOASES` 腿長-Roll 耦合線性 MPC vs. 單片機解析增量 MPC<br>• 1 kHz LESO 動態總擾動觀測器（山東理工齊奇方案）<br>• WBC 任務分層與 STM32 vs. Linux 上位機算力權衡<br>• 底盤速度融合（KF / EKF）與 IMU 桿臂旋轉／離心補償<br>• 三判據打滑檢測、動態偽卡爾曼自適應 $Q/R$ 與底盤功率控制聯動 |
| **03. RL、SysID 與 Sim2Real** | [03_rl_sim2real_and_tuning.md](03_rl_sim2real_and_tuning.md)<br>（240 行 / 35,662 B） | **RL 策略設計、閉鏈物理與系統辨識** | • 復旦星云 EGA（多策略切換 + CubeAI）vs. 華南虎（單策略 End-to-End）架構對照<br>• 觀測空間、動作空間、獎勵函數、課程與對稱增強設計（含反輔助外力退火陷阱）<br>• `≥ 500 Hz` 閉鏈步長、`spatial` tendon 氣彈簧與 MuJoCo 雙支路翻轉避坑<br>• 華南虎懸空 Real2Sim 辨識 + 北科大 Reborn 三階段 PRBS-ISID（含 `DM4310` 力矩標度檢查）<br>• 20 ms 延遲隨機化、`M3508` 轉矩-轉速外包絡與港科 RLS 功率截斷 |
| **04. 實車 Bring-Up 與排錯速查** | [TUNING_CHEATSHEET.md](TUNING_CHEATSHEET.md)<br>（135 行 / 21,775 B） | **現場調車 SOP 與異常現場排查** | • Phase 0 上電前機械預檢（連桿背隙、`DM-J4310` 同步帶記號線、`HTDW-4438` 四連桿、`250N` 氣彈簧與 SSR 超電）<br>• Phase 1 龍門架懸空四項必檢（極性、雙基準歸零、力矩與劈叉限幅、1 週期看門狗）<br>• Phase 2 懸空軌跡回放與三階段 PRBS-ISID 標準採集流程<br>• Phase 3 落地遞進四步測試（零指令站立 $\rightarrow$ 低速 $\rightarrow$ 腿高 $\rightarrow$ 衝坡小陀螺）<br>• 八大實車故障排查矩陣（腿部高頻抖動、機體俯仰震盪、`4438` 背隙、`4310` 打滑、輪端飛車、劈叉不對稱、欠壓超功、剛度失配） |

---

## 二、原始提取檔案與驗證範圍

所有手冊論點、公式與實測參數均經腳本驗證來自下列已存檔之離線快取與開源代碼庫（不含未驗證臆測）：

| 目錄 / 檔案 | 內容清單（已核對） |
| :--- | :--- |
| [seed_urls.json](seed_urls.json) | 驗證過可 SSR 直抓（含 `__NUXT__` 全文）的 RMbbs 種子列表：19 篇經典控制／狀態估計、2 篇 RL 核心文與 2 個專欄索引。 |
| [raw_classic/](raw_classic/) | • [articles_extracted.json](raw_classic/articles_extracted.json)：**34 篇** RMbbs 經典控制／結構／電控文章（另存 34 份 `article_*.md`）<br>• [attachments_extracted/](raw_classic/attachments_extracted/)：自文章附件提取之 **12 份**戰隊開源技術報告（`.pdf.txt`）與 C/MATLAB 源碼<br>• [repos_extracted/](raw_classic/repos_extracted/)：**5 套**提取之開源倉庫（`HKUAstar_Balance-Model-2026`、`JerryGong0911_RM2024_Reborn_LegWheel_Chassis`、`Particlela_WBR_simulation`、`Ultra-Mann_MATLAB-CODE`、`zpclyn_Mas_Balance_Control`） |
| [raw_rl/](raw_rl/) | • [articles_extracted.json](raw_rl/articles_extracted.json)：**33 篇** RMbbs 文章全文結構化快取（含 31 份數字 ID 原文 `.txt`）<br>• **8 份**關聯 GitHub / Gitee README（復旦訓練/部署、華南虎訓練/部署、ClearLab、COD、`swDescribe`、Reborn ISID）<br>• [repos/](raw_rl/repos/)：**13 份**核心配置、執行器、`M3508` 約束、C++ 部署與系統辨識關鍵檔案 |

---

## 三、建議調車與研發閱讀順序

1. **準備上實車或上龍門架調試前（必讀）**
   - 先依 [TUNING_CHEATSHEET.md](TUNING_CHEATSHEET.md) 的 **Phase 0 $\rightarrow$ Phase 1** 完成機械預緊、`DM-J4310` 同步帶張緊對位線、`HTDW-4438` 全行程檢查、IMU／四髖／兩輪符號驗證與看門狗測試。
   - 若出現懸空抖動、俯仰震盪或劈叉，直接對照 [TUNING_CHEATSHEET.md §二](TUNING_CHEATSHEET.md#二實車異常排查矩陣troubleshooting-matrix) 快速定位根因。
2. **搭建傳統底盤控制（作為保底控制器或與 RL 對照驗證）**
   - 按 [01_classic_vmc_lqr.md](01_classic_vmc_lqr.md) 建立 VMC 雅可比與分段 $K(L_0)$ LQR 控制器，並實作質心偏移／重力／防劈叉／Roll 調平前饋。
   - 若要提升下台階抗翻滾能力與冰面／彈丸打滑穩定性，進一步整合 [02_mpc_wbc_state_est.md](02_mpc_wbc_state_est.md) 的 100 Hz 腿長-Roll MPC、1 kHz LESO、IMU 桿臂補償與三判據卡爾曼自適應融合。
3. **訓練新版 17 連桿 `v3` RL 策略與 Real2Sim 對齊**
   - 先閱讀 [../../recovery/urdf_reexport/motor_torque_and_dof_guide.md](../../recovery/urdf_reexport/motor_torque_and_dof_guide.md) 確認 `recovery_0N_v3.xml` / `recovery_250N_v3.xml` 的 `nq=23, nv=22, nu=10`、四連桿 Pitch 傳動比 $r_D \approx -0.6333$ 與 `250N` 氣彈簧手動維持規則。
   - 依 [03_rl_sim2real_and_tuning.md](03_rl_sim2real_and_tuning.md) 與 [TUNING_CHEATSHEET.md §Phase 2](TUNING_CHEATSHEET.md#phase-2real2sim-系統辨識測試流程sysid-protocol) 進行懸空腿部軌跡辨識（更新 `armature / damping / frictionloss` 與 `20 ms` 延遲模型）及雲台三階段 PRBS-ISID，最後才在落地前展開 Phase 3 測試。
