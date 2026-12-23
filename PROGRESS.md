# 项目进展与交接文档（PROGRESS.md）

> 新对话接手入口：请先读 [AGENTS.md](AGENTS.md)，再读本文件，即可直接从「当前状态」继续推进。

## 当前状态快照

- **2026-12-22 Stage 4 / 方案 B Phase 2 · ACT v4 Colab 训练与双 100 题四轮评测完成（Gate B 真机域暴涨至 `99/100 = 99.0%` 含 Zero-GT EdgeSAM `99/100`；Gate A 旧硬舵机 S4 为 `88/100` GT / `85/100` EdgeSAM，待用户拍板直接下载验真机或调配比重训双过 90%）**：
  - **Colab 第 4 步实测成绩单（`replan=32`，模型归档已导出至 Google Drive `MyDrive/robot_arm/outputs/act_so101_vprompt_v4/act_v4_pretrained_model.tar.gz`, `182.2 MB`，待下载至 `logs/act_so101_vprompt_v4/`）**：
    - **Gate B（真机域 100 题压测 `seeds 5000..5099`：`40×55 mm` 紫瓶 + 实测 `P=24` 柔度/死区 + `table_z` 抬高 + 暗腕摄 `-8` + 白臂木桌）**：
      - **GT 掩码**：**`99/100 (99.0%)`**（较 ACT v3 `65/100` 暴涨 **`+34.0%`**）——`wide_40x55` **`50/50 (100.0%)`**、`wide_varied` **`30/30 (100.0%)`**、`multi_shape` `19/20 (95.0%)`；分区：右 `33/34 (97.1%)`、中 **`33/33 (100.0%)`**、左 **`33/33 (100.0%)`**；
      - **Zero-GT EdgeSAM**：**`99/100 (99.0%)`**（零掉点！）——`wide_40x55` **`50/50 (100.0%)`**、`wide_varied` `29/30 (96.7%)`、`multi_shape` **`20/20 (100.0%)`**；分区：右 **`34/34 (100.0%)`**、中 **`33/33 (100.0%)`**、左 **`32/33 (97.0%)`**。
    - **Gate A（旧冻结 100 题 S4 `seeds 2000..2099`，Menagerie `kp=998.22` 超硬舵机 + `table_z=0` + 黄臂 ArUco 垫）**：
      - **GT 掩码**：`88/100 (88.0%)`（Seen `69/80 = 86.2%`、Unseen `19/20 = 95.0%`：`teal_bottle 10/10`、`red_cube 13/14`、`green_block 12/13`、`orange_capsule 12/13`、`purple_block 9/10`、`earbuds_case 12/14`、`yellow_eraser 11/13`、`blue_cylinder 9/13 = 69.2%`）；
      - **Zero-GT EdgeSAM**：`85/100 (85.0%)`（Seen `66/80 = 82.5%`、Unseen `19/20 = 95.0%`；`blue_cylinder 9/13`、`earbuds_case 10/14`、`yellow_eraser 10/13`）。
  - **Gate A 低于 90% 的清晰归因**：`act_v4.py` 采样配比过度倾向真机软舵机域（75% `P=24` 重力前馈 + 65% 白臂木桌 + 75% 宽圆柱），导致「超硬 `kp=998` + `table_z=0` + 窄 `32×44 mm` 蓝柱」样本占比过低，将重力前馈高 Z 动作用于 12 倍硬度的仿真舵机时对最扁物（`yellow_eraser`/`earbuds_case`）与窄柱产生悬停偏高；真机对应的 Gate B 自身已达 **`99/100`** 满分线。待用户决定：**选项 1**（零额外 CU，下载 `act_v4_pretrained_model.tar.gz` 立即做真机左/中/右实测，Gate A 保留 ACT v3 `97/100` 基线）或 **选项 2**（调优配比至 `45%/55%` 重训一轮，追求单权重双 100 题全 ≥90%）。

- **2026-12-21 Stage 4 / 方案 B Phase 2 · ACT v4 真机域对齐模块、100 题 Gate-B 真机宽瓶压测基线与一键 Colab 采集/训练/双 100 题验收包已全部就绪（77/77 全绿，根目录 0 改动）**：
  - **已确认事实**：重新插拔后 USB 5-4 / COM5 → WSL2 `/dev/ttyACM0`。Windows 双摄桥前摄 2（180°、-7），腕摄 1（0°、-8，之前 -7 有过曝），腕摄偏移 [14,12]。接手只读诊断六轴力矩已开、Home 最大臂关节误差 0.91°，未重复回位。旧空桌与现视角差 180°，重拍后连续 10 个不同帧空桌均为 0 检出。
  - **四角重标定刚体核查**：用户实测标定垫宽边 190 mm，排除打印缩放。新四角 FK 宽边 180.3 / 170.5 mm，P2/P3 倾角 5.57° / 7.67°，腕转约 14°。与 190×110 mm 标称刚体对齐后四角 XY 残差为 P0 5.60 mm（ΔY=-5.58）、P1 4.92 mm（ΔY=+4.05）、P2 10.62 mm（ΔY=+10.51）、P3 9.17 mm（ΔY=-8.99），近侧 P2/P3 内缩最大；平面最大 Z 残差 0.12 mm（`table_z` 均值 +6.20 mm，范围 +2.43 ~ +10.37 mm）和相机重投影误差 1.044 px 不能证明 XY 尺度合格。注意 12-20 抓取录像 `step=32` 悬停时 TCP 已达 `Y=-2.7 cm`（距瓶心 `-2.3 cm` 仅 4 mm），`-1.8 cm` 横向漂移发生在 `step=32→64` 腕摄视觉伺服阶段。
  - **视觉预检**：新增 180° 方向防错、只读模式互斥、缺标拒绝改抓其他物体，干跑复用实抓的检测框、开度换算与首帧撤回自校正，输出实测力矩、投影与掩码质心。每区 3 帧，前摄均为唯一 purple，估计 XY（mm）右 (293,-53)、中 (228,-2)、左 (215,92)。Home 腕摄 320×240 投影到掩码质心的距离右 14.8–14.9 px，中 45.7–49.2 px，左区 3 帧因位于 Home 腕摄视锥左后侧均出视野（悬停后可入视野）。
  - **空载采样与离线拟合**：三次低速 Home→悬停→Home（`logs/real_telemetry/real_steps_20261221_{015354_air_right,015403_air_center,015413_air_left}.jsonl`，118/144/174 步，臂 P=24、夹爪 12%、≤1.5°/步、实测 ~13.6 Hz，0 地板干预）。各稳定悬停 10 帧均值 ΔXYZ（mm，实测减上一条 safe_cmd）右 (-5.19,+2.66,-7.18)、中 (-4.18,-1.40,-6.74)、左 (-3.50,-3.08,-7.56）。[fit_tracking.py](rua_arm/fit_tracking.py) 拟合前四轴柔度、静摩擦死区及一阶时间常数（`shoulder_lift/elbow_flex/wrist_flex` 柔度 `3.47/3.29/3.98 °/Nm`，死区 `0.49°–1.10°`，`τ=43–62 ms`），433 时刻整轨留出 3D FK 回放 RMSE 从 `8.841 mm` 降至 **`1.304 mm`**（P95 `2.195 mm`）。
  - **宽瓶与真机域定量归因 + 100 题 Gate-B 官方基线**：
    1. 单点探针（`logs/real_telemetry/cylinder_probe.json`，`X=240 mm, Y=-60/0/+60 mm`，无干扰物，假设质量 35 g）：4 组专家各 `30/30`；ACT v3 9 题对照：`32×44 mm` 原跟踪 GT `9/9`、拟合跟踪 GT `8/9`；`40×55 mm` 原跟踪 GT `7/9`（右 `3/3`、中 `2/3`、左 `1/3`）、拟合跟踪 GT `8/9`、EdgeSAM `8/9`（共 165 次）。
    2. 全工作区 100 题 **Gate-B 真机宽瓶压测集**（`seeds 5000..5099`，`logs/act_so101_vprompt_v3/gate_b_stress_gt_100.json`，白臂木桌无垫 + 实测 `P=24` 跟踪柔度/死区去重 `kp_scale=1.0` + `table_z ∈ [+2.5, +10] mm` + `--wrist-exposure -8` 暗腕摄顶盖低对比）：**ACT v3（GT 掩码）总分 `65/100 (65.0%)`**——其中**已训常规 6 类形状 `multi_shape` 拿满 `20/20 (100.0%)`**，而 **`40×55 mm` 实测紫瓶 `wide_40x55` 仅 `32/50 (64.0%)`**、**多尺度宽瓶 `wide_varied`（`36–46×46–62 mm`）仅 `13/30 (43.3%)`**（合计 80 题宽瓶仅 **`45/80 = 56.2%`**；分区域右 `67.6%` > 中 `66.7%` > 左 `60.6%`），同时核实 `so101.xml` 默认 `kp=998.22` 比真机 `P=24` 硬约 12 倍且旧专家未做实测柔度重力前馈。
  - **Phase 2 已落地（[act_v4.py](rua_arm/act_v4.py) + [colab_act_v4.ipynb](rua_arm/colab_act_v4.ipynb)，根目录 0 修改）**：
    1. `ActV4SimEnv` 动态注入 `28–48×24–64 mm` 独立采样多尺度圆柱/瓶体（覆盖 `40×55 mm` 并解耦单目直径/高度歧义，退出时无损恢复全局目录）、实测 `P=24` 四轴柔度/死区/一阶滞后（`25%` 低柔度兼容 Gate-A + `75%` `P=24` 真机域）、`table_z ∈ [-4, +11] mm` 桌高扰动及顶盖低对比光照/腕摄曝光 LUT DR；
    2. `v4_sag_compensated_cmd` 补齐重力矩 + 静摩擦死区平滑前馈（70 集全扰动专家 `69/70 = 98.6%`，`yellow_eraser 10/10`；2 进程 `spawn` 采集 8 集 `LeRobotDataset` H.264 编码与 PyAV 回读 `8/8 = 100%`；五阶段条带图见 `frames/act_v4_expert_filmstrip.jpg`）；
    3. [real_backend.py](rua_arm/real_backend.py) 新增 `resolve_default_policy_dir()`（`logs/act_so101_vprompt_v4/pretrained_model` 到位后自动优先加载 ACT v4，否则回退 v3）；
    4. 已生成净室上传包 `datasets/act_v4_code_bundle.tar.gz`（**`6.58 MiB`**, 33 文件含 19 个 STL 网格, `sha256=ebc42c6b0811be747439919a2909978877bbb95981296969f82761bae72baca3`）与一键 Colab 笔记本 [colab_act_v4.ipynb](rua_arm/colab_act_v4.ipynb)（纯 Python 实时流式输出替代 `%%bash`、设 `video_files_size_in_mb=2` 消除 `O(N²)` MP4 重复拼接、规避主进程前置 EGL 死锁并每 5 集刷新进度；Colab NVIDIA EGL 自动采完 640 集并缓存 Drive → 训练 ACT v4 → **Gate-A 原冻结 100 题 S4 + Gate-B 100 题真机宽瓶压测集 GT 与 Zero-GT EdgeSAM 四项 `≥90.0%` 准入校验** → 导出 `act_v4_pretrained_model.tar.gz` → 自动断连省 CU）；全仓 **`77/77` 测试全通**（[test_rua.py](rua_arm/test_rua.py) 56/56 + [test_sim.py](test_sim.py) 16/16 + [test_calibrate.py](test_calibrate.py) 5/5）+ `agent_loop.py --smoke-sim` PASS。
  - **下一步行动**：将 `datasets/act_v4_code_bundle.tar.gz` 上传至 Google Drive `MyDrive/robot_arm/`，在 Colab Pro（L4 或 A100）一键运行 `rua_arm/colab_act_v4.ipynb`；待双 100 题（Gate A & Gate B）全部 `≥90%` 后取回 `act_v4_pretrained_model.tar.gz` 解压至 `logs/act_so101_vprompt_v4/`，回迁真机做右/中/左多位置抓取验收。

- **2026-12-21 Stage 4 真机回迁三方取证审计完成，用户拍板「方案 B 根治路线」，Phase 1 `rua_arm/` 控制/感知底座与逐步黑盒遥测已落地（67/67 全绿，根目录 0 改动）**：
  - **真机首测现象与 A/B 对照**：前摄对齐 12-06 机位、完成 4/4 ArUco 重标定与 Colab `Qwen3-VL-8B` 鉴权隧道联调（VLM 选点 100% 命中紫瓶，`1.65–2.78 s`、`0` 错），但 RUA v2 与未改一行的 12-06 原版 `run_real_act.py` A/B 对照均在 `step=64` 出现 `-1.5 ~ -2.0 cm` 偏夹滑脱（`floor_clamps=15–17`）。用户实测紫色圆柱体精确尺寸为 **直径 `4.0 cm (40 mm)` × 高 `5.5 cm (55 mm)`**。
  - **Codex #1 + Codex #2 + Antigravity 三路独立只读取证结论（全部离线复现印证）**：
    1. **主因 1（横向 `-1.45 ~ -2.0 cm` `-Y` 偏航）**：腕摄左偏夹爪 `+5.2 cm`，单目高度 `+Z` 与横向 `-Y` 投影共轴；`40×55 mm` 紫瓶超出 ACT v3 训练最大圆柱（`32×44 mm` / `30×48 mm`），在中左区（`Y = 0 ~ -2.7 cm`）近垂直俯拍顶盖且 `--wrist-exposure -8` 偏暗时顶盖/侧壁明暗梯度坍缩 2–6 倍，像素贴图反事实实验证明掩码内部像素 100% 触发 ACT 将其误判为 `2.3–3.0 cm` 矮物（而 12-06 三连胜均在 `Y = -5 ~ -7.5 cm` 右侧大斜角强明暗甜点区）。
    2. **主因 2（前向 `-7.5 ~ -8.8 mm` 缺口与闭爪推迟）**：遍历 ACT v3 全部 `600` 集 `65,905` 帧训练数据，实机空中 `step=32` 持续负跟踪误差 `ΔX = -7.5 mm, ΔZ = -7.7 mm` 在训练集中出现次数为 **`0/600`（完全分布外）**；叠加实机夹爪跨度 `128.97°` vs 仿真 `110.0°` 使 `step=63` 少闭合 ~`10%`。
    3. **主因 3（近桌闭爪前伸锁死）**：`table_calibration.local.json` 中 `P2/P3` 斜触（`tilt = 11.3°–11.5°`）压缩 FK 宽边至 `179.1 / 167.15 mm`（标称 `190 mm`）并抬高 `-Y` 侧 `table_z = +7.0 ~ +10.8 mm`；单动爪闭弧下探 `-4.8 mm` 触发 `safe_filter_action` 冻结前伸（`+20 mm` 前伸仅动 `0.2 mm` 而夹爪闭至 `0%`），且旧版先 IK 抬高再 `4.5°` 限速会破坏笛卡尔耦合重新跌入冻结分支。
  - **已确认根治方案（方案 B）与 Phase 1 已落地修复（仅改 `rua_arm/`，根目录旧代码 0 修改）**：
    1. [real_backend.py](rua_arm/real_backend.py)：① **先逐关节限速/超前约束，再在限速盒内做单步 Z 抬高 IK 与闭爪同步门控**（彻底根除 Codex #1 复现的前伸锁死）+ 笛卡尔工作区 XY 硬边界；② 实机 `128.97°` ↔ 策略 `110.0°` 夹爪物理张角双向对齐；③ `on_runtime_stop` 冻结五臂关节同时**保留夹紧状态夹爪扭矩不丢件**（未上电 `stop` 绝不误开力矩），`on_runtime_enable` 保留到位 Home 抗下垂目标；④ 非 Home 姿态 3D FK 连杆/阴影投影遮罩（消除机械臂自身伪标记 `2,3,5`，且不覆盖首轮 `real_rua_som_preview.jpg`）+ 首轮干净 SoM `box_xyxy` 传入 EdgeSAM（防双色瓶半截分割）+ 推迟 `wrist_recalibrated` 至 `step=32` 悬停；⑤ 空抓早退（`step≈75–86`）与零循环阻塞逐步黑盒遥测（`logs/real_telemetry/real_steps_*.jsonl` & `latest_steps.jsonl`）。
    2. [runtime.py](rua_arm/runtime.py) & [agent_loop.py](rua_arm/agent_loop.py)：接入 `on_runtime_enable` / `on_runtime_stop`、`prompt_box_for_pixel`、`map_policy_state`、重规划后下发前二次 `is_fenced()` 校验、基于真实 `last_commanded_gripper_pct` 的抓持判定与 `held_steps>=3` 实测姿态锁定，`SimRobotBackend` 仿真路径逐位零改动。
    3. **全量回归通过**：[test_rua.py](rua_arm/test_rua.py) **46/46**（含 `TestStage4RealBackend` 10/10）+ [test_sim.py](test_sim.py) **16/16** + [test_calibrate.py](test_calibrate.py) **5/5** = **67/67 全通**，`agent_loop.py --smoke-sim` PASS，临时 `frames/diag_*` 已清理。
- **2026-12-20 RUA v2 (`high_som_v3` + `sort_ctrl_v2`) Colab GPU 真实开源 VLM 冻结 `100+100` 全量双达标收官（Pick S4 `97/100` + Color Sorting `94/100` / 逐物 `97.67%`，双项远超 `≥90%` 线，全程 938 请求 `0` API 错、零 API 账单）**：
  - **Colab GPU `Qwen/Qwen3-VL-8B-Instruct`（`high_som_v3` + `sort_ctrl_v2` + `hybrid_act_skill`，零 API 费用）最终冻结 `100+100` 官方验收成绩**：
    - **Gate 2（隔离开发集 `10+10`）**：Dev Pick S4 (`1000..1009`) **`10/10 (100.0%)`**、Dev Color Sorting (`dev_000..009`, `hlv3_sc2`) **`10/10 (100.0%)`**（`infra_errs=0`）。
    - **冻结 100 题 Pick S4（`seeds 2000..2099`，`eval_pick_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_hybrid.json`，`run_id=pick-7010c6a6ec`）**：**`97/100 (97.0%)`**（**160 步内同为 `97.0%`**，**已见 `78/80 (97.5%)`**、**未见 `19/20 (95.0%)`**，8 类逐物与 ACT v3 GT 掩码上限零掉点逐题追平；`p50=3.27 s / 102.5 步`、`p95=4.13 s / 127.1 步`、`201` 请求总输入 `46,620 tokens`、`0` 错）。
    - **冻结 100 场 Color Sorting `eval`（`seeds 4000..4099`，`eval_sort_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_sc2_hybrid.json`，`run_id=sort-eval-9038a054`，`sorting_controller_version=sort_ctrl_v2`，`suite_sha256=f6c92d4a...`）**：**`100/100` 完整跑满**（`not_run=0`、`0` API/传输错），**整场全对 `94/100 (94.0%)`**（较旧版 `69/100` 暴涨 **`+25.0%`**、较 v1 `0/41` 跃升 `+94%`，首 22 场 `22/22`、末 20 场 `20/20`）、**逐物准确率 `97.67%`**（较 `83.50%` 提升 `+14.17%`，零 `0.00` 整场崩盘）；`p50=17.38 s / 503.0 步`（较 `679.0` 步降 `25.9%`）、`p95=33.57 s / 987.6 步`（`step_budget_exhausted` 由 `14` 场清零至 **`0` 场**）、`737` 请求总输入仅 `202,858 tokens`（~`2.03k tok/场`）、`total_recovery_attempts` 由 `342` 压至 `146`（`-57.3%`）；仅 6 场失利（`physical_failure=5`：`eval_022/025/037/040/073` 均获 `0.50–0.67` 逐物分 + `max_requests_exhausted=1`：`eval_079` `acc=0.67`）。
    - **零过拟合验证**：全程未触碰冻结 `eval`，`dev_000..049`（`46/50 = 92%`）→ 独立盲测 `dev_050..099`（`46/50 = 92%`）→ 冻结 `eval_000..099` 真实 8B VLM（**`94/100 = 94.0%`**）呈现完美泛化。
  - **四阶段 Codex #1 (`codex`) ↔ Codex #2 (`codex_2`) 交叉审查与实现摘要**（根目录 0 改动、物体级 0 GT 泄漏；注：空桌标定沿用既有 `visual_prompt_bridge.py:build_sim_empty_table_calibration` 调用 `table_surface_z()` 拟合空桌 `plane_abc` 的基线边界，真机对应 `calibrate.py --table` 物理触桌标定）：
    1. **零 GT `InitialPrompt.box_xyxy` + 空抓早退（`agent_loop.py`）**：Sorting 模式下（由原始 RGB 是否检测到色区严格门控，Pick S4 `1000..1009` 1,021 步关节命令哈希 100% 逐帧不变）复用 SoM RGB 检测框传给 EdgeSAM，消除绿块与相邻绿垫合并（37 个绿块最大质心偏移由 >4 px 降至 `0.66 px`，6 场原失败首抓 `0/6 → 6/6`）；高位连续 6 帧空闭提前结束空抓（开发集 50/50 次触发零误截断）。
    2. **世界轴对齐低扭转放置（`agent_loop.py`）**：基于感知 FK 与 `jaw_axis_xy` 迭代求解与世界 X/Y 对齐的最小腕角转动解，并完整核验悬停/接触/张爪/抬升 IK 与工作区净空（红块轴偏角由 `36.58° → 2.67°`，49 个配对首放由 `36/49 → 44/49`）。
    3. **零 GT 自标定视差比轮廓验收（`perception.py`）**：按目标色区颜色过滤，用 36 方向完整轮廓 vs 亮顶面反推免高度视差比 `λ`，计算真实底面中心与连续有符号越界量 `signed_overhang_mm`（49 帧配对：`MAE 4.06 → 1.78 mm`、`P95 7.66 → 3.43 mm`、蓝柱 X 系统偏差 `-5.39 → +1.07 mm`、误重试率 `50.0% → 2.8%`），并与 `prepare()` 已放过滤完全联动（含目标区干净边界缓存与遮挡置信门控）。
    4. **短轴 38% 张口重抓 + 阻尼补偿 + 肩轴极坐标偏置 + 掉件/白误检修复**：顶面 PCA 短轴 + 38% 预张口将绿块强制配对重抓由 `5/14 → 14/14 (100%)`；阻尼重试补偿 `0.25 / ±8 mm` 消除过冲；按肩轴 `(38.8353, 0)` 做 Polar 跨区偏置传递（`dev_000..049` 较 Cartesian 额外 +3 场至 `46/50`）；修复未发现色区误隐藏、空爪 Home `uncertain` 误判、裸桌白高亮误检、搬运丢件（含 `move_pose` 与零落地视觉复核）及剩余物体步数预留；新增 `SORTING_CONTROLLER_VERSION="sort_ctrl_v2"` 与 Notebook `hlv3_sc2` 文件名隔离，防止 Colab 静默复用旧 `69/100` 断点（同时保留 Pick S4 `hlv3` `97/100` 断点兼容）。
  - **本地零 GT 纯提示词客户端全量 `dev` 验证（`high_level + hybrid_act_skill`，S4 全扰动，`max_steps=1200`，`max_requests=14`；非 Colab 真实 VLM 分数）**：
    - `dev_000..049`（50 场）：由基线 `40/50 (80.0%)`（最终全对 `38/50`、逐物 `89.6%`、误重试 `47/72`、均耗 `717.5` 步）跃升至 **`46/50 (92.0%)`**（最终全对 **`46/50`**、逐物 **`96.0%`**、误重试 **`7/20`**、均耗 **`530.6`** 步）；
    - `dev_050..099`（**50 场独立未见盲测，全程 `--use-http`**）：**`46/50 (92.0%)`**（最终全对 **`46/50`**、逐物 **`120/125 = 96.0%`**、双物 **`25/25 = 100%`**、三物 `21/25 = 84%`、误重试 `7/23`、均耗 `551.3` 步、`0` 传输错）；合计 100 场 `dev` **`92/100 (92.0%)` / 逐物 `240/250 (96.0%)`**；
    - M1–M6 审阅修复后复测：`dev_000..009`（Gate 2 开发集，`--use-http`）**`9/10 (90.0%)`**，`dev_050..059` `8/10` 零回归；Pick S4 `1000..1009` 保持 **`10/10 (100.0%)`** 且与旧包 1,021 步关节命令逐帧一致；
    - **全量本地回归与净室打包**：[test_rua.py](rua_arm/test_rua.py) **36/36** + 根目录基线 **21/21** = **57/57 全通**，`sorting_env.py` 校验与 `--smoke-sim` PASS，[colab_rua_vlm.ipynb](rua_arm/colab_rua_vlm.ipynb) 6/6 编译通过；新净室包位于 `logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz`（`188.98 MiB`, 43 文件, `sha256=4ec446e96d328aaa39e6018839b40d1766d92ac1275141b4168635cb63f8a7c9`）与 `_light.tar.gz`（`6.673 MiB`, 37 文件, `sha256=81b43dcefc34bcdf55acca900224c12934f434d5f47f83be33f9f324046aed04`），根目录业务 Python 0 修改。
- **2026-12-20 `rua_arm` RUA v2 (`high_som_v3` 旧版控制器) 首个 Colab GPU 真实开源 VLM 冻结 `100+100` 全量验收基线（Pick S4 `97/100` 追平 GT 上限达标；Color Sorting `69/100` / 逐物 `83.5%`；全程 `0` API 错）**：
  - **Colab GPU `Qwen/Qwen3-VL-8B-Instruct`（`high_som_v3` + `hybrid_act_skill`，零 API 账单）Gate 2 与冻结 `100+100` 全量实测**：
    - **Gate 2（隔离开发集 `10+10`）**：Pick S4 (`1000..1009`) **`10/10 (100.0%)`**、Color Sorting (`dev_000..009`) **`8/10 (80.0%)`**（`infra_errs=0`，与本地 Oracle-ID 上限完全一致）。
    - **冻结 100 题 Pick S4（`seeds 2000..2099`，`eval_pick_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_hybrid.json`，`run_id=pick-7010c6a6ec`）**：**`97/100 (97.0%)`**（**160 步内同为 `97/100 = 97.0%`**，**已见 `78/80 (97.5%)`**、**未见 `19/20 (95.0%)`**，`not_run=0`、`0` API/传输错）——**8 类逐物与 ACT v3 GT 掩码基线（`97/100`）零掉点逐题完全追平**（`red_cube 14/14`、`blue_cylinder 13/13`、`green_block 13/13`、`orange_capsule 13/13`、`teal_bottle [未见] 10/10`、`earbuds_case 13/14`、`yellow_eraser 12/13`、`purple_block [未见] 9/10`；仅 `ep=63/78/94` 物理/步数失败）；`p50=3.27 s / 102.5 步`、`p95=4.13 s / 127.1 步`、`201` 请求（均 `2.01` 轮/集）、总输入仅 `46,620 tokens`（`466 tok/集`），**远超 `≥90%` 仿真量化验收线**（较 v1 `2/100` 跃升 `+95%`）。
    - **冻结 100 场 Color Sorting `eval`（`seeds 4000..4099`，`eval_sort_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_hybrid.json`，`run_id=sort-eval-0027f6d4`，`suite_sha256=f6c92d4a...`）**：**`100/100` 完整跑满**（`not_run=0`、`0` API/传输错），**整场全对 `69/100 (69.0%)`**、**逐物准确率 `83.50%`**（`act_skill_invocations=327`、`p50=15.75 s / 679 步`、`p95=33.09 s / 1200 步`、`805` 请求总输入仅 `222,919 tokens` ~2.23k tok/场，较 v1 `0/41` 彻底打通）；31 场失利构成为 `physical_failure=16`、`step_budget_exhausted(1200)=14`（含 `eval_001` 结束时三物已全落区 `acc=1.00` 但步数耗尽）、`max_requests_exhausted=1`（诚实记录：Sorting 尚未达 `≥90%` 整场线）。
  - **Colab T4 `Qwen/Qwen3-VL-4B-Instruct` Gate 2 对照**：Dev Pick S4 (`1000..1009`) **`10/10 (100.0%)`**（全 2 轮、`8.88 s/集`、`463 tok/集`），Dev Color Sorting (`3000..3009`) **`7/10 (70.0%)` / 逐物 `86.67%`**（`0` 错）。
  - **本地验证基线**：[test_rua.py](rua_arm/test_rua.py) 27/27 + 根目录基线 21/21 = **48/48 全通**，`--smoke-sim` PASS，Notebook 6/6 编译通过；净室包位于 `logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz`（`188.97 MiB`, `sha256=ddc8537b...`）与 `_light.tar.gz`（`6.66 MiB`, `sha256=08273be7...`），根目录业务 Python 0 修改。
- **既有 ACT 基线最终状态（2026-12-06 历史记录）**：Sim-First · 零遥操作路线 A **Stage 1 → Stage 4 全阶段正式闭环收官！** 已在物理白臂 SO-ARM101 + 双普通 USB RGB 摄像头 + 无独显笔记本 CPU 上，以 **0 遥操作、0 真机训练数据、0 仿真真值掩码**，实测跑通 **纯自然语言（Gemini Robotics-ER 2）→ 跨视角 EdgeSAM → Visual-Prompted ACT v3 → 真机抓起并自动轻放归位** 全链路。
- **Stage 4 真机实测收官战绩（2026-12-06，物理白色 SO-ARM101，本机 CPU）**：
  - **硬件与光学对齐根因突破**：
    1. 修复 Windows `CAP_DSHOW` 带宽协商顺序（先 `WIDTH/HEIGHT/FPS=20` 再设 `FOURCC=MJPG`）+ 黑屏自动重连看门狗，USB 2.0 集线器带宽从 `36.9 MB/s` 降至 `14.3 MB/s`，连续 >19,000 帧 `20 fps` 零黑屏；
    2. 全新完成关节标定（`so101_f.json`）、桌面 ArUco 标定（`table_calibration.local.json`，重投影 `1.084 px`）与夹爪空闭标定（`gripper_empty_pct=1.09`）；
    3. 定位并解决三大 Sim-to-Real 实机鸿沟：(a) [visual_prompt_bridge.py](visual_prompt_bridge.py) 8 点环形回退 + 边界索引保护与白爪过滤；(b) [run_real_act.py](run_real_act.py) `prev_cmd` 限速消除 `P=16` 重力滞后饿死、臂关节刚度调至 `P=24`（重力下垂从 `4.4°` 降至 `0.4°`）、夹爪安全加固（`P=28 / Max_Torque=680 / Overload=55`）；(c) 真机与仿真腕部逐像素叠加实测出 3D 打印相机座 `(-14, -12) px` 光轴偏置，在 `config.json` 持久化 `"wrist_align_shift_320": [14, 12]` 彻底消除 ~2 cm 水平偏移。
  - **真机实测结果（同一套仿真蒸馏 ACT v3 权重，零真机微调）**：
    - 实机调试摸底：白色光面耳机盒（Run 2）精准跨夹并提离桌面 `2.3 cm`（因裸 PLA 爪面低摩擦 + 初始 `P=16` 滑脱，直接定位出光轴对齐与夹爪刚度两项根因）；
    - **对齐加固后连续 3/3 (100%) 真机抓举成功（训练集从未见过的真实紫色圆柱）**：
      1. **中心位置**（`real_act_purple3.mp4`）：对准误差 `3 mm`，稳举 **`4.2 cm`**、夹爪开度锁定 `28.0%` 持续 60+ 步，CPU 桥接 `1,003 ms`；
      2. **右侧大偏角泛化**（`Y = -7.0 cm`，`real_act_mp1.mp4`）：一发跨夹并高举 **`5.6 cm`**（`28.5%` 稳持），自动轻放回 Home；
      3. **全链路自然语言 + 无 A4 垫裸木桌 + 双物体同桌干扰**（`--mode gemini --task "Pick up the purple bottle."`，紧邻白色耳机盒仅 `2 cm`，`real_act_gemini_e2e_purple.mp4`）：Gemini 单次调用精准区分干扰物、EdgeSAM 仅锁目标、`step=125` 触发 `Grasp verified HELD (tcp_z = 5.4 cm, aperture = 28.3%, 6/6)`，全程无需 A4 纸垫与人工像素输入。
- **Stage 3b 零 GT 掩码 + 真实自然语言全量验收实测（2026-12-06，本机无独显 CPU Ryzen 7 5700U，同一套 ACT v3 权重 `replan=32`，完全禁用仿真器 `render_target_mask`）**：
  - **创新模块 [visual_prompt_bridge.py](visual_prompt_bridge.py)**：前摄 EdgeSAM-3x ONNX（`sam_norm`，14×14 px 小物体平均 IoU `0.883`）→ 空桌 ArUco 标定 + `TablePinholeModel` 视差校正反投 3D 桌面坐标（全套 S4 误差仅 `4.2 mm`）→ `SO101Kinematics` 正运动学刚体投影至腕部（误差 `0.0017 mm`）→ 广角桶形畸变边缘容差 + 色相不变阴影容忍外观锚定 + 夹爪排斥保护 + 全 3D 物体掩码优选（`mask[2]` IoU `0.97–0.98`）→ 悬停在线 3D 手眼自校正（吸收 `±2°` 关节零偏）+ 前摄 0.1 ms 帧差缓存。
  - **真实自然语言端到端（纯英文指令 → `gemini-robotics-er-2-preview` → EdgeSAM 跨视角 → ACT v3，0 GT 点 + 0 GT 掩码）**：
    - **标准 S4 全 8 类 16 题（`stage3b_gemini_s4_16.json`，`act_v3_stage3b_gemini_s4_demo.mp4`）**：**`16/16 (100.0%)`**（160 步内 `100%`，6 类已见 `12/12` + 2 类未见 `purple_block / teal_bottle 4/4`，`79–123` 步、抬升 `5.5–6.8 cm`；Gemini 单次定位均耗 `5.47 s`，每任务仅调用 1 次）。
    - **真机外观孪生（白臂 + 浅木桌 + `z=0.43m` + 无垫 + `3 mm` 标定误差，`act_v3_stage3b_gemini_realrig_demo.mp4`）**：连续 **`5/5 (100.0%)`** 通过（`earbuds_case / red_cube / blue_cylinder / yellow_eraser / green_block`，`96–107` 步、抬升 `5.6–6.5 cm`），第 6 题触达该新密钥的 Free Tier 每日 20 次上限（`429 RESOURCE_EXHAUSTED`）。**合计所有已执行的真实自然语言闭环测试 `21/21 (100.0%)` 全胜**（新密钥已写入 `.env`；WSL2 需透传 Windows 代理 `WSLENV=HTTP_PROXY:HTTPS_PROXY:ALL_PROXY:NO_PROXY`）。
  - **标准冻结 100 题 S4（`--mask-source edgesam --point-jitter-px 4.0`，零 GT 掩码）**：**`97/100 (97.0%)`**（160 步内同为 `97.0%`，前 60 题连续全对，全部成功 `78–123` 步、抬升 `5.62–6.84 cm`；**已见 `78/80 (97.5%)`**、**未见 `19/20 (95.0%)`**，8 类全员 ≥90%，**与仿真真值掩码相比 0.0% 掉点**；本机 CPU 桥接 `910.2 ms` + ACT `184.7 ms` = **`1,094.8 ms` < `1,600 ms` 动作块窗口**）。产物：`stage3b_edgesam_s4_100.json`、`act_v3_stage3b_edgesam_demo.mp4`（已抽帧肉眼核验）。
  - **真机外观孪生 100 题 S4（白臂 + 浅木桌 + `z=0.43m` + 无 ArUco 垫 + `3.0 mm` 空桌标定误差 + `±4.0 px` 点击噪声 + 零 GT 掩码）**：**`98/100 (98.0%)`**（160 步内同为 `98.0%`，全部成功 `79–121` 步、抬升 `4.96–6.83 cm`；**已见 `79/80 (98.8%)`**、**未见 `19/20 (95.0%)`**，6/8 类 100% 满分含白臂木桌下的白色耳机盒 `14/14 = 100%`；CPU 桥接 `840.8 ms` + ACT `181.2 ms` = **`1,022.0 ms` < `1,600 ms` 窗口**）。产物：`stage3b_edgesam_realrig_100.json`、`act_v3_stage3b_realrig_demo.mp4`（已抽帧肉眼核验）。
- **v3 ACT Stage 3a 策略基线实测（2026-12-06，本机 CPU，同一套 40k 步 G4 权重 `logs/act_so101_vprompt_v3/pretrained_model/`）**：
  - **关键归因与零重训突破**：逐步 trace 与 32 步动作块 X 光排查实锤，Colab 首测 `replan=8`（67%）与 `replan=6`（55%）掉分的唯一根因是**短重规划步长过早打断了悬停稳态/夹紧稳态**（模型已在预测块第 9–24 步规划好下抓与抬升，但每 6–8 步强行重规划导致滞留循环）。将执行步长匹配为与训练 `chunk_size=32` 一致的整阶段重规划后，**零重训直接跃升 +30%**：
    - `replan=6`：`55/100 (55.0%)` | `replan=8`：`67/100 (67.0%)`
    - `replan=24`：**`95/100 (95.0%)`**（已见 76/80，未见 19/20，CPU `147.5 ms/块`）
    - `replan=28`：**`96/100 (96.0%)`**（已见 77/80，未见 19/20，CPU `146.5 ms/块`）
    - **`replan=32`（主验收口径）**：**`97/100 (97.0%)`**（160 步内同为 **`97.0%`**，全部 97 次成功在 `78–124` 步 / `3.9–6.2 s` 内完成、抬升 `5.30–7.10 cm`；**已见物 `78/80 (97.5%)`**，**未见物 `19/20 (95.0%)`**；CPU **`165.66 ms/块`**，整 100 题仅 `253 s`）。
  - **逐物体（冻结 100 题 S4，`replan=32`，8 类全员 ≥90%）**：`red_cube 14/14 (100%)`、`blue_cylinder 13/13 (100%)`、`green_block 13/13 (100%)`、`orange_capsule 13/13 (100%)`、`teal_bottle [未见] 10/10 (100%)`、`earbuds_case 13/14 (92.9%)`、`yellow_eraser 12/13 (92.3%)`、`purple_block [未见] 9/10 (90.0%)`。
  - **三组 100 题 Sim-to-Real 极限压测（本机 CPU，`replan=32`）**：
    1. **真机外观孪生（白色 PLA 机械臂 + 浅木纹桌 + 真实 `z=0.43m` 前摄机位 + 无 ArUco 垫 + S4 物理恶化）**：**`98/100 (98.0%)`**（已见 79/80 = 98.8%，未见 19/20 = 95.0%，6 类 100%）。
    2. **粗糙噪声掩码（±5px 膨胀腐蚀 + 多边形粗糙化，模拟真实 SAM 分割误差）**：**`97/100 (97.0%)`**（已见 78/80，未见 19/20，零衰减）。
    3. **全部叠加极限压测（白臂 + 木桌 + `z=0.43m` + 无垫 + 噪声 + 用旋转外接框替代像素精确掩码）**：**`95/100 (95.0%)`**（已见 78/80 = 97.5%，未见 17/20 = 85.0%）。
  - **损失曲线核验**：`loss_history.jsonl`（200 点）显示 G4 `batch=64, 40k 步` 平滑收敛至 `l1_loss = 0.032, kld_loss = 0.000`。
- **清醒边界（工程诚实）**：Stage 1 → Stage 4 全链路已于仿真（2×100 题零 GT `97%/98%` + Gemini `21/21`）与真机（对齐后 `3/3` 连胜含裸木桌自然语言多物抓取）全部实测贯通；当前 Gemini 密钥为 Free Tier（`20` 次/日，超额需等次日或切换 `--mode point` 离线演示）；裸 PLA 爪尖抓镜面圆弧光面物体（如 AirPods 盒）时静摩擦偏低，建议贴一小段防滑胶带。
- **历史基线对照**：Stage 1 4A（50 题 S4）`48.0%` → SmolVLA v1（100 题 S4）`71.0%` → SmolVLA v2（100 题 S4）`76.0%`（CPU `13,990 ms/块`）→ ACT v3 Stage 3a GT 掩码（100 题 S4）`97.0%` → ACT v3 Stage 3b 零 GT 掩码 EdgeSAM（100 题 S4 / 真机孪生）`97.0% / 98.0%` → **Stage 4 SO-ARM101 真机对齐后实测 `3/3 (100%)`（含纯自然语言 + 裸木桌 + 双物干扰）**。

## 已确认事实（本轮核查与基线约束）

- **RUA 新资源/工作流约束（2026-12-15/18）**：三个 Google AI Pro 账号各 200 Colab CU（名义 600 CU，实际余额未登录核验）；`.env` 已配置三密钥 `GEMINI_API_KEYS`（Key #1/#3 实测为 `v1beta` Free Tier `5 RPM / 20 RPD`，Key #2 为 AI Studio 预付项目并已触发 `402` 预付耗尽），主线已全面转向零 API 账单的 Colab Pro 开源 VLM 方案 B。用户已确认仿真冻结三区颜色分类布局（[sorting_suite.json](rua_arm/sorting_suite.json)）。T3 多 agent 分工已实跑四轮：A1 主协调 + A2/A3 / Codex #1 & #2（`gpt-6.3-astra`）并行研发 + CodeBuddy（**仅用 `minimax-m4` 或 `deepseek-v4.1-flash`**）四轮独立对抗审查。
- **RUA v2 本地与前期实测结果**：全套纯 Python typed-job 引擎、零 GT SoM 感知器与闭环代理完整通过 **48/48 回归**（[test_rua.py](rua_arm/test_rua.py) 27/27 + [test_sim.py](test_sim.py) 16/16 + [test_calibrate.py](test_calibrate.py) 5/5）。RUA v2 本机 WSL2 Oracle-ID 物理上限（`high_level + hybrid_act_skill`，零 GT 进引擎/感知）：Pick S4 30 题（20 已见 + 10 未见）**`30/30 (100.0%)`**，Color Sorting `dev` 30 场 **`24/30 (80.0%)` / 逐物 `89.44%`**（审阅修复后 HTTP 抽检 `dev_000..009` 为 **`8/10 (80.0%)` / 逐物 `93.33%`**）。前期 RUA v1 Colab T4 首跑（`Qwen3-VL-4B` + `low_level` + `geometric_only`）跑完 Pick 100/100（2/100）+ Sorting 41 场（0/41，上下文溢出），已据此完成 RUA v2 架构重铸。根目录既有业务代码 0 修改。
- **动作空间与最优重规划步长**：20 Hz 绝对关节位置 + 夹爪开度；ACT v3 配置 `chunk_size=32`（1.6 s）匹配 `replan_steps=32`（`eval_sim_policy.py` 与 `train_colab.ipynb` 默认值已同步更新为 `32`），恰好对应每阶段 1 次视觉重规划（Home→悬停→腕部对准+下抓→闭合+举起，全抓仅需 3–4 次推理）；配合 EdgeSAM-3x ONNX 跨视角桥接单周期 `1.00–1.09 s`，在 1.6 s 窗口内留有充足余量。
- **冻结 100 题评测口径完全不变**：`seeds 2000..2099`、80 已见 + 20 未见（`purple_block`/`teal_bottle`）、S4 扰动、抬升 ≥4.0 cm 且连续接触稳持 6 帧；Stage 3a/3b 产物与最终权重统一归档于 `logs/act_so101_vprompt_v3/`，旧 SmolVLA 中间权重/调试日志与一次性截图已清理（释放 `1.36 GB`），全部代表性对比图与真机演示视频保留于 `frames/`。
- **测试回归全通**：[test_sim.py](test_sim.py)（16/16 通过，含真机标定缩放、`prev_cmd` 防重力滞后与桌高软限位安全测试）+ [test_calibrate.py](test_calibrate.py)（5/5 通过）= **21/21 全部通过**。

## 待确认项

- **方案 B 根治路线真机标定与遥测采样（当前主线：单物抓取）**：
  - 用户已确认走「方案 B 根治路线」，并给出紫色圆柱体实测尺寸：**直径 `40 mm` × 高 `55 mm`**；
  - 已重新透传、完成一次四点触桌并采集 3 条空载遥测。待核对尺度与定位，并评估空载模型在低位及负载下的适用范围；
  - 单物抓取全桌面（左/中/右）跑稳后，再启动第二阶段真机两区分类（光桌面 vs 白 A4 纸，采用静态标定四边形区域而非 CIELAB 差分）。

## 下一步行动

- **Phase 1b（真机垂直重标定 + 3 条黑盒遥测采样）**：
  1. 保持当前已验证的双摄方向与曝光。若改变机位或方向，复核与标定图及空桌图的一致性。
  2. 先核对标定垫几何、触点与跨视角投影，再决定如何修正 XY 尺度（目标宽边 `190 ± 5 mm`）。`calibrate.py --verify` 会驱动真机，需标定垫在位并先告知动作范围。
  3. 已按用户确认改为三条空载遥测。未授权接触动作，不把空载结果计为真机抓取验收。
- **Phase 2（MuJoCo 补齐四大真机域鸿沟 → Colab Pro 重训 ACT v4 → 双 100 题过线回迁真机）**：
  1. [已完成] 三条空载遥测拟合四轴 `P=24` 重力柔度/死区模型（整轨留出 RMSE `1.304 mm`），并测出 ACT v3 在 100 题 Gate-B 真机宽瓶压测集（`seeds 5000..5099`）基线为 **`65/100 (65.0%)`**（常规形状 `20/20 = 100%` vs 宽瓶 `45/80 = 56.2%`）。
  2. [已完成] 在 `rua_arm/` 落地非侵入式 [act_v4.py](rua_arm/act_v4.py) 与一键 Colab 笔记本 [colab_act_v4.ipynb](rua_arm/colab_act_v4.ipynb)，生成轻量净室上传包 `datasets/act_v4_code_bundle.tar.gz`（`6.58 MiB`, `sha256=ebc42c6b0811be747439919a2909978877bbb95981296969f82761bae72baca3`），全仓 `77/77` 测试全绿。
  3. [下一步] 上传 `datasets/act_v4_code_bundle.tar.gz` 至 Google Drive `MyDrive/robot_arm/`，在 Colab Pro（L4/A100）运行 [colab_act_v4.ipynb](rua_arm/colab_act_v4.ipynb)（Colab NVIDIA EGL ~5 分钟自动生成并备份 640 集 `so101_vprompt_act_v4` → 训练 ACT v4 → Gate-A 原冻结 100 题 S4 与 Gate-B 100 题真机宽瓶压测集 GT/EdgeSAM 全项 `≥90%` 达标后导出 `act_v4_pretrained_model.tar.gz` → 解压至 `logs/act_so101_vprompt_v4/` 回真机右/中/左多位置验收）。
- **日常既有 ACT 基线演示**：`python run_real_act.py --mode point --px U V --auto-release`（根目录驱动未改动）。
- **工作汇报交付**：已同步生成图文精简版 Word 汇报文档 [SO-ARM101_项目技术汇报.docx](SO-ARM101_项目技术汇报.docx)。

**v3 上传包 SHA-256（归档）**：`137f8abbeab9bc0235b0b782644c967cac4e4c72bb653ad78b933033f81e016b`（权重在 `logs/act_so101_vprompt_v3/pretrained_model/`）。

---

## 文件索引

```text
D:\robot_arm\
├── AGENTS.md                   # 协作规则、Sim-First 路线 A 边界与工程原则
├── PROGRESS.md                 # 本文件：唯一进度真相源与新对话交接入口
├── README.md                   # 完整终端启动、标定、真机演示与仿真复现手册
├── media/                      # 公开演示（MP4 / GIF）：RUA 抓取与分拣、VLM + ACT 自然语言抓取、ACT 中心抓取
├── rua_arm/                    # RUA v2：纯Python typed-job引擎/HTTP server、零GT SoM感知、颜色分区仿真、VLM约束解码闭环、Stage 4真机后端与ACT v4域对齐（56/56）
│   ├── README.md               # 路线定型证据、RUA v2架构、实测对照数据与方案B复现命令
│   ├── protocol.py             # Pydantic v2 typed-job契约（含ToolMode/SceneMarkModel）、观察白名单与预算追踪器
│   ├── perception.py           # 零GT原始RGB Set-of-Mark物体/色区检测、放置偏移估计与顶面亮区PCA抓取角估计（~4.3 ms CPU）
│   ├── runtime.py              # 非特权MuJoCo后端(EGL actor/空桌标定/逆投影)、typed-job引擎、safe_rehome_backend、SQLite账本、HTTP server/client
│   ├── real_backend.py         # Stage 4 真机RUA v2后端(SO101Arm+DualCameraRig)、真实木桌CIELAB SoM检测、只读干跑与单物抓取CLI（自动优先加载ACT v4）
│   ├── fit_tracking.py         # 三条空载轨迹的四轴等效跟踪模型拟合及 MuJoCo 整轨留出验证
│   ├── act_v4.py               # 方案B Phase 2：多尺度宽瓶/P24柔度死区/桌高/曝光DR仿真环境、补偿专家采集、100题Gate-B压测集与净室打包器
│   ├── colab_act_v4.ipynb      # 方案B Phase 2：Colab Pro一键自动采集640集+ACT v4训练+双100题（Gate A & Gate B）GT/EdgeSAM准入验收笔记本
│   ├── sorting_env.py          # 非侵入式SO101SortingEnv、3D->2D投影轮廓/无接触/0.5s稳态评分与套件校验器
│   ├── sorting_suite.json      # 冻结分类套件（dev 3000..3099 + eval 4000..4099，含SHA-256哈希）
│   ├── agent_loop.py           # RUA v2高层SoM约束解码(structured_outputs.choice)与低层双模式闭环、ACT v3隔离技能、在线偏置重试与断点续跑评测器
│   ├── test_rua.py             # Stage 1–4、RUA v2与ACT v4全量单元与集成测试（56/56通过）
│   ├── preflight.py            # 本机环境/双RGB预检与Colab净室打包工具（--pack-colab-bundle [--include-act]）
│   └── colab_rua_vlm.ipynb     # RUA v2一体化Colab Pro评测与Stage 4真机鉴权隧道Notebook（vLLM+Gate 1/2+Drive断点+Cell 7隧道）
├── SO-ARM101_项目技术汇报.docx   # 图文精简版全流程工作汇报（Word）
├── run_real_act.py             # Stage 4 真机闭环抓取主程序（Gemini / 点选 / 干跑 / 自动轻放）
├── sim_env.py                  # Stage 1–4 统一 MuJoCo SO-101 数字孪生 + 1:1 腕部特写 + 白臂/色彩/相机 DR
├── eval_4a_sim.py              # Stage 1 4A 250 次消融尸检脚本（基线对比：S4 = 48.0%）
├── collect_sim_data.py         # Stage 2 Hover-First 腕部优先专家 + 原生 LeRobot 0.7 三路 H.264 数据工厂
├── eval_sim_policy.py          # Stage 3a/3b 通用 100 题评测器（支持 GT 与零 GT EdgeSAM 跨视角/Gemini/真机孪生）
├── visual_prompt_bridge.py     # Stage 3b/4 运动学桥接跨视角实时分割（EdgeSAM-3x ONNX CPU + FK 投影 + 3D 自校正）
├── train_colab.ipynb           # Stage 3 v3 ACT 训练（持久化 loss 日志 + 100 题双 replan 评测）
├── test_sim.py                 # 仿真/DR/Hover-First/评测/跨视角桥接/真机安全回归测试（16/16 通过）
├── datasets/                   # [gitignored] v3 ACT 正式 600 集数据与 Colab 上传包（已清理旧 v1/v2）
│   ├── so101_vprompt_act_v3/   # v3：600 集、65,905 帧（224×224），含 provenance/summary/audit
│   └── act_v3_colab_bundle.tar.gz    # 当前 v3 ACT 上传包，168.03 MiB，含 19 个官方 STL 与哈希清单
├── logs/                       # [gitignored] 最终 ACT v3 权重、仿真验收结果与 SmolVLA/4A 历史基线 JSON/MP4
├── frames/                     # [gitignored] 精选保留的各阶段对比图、光轴标定图与真机成功视频
├── assets/
│   ├── so101_new_calib.urdf    # 官方 SO-ARM101 URDF（TheRobotStudio, Apache-2.0）
│   ├── so101_mjcf/             # 官方 MuJoCo Menagerie SO-101 MJCF 与凸分解 STL（STL 已 gitignore）
│   ├── calibration_mat_A4.pdf  # 可打印 A4 ArUco 标定垫
│   └── NOTICE.md               # 开源资产许可声明
├── cameras.py                  # [真机保留] 双 USB 摄像头采集 + Windows HTTP 桥
├── kinematics.py               # [共用] 纯 numpy SO-101 正逆解（与 MJCF 误差 0.0032 mm）+ IPPE 视差模型
├── arm.py                      # [真机基线/Stage 1 被测] LeRobot 0.7 安全执行层与 4A 原语
├── calibrate.py                # [真机保留] A4 ArUco 标定 + 验准 + 空爪/腕部锚点标定
├── test_calibrate.py           # 离线单元测试（5/5 通过）
├── agent.py                    # [System 2 基线] Gemini Robotics-ER 2 视觉慢脑
├── .env                        # 本机 API Key（gitignored；当前 Gemini 预付额度已耗尽）
└── .gitignore                  # 排除缓存、API Key、本机标定、大网格 STL、数据集、帧与日志
```

> 注：WSL2 内对应路径为 `/mnt/d/robot_arm`；虚拟环境位于 `~/.venvs/robot_arm`。

---

## 已确认事实（本机实测 + 用户确认）

- **用户已确认的路线决策（2026-12-02）**：
  1. 正式转向 **Sim-First · 路线 A**（WSL2 + MuJoCo 仿真先行 + AutoDL 云端 GPU 按需训练）。
  2. Stage 2 任务先专攻 **任意多物精准抓起并稳定举起（Pick）**，System 1 直接上 **`lerobot/smolvla_base` (450M)**。
  3. 保留现有真机 4A 代码作基线参照与 Stage 4 回迁底层驱动。
- **WSL2 仿真与 LeRobot 0.7 实测细节**：
  - 环境 `~/.venvs/robot_arm`：`Python 3.12.16` + `mujoco 4.1.0` + `lerobot 0.7.0` + `pyav 15.1.0` + `opencv 5.1.0` + `numpy 2.2.6` + `torch 2.15.0+cpu`。
  - MuJoCo 4.1 避坑实录：(a) 离屏默认 `offsamples=4`（4× MSAA）会在 Mesa/EGL 分割渲染边缘混色导致 `geom_id` 串色，设 `<quality offsamples="0"/>` 彻底根除；(b) Linux 下 EGL 初始化后再 `fork` 会触发 D3D12 `EGL_BAD_ALLOC`，多进程必须使用 `mp.get_context("spawn")`；(c) `lerobot 0.7.0` 中 `batch_encoding_size > 1` 存在上游 `NoneType` Bug，改用 `streaming_encoding=True, batch_encoding_size=1` + H.264 有损压缩且零临时 PNG；v2 另设 `encoder_queue_maxsize=0` 防止丢帧。
  - `lerobot/smolvla_base` 实测原生槽位为 3 路 `256×256` RGB（`camera1/2/3`）+ `observation.state (6,)` + `action (6,)`；即使设 `empty_cameras=1` 仍会对空图跑 SigLIP，因此直接将 `camera3` 喂入 **2× 腕部指尖特写（`make_wrist_zoom`）**，零额外硬件与算力开销，显著放大近距对准像素信号。
- **真机硬件事实（保留待 Stage 4 回迁）**：
  - 单台 SO-ARM101 从臂（无 Leader、无深度相机，`so101_f.json` 已标定，CH343 经 `usbipd-win 5.3.0` 透传 `/dev/ttyACM0`）+ 官方双 USB 普通 RGB 摄像头（Windows HTTP 桥 `127.0.0.1:8765`，实测 `640×480 @ 20–23 fps`，与本数据集 `20 Hz` 帧率完全对齐）。

---

## Sim-First 路线 A 四阶段推进清单

- [x] **Stage 1：MuJoCo 仿真底座与 4A 定量尸检**
  - [x] 更新 `AGENTS.md` 转向 Sim-First 路线 A；WSL2 安装并实测 `mujoco 4.1.0` + EGL 硬件加速渲染
  - [x] 接入官方 Menagerie `robotstudio_so101`（FK 与 URDF 误差 `0.0032 mm`），建成 [sim_env.py](sim_env.py)
  - [x] 运行 [eval_4a_sim.py](eval_4a_sim.py) 完成 5 组消融 × 50 冻结题（250 次真实物理仿真）尸检：`S0 94%` / `S3 90%` / `S1 60%` / `S2 58%` / `S4 48%`（XY 误差飙至 `16.0 / 28.6 mm`）
- [x] **Stage 2：零遥操作自动数据工厂（特权专家 → 原生 LeRobot 0.7 三路 SmolVLA 数据集）**
  - [x] 升级 [sim_env.py](sim_env.py)：电光洋红视觉提示渲染 + Mask DR + 2× 腕部特写 + 2 类保留未见物（`purple_block`/`teal_bottle`）+ 独立半分辨率分割渲染器（零 MSAA 串色）
  - [x] 实现 [collect_sim_data.py](collect_sim_data.py) 特权专家（全套 S4+DR 60/60 = 100% 冒烟；全量 360/364 = **98.9%**，74.7% 含 `1.2–3.4 cm` 偏移恢复轨迹）
  - [x] 本地免费采集并审计通过 **360 集（38,907 帧 @ 20 Hz）** LeRobot 0.7 数据集，打包单文件 `datasets/autodl_smolvla_bundle.tar.gz`（`118 MB`）
  - [x] 历史 AutoDL 启动方案已由现行 `train_colab.ipynb` 替代；100 题评测脚本为 `eval_smolvla_sim.py`
- [x] **Stage 3：Colab Pro Visual-Prompted ACT 训练、100 题零 GT 掩码验收与真实自然语言端到端闭环（目标 ≥90%）**
  - [x] v1/v2 SmolVLA 历史基线归档：v1 `71/100`、v2 `76/100`（L4 ~8h/轮、本机 CPU `13.99 s/块` 无法真机实时闭环，长条物 65.1% 卡死在腕角对齐与腕部特写裁切）
  - [x] v3 ACT 本地就绪：切为 LeRobot 0.7 原生 ACT（ResNet-18, 51.6M，本机 CPU `165.8 ms/块`）、Hover-First 全角度 `±90°` 专家、1:1 无右切 `make_wrist_zoom`、去中心大白点、白臂/物体色彩/桌面/相机高度 DR、600 集采集与 1,800 抽样全量审计通过、168.03 MiB Colab 包净室端到端验通
  - [x] **System 1（ACT v3）冻结 100 题 ≥90% 验收正式通过**：`replan=32` 拿下 **`97/100 (97.0%)`**（已见 97.5%、未见 95.0%、8 类全员 ≥90%、本机 CPU `165.7 ms/块`），三组 100 题 Sim-to-Real 极限压测（白臂木桌无垫 `z=0.43m` / 噪声掩码 / 叠加旋转框）分别达 **`98% / 97% / 95%`**
  - [x] **Stage 3b 零 GT 掩码跨视角分割 + 真实 Gemini 自然语言闭环正式通过**：落地 [visual_prompt_bridge.py](visual_prompt_bridge.py)（EdgeSAM-3x ONNX CPU + 空桌 3D 视差反投 + FK 腕部跨视角投影 + 色相不变阴影容忍 + 悬停 3D 自校正），完全禁用 `render_target_mask` 在标准 S4 100 题拿下 **`97/100 (97.0%)`**、在白臂浅木桌无垫 `z=0.43m` + `3 mm` 标定误差真机孪生 100 题拿下 **`98/100 (98.0%)`**（端到端 CPU `1.02–1.09 s < 1.60 s` 窗口）；接入新密钥实测真实自然语言 `gemini-robotics-er-2-preview` 在标准 S4 全 8 类 16 题拿下 **`16/16 (100.0%)`** + 真机孪生前 **`5/5 (100.0%)`**（合计 **`21/21 = 100%`**，随后触达 Free Tier 20 RPD 日限）
- [x] **Stage 4：最小代价 Sim-to-Real 真机回迁（正式闭环收官）**
  - [x] 修复 `cameras.py` USB 2.0 双摄 MJPG 协商与黑屏看门狗；完成关节/桌面 ArUco/空爪全量新标定
  - [x] 落地 [run_real_act.py](run_real_act.py)（含 `prev_cmd` 防重力滞后、软桌高护栏、`P=24` 臂刚度与夹爪加固、实测腕部光轴对齐 `(+14, +12)`、自动轻放归位）
  - [x] 物理 SO-ARM101 零真机数据实测达成 **3/3 连胜**（中心 `4.2 cm` + 右偏边缘 `5.6 cm` + **无 A4 垫裸木桌双物体干扰下 Gemini 自然语言一发抓起 `5.4 cm`**）
  - [x] 全库代码审查去冗余、清理 1.36 GB 中间文件、`21/21` 回归全通、交付 [README.md](README.md) 与 Word 汇报 [SO-ARM101_项目技术汇报.docx](SO-ARM101_项目技术汇报.docx)

---

## 交接日志

### 2026-12-20（Colab GPU 真实开源 VLM `sort_ctrl_v2` 冻结 100 场 Color Sorting `eval` 达标收官：`94/100 (94.0%)` / 逐物 `97.67%` / `0` 步数耗尽 / `0` API 错）

- **Colab GPU `Qwen/Qwen3-VL-8B-Instruct`（`high_som_v3` + `sort_ctrl_v2` + `hybrid_act_skill`）正式复测结果**：
  - **Gate 2 开发集**（`gate2_dev_sort_Qwen_Qwen3-VL-8B-Instruct_hlv3_sc2_hybrid.json`，`dev_000..009`）：**`10/10 (100.0%)`**（`infra_errs=0`）；
  - **冻结 100 场 `eval`**（`eval_sort_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_sc2_hybrid.json`，`run_id=sort-eval-9038a054`，`suite_sha256=f6c92d4add40ecaf8cc3d8bf54e43fa9451b18cfc5e0d55f1d6ce53a8ee7c144`）：**`100/100` 完整评估**（`not_run=0`、`suite_complete=true`）、**整场成功 `94/100 (94.0%)`**（较旧版 `69/100` 净增 `+25%`）、**逐物准确率 `97.67%`**（较 `83.50%` 净增 `+14.17%`）、`p50_wall_clock_s=17.377 s`、`p95_wall_clock_s=33.57 s`、`p50_physics_steps=503.0`、`p95_physics_steps=987.6`、`total_model_requests=737`、`total_input_tokens=202,858`、`total_output_tokens=2,750`、`act_skill_invocations=298`、`total_recovery_attempts=146`；
  - 失利仅 6 场：`physical_failure=5`（`eval_022/025/037/040/073`，逐物分均 `0.50–0.67`）+ `max_requests_exhausted=1`（`eval_079`，`acc=0.67`），**`step_budget_exhausted=0`、`api_error=0`、`transport_error=0`**。至此 RUA v2 仿真冻结 `100+100` 双基准全部高分越过 `≥90%` 验收线（Pick S4 **`97/100`** + Color Sorting **`94/100`**）。

### 2026-12-20（选项 B · `sort_ctrl_v2` 双 Codex 交叉审查攻关：全量 100 场 `dev` `92/100` 含 50 场盲测 `46/50`、`57/57` 全通、重打 Colab 净室包）

- **Codex #1 (`codex`) ↔ Codex #2 (`codex_2`) 四轮交叉审查与根因突破**：
  - Round 1（并行取证与第一性原理审计）：Codex #1 在 `dev_000..049` 跑出基线 `40/50 (80.0%)`（最终全对 `38/50`、误重试 `47/72` 占 65%、绿块重抓 12/19 失败、ACT 红/绿块仅 `57.7%/75.6%`）；Codex #2 数学证明红区 `jaw_yaw_deg=0` 致红块旋转 `~38°` 丢失 `6.2 mm` 余量、肩轴 `(38.8353, 0)` 下 Cartesian 跨区传递劣于 Polar、硬编码 `16 mm` 视差致蓝柱 `-4.82 mm`（实测 `-5.27 mm`）偏差。
  - Round 2（交叉审查与零 GT 原型验证）：Codex #1 定位 EdgeSAM 点提示合并绿块与绿垫（加 SoM `InitialPrompt.box_xyxy` 后 37 绿块最大漂移 `0.66 px`，6 场失败首抓 `0/6 → 6/6`）；Codex #2 用 49 帧配对回放验证世界轴对齐（`36/49 → 44/49`）、免高度视差比轮廓验收（`MAE 4.06 → 1.78 mm`、误重试 `50% → 2.8%`）、短轴 38% 重抓（绿块 `5/14 → 14/14`）与 `0.25/8 mm` 阻尼（联合 `48/49`），并实证否决低空腕摄叠加（`33/36 → 31/36` NO-GO）。
  - Step 3（Codex #1 实现与 `dev_000..049` 配对 A/B）：`40/50 (80.0%) → P0 Cartesian 43/50 (86.0%) → P0 + Polar 46/50 (92.0%)`（最终全对 `46/50`、逐物 `96.0%`、误重试 `7/20`、均耗 `530.6` 步、21/21 空抓早退零误截断）。
  - Step 4（Codex #2 独立对抗审查 + `dev_050..099` 50 场盲测）：全程 `--use-http` 独立盲测达成 **`46/50 (92.0%)` / 逐物 `96.0%` / 双物 `25/25 (100%)`**（与 `dev_000..049` 零过拟合衰减）；Pick S4 `1000..1009` `10/10` 且 1,021 步关节命令哈希逐帧一致；同步排查出 6 项 Major（M1 跨区 Polar 局部重抓/重放坐标系对齐、M2 `_aligned_roll` 补全抬升 IK/工作区校验、M3 遮挡区边界缓存与 `margin_reliable` 门控、M4 未发现色区防早退与 `10 mm` 位移复核、M5 `sorting_controller_version="sort_ctrl_v2"` + Notebook `hlv3_sc2` 断点隔离、M6 `move_pose` 与零落地丢件检测）并全部完成原地修复与单测覆盖（另在文档明确 C1 既有空桌 `plane_abc` 标定边界）。
- **最终新鲜验证与净室打包**：`rua_arm/test_rua.py` **36/36 OK** + 根目录 **21/21 OK** = **57/57 全通**，`sorting_env.py` 校验与 `--smoke-sim` PASS，`colab_rua_vlm.ipynb` 6/6 编译通过；M1–M6 修复后 HTTP 抽检 `dev_000..009` **`9/10 (90.0%)`**、`dev_050..059` `8/10` 零回归；净室包重打包完成：`rua_arm_colab_bundle_with_act.tar.gz`（`188.98 MiB`, `sha256=4ec446e96d328aaa39e6018839b40d1766d92ac1275141b4168635cb63f8a7c9`）与 `_light.tar.gz`（`6.673 MiB`, `sha256=81b43dcefc34bcdf55acca900224c12934f434d5f47f83be33f9f324046aed04`）；根目录业务 Python 0 改动，冻结 `eval 4000..4099` 全程未触碰，待 Colab GPU 正式复跑。

### 2026-12-20（Colab 真实开源 VLM 冻结 100 场 Color Sorting `eval` 验收完成：`69/100` 整场 / `83.5%` 逐物，0 API 错）

- **Colab `Qwen/Qwen3-VL-8B-Instruct` 冻结 100 场 Color Sorting `eval`（`seeds 4000..4099`，`high_som_v3` + `hybrid_act_skill`）**：
  - 产物：`eval_sort_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_hybrid.json`（`run_id=sort-eval-0027f6d4`，`suite_sha256=f6c92d4add40ecaf8cc3d8bf54e43fa9451b18cfc5e0d55f1d6ce53a8ee7c144`）；
  - 核心实测指标：**`100/100` 完整评估**（`not_run=0`、`suite_complete=true`）、**整场通过 `69/100 (69.0%)`**、**逐物准确率 `83.50%`**、`p50_wall_clock_s=15.745 s`、`p95_wall_clock_s=33.086 s`、`p50_physics_steps=679.0`、`p95_physics_steps=1200.0`、`total_model_requests=805`、`total_input_tokens=222,919`（~2,229 tok/场）、`total_output_tokens=3,048`、`act_skill_invocations=327`、`total_recovery_attempts=342`；
  - 失利构成：`physical_failure=16`、`step_budget_exhausted=14`、`max_requests_exhausted=1`，**`api_error=0` / `transport_error=0`**。较 RUA v1（Colab T4 `Qwen3-VL-4B` `0/41 = 0.0%`、上下文溢出）实现 0→69% 整场与 83.5% 逐物闭环突破，但距 `≥90%` 整场目标仍有 `21%` 物理执行差距；待用户补充贴回同步运行的 `eval_pick_100_Qwen_Qwen3-VL-8B-Instruct_hlv3_hybrid.json` 摘要。

### 2026-12-19（Colab T4 `high_som_v3` 实测 Dev Pick `10/10` 全 2 轮 + Sorting `6/10` 零规划错 + 物理执行精调至 30 场 `86.7%` / 40 场 `80.0%`）

- **Colab T4 真实 VLM `high_som_v3` 复测结果（`Qwen/Qwen3-VL-4B-Instruct`, `hybrid_act_skill`）**：
  - **Dev Pick S4（`1000..1009`）**：**`10/10 (100.0%)`**，全部 10 题 **2 轮完成**（`total_model_requests=20`、`total_input_tokens=4,628` 仅 ~463 tok/集、`p50=8.88 s`、`0` 错），已过 Gate 2；
  - **Dev Color Sorting（`3000..3009`）**：由 v2 的 `0/10` 跃升至 **`6/10 (60.0%)` / 逐物 `83.33%`**（0 API 错 / 0 死循环），逐场 trace 证实 4B 实现 **100% 零语义/配色失误**，4 场失利均为底层放置精度与步数瓶颈。
- **Sorting 底层物理执行 A/B 实证与精调**：
  - 对照实验排除 `place_yaw=90°` + 激进偏置（30 场 `19/30`）与空中前/腕摄伺服（持物近距遮挡与高空视差引入 `10–20 mm` 偏移，30 场 `19/30`）；
  - 落地 4 项精简零 GT 改进：(1) `pick retry` 失手不提前删 `som.placed`；(2) `prepare()` 优先排列出生区未动过物体；(3) 无阴影高饱和 `estimate_placed_object_offset_mm` + 保守全局 `bias`（`0.55/0.35`, 后续 `>20 mm` 边缘误抓离群屏蔽）+ 独立单次 `retry_place_xy`（`0.85`, 上限 `16 mm`）；(4) 贴桌轻放（`18 mm`）+ 半速松爪（`speed_scale=0.5`）+ 高阶分类步数上限 `1200`。保持 `PROMPT_VERSION_HIGH="high_som_v3"` 以兼容已跑 Pick 断点。
- **新鲜全量验证与净室重打包**：
  - 零 GT 纯提示词客户端基准：`dev_000..029`（30 场）**`26/30 (86.7%)` / 逐物 `94.44%` / `p50=668 步`**（`dev_000..009` **`8/10 = 80.0% / 93.33%`**、`dev_010..029` **`18/20 = 90.0%`**）；未看过盲测 `dev_030..039`（10 场真实 HTTP）`6/10 (60.0% / 71.67%)`；**40 场合计 `32/40 (80.0%)` / 逐物 `88.75%`**；
  - `rua_arm/test_rua.py` **27/27 OK** + 根目录 **21/21 OK** = **48/48 全通**，`sorting_env.py` 与 `--smoke-sim` PASS，`colab_rua_vlm.ipynb` 6/6 编译通过；
  - 净室包重打包审计通过：`rua_arm_colab_bundle_with_act.tar.gz`（`188.97 MiB`, 43 文件, `sha256=ddc8537bda040379c512030684cf15a8a802cb96227963fe0b8bb2e27c604159`）与 `_light.tar.gz`（`6.66 MiB`, 37 文件, `sha256=08273be7d30d622fc39864b7f95b166bc8ace86bbb0e68e0f83b852e8ed17554`）。

### 2026-12-19（Colab T4 实测 Dev Pick S4 `10/10 = 100%` + `high_som_v3` 根治 Sorting `observe` 死循环与 `Z2` 抬升拒单）

- **Colab T4 真实 VLM Gate 2 首跑结果（`Qwen/Qwen3-VL-4B-Instruct`, `high_som_v2`, `hybrid_act_skill`）**：
  - **Dev Pick S4（`1000..1009`）**：**`10/10 (100.0%)`**（`within_160_steps=10/10`，`p50=8.67s`，`p50=101.5 步`，总输入 `7,830 tokens`，0 API 错），较 v1（`2/100 = 2.0%`）实现质变突破；
  - **Dev Color Sorting（`3000..3009`）**：`0/10`（9 场 `max_requests_exhausted` + 1 场 `step_budget_exhausted`），Gate 2 硬闸门成功拦截 Cell 5 避免浪费 CU。
- **实锤 trace 诊断与 `high_som_v3` 定向修复**：
  1. `observe` 死循环根治：无状态 + `temperature=0` 下调用 `observe` 画面与提示词字节不变导致必循环；`agent_loop.py` 改为仅 `grip=="uncertain"` 或空桌首次允许 `observe`，Pick 与 Sorting 常规轮次移除 `observe` 陷阱；
  2. 零 GT 工作记忆 `held_color`：`grip=="held"` 时透传 `perception.py` 识别的 `held_color` 及对应目标色区提示；`grip=="empty"` 时显式区分 `Unsorted objects` 与 `Zones`，未分拣完前禁早退 `finish`（`turn>=10` 保底），仅颜色匹配落区写入 `placed` 且安全移除；
  3. `Z2` 内圈重抓 IK 拒单根治：实测 `dev_001` Step 3 `MoveRelativeStep(dz_mm=65)` 在 `x≈150 mm` 直抬到 `z=81.8 mm` 触发 422 不可达；将内圈（`R<186/190 mm`）几何抓取侧转护栏放宽至 `186 mm`、抬升/悬停收为 `48/62 mm`，并记录拒单翻角；
  4. `colab_rua_vlm.ipynb` 切换 `MODE_TAG="hlv3"` 防旧日志版本冲突，Gate 2 门槛拆分为 `GATE2_PICK_MIN_RATE=0.80` / `GATE2_SORT_MIN_RATE=0.70`。
- **新鲜验证与净室重打包**：`rua_arm/test_rua.py` **27/27 OK** + 根目录 **21/21 OK** = **48/48 全通**，`sorting_env.py` 与 `--smoke-sim` PASS，`colab_rua_vlm.ipynb` 6/6 编译通过；纯提示词零 GT 模拟客户端在 S4 HTTP Sorting `dev_000..009` 实测 **`7/10`（逐物 `86.67%`、`dev_001` 零 IK 拒单）**；净室包重打包审计通过：`rua_arm_colab_bundle_with_act.tar.gz`（`188.97 MiB`, `sha256=ab90002803b5b8efe0cee95c224f3c7426cea13d203bab991a167fc7d6e9cc80`）与 `_light.tar.gz`（`6.66 MiB`, `sha256=2b195564bba9506376ba52dd7b8003dda2b453db098f98394840ef924abe73e6`）。

### 2026-12-18（RUA v2 架构重铸：零 GT SoM 感知、vLLM 约束解码、S4 物理根因突破、第四轮 CodeBuddy 审阅与 48/48 全量验证）

- **v1 Colab T4 首跑复盘与决策**：用户在 Colab T4 上跑通了 v1 全套流程（验证 All-in-Colab vLLM + MuJoCo EGL + Drive 原子断点零故障），完成 Pick S4 `100/100`（669 次请求仅 1 次 `api_error`）与 Sorting `41/100`；但 `Qwen3-VL-4B` + `low_level` + `geometric_only` 仅得 Pick **`2/100 (2.0%)`**、Sorting **`0/41`**（第 10–12 轮撞 `8192` 上下文上限）。随即停跑止损，由 Codex #1（感知与定位实测）与 Codex #2（协议与上下文量化审计）并行攻关并实现 **RUA v2**。
- **RUA v2 核心工程落地**：
  1. **零 GT 原始 RGB SoM 感知（`rua_arm/perception.py` + `runtime.py`）**：JPEG 编码前在原始前摄帧上基于空桌标定差分检测物体与彩色分区（`~4.3 ms/帧` CPU），全套 100 题 S4 Pick 目标召回 **`100/100`**、全物 **`252/252`**（0 误检，`P50/P95=3.51/7.88 mm`），Sorting `dev` 30 场物体 **`75/75`**、色区 **`90/90`**（0 误检），新增纯 RGB 顶面亮区 PCA 抓取角估计（`green_block` 误差 `1.4°–6.8°`）与同色放置偏移检测；`runtime.py` 补齐 `table_xy_m_to_pixel_norm` 往返投影（误差 `<0.02 mm`）及低位抬升 IK 失败安全拒绝。
  2. **无状态约束解码与 S4 物理攻关（`protocol.py` + `agent_loop.py`）**：新增 `--tool-mode high_level` 与 `OpenAICompatibleModelClient.generate_choice`（vLLM `structured_outputs.choice`，整集 token 从 `118k` 压至 `~3.1k` 压缩 `38×`，从词表采样层根绝 JSON/XML 语法错与上下文溢出）；攻克 4 项 S4 物理失败根因：(a) `act_pick_skill` 需先下探再验证阻力闭合并持举锁存防空爪误报/末段早松；(b) `_SomState.recenter` 改为干净 Home-vs-Home 对比与 `0.55` 阻尼（`err_mm<=30 mm` 离群保护）+ 单次几何纠偏重试；(c) `place_steps` 切至随桌倾斜 `MovePixelStep(object_height_mm=0)`；(d) ACT 失手自动回退几何抓取 + PCA 抓取角 + 底座径向 `R<174 mm` 侧转 `±90°` 护栏 + 抬升后开度防滑脱校验。
  3. **Colab Notebook 与环境隔离（`colab_rua_vlm.ipynb`）**：针对 Colab 系统 Python 3.13 + `vllm` 与 `lerobot==0.7.0` 依赖冲突，使用 `uv` 建独立 Python 3.12 环境（`/content/rua_venv`）专跑 `agent_loop.py`；默认启用 `TOOL_MODE="high_level"` + `INCLUDE_ACT=True`；新增 **Gate 1** 多模态 `structured_outputs.choice` 探活（Cell 3）、**Gate 2** 隔离开发集 10+10（`--dev-pick 1000..1009` + Sorting `dev 3000..3009`，Cell 4）与 Cell 5 硬准入校验（含 `tool_mode`/`tool_profile` 一致性核验）。
- **本机 WSL2 Oracle-ID 物理上限实测（零 GT 进引擎/感知；非 Colab 真实 VLM 分数）**：
  - Pick S4（20 已见 `2000..2019` + 10 未见 `2080..2089`，`high_level + hybrid_act_skill`）：**`30/30 (100.0%)`**（`within_160_steps=30/30`，全 2 轮）；
  - Color Sorting `dev`（30 场无偏 `3000..3029`）：**`24/30 (80.0%)`** 整场通过、**`89.44%`** 逐物准确率（`p50=579 步`）；第四轮审阅修复后经真实回环 HTTP 复测 `dev_000..009` 达 **`8/10 (80.0%)`** 整场（`dev_000..004` 5/5）、**`93.33%`** 逐物准确率（`p50=612 步`）。
- **CodeBuddy (`minimax-m4`) 第四轮只读对抗审查全闭环**：发现 0 Critical、4 Major（M1 `uncertain` 禁 `rehome` 且仅 `empty` 时开爪、M2 `recenter` 离群 `>30 mm` 保护与直接单测、M3 `SO101SortingEnv` SoM 实测断言、M4 `--job-wait-timeout-s` 升至 `120s` 并透传 `RuaHttpClient`）与 8 Minor（m1 `leak_guard_violation` 单集兜底、m2 `_execute_job` 局部变量初始化、m3 按色/近邻稳定缓存区号、m4 排除已稳居中归位物体防重复抓取、m6/m7 Notebook 准入与 token 上限、m8 移除 `reset_episode` 冗余双校准；m5 经 30 场实测保留 `bias` 补偿几何抓取）。全部修复并新增 3 组测试（含端到端 HTTP `generate_choice` 分类闭环）。
- **新鲜全量验证与净室打包**：`rua_arm/test_rua.py` **27/27 OK** + 根目录 `test_sim.py` & `test_calibrate.py` **21/21 OK**（合计 **48/48 全通**），`sorting_env.py` SHA-256 校验通过，`--smoke-sim` PASS，`colab_rua_vlm.ipynb` 6/6 编译通过；打包并审计 `logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz`（`188.97 MiB`, 43 文件, `sha256=ebafa78d41164132780c38de9c5ea66f2119ef18f42b40a377db90a479c80a2b`）与 `logs/rua_arm/rua_arm_colab_bundle_light.tar.gz`（`6.66 MiB`, 37 文件, `sha256=94b83da2328743460cd29bbef3fdf57df15322390bdce4dd6e1943f242b772e6`），根目录业务代码 0 修改。

### 2026-12-16（方案 B 落地：OpenAI 兼容开源 VLM 客户端、原子断点续跑、Colab 净室打包与三轮审阅收口）

- **架构决策与并行实现**：用户确定采用零额外 API 费用的 **方案 B（3×200 CU Colab Pro 开源 VLM）**，并指出 Colab GPU 需要抢卡。采用 **All-in-Colab 本地 vLLM + MuJoCo EGL 闭环 + Google Drive 逐集断点续跑**（无内网穿透延迟/断连风险，T4 自动选 `Qwen/Qwen3-VL-4B-Instruct`，L4/A100 自动选 `Qwen/Qwen3-VL-8B-Instruct`，同接口亦可切换 `Fast-RUA-4B/9B-SFT` 或挂载远程隧道用于 Stage 4 真机）。A1 在 `agent_loop.py` 实现零新增依赖的 `OpenAICompatibleModelClient` 与 `--resume-file`；A3 并行扩展 `preflight.py` 净室打包并构建一体化 `colab_rua_vlm.ipynb`（替代旧 `colab_probe.ipynb`）。
- **CodeBuddy (`minimax-m4`) 第三轮只读对抗审阅全修复**：定位并逐项修复全部 3 项 Critical（C1 发包前裁剪旧图避免第 3 轮 6 图撞 vLLM 400；C2 `fsync` 原子落盘与损坏检查点清晰报错；C3 `max_retries_exhausted` 归类修正与连续 3 集基础设施错误熔断）及全部 Major（检查点校验 `model`/`allow_recovery`/`annotate_images`、Cell 4 文件名带 `SAFE_MODEL`、T4 `--openai-timeout-s 600`、`max-model-len` 提至 `16384/32768`、Cell 2 `filter="data"` + `isdev/isfifo` + `.sha256` 校验、跳过 `cv2` 重装、`preflight.py` 剔除 `train_config.json` 并递归扫描 ACT JSON、强化 M9/M10 真实裁剪与 503 回滚断言）。
- **产物与最终验证**：已生成可直接上传 Google Drive 的净室包 `logs/rua_arm/rua_arm_colab_bundle_light.tar.gz` 与 `logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz`（含 `.sha256`）；`colab_rua_vlm.ipynb` 全 6 个代码单元通过 `ast.parse + compile`；`rua_arm/test_rua.py` **19/19 OK** + `sorting_env.py` 校验通过 + `--smoke-sim` PASS + 根目录 `test_sim.py` & `test_calibrate.py` **21/21 OK**（合计 **40/40 全通**），根目录业务代码 0 修改。

### 2026-12-16（Stage 3 引擎优化、第二轮 CodeBuddy 审阅收口与云端 `geometric_only` vs `hybrid_act_skill` 实测对照）

- **Stage 3 引擎与代理循环升级**：用户确认三区分类布局后，A1 与 A3 并行落地 Stage 3 优化：`protocol.py` + `runtime.py` 新增 `MoveRelativeStep`（零横向偏置垂直抬升、禁止空步/隐式开爪、强校验 `workspace_bounds_mm()` 防底座自撞）、抬升后自动 **6 帧物理稳持**、跨 Job 夹紧持久化（`stop`/`cancel`/`disable`/`clear_fault` 清空防残留）、搬运模式连续 `mid_x` 补偿（消除 `0.18` 阈值 14.1 mm 阶跃）、S4 14 帧三连稳态 `stopped_short` 检测及先抬后回零 `safe_rehome_backend`；`agent_loop.py` 新增非特权 2D 前摄 `640×480` `0..1000` 网格叠加、多物 ACT v3 安全先抬回零、`--no-recovery` / `--no-annotate` 消融与预算 CLI 选项。
- **CodeBuddy (`minimax-m4`) 第二轮只读对抗审阅全修复**：定位并逐项修复全部 12 项问题（含 1 项 Critical：ACT v3 预抓回零缺先抬与桌面碰撞护栏及预算耗尽误报 `COMPLETED`；5 项 Major：`stop` 未清夹爪缓存、准入/执行搬运偏置分歧、`move_relative` 忽略 `gripper_opening` 捕获中心、`move_relative` 绕过 `workspace_bounds_mm()` 可撞底座、`0.18` 搬运偏置 14.1 mm 跳变；6 项 Minor），全部由 `test_rua.py` 新增回归测试锁定。
- **云端实测诊断与根因突破**：首轮 `geometric_only` 实测（`logs/rua_arm/stage3_dev/pick_geom/pick-a0ecbe7d29.json`）暴露两个硬事实：(1) 前摄网格首轮读取 `(y=470, x=440)` 投影精度已达 **7.3 mm**，但腕部 `"center = jaw align"` 中心十字准星误导模型偏离 +25 mm 撞上积木顶面；(2) `.env` 单密钥在 Free Tier 除 `5 RPM` 外还受 **`20 RPD`** 日限。随即移除误导性腕部中心十字准星并收紧 1-batch 几何抓取提示词（同时顺手修复瞬态重试成功后 `error` 字段残留旧报错）。
- **云端 S4 `ep=1` (`red_cube`) 实测对照双胜（本地回环 HTTP）**：
  - `geometric_only`（`logs/rua_arm/stage3_dev/pick_geom_v2/pick-2f70efa420.json`）：**1/1 零样本 PASS**（`zero_shot_claim_valid=true`、**2 轮 / 49 物理步 / 6.49 cm 抬升 / 13,261 输入 token / 30.4 s**，较优化前 9 轮 73.1k token FAIL 提效 5.5×）；
  - `hybrid_act_skill`（`logs/rua_arm/stage3_dev/pick_hybrid/pick-2d8f65b633.json`）：**1/1 PASS**（`zero_shot_claim_valid=false`、`act_skill_invocations=1`、**2 轮 / 95 物理步 / 6.60 cm 抬升 / 12,792 输入 token / 17.7 s**）；
  - 随后的 `sort_hybrid` `dev_000` 试跑（`sort-dev-c849d077.json`）在 Turn 1 干净命中 `20 RPD` 日限并按全分母规则记为 `rate_limited`。
- **多密钥故障转移与 Color Sorting 闭环突破**：在 `.env` 配置用户提供的 3 个 Gemini 密钥并实现 `GeminiGenAIClient` 对 `429 PerDay` 与 `402` 预付耗尽的自动顺序切换（绝不泄露密钥、绝不重放已提交动作）。针对首轮 `sort_hybrid_v2`（`sort-dev-e2968bfb.json`，5/5 物体成功抓放到区但 4/5 因平面视差 `object_height_mm=25` 或 S4 `±2°` 关节零偏压边 `1.5 mm` 判错，`acc=0.25`）做定向优化（目标区强制 `object_height_mm=0`、`z=20 mm` 轻放、像素空间闭环居中自纠），复跑 `sort_hybrid_v3`（`sort-dev-ee0e0c26.json`）实现实放 **4/4 (100%) 全部精准落区**：`dev_000` 双物 6 轮 **100% 整场通过**（0.5s 稳态达标，`red_cube` 误差 4.2 mm），`dev_001` 三物前两物均正中靶心（`green_block` 误差 3.7 mm / 1.8 mm），第 3 物启动前 Key #1 已无缝切换至 Key #2 并遇 Key #2 `402` 预付额度耗尽中止。
- **最终新鲜验证**：`rua_arm/test_rua.py` **17/17 OK** + `sorting_env.py` SHA-256 校验通过 + `--smoke-sim` PASS + 根目录 `test_sim.py` & `test_calibrate.py` **21/21 OK**（合计 **38/38 全通**）；`git status` 确认根目录既有代码 0 改动、`.env` 严格忽略不入库。

### 2026-12-15（接续 Codex：Stage 1 typed-job HTTP 引擎 + Stage 2 抓取/分类评测底座落地、CodeBuddy 对抗审查修复与云端首跑）

- **多 agent 协同与路线定型**：接替额度耗尽的 Codex，由 A1 主协调并行调度 A2（Hebbian 源码与协议深查）、A3（现有仿真/运动学/评测接口审计）。A2 实查确认 Hebbian 上游预编译 wheel 需 `glibc≥2.39`、`hebbian-rua-media` 依赖 Ubuntu 22.04 源缺失的 `clang-21` 与 `libwebrtc.a`、586 crate 源码编译耗时占盘且 `SimPlantContract` 缺 reset RPC/耦合上游 URDF；遂定型为在 `rua_arm/` 实现零新增依赖的纯 Python Hebbian 控制模型引擎，直接对接现有 Menagerie `sim_env.py` + `SO101Kinematics` + `TablePinholeModel`。
- **并行实现与冻结几何**：实测 SO-101 顶视 IK 全域包络，锁定 3 个 `<1 mm` 误差且前摄完全可见的彩色目标区（`red/green/blue_zone` 位于 `X=0.175, Y=+0.105/0/-0.105`，`6.4×6.4 cm`）与出生区（`X∈[0.232,0.258], Y∈[-0.066,0.066]`）。A1 编写 `protocol.py`、`agent_loop.py`、`test_rua.py`，A2 实现 `runtime.py`，A3 实现 `sorting_env.py` 并生成 SHA-256 校验的 `sorting_suite.json`（`f6c92d4add40ecaf8cc3d8bf54e43fa9451b18cfc5e0d55f1d6ce53a8ee7c144`）。
- **CodeBuddy (`minimax-m4`) 独立对抗审查与修复**：按用户要求切换 CodeBuddy 至 `minimax-m4` 完成只读审查，定位并全部修复 4 项 Critical（C1 `lift_m`→`lift_cm` 键名修复、C2 `make_act_v3_skill_runner` 3 返回值 `load_policy` 与 2 元组 `bridge.update` 对齐、C3 `reset_episode` 置于场景重置前并安全 join、C4 捕获 `transport_error` 保全分母）及多项 Major/Minor（`obs_seq` 绑定、原子化 `capture_snapshot` 帧新鲜度校验、`disable` 真清零 MuJoCo 增益、锁外 IK 校验、`cancel_job` 防误杀、三帧夹爪稳态防误报、按状态码分类 API 错误、CLI 默认只读校验冻结集、补上 ACT 技能下探武装保护）。
- **新鲜全量验证**：`rua_arm/test_rua.py` **14/14 OK**（含真实 ACT v3 技能隔离与 GenAI 线级防泄漏断言）、`sorting_env.py` 校验通过、`agent_loop.py --smoke-sim` PASS（3.21s）、根目录 `test_sim.py` + `test_calibrate.py` **21/21 OK**（总计 **35/35 全通**），根目录业务代码 0 改动。
- **真实云端 Gemini 闭环首跑（`logs/rua_arm/live_smoke/pick-e71d810054.json`）**：以 `--min-request-interval-s 13.0` 适配实测 Free Tier `5 RPM`，在全套 S4 扰动 `ep=1`（`red_cube`）经回环 HTTP server 跑完 9 轮（0 次 429、输入 `73,082` 其中缓存 `7,734`、输出 `728` + 思考 `974` tokens、耗时 `109.05 s`、74 物理步）。Gemini 自主完成视觉定位、`preview_pose`、422 不可达自动降高恢复，实抓并抬起方块至 **`4.72 cm`**（夹爪锁定 `18.4%`），因末段仅高举不足 6 帧便调用 `finish`，独立评分器严格判为 `physical_failure`；trace 已完整留档，直接指明 Stage 3 首轮优化方向（消除开爪 `mid_x` 与闭爪抬升切换的水平偏移 + 抬升稳持控制）。

### 2026-12-15（RUA 调研、资源确认与本机仿真预检）

- 用户确认新目录 `rua_arm/`，授权自主选路线、考虑未来开源；三个Google AI Pro账号各200 CU；首批任务为现有积木/圆柱抓取及按颜色物理分区。
- 实际调用 Antigravity A1/A2/A3 分别研究开源论文、云资源和本机接口，三个任务已返回；CodeBuddy独立复核已完成。Codex负责交叉核对、文件整合和本机验证。工作流与provider标识记录在 `rua_arm/README.md`，不将CLI订阅当成模型API额度。
- 官方证据覆盖 Hebbian RUA、OpenRUA、uni-robot-agent、Fast-RUA，记录四仓HEAD；首选SO101 typed-job+云端Gemini路线。确认Hebbian wheel需glibc≥2.39，本机2.35不兼容；未安装Rust/Clang21或更改WSL。Fast-RUA支持远程GPU及双RGB三角化，不能写成必需本地独显/深度相机；完整官方后训练超出目前单卡Colab方案。
- 新增 `rua_arm/preflight.py`：本机WSL实际执行退出0，MuJoCo物理步进、有限关节反馈、front/wrist两路320×240 RGB通过，双图已目视核验；结果在已忽略的 `logs/rua_arm/preflight/`。这不是抓取/分类成功率。
- 新增 `rua_arm/colab_probe.ipynb`：Python语法/JSON解析通过，全部3个代码单元在本地CPU顺序执行通过，200/5预算示例验证为40小时；临时输出已清理。未在Colab登录运行、未获配GPU、未下载模型，nbformat未安装未执行其schema校验。
- `git diff --check`通过；运行JSON/图片以及新目录中的`.env`/`config.json`均被现有`.gitignore`覆盖。根目录仿真/真机核心代码保持不变；本轮未重跑历史21项回归、未调用Gemini或操作真机。
- **复核收尾**：收紧结论为“现有MuJoCo/RGB可用，Hebbian server/SDK仍未验证”，明确server候选运行位置与构建/连通准入条件。分类开发seeds3000..3099、验收4000..4099、整场全对分母、0.5秒稳定阈值、API失败计分和单集资源上限已写成待实现清单；具体场景文件/评分器/真值隔离测试尚未落地，不宣称验收可运行。
- **复核后的代码验证**：预检改为`planned_model_input_fields`和`model_loop=not_implemented`，不带`--sim`明确输出`NOT_RUN`；notebook手工费率改为`user_entered_cu_per_hour`并标来源，GPU查询故障可记录JSON，预算未输入显式标记。重新运行MuJoCo双摄通过；本地验证notebook正常流程、模拟GPU返回成功/失败/超时/格式错误、跳过预算及非法预算均通过。这些故障注入不算云端GPU实测。重复空标题在审查返回前已删除，复核当前文档未再出现。

### 2026-12-06（Stage 4 真机闭环全链路收官 + 代码审查清理 + README 与 Word 汇报交付）

- **真机硬件排障与全新标定**：修复 `cameras.py` Windows `CAP_DSHOW` 设参顺序使双摄长期稳定 `20 fps` 零黑屏；完成全新 `lerobot-calibrate`、`calibrate.py --table`（`reproj_err=1.084 px`）与 `--calibrate-gripper`（`1.09%`）。
- **三大真机 Sim-to-Real 工程攻关**：
  1. `visual_prompt_bridge.py`：新增零编码开销 8 点环形回退（解决白纸白物首帧偏出问题）、近距印刷标签容差、白爪体排除与边界索引保护；
  2. `run_real_act.py` & `arm.py`：修复 `cur_pose` 限速导致的 `P=16` 重力滞后饿死 Bug，升级为 `prev_cmd` 限速 + 软贴面桌高护栏（放行 `shoulder_pan` 精对中与向上恢复）、`arm P=24`、`gripper P=28 / Max_Torque=680 / Overload=55`，并加入 `--home / --release / --auto-release`；
  3. 真机 vs 仿真腕部逐像素叠加定位出 `(-14, -12) px` 相机座光轴偏置，在 `config.json` 持久化 `"wrist_align_shift_320": [14, 12]` 消除 ~2 cm 水平偏移。
- **真机实测战绩**：未见紫色圆柱 **3/3 (100%)** 连续稳举（中心 `4.2 cm`、右侧边缘 `Y=-7.0 cm` `5.6 cm`、无 A4 垫裸木桌紧邻白色耳机盒干扰下 Gemini 自然语言 `"Pick up the purple bottle."` `step=125` 稳举 `5.4 cm`，CPU 桥接 `~1.0 s`）。
- **收官审查与交付**：清理 4 处未使用导入与 68 项过时中间文件（释放 `1,358.4 MiB`，保留核心实验对比图、真机视频与最终 ACT v3 权重/数据集）；`test_sim.py + test_calibrate.py` **21/21 全部通过**；交付完整操作手册 [README.md](README.md) 与图文工作汇报 [SO-ARM101_项目技术汇报.docx](SO-ARM101_项目技术汇报.docx)。

### 2026-12-06（新密钥实测通过 + 真实自然语言 Gemini Robotics-ER 2 Stage 3b 端到端 21/21 = 100%）

- **新密钥连通与代理排查**：排查 WSL2 未继承 Windows 宿主机 `HTTPS_PROXY` 导致的超时问题，透传 `WSLENV=HTTP_PROXY:HTTPS_PROXY:ALL_PROXY:NO_PROXY` 后实测 `AIStudio_v1beta` 下的 `gemini-robotics-er-2-preview` 直接连通（已安全更新至 `.env`；另核出该密钥为 Free Tier，每日限额 `20` 次请求）。
- **纯自然语言端到端全链路实测（0 GT 点 + 0 GT 掩码，含 `429/5xx` 重试与 `system2_mean_ms` 记录）**：
  - 2 题冒烟（`earbuds_case` + 未见 `purple_block`）：**`2/2 (100.0%)`**；
  - 标准 S4 全 8 类 16 题套集（`stage3b_gemini_s4_16.json`、`act_v3_stage3b_gemini_s4_demo.mp4`，已抽帧肉眼核验）：**`16/16 (100.0%)`**（已见 `12/12` + 未见 `4/4`，`79–123` 步、抬升 `5.5–6.8 cm`，Gemini 单次定位均耗 `5,469.2 ms`）；
  - 真机外观孪生（白臂 + 浅木桌 + `z=0.43m` + 无垫 + `3 mm` 标定误差，`act_v3_stage3b_gemini_realrig_demo.mp4`）：前 **`5/5 (100.0%)`** 全胜，第 6 题触及 Free Tier 20 RPD 日限。全套 **20/20** 回归测试再次全通，Stage 3 正式收官。

### 2026-12-06（Stage 3b 落地：运动学桥接跨视角 EdgeSAM 零 GT 掩码闭环达成 97% / 98%）

- **Gemini API 实测核查**：连测 `.env` 中 Key 对 `gemini-robotics-er-2-preview` / `gemini-2.5-flash` / `gemini-2.0-flash` 仍返回 `402 RESOURCE_EXHAUSTED`（AI Studio 预付额度耗尽）；按方案保留完整 `--system2 gemini` 适配接口，先推进本地零 GT 掩码跨视角闭环并跑满 2×100 题量化验收。
- **核心创新实现（[visual_prompt_bridge.py](visual_prompt_bridge.py)）**：
  - 安装 `onnxruntime` 并实测官方 `chongzhou/EdgeSAM`（`edge_sam_3x_{encoder,decoder}.onnx`，`sam_norm` 预处理，14×14 px 前摄小物体 IoU `0.883`，8 线程 CPU 编码 `356 ms` / 解码 `60 ms`）。
  - 验证 `SO101Kinematics.frames(q)["wrist_roll"]` 到 MJCF `arm_wrist_cam` 刚体变换误差仅 `0.0017 mm`；空桌 ArUco 标定 + `TablePinholeModel` 视差校正（全套 S4 含 `k1=-0.26` 畸变、倾斜、未知物高）3D XY 误差仅 `4.2 mm`。
  - 通过两轮实测尸检定位并解决三大关键难点：(a) 阴影侧立面 Lab 色度衰减导致仅切出顶面 → 改为**色相角不变兼容度 + 全 3D 物体掩码优选**（腕部 `blue_cylinder` 实测从 `0.22` 飙至 `0.97–0.98`）；(b) `±2°` 关节零偏导致近距腕部偏移 → 悬停期**在线 3D 手眼自校正**；(c) 广角桶形畸变在画面边缘把物体向内拉 ~45 px 导致 `t=0` 误判视野外 → 放宽边缘容差至 `85 px` 并加边缘外观一致性校验；另加夹爪排斥保护与前摄 0.1 ms ROI 帧差缓存。
- **2×100 题冻结 S4 零 GT 掩码全量验收（本机 CPU，`replan=32`，`±4.0 px` 点击噪声）**：
  - 标准 S4 100 题（`stage3b_edgesam_s4_100.json`）：**`97/100 (97.0%)`**（160 步内 `97.0%`，已见 `78/80 = 97.5%`，未见 `19/20 = 95.0%`，8 类全员 ≥90%，桥接 `910.2 ms` + ACT `184.7 ms` = `1,094.8 ms` / 1,600 ms 窗口，对比 GT 掩码 0.0% 衰减）。
  - 真机外观孪生 100 题（白臂 + 浅木桌 + `z=0.43m` + 无 ArUco 垫 + `3.0 mm` 空桌标定误差，`stage3b_edgesam_realrig_100.json`）：**`98/100 (98.0%)`**（160 步内 `98.0%`，已见 `79/80 = 98.8%`，未见 `19/20 = 95.0%`，6/8 类 100% 含白色耳机盒 `14/14`，桥接 `840.8 ms` + ACT `181.2 ms` = `1,022.0 ms`）。
- **视觉审计与测试回归**：已抽帧肉眼核验 `act_v3_stage3b_edgesam_demo.mp4` 与 `act_v3_stage3b_realrig_demo.mp4`；[test_sim.py](test_sim.py) 新增 4 项跨视角测试（含 `system2=gemini` 路径断言 `render_target_mask` 0 次调用），全套 **20/20** 回归测试全通。

### 2026-12-06（v3 ACT 根因 X 光定位 + 零重训 `replan=32` 突破 97.0% + 3×100 Sim-to-Real 极限压测）

- **回传产物核验**（`logs/act_so101_vprompt_v3/`）：`loss_history.jsonl`（200 点）确认 G4 `batch=64, 40k` 平滑收敛至 `l1_loss=0.032, kld_loss=0.000`；31/33 次失败抬升 `<0.5 cm`。
- **5 题逐步 trace + 32 步动作块 X 光**：直接证明 `ep 1 (red_cube)`、`ep 6 (earbuds_case)` 与 `ep 3 (yellow_eraser)` 均已对齐/夹紧，且模型在 32 步块的第 9–24 步早已规划好下抓与抬升，仅因 `replan=6/8` 过早截断导致悬停/夹紧滞留。
- **零重训 `replan` 消融与完整 100 题验收（本机 CPU，0 GPU 成本）**：
  - 前 20 题快测：`replan=6 (45%) → 8 (60%) → 12/16/20/24 (90%) → 32 (100.0%)`；同期验证位移提交自适应分块 DCAC（前 20 题 90%），而直接匹配整阶段 `replan=32` 最简且最优。
  - **完整 100 题冻结 S4**：`replan=24` **95.0%**、`replan=28` **96.0%**、**`replan=32` 97/100（97.0%）**（已见 78/80 = 97.5%、未见 19/20 = 95.0%、全 97 次成功耗时 `78–124` 步且抬升 `≥5.3 cm`、CPU `165.66 ms/块`）；已保存 `stage3_act_eval_v3_replan{32,28,24}.json` 与 `act_v3_replan32_demo.mp4` 并抽帧核验。
- **三组 100 题 Sim-to-Real 极限压测（`replan=32`，本机 CPU）**：
  - 真机外观孪生（白臂 + 浅木桌 + 真实 `z=0.43m` 机位 + 无垫）：**`98/100 (98.0%)`**（已见 79/80，未见 19/20）；
  - 粗糙噪声掩码（±5px 形态学 + 多边形粗糙化）：**`97/100 (97.0%)`**（零衰减）；
  - 全部叠加 + 旋转外接框替代像素掩码：**`95/100 (95.0%)`**（已见 78/80，未见 17/20）。
- **代码同步与回归**：`eval_sim_policy.py` 与 `train_colab.ipynb` 默认 `replan_steps` 同步更新为 `32`；`test_sim.py` + `test_calibrate.py` **16/16 全通**。

### 2026-12-06（v3 ACT 首轮 Colab G4 成绩回传与异常定位）

- 修复 `train_colab.ipynb` Cell 3 提前创建 `LOCAL_OUT` 触发 `lerobot-train` `FileExistsError` 的 Bug，并将日志迁至 `LOCAL_LOGS`、补齐 `test_sim.py` 回归断言。
- 用户在 Colab G4（`batch_size=64, lr=8e-5, lr_backbone=2e-5, steps=40k`）跑完训练与双档 100 题评测（每轮仅 ~4 分钟，GPU `8.31 ms/块`）：
  - **`replan=8`**：综合 **67/100（67.0%）**，160 步内 60.0%；**未见物 17/20（85.0%）** 超越 SmolVLA v2（80.0%）；长条物显著突破：`orange_capsule 92.3%`、`green_block 84.6%`（+23.1%）、`purple_block 80.0%`（+20.0%）、`teal_bottle 90.0%`。
  - **两项异常集中暴跌**：`earbuds_case 4/14 (28.6%)`、`red_cube 4/14 (28.6%)`。
  - **`replan=6` 消融**：综合降至 **55/100（55.0%）**（比 `replan=8` 低 12%），叠加 160→200 步新增 7 题成功，强烈指向**短 `replan_steps` 引起悬停滞留**（且 `earbuds_case` 55.8% / `red_cube` 52.7% 恰好是唯一两类 `pre_open ≈ PHASE1_PRE_OPEN_PCT(55%)` 的物体）。待权重与日志回传本地后立即在本机 CPU 做零重训 `replan` 消融与 trace 尸检，不盲猜重训。

### 2026-12-05（路线拍板切 Visual-Prompted ACT v3 + 600 集 Hover-First 数据与 Colab 包交付）

- **用户决策确认**：(1) 放弃 SmolVLA，System 1 切为本机 CPU 可实时闭环的 LeRobot 0.7 原生 **Visual-Prompted ACT（ResNet-18, 51.6M）**；(2) 真机全局相机确认架在机械臂前方（反解 `table_calibration.local.json` 为 `[+0.529, -0.244, +0.429] m`，与仿真 `[+0.555, -0.225, +0.495] m` 吻合，仅原标定图镜头倒挂 180°）；(3) System 2 沿用 Gemini API（训练阶段 0 调用），任务物体以方块为主、兼顾准确性与实时性。
- **四项根因代码落地**：
  1. `sim_env.py`：修正 `make_wrist_zoom` 至 `x:[0.34..1.00], y:[0.06..0.95]`（320×240 下为 211×214 近 1:1 正方形，彻底消除悬停/下抓右边缘裁切）；`apply_visual_prompt` 去掉遮挡目标中心的 9px 大白点；`visual_dr` 新增真实木纹/中性桌色（屏蔽粉紫）、40% 白色 PLA 机械臂色、85% 物体全色彩随机化（防 ResNet-18 背颜色）与 `z∈[0.415, 0.535] m` 相机高度抖动，同时冻结 S4 评测（`visual_dr=False`）保持逐位不变。
  2. `collect_sim_data.py`：升级为 **Hover-First 腕部优先专家**（Phase 1 以中性腕角 + 55% 统一预开口抵达悬停，消除 Home 视角盲猜朝向；Phase 2 在腕摄高清俯视下执行全范围 `±90°` 腕角旋转 + `1.0–2.8 cm` XY 纠偏，步进细化至 `5°`，末 2 帧软舵机稳态收敛后再下抓）；默认 `224×224` 与 30 集均衡循环（×20 = 600 集）。
  3. `eval_sim_policy.py`（替代 `eval_smolvla_sim.py`）：统一加载 ACT/SmolVLA，非重规划步（非录视频集）直接弹出缓存动作跳过冗余渲染与预处理，自动推断图像分辨率并记录 `mean_replan_ms`。
  4. `train_colab.ipynb` & `test_sim.py`（替代 `test_sim_v2.py`）：切为 ACT v3（L4 默认 `batch=32, lr=5e-5, lr_backbone=2e-5, steps=50000, chunk_size=32, replan=8`），实时落盘 `train.log` / `loss_history.jsonl` 并自动同步 Drive，评测段同步跑 `replan=8` 与 `replan=6` 两档 100 题冻结评测。
- **采集、审计与净室验证**：
  - 回归测试：`test_sim.py` **11/11 通过**、`test_calibrate.py` **5/5 通过**、Notebook 全单元 Python/Bash 语法通过；专家 120 题冒烟 **117/120（97.5%）**（四类长条物 + 圆柱 100/100），三视角序列图 `frames/stage2_expert_filmstrip.jpg` 肉眼确认对齐与裁切无误。
  - 正式采集：`datasets/so101_vprompt_act_v3` 共 **600 集、65,905 帧（20 Hz, 224×224, 171.3 MB）**，专家一次成功率 **600/603 = 99.5%**（`earbuds_case 120/120, green_block 120/120, orange_capsule 100/100, blue_cylinder 80/80, yellow_eraser 100/101, red_cube 80/82`；447 集含 XY 偏移恢复；长条物 `|roll_opt|` 分布为 `0–30°: 126 / 30–60°: 129 / 60–90°: 185`）。
  - 完整性审计（`datasets/so101_vprompt_act_v3/audit.json`）：三路 H.264 视频 PyAV 全量解码均为 `65,905` 帧（0 丢帧）；全量 Parquet 有限值与 600 集区间对齐通过；LeRobot 回读 1,800 样本通过。
  - 上传包与净室验通：`datasets/act_v3_colab_bundle.tar.gz`（`168.03 MiB`，39 文件含 19 STL，SHA-256 `137f8abbeab9bc0235b0b782644c967cac4e4c72bb653ad78b933033f81e016b`，记录于 `logs/stage3_v3_bundle.json`）已在临时目录独立解压通过全部 38 项文件哈希核对、Colab 自检脚本及 2 步 ACT 训练→评测端到端冒烟（本机 CPU 实测 `165.81 ms/块`），全部临时目录已清理。

### 2026-12-05（6 题扩展诊断收尾 + 100 题全量量化复核与路线审视）

- **6 题 CPU 扩展诊断自然完成**（`logs/stage3_v2_orientation.json`，退出码 0，1040.2s）：`ep 16/21/80` 通过、`ep 9/46/88` 失败（3/6 = 50%），其中 `ep 9`（Colab OK→CPU FAIL）与 `ep 21`（Colab FAIL→CPU OK）出现随机种子/运行路径翻转。
- **合并 8 题逐步 trace（`ep 3/4/9/16/21/46/80/88`）实测**：
  - 接触前 XY 误差已很小（`1.9–11.0 mm`，其中 3 个失败案例 `ep 9/4/46` 仅 `1.9 / 3.4 / 5.7 mm`）。
  - 接触前夹爪闭合轴与物体窄轴夹角呈现 **8/8 完全分离**：3 个成功题均为 `<45°`（`18.0° / 29.3° / 44.8°`，物体平移 `2.7–6.0 mm`）；5 个失败题均为 `53.9°–84.2°`（`53.9° / 67.5° / 68.9° / 82.7° / 84.2°`，被活动爪推走 `28.9–93.9 mm`）。
  - 腕角时序显示策略在 step 0–30（Home→悬停）锁死一个错误腕角（如 `ep 4/46/9/88` 专家需 `+80/+80/-70/-80°`，策略均坍缩到 `-21° ~ -17°` 附近），step 30–75 悬停看清物体后几乎不再纠正；对应 `collect_sim_data.py` 第 240 行悬停恢复仅注入 `±14°` 腕角扰动，从未示范大幅腕角视觉伺服纠偏。
- **100 题冻结集全量交叉统计（v1 vs v2）**：
  - **圆/方物**（`red_cube` / `blue_cylinder` / `teal_bottle`）：v1 `31/37 (83.8%)` → v2 **`35/37 (94.6%)`**（已超 90% 验收线）。
  - **长条物**（`earbuds_case` / `green_block` / `yellow_eraser` / `orange_capsule` / `purple_block`）：v1 `40/63 (63.5%)` → v2 **`41/63 (65.1%)`**（仅 +1 题）。
  - 长条物失败强聚集于大腕角与径向接缝区：`|roll_opt| ∈ [75°, 95°)` 仅 **`7/19 (36.8%)`**，`roll_opt ≥ +50°` 仅 **`8/19 (42.1%)`**，`|want @ radial| < 0.50` 仅 **`12/27 (44.4%)`**；近基座 `x < 0.225` 长条物仅 **`11/24 (45.8%)`**（同区圆/方物 `11/11 = 100%`），未见 `purple_block` 4 次失败中有 3 次（`ep 88/90/94`）在 Home 姿态完全不在腕摄视野内（`wrist_home_px = 0`）。
- **视觉与评测工程盲区核出**：(a) 前摄目标掩码中位面积仅 `208 px`（约 `14×14 px`）且中心被 9px 白点+2px 洋红边覆盖，冻结 SigLIP 难判细小朝向；(b) `make_wrist_zoom`（`x: 20%..80%`）因腕摄偏置在近距将目标右半边裁出画面；(c) `eval_smolvla_sim.py` 在全部 13,092 步逐帧执行渲染与预处理（实际仅 ~870 步重规划），导致 Colab 100 题耗时 44.5 分钟。

### 2026-12-05（v2 两题诊断完成）

- 已在现有评测器加入 `--episode-indices`、`--inference-seed`、`--trace-jsonl`；子集保持原始 seed/target/80-20 分界，独立输出，保留 4 cm + 连续 6 帧判据。CPU 完整 checkpoint 严格加载避免重复下载基座权重。
- 11 项测试通过，涵盖 trace 开关前后的逐步动作一致、物理前后状态连续、原始题号映射和子集统计分母。独立只读审查无阻塞项；已补强逐步动作比较。录制两题时显式使用 `--video-episodes 6`，因为该参数仍按原始题号筛选。
- 首轮执行中断于 ep 3 step 195；隐藏 WSL 进程重跑完成，退出码 0。同种子重跑前 195 步指令、状态、抓取判据完全一致；两题全部 400 步按记录动作做纯物理重放，物体位置最大误差均为 0。视频全量解码 400 帧；中断副本及临时抽帧已清理。
- 黄橡皮：最高抬升 0.25 cm，最终平移 43.66 mm；step 70 闭合轴相对物体窄轴偏差约 67.7°，随后逐渐增大。step 75 活动颚对物体的世界 Z 向合力约 -11.33 N，桌面支撑约 +11.55 N，说明本次在下压/推移而非有效举起。后段失去夹爪接触。相邻指令腕角最大变化约 5.20°，没有观察到 ±180° 跳变。
- 绿积木：最高抬升 4.26 cm，只有 step 199/200 满足完整成功判据，最长连续 2 帧；最终平移 48.64 mm。step 75 闭合轴与窄轴偏差约 83.5°，接触后接近 90°。末帧指令 FK 与实际固定指尖 Z 均约 62.63 mm，此时不能简单归咎于执行器达不到指令高度；本次可确定的是达标过晚，尚不能断言延长后是否稳定。
- 特权专家参照：仅在诊断运行中固定相同 S4、初始 Home，关闭恢复注入；初始关节、物体位置/朝向与学生记录逐项一致。黄橡皮 101 步、末帧抬升 6.97 cm、腕角选择 10°；绿积木 102 步、末帧抬升 4.90 cm、腕角选择 80°，均通过最后 8 帧稳持。专家使用真值，这不是学生策略分数，也没有证明单改腕角就能修复失败。
- 诊断代码已演进，原训练上传包保持冻结；以后若在 Colab 运行诊断，需要上传当前 `eval_smolvla_sim.py`，不能假定旧训练包包含新参数。

### 2026-12-04（v2 checkpoint 收到并核验）

- 模型位于 `logs/pretrained_model/`，共 10 个文件，含权重、模型/训练配置、前后处理配置与状态、本地 tokenizer；所有处理器引用文件存在。
- 权重文件 906,712,552 字节，500 个张量、450,046,176 个元素，全部有限；两个归一化状态文件各 100 个张量，全部有限。动作/状态 mean、std 与本地 v2 数据统计一致。
- `train_config.json`：v2 数据集、smolvla_base、steps=20000、batch_size=32、resume=false、use_amp=true、seed=1000。没有从 batch size 推断 GPU，也未把目标步数当成训练 loss 记录。
- WSL 原环境缺少推理依赖，已安装 `lerobot[smolvla]==0.7.0` 所需组件（transformers 5.22.2、accelerate 1.16.0 等），原 torch 2.15.0+cpu 保持不变。严格加载通过：只在内存关闭重复下载 VLM 基座权重，构建结构后加载用户完整 checkpoint，`strict=True` 验证，无模型文件修改。
- 权重 SHA-256：`161f15b09fc25ba75ecbe27f1d5c718cf25f04b24a15fa8232b78fa2827539c5`；完整性与运行检查记录在 `logs/stage3_v2_checkpoint_audit.json`。
- 单次推理冒烟通过：S4 seed 2003 黄橡皮场景，三路图像 + 状态经保存的处理器与模型生成 6 维有限动作。4 CPU 线程首次动作块推理 13.99 秒；只验证推理链可运行，尚未执行整集闭环或复现原失败，不替代 Colab 成绩。

### 2026-12-04（v2 成绩回传与逐题核验）

- 后续收到样例视频：1028 帧与录制的 8 题步数完全吻合；抽帧核查两次失败及红方块成功对照，并逐帧读取绿积木 step 150–199 高度字幕。黄橡皮未有效抓起；绿积木后段抬起但未持续达到高度门槛。未获得 ±180° 翻转的证据，不能诊断所有失败。一次性抽帧图片看完即清理，原视频保留。
- 总分 76/100，已见 60/80，未见 16/20；160 步与 200 步相同，未达到验收目标。
- 逐行、各物体与分组汇总一致，冻结 seed/target 安排与 v1 一致；修复 16 题、退步 11 题。提示词、数据量/质量和专家动作同时改变，不能单因素归因。
- 24 个失败中 23 个最高抬升不足 4 cm；ep 4 峰值 4.22 cm 也不能证明连续接触满足。下一步需要视频/训练记录，不能从成绩单直接诊断腕角翻转或训练不足。
- 本轮仅分析日志并更新进度，未改策略、重训或操作真机。

### 2026-12-03（Stage 3 v2 本地数据与上传包完成）

- 用户确认：确定性腕角选支、每集保持分支、允许必要边界切换；从 smolvla_base 重新微调20k，保留v1。
- 关键修复：离线编码默认30帧队列造成的丢帧；最终8帧逐帧验证稳持；圆柱/方块小腕角，方块对角线开口；耳机盒/绿积木36mm开口余量与双倍配额。
- 正式采集：480/482，51,862帧，365集恢复轨迹。每路完整解码51,862帧；时间戳和每集区间一致，1,440个LeRobot读取样本通过。
- 上传包：164.9MiB，含代码、数据、19个网格和manifest。新Colab使用独立v2目录及包哈希绑定，首次基座重训；评测保留160步对照口径并延长至200步。
- v2模型尚未训练/评测，不把专家数据成绩当作模型验收。

### 2026-12-03（v1 评测与 v2 接手）

- v1 日志：综合 71/100，已见物 52/80，保留两类未见物 19/20。提示词与腕角的因果解释未经消融；旧分析的“随机翻转”“彻底验证开放词汇”等表述已撤回。
- 用户选择选项 1，进入 v2 数据与评测修订，具体实施和待确认事项见顶部。

### 2026-12-02（Stage 2 验收完成：360 集视觉提示 SmolVLA 数据集与 AutoDL 一键包就绪）

- **用户决策落地**：按用户拍板直接上 `lerobot/smolvla_base` (450M)，先专攻任意多物精准 Pick。实查 `lerobot 0.7.0` 源码确认 `smolvla_base` 固定走 3 路 `256×256` RGB 槽位（空相机仍过 SigLIP），故将 `camera3` 设为 2× 腕部指尖特写（零硬件/算力增量）。
- **视觉与底层排障**：发现并彻底修复三处隐蔽坑：(1) MuJoCo 4.1 默认 `offsamples=4` 导致分割掩码边缘 ID 混色泄露到机械臂底座 → 设 `offsamples=0` + 独立半分辨率分割渲染器根除；(2) Linux 下 EGL 后 `fork` 触发 D3D12 `EGL_BAD_ALLOC` → 改为 `spawn` 进程池 + 异步滑窗流水线；(3) `lerobot 0.7.0` `batch_encoding_size > 1` 上游 `NoneType` 崩溃 → 切为 `streaming_encoding=True` + H.264（零临时 PNG，仅 `0.34 MB/集`；离线默认队列丢帧问题见本轮核查）。
- **全量数据采集与审计**：本地 WSL2 免费采集 **360 集**（`360/364 = 98.9%` 特权专家在全套 S4+DR 下一次抓起成功，4 条失败自动丢弃），共 **`38,907` 帧 @ 20 Hz**，6 类物体严格均衡（59–61 集/类），含 **269 集（74.7%）** `1.2–3.4 cm` 偏移主动对准恢复轨迹，曾做 LeRobot 回读，但本轮逐帧解码发现漏帧，原完整性结论撤回。
- **AutoDL 一键交接**：完成 [eval_smolvla_sim.py](eval_smolvla_sim.py)（含 80 题 S4 已见物 + 20 题 `purple_block`/`teal_bottle` 全新未见物零样本评测 + MP4 回放）与当时的 AutoDL 启动脚本（现已被 Colab notebook 替代），并将代码、MJCF/URDF 与 360 集数据统一打包为 **`datasets/autodl_smolvla_bundle.tar.gz`（118 MB）**，准备上卡开训。

### 2026-12-02（Stage 1 验收完成：MuJoCo 数字孪生落地与 4A 250 次尸检归因）

- 转向 Sim-First 路线 A；WSL2 安装 `mujoco 4.1.0`（Mesa/EGL D3D12 硬件加速 `240 fps @ 224×224`），接入官方 Menagerie `robotstudio_so101`（FK 与 URDF 误差 `0.0032 mm`），跑完现有 4A 的 5×50 题（250 次）消融尸检：`S0 94%` / `S3 90%` / `S1 60%` / `S2 58%` / `S4 48%`，精确定位 16–29 mm 开环定位误差与闭眼下抓为失败主因；同步排查出 `.env` Gemini 预付额度耗尽（`402`）。

### 2026-12-01 — 2026-12-02（历史真机 4A 阶段归档）

- 真机 4A 串口透传、双摄 HTTP 桥（`20–23 fps`）、从臂标定、URDF FK/IK 与安全护栏全部保留在仓内待 Stage 4 回迁复用。
