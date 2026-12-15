# 项目进展与交接文档（PROGRESS.md）

> 新对话接手入口：请先读 [AGENTS.md](AGENTS.md)，再读本文件，即可直接从「当前状态」继续推进。

## 当前状态快照

- **主线与最终状态**：Sim-First · 零遥操作路线 A **Stage 1 → Stage 4 全阶段正式闭环收官！** 已在物理白臂 SO-ARM101 + 双普通 USB RGB 摄像头 + 无独显笔记本 CPU 上，以 **0 遥操作、0 真机训练数据、0 仿真真值掩码**，实测跑通 **纯自然语言（Gemini Robotics-ER 2）→ 跨视角 EdgeSAM → Visual-Prompted ACT v3 → 真机抓起并自动轻放归位** 全链路。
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

- **动作空间与最优重规划步长**：20 Hz 绝对关节位置 + 夹爪开度；ACT v3 配置 `chunk_size=32`（1.6 s）匹配 `replan_steps=32`（`eval_sim_policy.py` 与 `train_colab.ipynb` 默认值已同步更新为 `32`），恰好对应每阶段 1 次视觉重规划（Home→悬停→腕部对准+下抓→闭合+举起，全抓仅需 3–4 次推理）；配合 EdgeSAM-3x ONNX 跨视角桥接单周期 `1.00–1.09 s`，在 1.6 s 窗口内留有充足余量。
- **冻结 100 题评测口径完全不变**：`seeds 2000..2099`、80 已见 + 20 未见（`purple_block`/`teal_bottle`）、S4 扰动、抬升 ≥4.0 cm 且连续接触稳持 6 帧；Stage 3a/3b 产物与最终权重统一归档于 `logs/act_so101_vprompt_v3/`，旧 SmolVLA 中间权重/调试日志与一次性截图已清理（释放 `1.36 GB`），全部代表性对比图与真机演示视频保留于 `frames/`。
- **测试回归全通**：[test_sim.py](test_sim.py)（16/16 通过，含真机标定缩放、`prev_cmd` 防重力滞后与桌高软限位安全测试）+ [test_calibrate.py](test_calibrate.py)（5/5 通过）= **21/21 全部通过**。

## 待确认项

- 无阻塞项（Stage 4 已正式收官；后续如扩展 Pick-and-Place 抓放或大规模真机多物体批量压测，可基于现行 `run_real_act.py` 直接演进）。

## 下一步行动

- **日常演示与复现**：请直接按 [README.md](README.md) 的终端步骤启动 Windows 双摄桥 → 透传 `/dev/ttyACM0` → 运行 `python run_real_act.py --mode gemini --task "Pick up the purple bottle." --auto-release`。
- **工作汇报交付**：已同步生成图文精简版 Word 汇报文档 [SO-ARM101_项目技术汇报.docx](SO-ARM101_项目技术汇报.docx)。

**v3 上传包 SHA-256（归档）**：`137f8abbeab9bc0235b0b782644c967cac4e4c72bb653ad78b933033f81e016b`（权重在 `logs/act_so101_vprompt_v3/pretrained_model/`）。

---

## 文件索引

```text
D:\robot_arm\
├── AGENTS.md                   # 协作规则、Sim-First 路线 A 边界与工程原则
├── PROGRESS.md                 # 本文件：唯一进度真相源与新对话交接入口
├── README.md                   # 完整终端启动、标定、真机演示与仿真复现手册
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
