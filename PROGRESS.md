# 项目进展与交接文档（PROGRESS.md）

> 新对话接手入口：请先读 [AGENTS.md](AGENTS.md)，再读本文件，即可直接从「当前状态」继续推进。

## 当前状态快照

- **当前主线**：方案 4A（Gemini Robotics-ER 2 慢脑 + 本地 30 Hz 运动学/双摄视觉闭环，暂不部署 VLA，保留未来平滑扩展接口）
- **当前阶段**：`双摄通道 + 视觉慢脑（Gemini API）均已真机实测打通 → 等待机械臂串口接线完成 Phase 1 标定`
- **进度状态**：
  - WSL2 Python 3.12 虚拟环境（`~/.venvs/robot_arm`）及 `lerobot 0.7.0` / `google-genai 3.6.1` / `opencv 5.1.0` 全部就绪；
  - **双摄已实测跑通**：通过 [cameras.py](cameras.py) 的 Windows 本机 HTTP 桥（`uv run cameras.py --serve`，`http://127.0.0.1:8765`）向 WSL2 供流，实测 20–23 fps、延迟 53–78 ms、零花屏零丢包；
  - **视觉慢脑已实测跑通**：[agent.py](agent.py) 已打通 `gemini-robotics-er-2-preview`（必须走 `api_version="v1beta"`），在实拍全局画面上直接完成手机/空旷放置区/机械臂的像素级 `point` + `box_2d` + 朝向角定位，且多轮工具调用（`look → pick → place`）单步延迟 `1.4–2.6 s`、滑动窗口图像记忆裁剪工作正常；
  - 从臂串口尚未接线，待接线后走 `usbipd-win` 透传进 WSL2 完成首次标定，再进入 Phase 2（运动学 + 安全护栏 + 桌面标定）。
- **下一步行动**：
  1. 接上 SO-ARM101 从臂供电与 USB 数据线（优先用 USB-A 转 Type-C 数据线）→ `usbipd` 透传进 WSL2；
  2. 只读扫描总线舵机 ID 1..6 → 跑首次 `lerobot-calibrate` 与 `wrist_roll` 限位检查；
  3. 落地 Phase 2 的 `kinematics.py`、`arm.py`、`calibrate.py` 并把真机原语挂进 `agent.py` 跑通首条实体抓放闭环！

---

## 当前目录结构（保持清爽）

```text
D:\robot_arm\
├── AGENTS.md       # 协作规则、文件卫生与工程原则
├── PROGRESS.md     # 本文件：实时进展、定型方案与新对话交接入口
├── cameras.py      # 双 USB 摄像头采集 + Windows 本机 HTTP 桥（默认 front=2, wrist=1）
├── agent.py        # System 2 视觉慢脑（Gemini Robotics-ER 2 选点 + 多轮工具调用 + 滑窗记忆）
├── .env            # 本机 Gemini API Key（已被 .gitignore 排除，不入库）
└── .gitignore      # 排除缓存、API Key、本机标定与实时图像帧
```

> 注：WSL2 内对应路径为 `/mnt/d/robot_arm`（后续如遇到跨文件系统 I/O 慢，仅将 `.venv` 建在 WSL2 本地目录如 `~/.venvs/robot_arm`，代码仍保留在 `/mnt/d/robot_arm` 保持单一真相源）。

---

## 已确认事实（本机实测 + 用户确认）

- **硬件配置**：单台 SO-ARM101 从臂（Follower，已组装，**尚未跑过任何标定**）+ SO-ARM101 官方双 USB 摄像头（全局 + 腕部），无深度相机、无 Leader 主臂。
- **目标任务**：桌面物品抓取与摆放（Pick & Place）。
- **运行环境**：**WSL2 Ubuntu 22.04**（为后续升级 VLA 保持 Linux / LeRobot 生态一致）。
  - WSL2 内核：`6.18.58.1-microsoft-standard-WSL2`，已加载 `uvcvideo`、`cdc_acm`、`ch341` 模块；用户已加入 `dialout`、`video` 组。
  - WSL2 虚拟环境：`~/.venvs/robot_arm`（`uv 0.13.10` + Python `3.12.16` + `lerobot 0.7.0` + `google-genai 3.6.1` + `opencv 5.1.0` + `numpy 2.2.6` + `torch 2.15.0+cpu`）。
  - Windows USB 透传：`usbipd-win 5.3.0` 已安装并成功绑定/透传双摄至 WSL2（因火绒 `hrdevmon` 过滤驱动，首次 `bind` 需加 `--force`）。
  - **双摄实测配置（已跑通）**：
    - 经实测 `usbipd-win` 透传 UVC 摄像头存在同步传输（Isochronous）严重丢包花屏；已改为 **Windows 原生采帧 + 本机 `127.0.0.1:8765` HTTP 桥（WSL2 `mirrored` 模式直连）**，WSL2 内实测双路同时 `640×480 @ 20–23 fps`，帧龄 `53–78 ms`，画面完全无损清晰。
    - Windows 相机编号：`index=0` 为笔记本自带摄像头；**`index=2`（`32e6:9221`）= 全局俯视摄像头（`front`）**；**`index=1`（`32e6:9005`）= 腕部摄像头（`wrist`）**。
    - 启动命令（Windows）：`uv run D:\robot_arm\cameras.py --serve`（默认已设为 `--front 2 --wrist 1 --port 8765`）。
  - **待接线**：SO-ARM101 从臂控制板尚未接线，后续接上后通过 `usbipd-win` 透传进 WSL2（Bulk 传输无丢包）。
  - 本机显卡为 AMD Radeon 核显（无本地 NVIDIA GPU），对纯方案 4A 零影响；未来跑 VLA 训练/推理时可对接云端或局域网 GPU 主机。
- **VLM API（已实测打通）**：
  - 账号：Google AI Pro / Google AI Studio Key，已存入本机 `.env`（gitignored）。
  - 关键实测细节：`google-genai 3.6.1` 默认走 `v1`，而 **`gemini-robotics-er-2-preview`** 位于 **`api_version="v1beta"`**；已验证原生 `[y, x]`（0..1000）点定位、`box_2d`、物体朝向角 `angle_deg` 与多轮 Function Calling 全部可用。
  - 实测性能（`thinking_budget=256`）：单轮工具调用 `1.4–2.6 s`；多目标结构化 JSON 定位约 `6.1 s`（`in=1652, out=398 tokens`）。

---

## 方案 4A 定型设计（吸收 Astranomy + v1.0 PDF + `so101-claude` 精华）

### 1. 核心架构：System 2（Agentic 慢脑）+ System 1（本地 30 Hz 确定性原语）

| 层级 | 模块 | 关键设计（均有实证依据） |
|---|---|---|
| **System 2 慢脑** | `agent.py` (Gemini API) | • **绝不逐帧发关节角**（Astranomy 实测直控 API 95–97% 时间在干等），只负责语义理解、选点、调用高层原语、视觉核验与失败重试。<br>• **完整文本历史 + 最近 2–3 帧图**（Astranomy 表 A4 消融：完整文本+近期图达 95.7%，远超纯图历史 56.5%，同时大幅省图像 Token）。<br>• **中/低推理深度**（Astranomy Fig 15：xhigh 延迟涨 2.6× 费用涨 2.2×，成功率几乎无提升）。<br>• **不强制长篇计划模板**（Astranomy 表 A8：不强制写显式计划反而略高），简明说明并直接调工具。<br>• **强几何先验 System Prompt**（Astranomy Fig 10：补齐夹爪+相机几何让成功率暴涨 +53 pp）：注入 SO-101 基座坐标系、有效扇环、5-DOF 俯抓约束、单动颚偏置、以及实测的腕部夹爪投影锚点（非画面中心）。 |
| **视觉采集层** | `cameras.py` | • **双通道分离**（v1.0 PDF + `so101-claude`）：原始纯净帧保留给模型与未来数据采集；按需生成像素网格/局部 3× 放大图与调试监控图。<br>• 后台线程持续抓流（MJPG 640×480）+ 帧时间戳校验，杜绝 OpenCV 缓冲区旧帧。 |
| **System 1 执行层** | `kinematics.py` + `arm.py` | • **纯 numpy 官方 `so101_new_calib.urdf` 正逆解**（对齐 LeRobot 角度制，零重依赖）。<br>• **本地原子原语**：`look`、`pick`、`align_wrist_and_grab`、`place`、`move_to`、`turn_wrist`、`set_gripper`、`go_home`、`get_state`、`diagnose`。<br>• **真机关键保护与补差**：上电前 `Goal_Position = Present_Position` 防甩臂；到位后 2–3 步补差抵消 STS3215 重力下垂；轻握（`actual - 4%`）+ 夹爪位置判在爪防烧舵机；倾斜桌面防撞平面 + 关节限位 + 限速平滑插值。 |
| **标定工具** | `calibrate.py` | • **单从臂 4 块彩色胶带手扶轻触标定**：同时拟合全局单应性 $H$ 与倾斜桌面平面 $z = a + bx + cy$，并用第 5 测试点实测开环落点误差；支持胶带位置重锚对抗相机微移。<br>• **腕部锚点与固定颚屏蔽区标定**：用于高物体悬停后的局部雅可比视觉伺服对齐，消除普通双 RGB 的全局透视视差与舵机背隙。 |

### 2. 明确摒弃的旧误导点（防踩坑备忘）
- 不用单目相对深度（Depth Anything）直接算抓取高度；不用 STS3215 负载突变触发闭爪（仅做过载/温控诊断）。
- 不做 B-spline 关节轨迹让 VLM 输出（Astranomy 实证最差 37.3%，且本地 30 Hz 线性/缓动插值已足够平滑）。
- 现阶段不引入 D435i RGB-D 依赖、不搭 SAM 2.1 / SmolVLA / RTC / 复杂空目录框架；所有控制统一走 `arm.py` 单一安全出口，未来升级 4B（VLA / Orchestrated 监护模式）时直接平滑接入。

---

## 方案 4A 主线推进清单

- [x] **Phase 0：目录清理、规则建档与方案定型**
  - [x] 清理旧目录 PDF / HTML / `.pdf_review` 缓存垃圾
  - [x] 建立 `AGENTS.md`、`PROGRESS.md`、`.gitignore`
  - [x] 深度吸收 `so101-claude`、v1.0 PDF 与 NVIDIA SRL Astranomy 结论，定型 WSL2 + Gemini API 4A 架构
- [ ] **Phase 1：WSL2 环境、USB 透传与硬件首次标定**
  - [x] Windows 安装 `usbipd-win`（5.3.0 已就绪）
  - [x] WSL2 安装 `uv`、Python 3.12、`lerobot 0.7.0`、`opencv`、`google-genai`，配置 `dialout`/`video` 组并加载 `uvcvideo`/`cdc_acm`/`ch341`
  - [x] 写出 `cameras.py` 并实测跑通 Windows 本机桥 → WSL2 双摄同步无损采帧（`front=idx 2` 全局，`wrist=idx 1` 腕部，20–23 fps，帧龄 53–78 ms）
  - [ ] 接上 SO-ARM101 从臂串口并透传至 WSL2 Ubuntu 22.04（验证 `/dev/ttyACM*` 或 `/dev/ttyUSB*`）
  - [ ] 核对舵机 ID 1..6，完成首次 `lerobot-calibrate` 从臂标定与 `wrist_roll` 限位检查
- [ ] **Phase 2：底层运动学、安全护栏与桌面/腕部标定**
  - [ ] 接入官方 `so101_new_calib.urdf` 与 `kinematics.py`（纯 numpy FK/IK）
  - [ ] 写出 `arm.py`（开机同步防甩臂、限速平滑、重力补差、倾斜桌面防撞、轻握、诊断）并空载低速实测
  - [ ] 写出 `calibrate.py`，完成 4 胶带手扶触点标定 + 第 5 点开环误差实测
- [ ] **Phase 3：Gemini API 最小抓放闭环（全局视角）**
  - [x] 配置 `.env` 中的 `GEMINI_API_KEY`，锁定 `gemini-robotics-er-2-preview` (`v1beta`) 并在实拍桌面图验证选点、`box_2d`、朝向角与多轮工具调用（[agent.py](agent.py)）
  - [ ] 将 Phase 2 真机原语（`look / pick / place / go_home / get_state`）挂入 `RobotAgent`，跑通首条实体端到端抓放闭环
- [ ] **Phase 4：腕部相机近距精调（消视差与背隙）**
  - [ ] 标定腕部夹爪锚点与定颚遮挡区
  - [ ] 接入悬停后在线 1 cm 局部雅可比伺服对齐 + 抬升后双摄在爪核验，提升有高度物体的抓取稳健性
- [ ] **Phase 5：多轮纠错与任务打磨**
  - [ ] 优化完整文本历史 + 最近 2–3 帧滑窗记忆，验证抓空/偏位自动重试
  - [ ] 针对实际测试物品记录成功率、耗时与 Token 消耗；按需开启标准数据落盘钩子为后续 VLA 铺路

---

## 交接日志

### 2026-11-30
- **清理与建档**：删除过时 PDF/HTML/`.pdf_review` 垃圾，建立 `AGENTS.md`、`PROGRESS.md`、`.gitignore`。
- **深度调研**：完整阅读 `omjambhale/so101-claude` 源码、用户提供的 v1.0 方案 PDF，以及 NVIDIA SRL `Astranomy`（Oct 2026）全文消融数据（Policy Configurations、Action Space、Prompt Geometry、Context History、Tool Use、Explicit Planning、Timing & Cost）。
- **锁定决策**：确定在 **WSL2 Ubuntu 22.04** 上开发运行（为未来 VLA 留路），从零做首次标定，采用 **Gemini API（Google AI Pro）+ 方案 4A 精简 5 文件分层架构**。
- **下一步**：等用户确认方案无异议并准备好连接从臂与双摄像头后，立即开始 Phase 1。
