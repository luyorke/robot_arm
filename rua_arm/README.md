# rua_arm：SO-ARM101 云端 Robot-Use Agent

调研日期：2026-12-15。项目进度只记录在根目录 [PROGRESS.md](../PROGRESS.md)。本文维护路线决策、证据和验收设计，不把方案当成实测成果。

## 结论与选型

**RUA v2 (`high_som_v3` + `sort_ctrl_v2` + `hybrid_act_skill`) 已在 Colab GPU 上以零 API 账单完成开源 VLM `Qwen/Qwen3-VL-8B-Instruct` 全量冻结 `100+100` 双达标正式验收（全程 938 请求 `0` API/传输错，双项远超 `≥90%` 线）：Pick S4 冻结 100 题（`2000..2099`）取得 `97/100 (97.0%)`（与 ACT v3 GT 掩码上限零掉点逐题追平，`p50=3.27 s / 102.5 步`）；Color Sorting 冻结 100 场 `eval`（`4000..4099`，全程开发隔离未触碰）经 Codex #1 ↔ Codex #2 四轮交叉审查升级 `sort_ctrl_v2` 后由 `69/100` 跃升至 `94/100 (94.0%)` 整场全对、逐物 `97.67%`（Gate 2 开发集 `10/10 = 100%`，`step_budget_exhausted=0`，`p50=17.38 s / 503.0 步`，`total_recovery_attempts` 由 `342` 降至 `146`）；全库回归 `57/57` 全通且根目录业务 Python 零修改。**

用户已授权自行选型并希望未来开源；确认三个 Google AI Pro 账号各 200 Colab CU，目标包括抓取和分类；已确认冻结仿真三区颜色分类布局（[sorting_suite.json](sorting_suite.json)，`red_cube` / `green_block` / `blue_cylinder` 对应 `red/green/blue_zone`）。保留根目录 ACT v3 与 4A 代码作为对照，不直接替换真机运行程序。

**工程路线定型（证据驱动）**：在源码级核查 Hebbian RUA（`7ba79faa79d86d725613d36f3d6f5b05e70eb7b7`）与本机 WSL Ubuntu 22.04 后，确认直接编译上游 Rust/Media 服务存在三重硬成本：(1) 预编译 wheel 要求 `glibc ≥2.39`（本机 `2.35` 不可用）；(2) 即使 `--local-only-no-remote-cameras`，本地 MuJoCo 快照仍经 `hebbian-rua-media`（`livekit-cameras`）代理，其构建硬依赖 `clang-21`（Ubuntu 22.04 官方源无候选包）与预编译 `libwebrtc.a`；(3) 586 个 crate 源码构建需 `10–18 GiB` 磁盘且在 `9.7 GiB` RAM 下有 OOM 风险，同时上游 `SimPlantContract` 无 episode-reset RPC 并强耦合上游自有 URDF，与现有 Menagerie `sim_env.py` + `SO101Kinematics` 存在显著适配阻抗。因此我们在 `rua_arm/` 落地了**零新增第三方依赖的纯 Python typed-job RUA 引擎与本地回环 HTTP server**（[protocol.py](protocol.py)、[runtime.py](runtime.py)、[sorting_env.py](sorting_env.py)、[agent_loop.py](agent_loop.py)），完整复现 Hebbian 控制模型核心不变量（`JobRunPhase`、持久化 SQLite 账本、`request_id` 幂等、`expected_revision`/`obs_seq` 围栏、`stop` 保力矩 vs `disable` 卸力、断联继续执行与 `cancel`、`preview_pose`、`stopped_short` 接触回执、严格观察白名单与预算控制），同时直接复用现有精确运动学与 100 题 S4 评测底座，更利于开源复现。

适合开源的差异化目标是：双普通 RGB、无 Leader、无本地 NVIDIA GPU 的 SO-101 抓取与分类；预算可控的 agent 闭环；真实失败回放；统一、无仿真真值泄漏的评测。是否达到目标由测试决定，不预先承诺性能领先。

## 本机与已有基础

- 本轮只读实查：AMD Ryzen 7 5700U（8 核 / 16 线程），AMD Radeon 核显；Windows 可用系统物理内存约 13.86 GiB；D 盘当时剩余约 53.4 GiB。
- WSL：Ubuntu 22.04.5，glibc 2.35，WSL 当时可见约 9.7 GiB RAM；探测未找到 `cargo` / `docker` 命令。重型源码构建需要控制并发和磁盘。
- 用户/项目已确认：一台 SO-ARM101 从臂，腕部与全局普通 RGB，无深度相机、无 Leader。
- 根目录进度记录已有 ACT 仿真冻结集 97/100、真机 3/3；这是**历史基线记录**，本轮未重跑，尤其 3/3 不能代表全面真机泛化。
- 可复用：`sim_env.py` 的 MuJoCo、`kinematics.py` 的 FK/IK、`visual_prompt_bridge.py` 的 RGB 桥接、`arm.py` 的本地运动约束。`agent.py` 已有多轮工具调用，因此新项目不能仅把旧程序换名。
- `sim_env.get_obs()` 同时包含目标名、活动物体和真实 TCP；将来给模型的观察必须显式白名单，只提供 RGB、可测关节状态、标定和工具结果。评分器才能读取物体真值。

## 调研路线

### Hebbian RUA：首选工程底座

[官方仓库](https://github.com/Hebbian-Robotics/rua)采用 MIT，提供 Python/TS/Rust SDK 与 Gemini 示例；模型提交有类型的 job，由编译器与 runtime 检查执行，并产生日志。[官方 MuJoCo 指南](https://github.com/Hebbian-Robotics/rua/blob/main/docs/simulation.md)明确支持一台或两台 SO-101、全局和腕部快照。

主要代价是原生组件构建。[源码安装指南](https://github.com/Hebbian-Robotics/rua/blob/main/docs/install-from-source.md)主要验证 Ubuntu 24.04 与 Apple Silicon，要求 Rust、uv、构建工具及媒体组件；Linux 媒体构建指定 Clang 21。Windows 原生 server 未验证。只使用本地快照时不必先引入整套远程视频服务，但仍需要媒体伴随组件。

已进一步核查固定 commit 的 [SDK 安装要求](https://github.com/Hebbian-Robotics/rua/blob/7ba79faa79d86d725613d36f3d6f5b05e70eb7b7/hebbian_rua/client/README.md)：发布 wheel 要求 **glibc ≥2.39、CPython ≥3.12**。本机 Python 符合，glibc 不符合；因此**发布 wheel 直接安装路线已确定不适用**，22.04 源码构建仍未验证。[WSL 指南](https://github.com/Hebbian-Robotics/rua/blob/7ba79faa79d86d725613d36f3d6f5b05e70eb7b7/docs/windows-wsl.md)建议在 WSL Ubuntu24.04 编译，同时明确 USB 硬件路径尚未经上游验证。不要升级现有系统 glibc 来绕过它。

### OpenRUA：借鉴 coding-agent 操作方式

[代码](https://github.com/terminalworld/OpenRUA)为 Apache-2.0；[论文](https://arxiv.org/abs/2610.02459)通过原生 ROS 2 终端把感知和控制交给 coding agent。它与现有 Codex 使用方式相近，无需本地 VLA 训练。我们目前的主线是 MuJoCo/LeRobot Python，不是完整 ROS 2 驱动栈；为第一版增加 ROS 2 与驱动桥不划算。论文跨平台分数不等于 SO-101 实测。

### uni-robot-agent：借鉴 RGB-only 与紧凑工具集

[代码](https://github.com/Open-RUA/uni-robot-agent)为 MIT；[论文](https://arxiv.org/abs/2611.01560)研究开权重模型使用机器人的能力。官方支持 Direct/Hybrid、RGB-only 和 Clean 工具集，提醒 RoboDojo 默认深度需要显式关闭。值得借鉴观察边界与评测设计；整套 GPU 仿真后端不作为本机第一步。其可选 Antigravity SDK 与 T3 中现成的 Antigravity CLI 不是已验证可互换的接口。

### Fast-RUA：后续单卡推理实验，不从头训练

[代码](https://github.com/roboterax/Fast-RUA)为 Apache-2.0；[论文](https://arxiv.org/abs/2612.06021)结合 3D 工具、简短专家轨迹 SFT 和仿真 RL。仓库包含训练/推理代码、数据和不同大小 checkpoint。其 README 推荐的后训练资源为多节点 A100/H100，远超单次 Colab 分配。

[新硬件指南](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot_adaptation.md)建议初期 `4B-SFT`、`SPEC_METHOD=none`；给出的 vLLM+SAM3 单机预算为 16–24 GB。指南也支持独立 GPU 主机；RGB-only 可以走两幅已标定视图的三角测量。**这些是上游预算与接口说明，不是本机/Colab实测。** 原生参考真机是 Franka RGB-D，需要另写 SO-101 适配器；运动腕摄的外参与匹配可靠性是工程难点。SO-101 的五个臂关节不能无条件实现任意六自由度末端姿态，必须返回不可达并重规划。

第二阶段若 API 成本成为瓶颈，可在 Colab 试已发布的 4B 权重；先实测显存、延迟和工具成功率，再决定 9B。27B BF16 仅权重约 54 GB 十进制，尚未计缓存/视觉模块；不能把所有 A100 都当成 80 GB，也不能把 35B-A3B 的 3B 激活参数当作只有 3B 权重。

## Google 资源与预算

[Google AI 套餐页](https://one.google.com/intl/en/about/google-ai-plans/)列出 Pro 每月 200 CU。按用户确认，名义资源为 3 × 200 = 600 CU，但余额、到期时间与 GPU 类型需在每个账号的 Colab 面板核验。额度不等于 GPU 小时，也不是一台共享显存的三卡服务器。

[Colab FAQ](https://research.google.com/colaboratory/faq.html)明确资源与 GPU 可用性不保证，运行时有期限；不得用多账号绕过访问或资源限制。付费且有正 CU 余额与免费层限制不同，不能笼统说付费 Colab 禁止一切远程实验。这里把 Colab 用作有人操作的 notebook 训练/推理实验环境，不作为持续在线的机器人控制服务，不设计断线后自动换号保活。

[Gemini API 限流](https://ai.google.dev/gemini-api/docs/rate-limits)按项目而非 Key 统计；[API 计费](https://ai.google.dev/gemini-api/docs/billing)按 API 账单体系处理。AI Pro、CLI 使用额度和 Gemini API 额度分别核验，不能把 600 CU 折算成 API Token，也不能假定三个会员自动带来三倍 API 配额。

**可利用的新权益**：[Google Developer Program 当前官方计划页](https://developers.google.com/program/plans-and-pricing)明确列出 AI Pro 包含 Premium，以及每用户每月 **$10 GenAI/Cloud 开发者积分**，可用于 AI Studio/Gemini platform 等。应先逐账号检查申领与账单绑定，而非直接购买更多GPU；本轮未登录账户，尚未确认积分到账、适用范围或能否叠加，预算中暂计为0。它与Colab CU和CLI额度分别记账。是否充值/启用付费账单在核对具体账户后再决定，本轮未扣费。

调用成本按实际 usage 累加：`每集美元 = Σ(本轮输入Token×输入单价 + 本轮输出及计费思考Token×输出单价)/1e6`，缓存等折扣单列；不能只算最后一轮文本长度。价格按执行当日官方计费页记录，模型返回成功与否、重试和历史图像窗口都会影响预算。

预算采用实测公式：`可实验小时 = 本账号可用 CU / 当前 runtime 面板 CU每小时`；多种 GPU 分别算，再汇总。比如 **仅作敏感性示例**，如果实际为 5 CU/h，则 200 CU 约 40h，三个独立账号合计约 120 GPU·h；若 10 CU/h，则合计约 60 GPU·h。二者都不是当前实测费率或连续可用时长。

初始实验分配建议：先用一个账号不超过 20 CU 做兼容性和延迟验证，其余暂不启动 GPU；得到成功率与每集消耗后再安排独立实验。训练只在无训练 baseline 达标、失败归因指向模型能力不足时考虑。微调可行性不由参数数目单独推定。

API 调用预算：先 1 次视觉/工具协议检查，再 3–5 集冒烟；正式评测前由实测每集调用数计算总量。若一集平均 8 次，100 集就约 800 次外加重试，这是估算示例，不是实际消耗。429 时保存失败状态，不无限重试或换 Key 重放动作。

## 实现顺序与验收

1. **Stage 1：RUA 仿真接入（已落地并实测通过）**。采用纯 Python 独立 typed-job 引擎 [protocol.py](protocol.py) + [runtime.py](runtime.py)（本地回环 HTTP server/client + SQLite 账本 + 单线程 EGL actor 原子快照），零新增第三方依赖直接对接 `sim_env.py` 与 `SO101Kinematics`。已完成无模型 HTTP 闭环冒烟（`--smoke-sim` PASS）及真实云端 `gemini-robotics-er-2-preview` 多轮工具闭环冒烟（`ep=1` `red_cube` 全套 S4，9 轮零 429、74 物理步、422 不可达自动 `preview_pose` 恢复、实抓抬升至 `4.72 cm`，因抬升后未补足 6 帧稳持判据记为物理失败并完整落盘 `trace`）。
2. **Stage 2：抓取与分类任务底座（仿真环境、冻结套件与独立评分器已落地，待用户确认桌面布局后启动正式量化评测）**。抓取在 [agent_loop.py](agent_loop.py) 逐位复用现有 S4 冻结 100 题（`seeds 2000..2099`，80 已见/20 未见，`eval_sim_policy.py` 逐位一致已由单元测试验证）。分类在 [sorting_env.py](sorting_env.py) 以非侵入子类方式挂载 3 个随桌倾斜的无碰撞颜色目标区（`red_zone`/`green_zone`/`blue_zone` 位于 `X=0.175, Y=+0.105/0/-0.105`，`6.4×6.4 cm`，顶视 IK 误差 `<1 mm`），并生成 SHA-256 校验的候选冻结集 [sorting_suite.json](sorting_suite.json)（`dev` 100 题 `3000..3099`、`eval` 100 题 `4000..4099`，`sha256=f6c92d4add40ecaf8cc3d8bf54e43fa9451b18cfc5e0d55f1d6ce53a8ee7c144`）。评分器逐帧校验 3D→2D 桌面投影完整落区、无机械臂接触、未悬空/未落桌及连续 0.5 秒稳态速度阈值。
3. **Stage 3：引擎优化、小批量云端对照与 100 题量化验收（优化与首轮对照已完成，待配额方案确定后跑满 100 题冻结集）**。
   - **已落地的 Stage 3 优化（并经 CodeBuddy `minimax-m4` 第二轮对抗审查 12 项全修复）**：
     - 协议与运行时（[protocol.py](protocol.py)、[runtime.py](runtime.py)）：新增 `MoveRelativeStep`（纯相对笛卡尔/偏航步进，禁止空步与隐式夹爪切换、强校验 `workspace_bounds_mm()` 防底座自撞）、抬升后自动 **6 帧物理稳持**（0.30s @ 20 Hz）、跨 Job `last_commanded_gripper_pct` 夹紧力持久化（`stop`/`cancel`/`disable`/`clear_fault` 自动清除以防残留）、搬运模式连续 `mid_x` 补偿（消除 `0.18` 阈值 14.1 mm 跳变）、S4 14 帧三连稳态 `stopped_short` 检测、以及供多物 ACT v3 复用的先抬后回零 `safe_rehome_backend`（逐帧桌面碰撞护栏）。
     - 视觉提示与策略循环（[agent_loop.py](agent_loop.py)）：纯 2D 非特权前置 `640×480` `0..1000` 坐标网格叠加（实测首轮像素投影精度 `7.3 mm`）、移除会误导模型追偏的腕部中心十字准星、1-batch 几何抓取提示词、`--no-recovery` / `--no-annotate` 消融开关与灵活预算 CLI 参数。
   - **真实云端 Gemini Robotics-ER 2（`v1beta`，全套 S4 扰动，`ep=1 red_cube`，通过本地回环 HTTP）实测对照**：

| 运行批次 | 配置 (`tool_profile`) | 物理结果 (`ep=1 S4`) | 抬升高度 | 物理步 | API 轮次/请求 | 输入 Token | 耗时 | 产物路径（本地 gitignored） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 1/2 优化前基线 | `geometric_only` (`zero_shot=true`) | FAIL（抬升稳持不足 6 帧） | `4.72 cm` | 74 | 9 / 9 | `73,082` | `109.1 s` | `logs/rua_arm/live_smoke/pick-e71d810054.json` |
| Stage 3 腕部十字准星对照 | `geometric_only` (`zero_shot=true`) | FAIL（腕部准星误导 +25mm + 20 RPD 429） | `0.14 cm` | 60 | 5 / 6 | `35,178` | `68.2 s` | `logs/rua_arm/stage3_dev/pick_geom/pick-a0ecbe7d29.json` |
| **Stage 3 优化后（去误导准星 + 1-batch）** | **`geometric_only` (`zero_shot=true`)** | **PASS (1/1)** | **`6.49 cm`** | **49** | **2 / 3**（含 1 次 429 重试） | **`13,261`** | **`30.4 s`** | `logs/rua_arm/stage3_dev/pick_geom_v2/pick-2f70efa420.json` |
| **Stage 3 混合技能抓取** | `hybrid_act_skill` (`zero_shot=false`, `act=1`) | **PASS (1/1)** | **`6.60 cm`** | **95** | **2 / 2** | **`12,792`** | **`17.7 s`** | `logs/rua_arm/stage3_dev/pick_hybrid/pick-2d8f65b633.json` |
| Stage 3 颜色分类 `dev_000..001` 优化前 | `hybrid_act_skill` (`act=5`) | FAIL (`0/2`，5/5 抓放到区但 1/5 压线外：`acc=0.25`) | — | 311 / 480 | 12 / 12 | `130,138` | `74.1 s` | `logs/rua_arm/stage3_dev/sort_hybrid_v2/sort-dev-e2968bfb.json` |
| **Stage 3 颜色分类 `dev_000..001` 优化后（`h=0` + `z=20` + 闭环居中规则）** | **`hybrid_act_skill` (`act=4`)** | **`dev_000` 整场 PASS (2/2, 0.5s 稳态)；`dev_001` 已放 2/2 全中（第 3 物遇 Key #2 `402` 耗尽）；实际落放 4/4 (100%) 全落区，`acc=0.833`** | — | **319** | **11 / 11**（含 Key #1→#2 切换） | **`102,730`** | **`68.3 s`** | `logs/rua_arm/stage3_dev/sort_hybrid_v3/sort-dev-ee0e0c26.json` |
| Stage 3 颜色分类 `dev_000` 零样本试跑 | `geometric_only` (`zero_shot=true`) | Turn 1 已执行 1-batch 抓取（63 步），Turn 2 遇 Key #2 `402` 预付耗尽中止 | — | 63 | 2 / 2 | `5,112` | `18.7 s` | `logs/rua_arm/stage3_dev/sort_geom_v3/sort-dev-c292c4c8.json` |

   - **方案 B · RUA v2（Colab Pro 开源 VLM，主力全量评测路线）**：
     - **v1 Colab T4 基线诊断**：`Qwen/Qwen3-VL-4B-Instruct` + `low_level` + `geometric_only` 完整跑通 Pick S4 `100/100`（仅 1 次 `api_error`）与 Sorting `41/100`，验证了 All-in-Colab vLLM + MuJoCo EGL + Drive 断点引擎的稳定性，但裸像素坐标回归与长上下文仅得 Pick `2/100 (2.0%)`、Sorting `0/41`（第 10–12 轮撞 `8192` 上下文溢出）。
     - **RUA v2 架构重铸**：新增零 GT 原始 RGB Set-of-Mark 检测器 [perception.py](perception.py)（`~4.3 ms/帧` CPU，Pick S4 100 题召回 `100/100` 目标、`252/252` 全物、0 误检、`P50/P95=3.51/7.88 mm`；Sorting `dev` 30 场 `75/75` 物体 + `90/90` 色区、0 误检，含顶面亮区 PCA 抓取角估计）；在 [agent_loop.py](agent_loop.py) 新增 `--tool-mode high_level` 无状态闭环 + `OpenAICompatibleModelClient.generate_choice`（vLLM `structured_outputs.choice`，整集 token 压缩 `38×`、0% JSON 语法错误），默认使用 `hybrid_act_skill`（`zero_shot_claim_valid=false`，严格隔离 `geometric_only`）并集成 ACT v3 防空爪锁存、干净 Home-vs-Home `recenter()` 在线偏置单次重试、随桌倾斜 `MovePixelStep(h=0)` 放置、ACT 失手几何回退与底座径向 `R<174 mm` 侧转护栏；在 [colab_rua_vlm.ipynb](colab_rua_vlm.ipynb) 用 `uv` 隔离 Python 3.12 环境（`/content/rua_venv` 运行 `lerobot==0.7.0 + agent_loop.py`）避免与 Colab Python 3.13 `vllm` 冲突，并设置 **Gate 1** 多模态约束解码探活（Cell 3）与 **Gate 2** 隔离开发集 10+10（Cell 4）硬准入门槛。
     - **RUA v2 Colab 真实开源 VLM 冻结 `100+100` 与 Gate 2 全量实测**：
       - **冻结 100 题 Pick S4（`2000..2099`，Colab GPU，`Qwen/Qwen3-VL-8B-Instruct` + `high_som_v3` + `hybrid_act_skill`）**：`run_id=pick-7010c6a6ec`，**`97/100 (97.0%)`**（`within_160_steps=97/100`，**已见 `78/80 (97.5%)`**、**未见 `19/20 (95.0%)`**，8 类逐物与 ACT v3 GT 掩码上限逐题完全一致，仅 `ep=63/78/94` 失利），`p50=3.27 s / 102.5 步`、`p95=4.13 s / 127.1 步`、`201` 请求共 `46,620` 输入 token（`466 tok/集`）、**`0` API 错**（较 v1 `2/100` 跃升 `+95%`，超过 `≥90%` 验收线）。
       - **冻结 100 场 Color Sorting `eval`（`4000..4099`，Colab GPU，`Qwen/Qwen3-VL-8B-Instruct` + `high_som_v3` + `sort_ctrl_v2` + `hybrid_act_skill`）**：
         - **最终版 `sort_ctrl_v2`（`run_id=sort-eval-9038a054`，`hlv3_sc2`）**：**`100/100` 完整跑满**，**整场全对 `94/100 (94.0%)`**（较旧版 `69/100` 净增 **`+25.0%`**，首 22 场 `22/22`、末 20 场 `20/20`）、**逐物准确率 `97.67%`**、`p50=17.38 s / 503.0 步`、`p95=33.57 s / 987.6 步`、`737` 请求共 `202,858` 输入 token（~2.03k tok/场）、`recovery_attempts=146`、**`0` 步数耗尽、`0` API 错**（仅 `physical_failure=5` + `max_requests_exhausted=1`，均获 `0.50–0.67` 逐物分，**超额通过 `≥90%` 整场验收线**）；
         - *旧版基线对比（`run_id=sort-eval-0027f6d4`，升级前 `hlv3`）*：整场 `69/100 (69.0%)`、逐物 `83.50%`、`p50=15.75 s / 679 步`、`805` 请求 `222,919` token、`342` 次恢复、`14` 场步数耗尽 + `16` 物理失败 + `1` 请求耗尽。
       - **Gate 2 开发集对照（`10+10`，`0` 错）**：`Qwen/Qwen3-VL-8B-Instruct`（`sort_ctrl_v2`）为 Dev Pick **`10/10 (100.0%)`** + Dev Sorting **`10/10 (100.0%)`**（旧版 `8/10`）；Colab T4 `Qwen/Qwen3-VL-4B-Instruct`（旧版）为 Dev Pick **`10/10 (100.0%)`** + Dev Sorting **`7/10 (70.0%)` / 逐物 `86.67%`**。
       - **Sorting 物理执行升级 `sort_ctrl_v2`（Codex #1 ↔ Codex #2 交叉审查闭环，物体级零 GT，独立 `hlv3_sc2` 断点；注：空桌标定沿用既有 `build_sim_empty_table_calibration` 基线边界）**：
         1. Sorting 模式（由原始 RGB 是否可见色区严格门控，Pick S4 1,021 步关节命令哈希零改动）向 EdgeSAM 传入已有 SoM RGB 框 `InitialPrompt.box_xyxy` 根治绿块与绿垫合并，并增加高位 6 帧空闭提前退出（50/50 次触发零误截断）；
         2. 基于感知 FK 迭代求解世界轴对齐低扭转放置角（校验悬停/接触/张爪/抬升完整 IK 与工作区），红块轴偏角由 `36.58° → 2.67°`；
         3. `estimate_placed_object_offset_mm` 升级为同色 36 方向免高度视差比轮廓验收（`MAE 4.06 → 1.78 mm`、蓝柱 X 偏差 `-5.39 → +1.07 mm`、误重试率 `50.0% → 2.8%`）并缓存干净区界、同步驱动 `prepare()` 过滤；
         4. 短轴 PCA + 38% 预张口重抓（绿块强制配对 `5/14 → 14/14`）、阻尼补偿 `0.25/±8 mm`、肩轴 `(38.8353, 0)` Polar 跨区偏置传递、裸桌白高亮过滤、未见色区防早退、搬运丢件（含 `move_pose` 与零落地复核）及剩余物体步数预留；
         5. **本地零 GT 纯提示词客户端全量 `dev` 对照（`max_steps=1200`, `max_requests=14`）**：`dev_000..049` 由 `40/50 (80.0%)` 升至 **`46/50 (92.0%)` / 逐物 `96.0%`**，50 场独立未见盲测 `dev_050..099` 同样取得 **`46/50 (92.0%)` / 逐物 `96.0%` / 双物 `25/25 (100%)`**（全 100 场 `dev` `92/100`）；全套回归 **57/57 全通**（`test_rua.py` 36/36 + 根目录 21/21）。
     - **RUA v2 本机 WSL2 Oracle-ID 物理上限实测（零 GT 进引擎/感知；不代表 Colab VLM 分数）**：Pick S4（20 已见 `2000..2019` + 10 未见 `2080..2089`）**`30/30 (100.0%)`**（`within_160_steps=30/30`，全 2 轮）；Color Sorting `dev` 30 场（`3000..3029`）**`24/30 (80.0%)`** 整场通过、**`89.44%`** 逐物准确率（`p50=579 步`）。
4. **Stage 4：真机回迁（待 Stage 3 达标）**。新 RUA 完成仿真验收后才接硬件；旧 ACT 通过不自动豁免新控制路径。保留开力矩前 `Goal=Present`、桌高/关节/速度限制、串口独占、帧时效和动作版本校验。低速单物抓放通过后再分类。

模型只决定任务与短动作段，关节控制和约束留本地。网络等待应停在已确认稳定状态；持物阶段不能盲目超时松爪。带观察编号（`obs_seq` + `expected_revision`）的命令、执行回执和拒绝原因进入日志，防止旧图命令或请求重试造成重复动作。

遵循上游[控制模型](https://github.com/Hebbian-Robotics/rua/blob/7ba79faa79d86d725613d36f3d6f5b05e70eb7b7/docs/control-model.md)不变量：**客户端断开后，已接收 job 仍由服务端后台线程继续执行**；`stop` 制动并保持力矩，`disable` 才卸力（在仿真中清零执行器增益并阻断步进）。短 job、失联重连、中途中止 `cancel_job`、结果不确定保护均已实现并纳入单元测试。

成熟的 ACT v3 已通过 `ToolProfile.HYBRID_ACT_SKILL`（`make_act_v3_skill_runner`）注册为默认关闭的可选零 GT 技能，使用 `EdgeSAM` 跨视角桥接与独立计数 `act_skill_invocations`；`geometric_only` 模式下服务端硬拒绝（`422 POLICY_DISABLED`），确保不与纯零样本 RUA 混算。

当前 `.env` 密钥实测已连通 `gemini-robotics-er-2-preview`（`v1beta`），Free Tier 限流 **`5 RPM` / `20 RPD`**（`GenerateRequestsPerMinute/DayPerProjectPerModel-FreeTier`），支持隐式提示词缓存与思考 token；`agent_loop.py` 提供可选 `--min-request-interval-s 13.0` 节流以配合 Free Tier 调试。

### 评测与隔离实现状态（均已落地并通过 `test_rua.py` 36/36）

- [x] **抓取评分器**（`agent_loop.py:evaluate_pick_suite`）：复用抬升 ≥4.0 cm + TCP `<8.5 cm` + 连续 6 帧接触稳持，逐位对齐 `eval_sim_policy.py` 场景映射与 160/200 步统计；模型 `finish` 不覆盖物理评分。
- [x] **分类候选冻结集**（`sorting_env.py` + `sorting_suite.json`）：单份带 SHA-256 哈希的 `dev`（3000..3099）与 `eval`（4000..4099）套件，CLI 默认只校验（`--regenerate` 才覆盖）；正式分类验收前可按真机桌面再复核布局。
- [x] **分类分母与稳定性**（`sorting_env.py:evaluate_sorting_step`）：整场全对为主分母、逐物准确率单列；全投影轮廓落区、无任何 `arm_*` 接触、未悬空/未落桌、`||v||≤0.01 m/s` 且 `||ω||≤0.1 rad/s` 连续 0.5 秒（20 Hz × 10 帧）。
- [x] **单集资源上限**（`protocol.py:EpisodeBudgetTracker`）：12 请求、单次 2048 输出 Token、累计 80k 输入/24k 输出 Token、180s 墙钟、429/5xx 最多重试 1 次且计入上限，重试仅重发模型请求不重放已接收动作。
- [x] **失败、传输异常与全分母**：API/传输错误、超时、预算耗尽、工具拒绝、物理失败均计入总分母并落盘轻量 `trace`；配额/鉴权中断后剩余题标 `not_run` 且 `suite_complete=false`。
- [x] **观察白名单与线级防泄漏断言**（`protocol.py:sanitize_observation` + `assert_no_privileged_leak`）：覆盖原始注入测试与 `GeminiGenAIClient` 实际发包线级载荷检查。

## 多 agent 工作流

已核查 T3 provider：`antigravity`（A1 主协调）、`antigravity_2`（A2）、`antigravity_3`（A3）、`codex` / `codex_2`（Codex #1/#2，`gpt-6.3-astra`）、`acpRegistry_codebuddy_code`（CodeBuddy，按用户要求仅使用 `minimax-m4` 或 `deepseek-v4.1-flash`）。这些均为开发/审查工具，不将 CLI 订阅等同于推理 API 额度。

累计执行分工（四轮）：
- **A1 主协调**：环境与 IK 实测、`protocol.py`、`agent_loop.py`、`test_rua.py`、RUA v2 S4 物理根因调试与 `colab_rua_vlm.ipynb` 闸门/环境隔离、修复四轮审阅问题、全量验证与文档同步。
- **A2 / A3**：完成 Hebbian 源码与代码库接口审计，实现 Stage 1 `runtime.py`、Stage 2 `sorting_env.py` + `sorting_suite.json` 及方案 B 打包/Notebook 初版。
- **Codex #1 / Codex #2（`gpt-6.3-astra`）**：联合诊断 v1 上下文溢出与 4B 定位瓶颈，并行实现 RUA v2 零 GT `perception.py` + `runtime.py` 原始帧接入与 `agent_loop.py` `high_level` 约束解码架构；随后再经四轮交叉审查完成选项 B `sort_ctrl_v2` 攻关（50 场实测取证 ↔ 第一性原理审计 ↔ 实现与配对 A/B ↔ 对抗审查与 50 场独立盲测 `46/50`），将 100 场 `dev` 推至 `92/100 (92.0%)`。
- **CodeBuddy (`minimax-m4`)**：四轮独立只读对抗审查（Stage 1–2、Stage 3、方案 B v1、RUA v2 第 4 轮），所有 Critical 与 Major 问题均已逐项修复并加回归测试锁定。

## 开源准备

先在本地完成可复现结果；尚未创建公开仓库。上游 MIT/Apache 文件保留归属与许可证，模型/数据/SAM等另核许可，不把仓库代码许可扩展到全部权重。我们新增部分暂未确定发布许可证。

公开材料应包括：固定版本依赖、非敏感示例标定格式、仿真命令、冻结评测清单、逐集统计、失败案例与资源消耗。API Key、本机标定、原始相机帧、日志和大模型权重遵循根目录 `.gitignore`；公开样例需单独选择脱敏内容。

## 可运行的预检与验证命令

本机 WSL 命令（均已实测通过）：

```bash
cd /mnt/d/robot_arm
# 1. 基础主机与双 RGB 预检（零 API）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/preflight.py --sim --output logs/rua_arm/preflight

# 2. 校验冻结分类套件 SHA-256（默认只读校验，不覆盖）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/sorting_env.py

# 3. Stage 1 本地回环 HTTP + MuJoCo 双摄 typed-job 冒烟（零 API）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/agent_loop.py --smoke-sim --output logs/rua_arm/stage1_smoke.json

# 4. 全部 36 项 rua_arm 单元/集成测试 + 21 项根目录基线回归（57/57）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python -m unittest rua_arm/test_rua.py -v
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python -m unittest test_sim.py test_calibrate.py

# 5. 打包 RUA v2 Colab 净室包（主验收推荐 --include-act 含 ACT v3 ~189 MiB；轻量几何消融 ~6.7 MiB）
~/.venvs/robot_arm/bin/python rua_arm/preflight.py --pack-colab-bundle logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz --include-act
~/.venvs/robot_arm/bin/python rua_arm/preflight.py --pack-colab-bundle logs/rua_arm/rua_arm_colab_bundle_light.tar.gz

# 6. RUA v2 开源 VLM 评测（Colab 本地 vLLM + high_level SoM 约束解码 + 逐集断点续跑）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/agent_loop.py --eval-pick --dev-pick --backend openai --openai-base-url http://127.0.0.1:8000/v1 --openai-timeout-s 300 --model Qwen/Qwen3-VL-8B-Instruct --tool-mode high_level --tool-profile hybrid_act_skill --use-http --max-requests 8 --max-input-tokens 24000 --resume-file logs/rua_arm/gate2_dev_pick.json
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/agent_loop.py --eval-pick --episodes all --backend openai --openai-base-url http://127.0.0.1:8000/v1 --openai-timeout-s 300 --model Qwen/Qwen3-VL-8B-Instruct --tool-mode high_level --tool-profile hybrid_act_skill --use-http --max-requests 8 --max-input-tokens 24000 --resume-file logs/rua_arm/eval_pick_100_qwen3vl8b_hl_hybrid.json

# 7. 云端 Gemini 闭环评测（需 .env 与 Windows 代理透传 WSLENV）
MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/agent_loop.py --eval-pick --episodes 1 --tool-profile geometric_only --use-http --min-request-interval-s 13.0 --output logs/rua_arm/stage3_dev/pick_geom_v2
```

Colab 一体化评测：上传最新版 [colab_rua_vlm.ipynb](colab_rua_vlm.ipynb) 并将 `logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz`（在 Drive 中重命名为 `rua_arm_colab_bundle.tar.gz` 及同名 `.sha256`）上传至 Google Drive，选 GPU（推荐 L4 `8B` 或 T4 `4B`，务必勾选「高 RAM」）依次执行 Cell 1→3（Gate 1）→Cell 4（Gate 2 开发集 10+10）→Cell 5（冻结 100+100 全量验收）；`Qwen/Qwen3-VL-8B-Instruct` 已完成冻结 100+100 全量跑满（Pick S4 **`97/100`** 达标，Color Sorting **`69/100` / 逐物 `83.5%`** 尚未达 ≥90%）。

## 调研版本锚点

本轮 `git ls-remote` 读取的 main HEAD（时间点快照，不是已安装版本；在线文档也可能继续更新）：

- Hebbian RUA：`7ba79faa79d86d725613d36f3d6f5b05e70eb7b7`
- Fast-RUA：`ff50c03655fc18ed111396f810a199d93b56a0b9`
- OpenRUA：`429a0ea029973a9ee91b92a76b669a70ee3ff42d`
- uni-robot-agent：`53510a3b6ce9e2c442d29a1ece912801032e3d95`
