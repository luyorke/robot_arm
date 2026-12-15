# SO-ARM101 零遥操作 Sim-to-Real 视觉语言闭环抓取系统

单台 **SO-ARM101 从臂**（无 Leader 主臂、无深度相机）+ 双普通 USB RGB 摄像头（前摄 + 腕摄），在本机无独显 CPU 上实现 **「自然语言指令 → 跨视角实时分割 → 闭环精准抓举」** 全流程。

- **技术架构（Sim-First · 零遥操作分层视觉提示闭环）**：
  - **System 2（语义慢脑，每任务仅调用 1 次）**：`gemini-robotics-er-2-preview` 理解自然语言并输出目标像素与物高估计（亦支持 `--mode point` 本地零 API 像素点选）。
  - **跨视角视觉提示桥（本机 CPU ~1.0 s）**：[visual_prompt_bridge.py](visual_prompt_bridge.py) 使用 `EdgeSAM-3x` ONNX 抠出前摄目标掩码 → 空桌标定视差反投 3D 坐标 → `SO101Kinematics` 正运动学刚体投影到腕部相机 → 色相不变阴影容忍分割 + 在线 3D 手眼自校正，全程 **0 仿真真值掩码**。
  - **System 1（视觉运动快脑，本机 CPU ~180 ms/块）**：在 MuJoCo 数字孪生中零遥操作蒸馏出的 **Visual-Prompted ACT（ResNet-18, 51.6M, `chunk_size=32, replan_steps=32`）**，通过电光洋红视觉提示实时驱动 6 自由度机械臂完成「高悬停 → 腕部特写对准 → 垂直跨夹 → 稳举」。

---

## 核心实测成果一览

| 阶段 / 方案 | 测试口径 | 成功率 | 本机 CPU 耗时 | 关键突破 |
| --- | --- | --- | --- | --- |
| Stage 1 · VLM 4A 规则基线 | MuJoCo S4 冻结 50 题 | `48.0%` | — | 定位出 16–29 mm 开环误差与闭眼下抓瓶颈 |
| Stage 3 · SmolVLA v1 / v2 | MuJoCo S4 冻结 100 题 | `71.0% / 76.0%` | `13,990 ms/块` | 450M CPU 无法实时闭环；长条物大腕角卡在 65.1% |
| Stage 3a · Visual-Prompted ACT v3 (GT 掩码) | MuJoCo S4 冻结 100 题 | **`97.0%`**（未见 `95%`） | `165.7 ms/块` | Hover-First + 1:1 腕部特写 + `replan=32` 整阶段规划 |
| Stage 3b · EdgeSAM 跨视角（0 GT 掩码） | 标准 S4 / 真机孪生 2×100 题 | **`97.0% / 98.0%`** | `1,022–1,095 ms` | 对比真值掩码 0% 掉点，低于 1,600 ms 动作块窗口 |
| Stage 3b · Gemini 自然语言全链路（仿真） | 标准 S4 全 8 类 + 真机孪生 | **`21/21 (100%)`** | 单次定位 ~5.5 s | 纯自然语言 0 GT 点 + 0 GT 掩码全胜 |
| **Stage 4 · SO-ARM101 真机闭环实测** | 未见紫色圆柱（中心/右偏/裸桌多物自然语言） | **`3/3 (100%)`** | `~1.0 s/重规划` | **零真机训练数据、无 A4 垫裸木桌、紧邻干扰物下自然语言一发抓起 `5.4 cm`** |

---

## 运行环境说明

- **Windows 宿主机**：运行双 USB 摄像头 HTTP 桥（`uv run cameras.py --serve`）与 `usbipd` 串口透传。
- **WSL2（Ubuntu 22.04）**：仓库路径 `/mnt/d/robot_arm`，Python 虚拟环境 `~/.venvs/robot_arm`（含 `mujoco`、`lerobot 0.7`、`onnxruntime`、`torch`、`google-genai`）。
- **本机私密与标定文件（已由 `.gitignore` 排除，无需入库）**：
  - `.env`：存放 `GEMINI_API_KEY=...`
  - `config.json`：已保存摄像头编号/旋转/曝光、夹爪空闭零点与腕部光轴对齐 `[14, 12]`
  - `table_calibration.local.json`：已保存桌面单应性矩阵、倾斜平面与针孔视差参数

---

## 真机完整启动与演示操作指南（按顺序复制执行）

> **安全提醒**：上电演示前请确保机械臂周边净空、手部远离运动范围，并将 12V 电源排插/开关放在伸手可及处。不要在机械臂悬空时直接拔电（建议先轻托机械臂再断电）。

### 第 1 步：启动 Windows 双摄像头桥（PowerShell 窗口 1）

保持该窗口后台运行不要关闭：

```powershell
cd D:\robot_arm
uv run cameras.py --serve
```

- 浏览器打开实时双摄预览检查画面是否正常、清晰无黑屏：`http://127.0.0.1:8765/preview`
- 终端快速核查帧率（正常双摄均约 `20 fps`）：
  ```powershell
  curl.exe --noproxy '*' http://127.0.0.1:8765/status
  ```

### 第 2 步：将机械臂串口透传进 WSL2（管理员 PowerShell 窗口 2）

1. 查看 CH343 串口的 `BUSID`（通常为 `3-3` 或 `4-3`，以实际列表为准）：
   ```powershell
   usbipd list
   ```
2. 若状态为 `Not shared` 先绑定一次，再挂载到 WSL2：
   ```powershell
   usbipd bind --busid 3-3
   usbipd attach --wsl Ubuntu-22.04 --busid 3-3
   ```
3. 打开一个 WSL2 终端窗口（保持打开以维持 USB 连接），加载驱动并赋权：
   ```bash
   sudo modprobe cdc_acm && sudo chmod 666 /dev/ttyACM0 && ls -l /dev/ttyACM0
   ```

### 第 3 步：激活 WSL2 环境并做只读硬件体检（零力矩）

```bash
source ~/.venvs/robot_arm/bin/activate
cd /mnt/d/robot_arm
python arm.py --diagnose
```

确认返回 `calibrated_file_found: true`，6 颗舵机电压约 `12.0 V`（读数 `120`）、温度 `< 65°C`。

### 第 4 步：执行真机闭环抓取演示

#### 方式 A（推荐展示）：自然语言全链路闭环（无需 A4 垫、支持多物体）

将目标物体（及任意干扰物）放在裸木桌原工作区内（机械臂正前方约 `18–30 cm`、左右 `±10 cm`），切勿碰动前摄支架。

- **在 WSL2 终端直接运行**（按需将 `18791` 改为你本机代理端口）：
  ```bash
  export HTTP_PROXY=http://127.0.0.1:18791
  export HTTPS_PROXY=http://127.0.0.1:18791
  export NO_PROXY=127.0.0.1,localhost

  python run_real_act.py \
    --mode gemini \
    --task "Pick up the purple bottle." \
    --auto-release
  ```
- **或从 Windows PowerShell 一行自动透传系统代理启动**：
  ```powershell
  $p = (Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings').ProxyServer
  if ($p -and -not $p.StartsWith('http')) { $p = "http://$p" }
  $env:HTTP_PROXY=$p; $env:HTTPS_PROXY=$p; $env:NO_PROXY="127.0.0.1,localhost"
  $env:WSLENV="HTTP_PROXY:HTTPS_PROXY:NO_PROXY"
  wsl -d Ubuntu-22.04 -e bash -lc "source ~/.venvs/robot_arm/bin/activate && cd /mnt/d/robot_arm && python run_real_act.py --mode gemini --task 'Pick up the purple bottle.' --auto-release"
  ```

> `--auto-release` 会在确认稳举 `≥4.0 cm` 并悬空保持 1 秒后，自动将物体轻放回桌面并安全归位 ACT Home。若想一直举着展示，去掉 `--auto-release` 即可，展示完再运行 `python run_real_act.py --release` 放下。

#### 方式 B：本地零 API 像素点选抓取（无须联网 / 零额度消耗）

1. 抓拍一张当前前摄画面查看目标像素坐标 `(U, V)`（保存为 `frames/front_test.jpg`）：
   ```bash
   python cameras.py --test --bridge http://127.0.0.1:8765
   ```
2. （可选）先做 **零力矩安全预演**，生成 `frames/real_act_dryrun.jpg` 检查双视角洋红掩码与 FK 绿色准星是否套准物体：
   ```bash
   python run_real_act.py --mode point --px 303 351 --height-cm 4.2 --dry-run
   ```
3. 启动真机闭环抓举（默认 `0.75×` 速度；首次保守测试可加 `--speed-scale 0.5`）：
   ```bash
   python run_real_act.py --mode point --px 303 351 --height-cm 4.2 --auto-release
   ```

#### 常用演示辅助命令

```bash
# 安全抬升并回到 ACT 标准高悬待机姿（DEFAULT_HOME_DEG）
python run_real_act.py --home

# 将当前夹持中的物体轻放回桌面、松爪并回到 ACT Home
python run_real_act.py --release

# 自定义录像保存路径与执行速度倍率（0.5=10Hz 慢速，0.75=15Hz 推荐）
python run_real_act.py --mode gemini --task "Pick up the white earbuds case." \
  --speed-scale 0.75 --auto-release --save-video frames/demo_earbuds.mp4
```

---

## 仅在重新装配或移动摄像头后才需执行的标定命令

当前 `config.json` 与 `table_calibration.local.json` 已完成标定，日常演示**无需重复标定**。仅当改动舵机中位、移动前摄支架或更换相机时按需执行：

```bash
# 1. 重扫 Windows 双摄像头索引并持久化配置（PowerShell）
uv run cameras.py --scan --save
uv run cameras.py --front 1 --wrist 2 --front-rotate 180 --front-exposure -7 --save-indices --serve

# 2. 重新标定 SO-ARM101 关节零点与行程（WSL2）
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=so101_f --robot.use_degrees=true

# 3. 铺上打印好的 assets/calibration_mat_A4.pdf 执行 4 点桌面平面与针孔视差标定（标完可撤走纸垫）
python calibrate.py --table

# 4. 标定夹爪空闭零点（用于稳持判据）
python calibrate.py --calibrate-gripper
```

---

## 仿真复现、评测与单元测试命令（WSL2）

```bash
source ~/.venvs/robot_arm/bin/activate
cd /mnt/d/robot_arm

# 1. 全量离线回归单元测试（仿真、运动学、跨视角桥接、安全桌高护栏）
MUJOCO_GL=egl python -m unittest test_sim test_calibrate -v

# 2. Stage 3b 零 GT 掩码 EdgeSAM 跨视角 100 题冻结 S4 评测（本机 CPU）
MUJOCO_GL=egl python eval_sim_policy.py \
  --policy logs/act_so101_vprompt_v3/pretrained_model \
  --episodes 100 --replan-steps 32 --mask-source edgesam --point-jitter-px 4.0 \
  --save-video frames/eval_s4_demo.mp4

# 3. Stage 3b 真机外观孪生 100 题评测（白臂 + 浅木桌 + 无垫 + 3mm 标定误差）
MUJOCO_GL=egl python eval_sim_policy.py \
  --policy logs/act_so101_vprompt_v3/pretrained_model \
  --episodes 100 --replan-steps 32 --mask-source edgesam --real-rig-twin \
  --point-jitter-px 4.0 --calib-xy-error-mm 3.0

# 4. Stage 3b 真实自然语言 Gemini 仿真端到端评测（需代理与 API Key）
MUJOCO_GL=egl python eval_sim_policy.py \
  --policy logs/act_so101_vprompt_v3/pretrained_model \
  --episodes 16 --replan-steps 32 --mask-source edgesam --system2 gemini

# 5. Stage 2 重新采集 Hover-First 仿真数据集（已保存于 datasets/so101_vprompt_act_v3）
MUJOCO_GL=egl python collect_sim_data.py --episodes 600 --workers 4
```

---

## 常见排障速查

| 现象 | 原因与解决办法 |
| --- | --- |
| `/dev/ttyACM0: No such file or directory` | 管理员 PowerShell 重跑 `usbipd attach --wsl Ubuntu-22.04 --busid <ID>`，再到 WSL2 跑 `sudo modprobe cdc_acm && sudo chmod 666 /dev/ttyACM0`。 |
| 相机画面黑屏或提示端口占用 | 确认没有重复开两个 `cameras.py --serve`；重插 USB 集线器后重跑 `uv run cameras.py --serve`（已内置 MJPG 降带宽协商与黑屏自动重连看门狗）。 |
| Gemini 报错 `ConnectTimeout` 或 `429` | 超时请确认 WSL2 已设置 `HTTPS_PROXY`；`429` 表示免费 Key 触发每日 20 次上限，可等待次日刷新、换绑卡 Key 或切 `--mode point` 离线演示。 |
| 抓取光滑圆柱或亮面耳机盒打滑 | 裸 3D 打印 PLA 爪面摩擦系数较低；在两只爪尖内侧各贴一小条电工胶带/医用胶布即可大幅提升静摩擦。 |
| 舵机温度超过 `62°C` | 演示间隙避免持续悬空承重；扶稳机械臂后断开 12V 电源静置降温几分钟。 |

---

## 仓库核心文件索引

```text
D:\robot_arm\
├── README.md                    # 本文件：项目说明与终端操作/演示手册
├── PROGRESS.md                  # 完整阶段进展、实测指标与交接日志
├── AGENTS.md                    # 项目协作规则与安全底线
├── SO-ARM101_项目技术汇报.docx    # 图文精简版全流程工作汇报（Word）
├── run_real_act.py              # [Stage 4] 真机闭环抓取主程序（Gemini / 点选 / 干跑 / 自动释放）
├── visual_prompt_bridge.py      # [Stage 3b/4] 零 GT 跨视角分割桥（EdgeSAM-3x + FK 投影 + 3D 自校正）
├── sim_env.py                   # [Stage 1-3] MuJoCo SO-101 数字孪生 + 物理扰动与视觉域随机化
├── collect_sim_data.py          # [Stage 2] 零遥操作 Hover-First 特权专家与 LeRobot 0.7 数据工厂
├── eval_sim_policy.py           # [Stage 3] 100 题冻结评测器（支持 GT / EdgeSAM / Gemini / 真机孪生）
├── eval_4a_sim.py               # [Stage 1] 4A 规则基线 250 次消融尸检脚本
├── train_colab.ipynb            # [Stage 3] Colab Pro Visual-Prompted ACT 训练与评测 Notebook
├── arm.py                       # [底层驱动] SO-101 安全控制层（桌高护栏、限位、防甩臂、串口锁）
├── cameras.py                   # [底层驱动] Windows 双 USB 摄像头 MJPG HTTP 桥与黑屏看门狗
├── kinematics.py                # [共用算法] SO-101 URDF 正逆解（误差 0.0032 mm）与针孔视差模型
├── calibrate.py                 # [标定工具] A4 ArUco 桌面标定与夹爪空闭零点标定
├── agent.py                     # [System 2] Gemini Robotics-ER 2 自然语言目标定位
├── test_sim.py / test_calibrate.py  # 全套离线单元测试
├── assets/                      # 官方 URDF、MuJoCo MJCF 模型与可打印 A4 标定垫 PDF
├── logs/act_so101_vprompt_v3/   # [gitignored] 最终 ACT v3 权重、训练日志与仿真验收视频/JSON
├── datasets/                    # [gitignored] 最终 600 集 ACT v3 训练数据集与 Colab 上传包
└── frames/                      # [gitignored] 保留的各阶段核心实验对比图与真机成功视频
```
