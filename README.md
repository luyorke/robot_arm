# SO-ARM101 视觉抓取与分拣

一台 SO-ARM101 从臂，两路普通 RGB 相机。前置相机观察整张桌面，腕部相机在夹爪接近物体时补充细节。项目从视觉语言模型（VLM）定位目标开始，比较 SmolVLA 和 ACT 抓取策略，再用 **Robot-Use Agent（RUA）** 组织抓取、放置与重试。

## RUA 真机抓取与分拣

| [单物抓取 · 13 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/pick.mp4) | [双物分拣 · 55 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/sort.mp4) |
| :---: | :---: |
| [![白色机械臂抓起紫瓶并放回桌面](media/pick.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/pick.mp4) | [![紫瓶移至木桌，黑色物体移至白纸](media/sort.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/sort.mp4) |

左侧是单物抓取，机械臂在干扰物之间抓起紫瓶并放回。右侧是两区分拣，先把紫瓶从白纸移到木桌，再把黑色物体移到白纸上。点击动图查看原速无声视频。

## VLM 选物与 ACT 抓取

左侧演示中，Gemini 根据指令 “Pick up the purple bottle.” 从紫瓶和白色耳机盒中选出目标。EdgeSAM 分割目标，视觉提示模块把目标位置从前置相机映射到腕部视角。ACT 根据图像和关节状态生成抓取动作。

| [Gemini + ACT 语言抓取 · 6.3 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/vlm-act.mp4) | [ACT 中心抓取 · 8 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/act-purple.mp4) |
| :---: | :---: |
| [![自然语言指定紫瓶后，ACT 控制夹爪抓取并抬升](media/vlm-act.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/vlm-act.mp4) | [![前置与腕部视角记录夹爪对准并提起紫瓶](media/act-purple.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/act-purple.mp4) |

两次实机记录都从左到右显示**前置视角、腕部视角、腕部局部放大**。洋红色标记表示目标，绿色十字表示投影位置。左侧展示从语言选物到抓取的协同过程。右侧是另一次 ACT 控制实验，展示夹爪如何对准、夹持并提起桌面中央的紫瓶。

## 从目标选择到动作执行

- **真机分拣** · [执行程序](rua_arm/real_backend.py) 根据颜色和桌面分区寻找可达的空位，按抓取、抬升、转运、释放的顺序执行。两区任务使用几何动作，规则可通过 `--sort-rules` 配置。
- **语言抓取** · [目标定位](agent.py) 将语言指令转为目标点。[视觉提示桥](visual_prompt_bridge.py) 通过 EdgeSAM 分割、桌面标定和正运动学，把同一目标投影到腕部视角。[ACT](run_real_act.py) 根据双视角图像和关节状态预测动作序列。
- **仿真评测** · [RUA 智能体](rua_arm/agent_loop.py) 从带编号的图像中选择目标和技能。[运行时](rua_arm/runtime.py) 校验请求和观测版本，防止重试时重复执行动作。任务结束后，独立评测器按物体实际位置判分。

## MuJoCo 评测

抓取使用冻结的 S4 测试集，共 100 个场景。三区分拣使用[固定评测集](rua_arm/sorting_suite.json)中的 100 场测试，其中双物、三物各 50 场。每场所有物体都要完全进入对应颜色的区域，脱离机械臂并保持稳定至少 0.5 秒，才算整场成功。真机视频展示的是两区分拣。

| 任务 | 方法 | 成功次数 |
| --- | --- | ---: |
| 抓取 | SmolVLA v2 | 76 / 100 |
| 抓取 | 视觉提示 ACT v3，EdgeSAM 掩码 | 97 / 100 |
| 抓取 | RUA v2，Qwen3-VL-8B + ACT v3 技能 | **97 / 100** |
| 三区分拣 | RUA v2，混合技能与 `sort_ctrl_v2` | **94 / 100 场** |

**仿真与实机的差距** · 在真机上观察到宽瓶偏夹后，用三条空载轨迹[拟合关节柔度与死区](rua_arm/fit_tracking.py)，再将这些参数引入 [ACT v4 训练](rua_arm/act_v4.py)。在模拟实机参数的 Gate B 中，使用真值掩码的抓取成绩由 65/100 提升到 99/100。同一版模型在原 S4 测试中为 88/100，说明新策略仍需兼顾不同舵机特性。

[RUA 评测与复现](rua_arm/README.md) · [分拣场景](rua_arm/sorting_suite.json) · [训练与实验记录](PROGRESS.md) · [ACT 运行指南](#act-运行指南)

## ACT 运行指南

以下命令用于 ACT 抓取。模型权重、相机配置和桌面标定依赖本机环境，需单独准备。RUA 真机分拣入口见 [real_backend.py](rua_arm/real_backend.py)。

### 运行环境

- **Windows 宿主机**：运行双 USB 摄像头 HTTP 桥（`uv run cameras.py --serve`）与 `usbipd` 串口透传。
- **WSL2（Ubuntu 22.04）**：仓库路径 `/mnt/d/robot_arm`，Python 虚拟环境 `~/.venvs/robot_arm`（含 `mujoco`、`lerobot 0.7`、`onnxruntime`、`torch`、`google-genai`）。
- **本机私密与标定文件（已由 `.gitignore` 排除，无需入库）**：
  - `.env`：存放 `GEMINI_API_KEY=...`
  - `config.json`：已保存摄像头编号/旋转/曝光、夹爪空闭零点与腕部光轴对齐 `[14, 12]`
  - `table_calibration.local.json`：已保存桌面单应性矩阵、倾斜平面与针孔视差参数

---

## ACT 真机启动与演示

以下相机编号、串口和代理端口是示例。首次运行前请完成本机标定，先用 `--dry-run` 检查目标和工作区。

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

### 第 3 步：激活 WSL2 环境并做只读硬件体检（只读）

```bash
source ~/.venvs/robot_arm/bin/activate
cd /mnt/d/robot_arm
python arm.py --diagnose
```

确认返回 `calibrated_file_found: true`，6 颗舵机电压约 `12.0 V`（读数 `120`）、温度 `< 65°C`。

### 第 4 步：执行真机闭环抓取演示

#### 方式 A：自然语言全链路闭环（无需 A4 垫、支持多物体）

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
2. 先做 **零力矩安全预演**，生成 `frames/real_act_dryrun.jpg` 检查双视角洋红掩码与 FK 绿色准星是否套准物体：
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
| Gemini 报错 `ConnectTimeout` 或 `429` | 超时请确认 WSL2 已设置 `HTTPS_PROXY`；`429` 表示请求受配额限制，可等待次日刷新、换绑卡 Key 或切 `--mode point` 离线演示。 |
| 抓取光滑圆柱或亮面耳机盒打滑 | 裸 3D 打印 PLA 爪面摩擦系数较低；在两只爪尖内侧各贴一小条电工胶带/医用胶布即可大幅提升静摩擦。 |
| 舵机温度超过 `62°C` | 演示间隙避免持续悬空承重；扶稳机械臂后断开 12V 电源静置降温几分钟。 |
