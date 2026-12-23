# SO-ARM101 机械臂抓取与分拣 · RUA 真机部署

我参考 [Hebbian RUA 控制模型](https://github.com/Hebbian-Robotics/rua/blob/7ba79faa79d86d725613d36f3d6f5b05e70eb7b7/docs/control-model.md)，用 Python 实现了 **Robot-Use Agent（RUA）任务执行框架**，并在 SO-ARM101 真机上部署。前置 RGB 相机观察桌面，腕部相机提供夹爪附近的细节。下方两段实拍展示 RUA 如何控制单臂抓取和两区分拣。

[真机执行程序](rua_arm/real_backend.py) · [RUA 运行时](rua_arm/runtime.py) · [任务协议](rua_arm/protocol.py) · [仿真评测](#mujoco-评测)

## RUA 真机演示

| [单物抓取 · 13 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/pick.mp4) | [双物分拣 · 55 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/sort.mp4) |
| :---: | :---: |
| [![白色机械臂抓起紫瓶并放回桌面](media/pick.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/pick.mp4) | [![紫瓶移至木桌，黑色物体移至白纸](media/sort.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/sort.mp4) |

左侧，机械臂从干扰物中抓起紫瓶并放回。右侧，机械臂把紫瓶从白纸移到木桌，再把黑色物体移到白纸。点击动图可下载原速无声视频。

### 从选物到放置，RUA 如何执行一次分拣

以右侧两区分拣为例，颜色规则指定每件物体的目标区域，RUA 负责执行抓放任务。真机分拣采用几何控制，整个过程无需调用语言模型或 ACT。

1. **选择目标。** [分拣程序](rua_arm/real_backend.py)读取当前画面，识别待抓物体和白纸边界。根据桌面标定和逆运动学，在目标区域内寻找机械臂能够到达的空位。
2. **提交抓取任务。** 将悬停、下探、合爪和抬升组成一次抓取请求。[RUA 运行时](rua_arm/runtime.py)检查请求编号、机械臂状态版本和图像序号，防止重复执行或依据旧画面运动。
3. **检查抓取结果。** 程序比较夹爪开度与空闭阈值，判断物体是否仍被夹持（同时记录夹爪舵机负载），并检查任务是否完成、夹爪末端是否高出桌面至少 3.5 cm。未通过时，机械臂回到初始位置并停止本轮分拣。
4. **提交放置任务。** 确认抓稳后，重新读取机械臂状态，提交搬运、下放、松爪和回位动作。处理下一件物体前，再次观察桌面。

单物抓取由 `RuaAgentRunner` 组织任务。两区分拣由 `--sort-real` 按颜色规则提交任务。两个入口共用 `RuaRuntime` 和 `RealRobotBackend`。[查看真机与仿真的执行方式](rua_arm/README.md)

## 独立的 Gemini + ACT 真机抓取实验

左侧演示中，[视觉语言模型（VLM）Gemini](agent.py) 根据指令 “Pick up the purple bottle.” 从紫瓶和白色耳机盒中选出目标。[视觉提示模块](visual_prompt_bridge.py)用 EdgeSAM 分割目标，再通过桌面标定和正运动学把目标投影到腕部视角。[ACT v3](run_real_act.py) 根据两路图像和关节状态预测动作序列。

| [Gemini + ACT 语言抓取 · 6.3 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/vlm-act.mp4) | [ACT 中心抓取 · 8 秒 MP4](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/act-purple.mp4) |
| :---: | :---: |
| [![自然语言指定紫瓶后，ACT 控制夹爪抓取并抬升](media/vlm-act.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/vlm-act.mp4) | [![前置与腕部视角记录夹爪对准并提起紫瓶](media/act-purple.gif)](https://github.com/luyorke/robot_arm/raw/refs/heads/main/media/act-purple.mp4) |

两次实机记录都从左到右显示**前置视角、腕部视角、腕部局部放大**。洋红色标记表示目标，绿色十字表示投影位置。右侧单独展示 ACT 对准、夹持并提起桌面中央紫瓶的过程，语言选物见左侧。

## MuJoCo 评测

RUA 在 MuJoCo 中使用混合策略。Qwen3-VL-8B 根据物体编号选取目标，RUA 调用 ACT v3 抓取，放置后检查物体轮廓，必要时改用几何控制重抓。下表的 97/100 和 94/100 均为仿真结果。

抓取使用固定的 S4 测试集，包含 80 个已见物体场景和 20 个未见物体场景。SmolVLA 与 ACT 使用仿真示范训练。

| 任务 | 方法 | 目标提示与执行方式 | 成功次数 |
| --- | --- | --- | ---: |
| 抓取 | SmolVLA v2 | 仿真真值掩码 | 76/100 |
| 抓取 | ACT v3 | 仿真真值掩码 | 97/100 |
| 抓取 | ACT v3 | 初始目标点加入 ±4 像素扰动，EdgeSAM 跨视角分割 | 97/100 |
| 抓取 | RUA v2 | Qwen3-VL-8B 选物，调用 ACT v3 抓取技能 | **97/100** |
| 三区分拣 | RUA v2 | Qwen3-VL-8B 与 ACT v3 协同，几何控制器纠偏 | **94/100 场** |

**分拣改进**　整场成功次数从 69/100 提高到 94/100。物体中心进入色区后，长边仍可能压线。[分拣控制器](rua_arm/agent_loop.py)调整放置方向，复查物体轮廓，必要时沿短轴重抓。[同一组 100 场测试](rua_arm/sorting_suite.json)中，双物和三物各 50 场。全部物体落在对应色区内、脱离机械臂并稳定至少 0.5 秒，才算整场成功。

**仿真与实机的差距**　真机抓宽瓶时曾出现偏夹。我用三条空载运动轨迹[拟合关节柔度和死区](rua_arm/fit_tracking.py)，每次留出一条轨迹验证，末端位置回放 RMSE 从 8.84 mm 降至 1.30 mm。该指标衡量空载运动模型的拟合效果。

将实测参数用于 [ACT v4 训练](rua_arm/act_v4.py)后，在模拟宽瓶、桌高和舵机特性的 Gate B 压测集上，真值掩码抓取由 v3 的 65/100 提升至 v4 的 99/100。v4 使用 EdgeSAM 时也达到 99/100。在原 S4 集上，v4 使用真值掩码时为 88/100，低于 v3 的 97/100。v4 的 EdgeSAM 测试为 85/100，额外加入 3 mm 的平面标定扰动，v3 对应测试未加入该扰动。

[RUA 评测配置与运行编号](rua_arm/README.md) · [ACT 训练](train_colab.ipynb) · [仿真评测器](eval_sim_policy.py) · [实验记录](PROGRESS.md)

## 运行指南

在仓库根目录执行。实验环境为 Windows 双摄像头桥和 WSL2 Ubuntu 22.04。Python 环境使用 MuJoCo、LeRobot、PyTorch、OpenCV、Pydantic v2 与 ONNX Runtime。策略权重、个人标定、相机配置和 API 密钥需自行准备。EdgeSAM 首次使用会从 `chongzhou/EdgeSAM` 下载编码器和解码器。

### 仿真与离线测试

```bash
# WSL2，先激活已安装依赖的 Python 环境
export MUJOCO_GL=egl
python rua_arm/sorting_env.py
python -m unittest rua_arm.test_rua test_sim test_calibrate -q
```

2026 年 12 月 23 日复跑通过 80 项测试，覆盖 RUA（59 项）、仿真（16 项）与标定（5 项）。[RUA 评测指南](rua_arm/README.md)列出两组完整评测的命令与前置条件。

<details>
<summary>生成 ACT 训练示范与评测 ACT v3</summary>

```bash
# 生成训练示范，输出到新目录。训练流程见 train_colab.ipynb
python collect_sim_data.py --episodes 600 --workers 4 --out datasets/so101_vprompt_act_v3

# 准备好训练后的权重，再评测 S4
python eval_sim_policy.py --policy logs/act_so101_vprompt_v3/pretrained_model \
  --episodes 100 --seed 2000 --replan-steps 32 --mask-source edgesam \
  --system2 noisy_point --point-jitter-px 4.0

# 换用真机外观的仿真场景，另加 3 mm 标定扰动
python eval_sim_policy.py --policy logs/act_so101_vprompt_v3/pretrained_model \
  --episodes 100 --replan-steps 32 --mask-source edgesam --real-rig-twin \
  --point-jitter-px 4.0 --calib-xy-error-mm 3.0
```

</details>

### 双摄像头与真机标定

<details>
<summary>首次连接、标定与重新装配</summary>

在 Windows 端安装 `uv` 和 `usbipd-win`。先扫描相机，确认前置和腕部编号，再启动[双摄桥](cameras.py)。下面的编号、方向、曝光与 USB 总线号仅为示例，按本机设备调整。

```powershell
uv run cameras.py --scan --save
uv run cameras.py --front 1 --wrist 2 --front-rotate 180 --front-exposure -7 --wrist-exposure -8 --save-indices --serve
```

日常启动用 `uv run cameras.py --serve`。保持窗口运行，在运行相机桥的电脑上打开 `http://127.0.0.1:8765/preview` 检查两路画面。另开 PowerShell 核对串口，首次绑定需管理员权限。

```powershell
usbipd list
usbipd bind --busid 3-3
usbipd attach --wsl Ubuntu-22.04 --busid 3-3
```

在 WSL2 核对设备节点与串口访问权限。首次装配先按 LeRobot 流程标定关节，打印[标定垫](assets/calibration_mat_A4.pdf)后运行桌面标定。相机、末端或桌面位置改变时重做对应标定。标定会涉及实体机械臂，先清空工作区并确保可随时断电。

```bash
python arm.py --diagnose
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=so101_f --robot.use_degrees=true
python calibrate.py --table
python calibrate.py --calibrate-gripper
python calibrate.py --wrist-anchor
```

</details>

### 真机预检与抓取

[RUA 两区分拣预检](rua_arm/README.md#真机预检)需要先采集空桌参考图。以下命令用于独立的 ACT v3 抓取程序。先通过前置图像确认目标像素和物体高度，再用 `--dry-run` 查看预测。示例数值仅对应一次布置。

```bash
python cameras.py --test --bridge http://127.0.0.1:8765
python run_real_act.py --mode point --px 303 351 --height-cm 4.2 --dry-run
```

<details>
<summary>实机动作命令（会驱动机械臂）</summary>

确认相机方向、目标位置、关节标定与工作区后，选择一种方式运行。语言模式需要在本机配置 `GEMINI_API_KEY`。`--auto-release` 在检测到成功抬升后放回物体并回到待机姿态。

```bash
# 自然语言选物
python run_real_act.py --mode gemini --task "Pick up the purple bottle." --auto-release

# 或使用本次实测的前置相机像素坐标和物体高度
python run_real_act.py --mode point --px 303 351 --height-cm 4.2 --auto-release
```

辅助操作可用 `python run_real_act.py --home` 回到待机姿态，或用 `python run_real_act.py --release` 放下夹持中的物体。

</details>
