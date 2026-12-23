# RUA · SO-ARM101 抓取与分拣

[真机演示](../README.md) · [执行程序](real_backend.py) · [仿真评测器](agent_loop.py) · [实验记录](../PROGRESS.md)

同一套机械臂有两种抓取方式。几何控制根据目标位置和夹爪姿态求逆运动学，混合控制允许调用训练好的 ACT 技能。两者共用任务执行与反馈机制。

## 从观察到动作

1. [感知模块](perception.py)从 RGB 图像提取轮廓，给候选物体和色区编号。仿真评测时，Qwen3-VL 根据编号选择操作目标。物体真值留给独立评分器。
2. [动作协议](protocol.py)把请求写成有明确参数的任务。[运行时](runtime.py)用 SQLite 记录请求和结果，根据 `request_id` 识别重复请求，检查 `obs_seq` 和 `expected_revision`，避免用过期画面继续执行动作。
3. [分拣控制器](agent_loop.py)根据目标区方向和关节可达范围选择放置角。放下后再次估计轮廓，若物体压线，沿短轴重抓并修正位置。若 ACT 已在某处抓取失败，再次选中距该失败点不足 25 mm 的目标时，切换到几何抓取。

运行时参考 [Hebbian RUA 控制模型](https://github.com/Hebbian-Robotics/rua/blob/7ba79faa79d86d725613d36f3d6f5b05e70eb7b7/docs/control-model.md)，以 Python 实现，支持进程内调用和本地 HTTP。客户端断开连接后，已接受的任务仍由服务端执行。`stop` 停止运动并保持力矩，`disable` 卸力。

## 真机与仿真分别走哪条路径

| 入口 | 选物和执行方式 |
| --- | --- |
| [真机两区分拣](real_backend.py) `--sort-real` | 前置相机识别物体和纸面，按 `purple->wood,black->white` 分区，使用几何抓放。可用 `--sort-rules` 修改映射。 |
| [真机单物抓取](real_backend.py) | 可由视觉语言模型或手动编号选物。`geometric_only` 通过标定和逆运动学抓取。默认 `hybrid_act_skill` 优先读取 ACT v4 配置，找不到时回退到 v3，分割默认 `fast`，可选 `edgesam`。 |
| [Gemini 语言抓取](../run_real_act.py) | 独立程序通过 `--mode gemini` 选择目标，使用 EdgeSAM 和 ACT v3。也可用 `--mode point` 直接指定像素。 |
| [MuJoCo 评测](agent_loop.py) | 命令行默认 `low_level` 与 `geometric_only`。下表的评测显式启用 `high_level` 和 `hybrid_act_skill`，抓取技能使用 ACT v3。 |

## 固定场景评测

三个批次均使用 Qwen3-VL-8B-Instruct。下表按 [Colab 实验记录](../PROGRESS.md)整理，保留运行编号供追溯。仓库包含场景、评测程序和配置，未附云端逐场输出或模型权重。

| 任务 | 版本与运行编号 | 成功次数 |
| --- | --- | ---: |
| S4 抓取 | `high_som_v3` · `pick-7010c6a6ec` | **97/100** |
| 三区分拣，改进前 | `hlv3` · `sort-eval-0027f6d4` | 69/100 |
| 三区分拣，改进后 | `sort_ctrl_v2` · `sort-eval-9038a054` | **94/100** |

- **抓取**　种子为 `2000–2099`。目标抬升至少 4 cm、距夹爪工具中心小于 8.5 cm 且与夹爪接触，连续满足 6 帧才算成功。[物理判定](../sim_env.py)与[连续帧计数](agent_loop.py)分别实现。已见物体场景通过 78/80，未见物体场景通过 19/20。
- **分拣**　[固定套件](sorting_suite.json)的 `eval` 使用种子 `4000–4099`，包含 50 场双物和 50 场三物任务。[评分器](sorting_env.py)要求所有物体的完整投影都在对应色区内，已落桌、与机械臂分离且稳定至少 0.5 秒。改进后 94 场全部完成。另一个指标 97.67% 是先计算每场正确放置的物体比例，再对 100 场取平均。
- **资源限制**　抓取每次最多 200 个动作步、8 次模型请求和 180 秒。分拣每场最多 1,200 个动作步、14 次请求和 300 秒。六场未完成的分拣中，五场物理执行失败，一场用完请求次数。

## 运行评测

从仓库根目录在已安装依赖的 Python 环境中运行。[环境与训练说明](../README.md#运行指南)列出依赖。先做不调用模型的检查。

```bash
export MUJOCO_GL=egl
python rua_arm/sorting_env.py
python rua_arm/preflight.py --sim --output logs/rua_arm/preflight
python rua_arm/agent_loop.py --smoke-sim --output logs/rua_arm/stage1_smoke.json
python -m unittest rua_arm.test_rua test_sim test_calibrate -q
```

完整混合评测需要将 ACT v3 权重放在 `logs/act_so101_vprompt_v3/pretrained_model/`。可按 [Colab 笔记本](colab_rua_vlm.ipynb)准备 vLLM 服务。打包时加 `--include-act` 才会包含抓取权重。

```bash
python rua_arm/preflight.py --pack-colab-bundle logs/rua_arm/rua_arm_colab_bundle_with_act.tar.gz --include-act
```

在可访问该模型服务的 Bash 环境中运行以下命令。这里假定服务在本机 8000 端口，使用 OpenAI 兼容接口。`--use-http` 启用本地任务服务。两个评测分别记录断点。

```bash
common=(--backend openai --openai-base-url http://127.0.0.1:8000/v1
        --openai-timeout-s 300 --model Qwen/Qwen3-VL-8B-Instruct
        --tool-mode high_level --tool-profile hybrid_act_skill --use-http --episodes all)

python rua_arm/agent_loop.py --eval-pick "${common[@]}" \
  --max-requests 8 --max-wall-clock-s 180 --max-input-tokens 24000 \
  --resume-file logs/rua_arm/eval_pick_100_hlv3_hybrid.json

python rua_arm/agent_loop.py --eval-sort --split eval "${common[@]}" \
  --max-requests 14 --max-wall-clock-s 300 --max-input-tokens 40000 \
  --resume-file logs/rua_arm/eval_sort_100_hlv3_sc2_hybrid.json
```

## 真机预检

先按[双摄与标定说明](../README.md#双摄像头与真机标定)准备相机桥、串口和桌面标定。让机械臂保持在待机姿态，移开物体，采集空桌参考图。随后放好物体，预览编号，再检查两区分拣计划。以下命令需要硬件在场，不执行抓放动作。

```bash
python rua_arm/real_backend.py --capture-empty
python rua_arm/real_backend.py --preview-som
python rua_arm/real_backend.py --sort-real --dry-run
```

单物几何抓取可以在预览中确认目标编号后离线检查。示例选择编号 1。

```bash
python rua_arm/real_backend.py --backend offline --pick-mark 1 --tool-profile geometric_only --dry-run
```

去掉 `--dry-run` 会驱动机械臂。真机演示记录单次运行，结果与上方仿真统计分开报告。
