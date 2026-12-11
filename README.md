# RL Car · 两轮自平衡车

用 PPO 训练两轮直驱平衡车，在 MuJoCo 里评估策略，再由 STM32H723 上的 C 控制器以 500 Hz 执行。此目录合并了仿真、训练代码和 v59b 固件，随附可直接播放的权重及归一化统计。

| 目录 | 内容 |
| --- | --- |
| [simulation/](simulation/) | MuJoCo 车体与地形、PPO 训练、策略播放和 C 导出 |
| [simulation/policies/v59b/](simulation/policies/v59b/) | v59b 权重、归一化统计和运行配置 |
| [firmware/](firmware/) | STM32H723 工程、板载 C 策略、串口工具和主机测试 |
| [docs/](docs/) | 传感器接口、验证范围和公开发布说明 |

## Ubuntu 24.04 快速开始

使用 Ubuntu 24.04 的系统 Python 3.12 和 CPU 版 PyTorch。从仓库根目录执行。无窗口仿真可在 Linux 服务器上运行，图形查看器需要桌面会话。

```sh
sudo apt update
sudo apt install -y build-essential python3-venv libgl1 libglfw3
cd simulation
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements.txt
python play_balance.py --policy policies/v59b --scene flat --route flat --headless --episodes 1
```

无窗口运行完成后会打印一回合的模拟时长、回报和结束原因。带桌面的 Ubuntu 可以直接用同一虚拟环境打开 MuJoCo 窗口。需要软件 OpenGL 渲染时安装 `libgl1-mesa-dri`。

```sh
python play_balance.py --policy policies/v59b --scene terrain --route uphill --keyboard
```

点击窗口后，用方向键设定速度和转向，空格清空全部目标，X 清空转向。松开方向键后目标保持。其他路线可用 `downhill`、`stairs_down`、`platform_hold`、`step_hold`、`slope_start` 或 `jump`。播放器调用 Python 策略。要连同固件的 C 控制和保护逻辑一起测，在 `simulation/` 运行以下命令。需要本机 C 编译器。

```sh
python evaluate_continuous.py --policy policies/v59b --firmware ../firmware \
  --profiles nominal --cases hold straight uphill_slow --output runs/v59b-smoke
```

## 训练和导出

在 `simulation/` 中从零训练平地基线。小步数可先用来检查训练链路。

```sh
python train_balance.py --task balance --steps 100000 --output runs/balance_ppo
python play_balance.py --policy runs/balance_ppo --headless --episodes 1
```

`train_terrain.py` 提供地形训练，`train_proprio.py` 提供传感器历史策略训练。`train_recovery.py` 和 `train_continuous.py` 是研究入口，需要另行提供与脚本匹配的已有检查点和运行时资料。随附 v59b 策略可直接用于播放、导出及离线评估。

导出随附策略的通用 C 推理头并运行数值对照。

```sh
python export_actor.py --policy policies/v59b --output runs/v59b-export
```

随附固件的 `actor.h` 在同一模型参数上增加了板端矩阵运算和 tanh 优化。复现板端行为请用 `firmware/` 中现成的头文件、运行时和主机测试。

车体几何、坐标、惯性和碰撞代理见 [URDF 配置](simulation/mechanical/URDF_MODEL_CONFIGURATION.md)。

## 固件与发布状态

从仓库根目录运行 `python3 firmware/tools/check_host.py` 可测试推理、串口、遥控重解锁和保护逻辑。交叉编译、板型、串口权限和构建档位见[固件说明](firmware/README.md)。[GitHub Actions](.github/workflows/linux.yml) 在 Ubuntu 上复跑主机测试、仿真和 C 导出。v59b 实车校准、时序和带动力验证仍需完成。

对外公开前由项目权利人确认授权和许可范围。第三方组件、外置 AHRS 依赖和公开发布检查见[发布说明](docs/PUBLISHING.md)。
