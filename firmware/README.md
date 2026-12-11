# RL Car 固件 · v59b

目标硬件为 DM-MC-Board02 / STM32H723VGT6、BMI088、两路 C620 和去减速箱的 M3508。原车为 1:1 直驱，CAN1 左右电机分别对应 C620 ID 1 和 2，DT7/DR16 接 UART5。移植到其他车时先核对 [rl_config.h](User/RL/rl_config.h)、[传感器约定](../docs/SENSOR_CONTRACT.md)和 [标定模板](calibration.example.json)。

## 本机验证

在 `firmware/` 运行下列命令。测试覆盖 C 推理、输出与故障保护、遥控重解锁、UART 错误恢复和 Python/C 协议。

```sh
sudo apt update
sudo apt install -y build-essential python3
python3 tools/check_host.py
```

## 交叉编译

在 Ubuntu 24.04 安装 CMake、Ninja、Arm GNU 交叉编译器和 Newlib。编译完整固件还需要兼容 Cortex-M7 hard-float ABI 的 `AHRS.lib`，由使用者从其有权使用的渠道取得。验证用库的 SHA-256 为 `ace29e114d892a48a473cc3421f0c22d16841c1316313746650b8f441749413a`。

```sh
sudo apt install -y --no-install-recommends cmake ninja-build gcc-arm-none-eabi libnewlib-arm-none-eabi
cmake --preset Release -DRL_AHRS_LIBRARY="/absolute/path/to/AHRS.lib"
cmake --build --preset Release
```

| CMake 档位 | 输出目录 | 用途 |
| --- | --- | --- |
| `Release` | `build/RL_Release/` | 影子模式，强制两轮电流输出为零 |
| `TrialRelease` | `build/RL_Trial_Release/` | 受控 2 A、5 秒试验，可能输出电流 |
| `Debug` | `build/RL_Debug/` | DT7 带动力遥控，原配置限流 8 A |

每档位独立配置 `RL_AHRS_LIBRARY`，输出 `RL_car.elf`、`RL_car.hex` 和 `RL_car.bin`。三个档位均在 Ubuntu 24.04 上用 Arm GNU 13.2.1 完成链接，外部库仍有 `wchar_t` 宽度不同的链接警告。`26_Code.ioc` 供参考引脚和外设，CMake 使用检入的 `Core/`、`USB_DEVICE/` 和链接脚本。

## 移植与诊断

- 先在仿真和主机跑通，再用 `Release` 验证新车的 CAN、IMU、两轮方向、看门狗和 2 ms 控制周期。带动力测试前在受支撑台架确认标定、急停和电流限制。
- 现有固件采用原车参数和名义 Kt，`RL_CALIBRATION_VERIFIED` 等标志为 0。标定模板用于记录新车测量，固件参数由 `rl_config.h` 提供。
- DT7 接收错误时控制器撤销使能，随后在停机状态尝试恢复接收。收到有效帧后先在停止档将摇杆回中至少 300 ms，待姿态、轮速和传感器连续就绪 50 ms，再将拨杆拨回中位。可观察 `rl_remote_debug.ready`、`rl_remote_debug.entry_fault` 和 `rl_board_fatal`。
- 烧录校验脚本使用 OpenOCD 和 CMSIS-DAP。Ubuntu 上可用 `sudo apt install openocd` 安装调试工具。烧录校验需要本机提供与本次固件源码及 ELF 哈希匹配的 `VALIDATION.json`。

### Linux 串口采集

UART1 使用 921600 波特率。接入 USB 转串口后用 `ls -l /dev/serial/by-id/` 查找设备。Ubuntu 的串口通常由 `dialout` 组访问。若当前用户没有权限，运行 `sudo usermod -aG dialout "$USER"` 后重新登录。把示例中的设备路径换成实际端口。

```sh
sudo apt install -y python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install pyserial
.venv/bin/python tools/rl_monitor.py --port /dev/ttyUSB0 --listen-only --seconds 10
```

随附生成头与策略文件的哈希见 [model_manifest.json](User/RL/model_manifest.json)，其中的策略路径以仓库根目录为基准。
