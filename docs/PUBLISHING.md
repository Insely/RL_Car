# 公开发布说明

此目录是仿真和固件的独立发布候选。当前工作树以 v59b 为基准，收录一个可用策略及对应板载推理实现。旧实验、训练轨迹、临时固件候选、原车标定和串口日志、备份、虚拟环境、旧步兵代码和原工程 Git 历史均在发布目录之外。供仿真重建使用的 URDF/STL 随附，完整机械设计与供应商参考件留在原目录。

## 许可和来源

请由项目权利人确认自研代码、模型权重和 URDF/STL 的授权范围，核对固件继承的代码，再添加适用的项目许可证。发布候选保留现有版权及作者标注。

| 组件 | 许可或来源记录 |
| --- | --- |
| Arm CMSIS 核心头文件 | [Arm CMSIS 许可](../firmware/Drivers/CMSIS/LICENSE.txt) |
| STM32H7 CMSIS Device 与 HAL | [Device 许可](../firmware/Drivers/CMSIS/Device/ST/STM32H7xx/LICENSE.txt) · [HAL 许可](../firmware/Drivers/STM32H7xx_HAL_Driver/LICENSE.txt) |
| STM32 USB Device Library | [ST 组件许可及平台条款](../firmware/Middlewares/ST/STM32_USB_Device_Library/LICENSE.txt) |
| FreeRTOS 与 CMSIS-RTOS 适配 | [FreeRTOS 许可](../firmware/Middlewares/Third_Party/FreeRTOS/Source/LICENSE)，适配层保留文件头 |
| `firmware/User/Algorithm/AHRS_middleware.c` | 带 DJI RoboMaster 版权标注。核对与官方示例的继承关系及对应许可后再公开。[官方示例许可](https://github.com/RoboMaster/Development-Board-C-Examples/blob/master/license.txt) |
| `AHRS.lib` | 源码和再分发许可待确认，固件从使用者指定的外部路径链接。 |
| 其他继承的板级代码 | `firmware/User/`、`firmware/Drivers/Chip/` 中的旧代码需要由原作者或团队核对。 |

## 验证范围

v59b 在 v59a 策略权重上加入 DT7 接收恢复及调试串口故障隔离。原始离线回归的 42 个场景中有 36 个达到各自门槛，42 个场景与 v59a 的轨迹一致。串口故障注入由主机测试覆盖。随附 Python 权重及板载生成头保留原文件内容，运行配置中的历史来源改用相对路径。

在 Ubuntu 24.04（arm64）和系统 Python 3.12 上，从干净副本验证了 CPU 依赖安装、无窗口播放、Xvfb 下启动 MuJoCo 窗口、基础 PPO 训练、URDF 检查、C 导出、三个 C 闭环场景和 13 项地形奖励回归。固件主机测试通过，三个 ARM 档位使用原版 AHRS 库交叉编译成功。串口工具通过 Linux 虚拟串口接收并保存 RLT2 遥测。实车验证待完成。

[GitHub Actions](../.github/workflows/linux.yml) 配置在 Ubuntu 24.04（x86-64）运行主机测试、仿真、C 导出及闭环检查。
