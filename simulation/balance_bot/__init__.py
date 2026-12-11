"""小车环境包的入口：导出基础平衡、行驶、平地改进及地形环境。

import balance_bot 时会执行本文件，但不会启动训练。
随后可用 gym.make("BalanceBot-v0") 或 gym.make("BalanceBotDrive-v0") 创建环境。
"""

from gymnasium.envs.registration import register

from .env import BalanceBotEnv
from .drive import DriveBotEnv
from .responsive import ResponsiveDriveEnv
from .terrain_drive import TerrainDriveEnv

# 环境名字与 Python 类建立对应关系：前者是平衡任务，后者是行驶任务。
register(id="BalanceBot-v0", entry_point="balance_bot:BalanceBotEnv")
register(id="BalanceBotDrive-v0", entry_point="balance_bot:DriveBotEnv")
register(id="BalanceBotResponsive-v0", entry_point="balance_bot:ResponsiveDriveEnv")
register(id="BalanceBotTerrain-v0", entry_point="balance_bot:TerrainDriveEnv",
         kwargs={"frame_skip": 1, "command_limits": [1.0, 1.5], "command_rates": [3.0, 6.0], "stopping": {}})

# 声明这个包对外提供的主要类，便于其他脚本导入。
__all__ = ["BalanceBotEnv", "DriveBotEnv", "ResponsiveDriveEnv", "TerrainDriveEnv"]
