"""冻结已验证 actor 的输入尺度，仅更新训练回报的归一化统计。"""
from copy import deepcopy
from stable_baselines3.common.running_mean_std import RunningMeanStd


class FrozenObservationStats(RunningMeanStd):
    def __init__(self, source):
        self.__dict__.update(deepcopy(source.__dict__))

    def update(self, arr):
        # 继续学习回报尺度时，不能同时改变已验证传感器/门控的输入尺度。
        pass
