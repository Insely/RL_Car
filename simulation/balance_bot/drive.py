"""在基础平衡环境上增加“希望怎样移动”的目标指令。

键盘只设定目标速度，不直接输出轮子扭矩。
策略同时看到实际状态和目标指令，再决定两轮各施加多少扭矩。
这里保留初始版本，尚未针对控制效果进行调优。
"""

from gymnasium import spaces
import mujoco
import numpy as np

from .env import BalanceBotEnv


class DriveBotEnv(BalanceBotEnv):
    """子类复用平衡环境的物理模型，只扩展指令、观测和奖励。"""

    # 两个目标依次是：[车身前向速度 m/s, 绕世界竖直方向的转向角速度 rad/s]。
    # 正值分别代表前进、左转；负值分别代表后退、右转。
    command_limits = np.array([0.25, 1.0], dtype=np.float32)

    def __init__(self, *, randomize_commands=True, **kwargs):
        """训练时随机产生指令，手动播放时设置 randomize_commands=False。

        **kwargs 收集其他命名参数，并转交给父类，如 render_mode、key_callback。
        super() 表示调用父类中对应的方法，这里复用小车模型和物理设置。
        """
        super().__init__(**kwargs)
        # 原来的 17 个状态数值，再加上 2 个目标数值。
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(19,), dtype=np.float32)
        # 行驶需要更大的活动范围，不再使用平衡任务的 1 米范围。
        self.distance_limit = 10.0
        self.randomize_commands = randomize_commands
        self.command = np.zeros(2, dtype=np.float32)
        self._manual_command = not randomize_commands
        self._next_command_step = 0

    def set_command(self, forward, turn):
        """手动指定目标并返回新观测；只改变目标，不改变小车的位置或速度。"""
        command = np.asarray([forward, turn], dtype=np.float32)
        if not np.isfinite(command).all() or np.any(np.abs(command) > self.command_limits):
            raise ValueError("Command limits: forward +/-0.25 m/s, turn +/-1.0 rad/s")
        self.command[:] = command
        # 手动设定后，停止自动抽取目标，防止键盘指令被随机指令覆盖。
        self._manual_command = True
        return self._observation()

    def _sample_command(self):
        """训练用：随机选取一种运动目标，让策略见到不同情况。"""
        mode = self.np_random.choice(5,p=[0.50, 0.15, 0.15, 0.10, 0.10],)
        self.command.fill(0)
        # mode=0：停止；1、2：只改变前后速度；3：只改变转向；4：两者都改变。
        # 前后速度在正负区间内随机取值，所以这些模式都可能取到前进或后退。
        if mode in (1, 2, 4):
            self.command[0] = self.np_random.uniform(-0.25, 0.25)
        if mode in (3, 4):
            self.command[1] = self.np_random.uniform(-1.0, 1.0)
        # 200～400 个控制步对应 2～4 秒，到时再换下一个目标。
        self._next_command_step = self._steps + int(self.np_random.integers(200, 401))

    def _observation(self):
        """沿用父类 17 维观测，在末尾附加两个按指令上限缩放的目标。"""
        # 例如目标 0.1 m/s、0.5 rad/s，末尾两项就是 [0.4, 0.5]。
        return np.concatenate([
            super()._observation(), self.command / self.command_limits,
        ]).astype(np.float32)

    def _info(self):
        """计算实际运动速度和目标之间的差值，供评分与画面显示使用。"""
        info = super()._info()
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        # qvel[:3] 是世界坐标速度，rotation[:, 0] 是车头前向在世界中的方向。
        # @ 是矩阵乘法；这里两个向量相乘求点积，得到沿车头方向的速度。
        forward_velocity = float(rotation[:, 0] @ self.data.qvel[:3])
        # 陀螺仪读数在车身坐标中，把它投影到世界竖直方向得到转向角速度。
        yaw_rate = float(rotation[2, :] @ self.data.sensor("body_gyro").data)
        info.update({
            "forward_velocity": forward_velocity,
            "lateral_velocity": float(rotation[:, 1] @ self.data.qvel[:3]),
            "yaw_rate": yaw_rate,
            "target_forward": float(self.command[0]),
            "target_turn": float(self.command[1]),
            # error = 实际值 - 目标值；误差为 0 表示与指令一致。
            "forward_error": forward_velocity - float(self.command[0]),
            "turn_error": yaw_rate - float(self.command[1]),
        })
        return info

    def reset(self, *, seed=None, options=None):
        """先重置物理状态，再设置本回合的目标指令。"""
        super().reset(seed=seed, options=options)
        self._manual_command = not self.randomize_commands
        # 可以显式指定，例如 reset(options={"command": (0.1, 0.0)})。
        if options is not None and "command" in options:
            # * 把二元素列表/元组展开成 forward、turn 两个参数。
            self.set_command(*options["command"])
        elif self.randomize_commands:
            self._sample_command()
        else:
            self.command.fill(0)
        return self._observation(), self._info()

    def step(self, action):
        """先完成物理推进和评分；自动模式下，到时间再更换下一步的目标。"""
        observation, reward, terminated, truncated, info = super().step(action)
        if not self._manual_command and self._steps >= self._next_command_step:
            self._sample_command()
            # 新目标必须立刻进入返回的观测，下一次策略预测才能读到它。
            # 此次 reward、info 中的误差仍对应刚执行动作时的旧目标。
            observation = self._observation()
        return observation, reward, terminated, truncated, info

    def _reward(self, info, action, action_change):
        # 只有前后、转向目标都为零时，才额外惩罚残余车速。
        stop_penalty = 0.0

        if (
            abs(info["target_forward"]) < 1e-6
            and abs(info["target_turn"]) < 1e-6
        ):
            stop_penalty = 2.0 * abs(info["forward_velocity"])
            
        """初始行驶奖励：直立 + 速度跟踪 + 转向跟踪，再减去控制代价。

        exp(-误差平方) 在误差为 0 时最大；误差增大时逐渐降低。
        0.15、0.6 用来确定误差变化对评分的影响程度，都是当前的初始设定。
        """
        return (
            1.5 * np.exp(-5.0 * info["tilt"] ** 2)  # 保持直立。
            + np.exp(-np.square(info["forward_error"] / 0.15))  # 跟随前后速度。
            + 0.6 * np.exp(-np.square(info["turn_error"] / 0.6))  # 跟随转向速度。
            - 0.1 * info["lateral_velocity"] ** 2  # 扣除横向滑移的分数。
            - 0.005 * float(np.square(action).sum())  # 控制量代价。
            - 0.002 * float(np.square(action_change).sum())  # 动作变化代价。
            - stop_penalty  #残余车速的绝对值惩罚
        )
        

    def render(self):
        """复用父类画面，并在窗口左上角显示目标、实际速度和按键提示。"""
        result = super().render()
        if self.render_mode == "human" and self._viewer is not None:
            info = self._info()
            # 两组字符串构成左右两列，\n 表示显示时换行；不参与物理或奖励计算。
            self._viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Forward target\nForward actual\nTurn target\nTurn actual\nUp / Down\nLeft / Right\nSpace / X",
                f"{info['target_forward']:+.2f} m/s\n{info['forward_velocity']:+.2f} m/s\n"
                f"{info['target_turn']:+.2f} rad/s\n{info['yaw_rate']:+.2f} rad/s\n"
                "set: speed\nset: turn\nstop / straight",
            ))
        return result
