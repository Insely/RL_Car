"""原生 MuJoCo 窗口的方向键控制：点按设定目标，空格归零。

原生 Python 回调只传按键编号，没有松开事件，因此不尝试判断按键是否仍按住。
例如先按 ↑ 再按 ←，前进和左转目标都会保持，直到再次设定或按空格。
"""

from queue import Empty, SimpleQueue

from glfw import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_UP, KEY_X
import numpy as np


class KeyboardCommands:
    """窗口线程将按键放入队列，仿真主循环再更新目标速度。"""

    def __init__(self, forward_speed=1.0, turn_speed=1.5):
        # 新地形策略的键盘目标：1 m/s、1.5 rad/s。
        # 播放入口会按加载策略的训练范围限制速度，避免旧策略收到超范围指令。
        if not np.isfinite([forward_speed, turn_speed]).all():
            raise ValueError("Keyboard speeds must be finite")
        if not 0 < forward_speed <= 1.5 or not 0 < turn_speed <= 1.5:
            raise ValueError("Keyboard speed limits: forward (0, 1.5], turn (0, 1.5]")
        self.forward_speed = forward_speed
        self.turn_speed = turn_speed
        self._keys = SimpleQueue()

    def __call__(self, key):
        """原生查看器的 key_callback 接口：参数只有按键编号。"""
        if key in (KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_X, ord("x")):
            self._keys.put(key)

    def clear(self):
        """开始新回合时丢弃旧回合尚未处理的按键。"""
        while True:
            try:
                self._keys.get_nowait()
            except Empty:
                return

    def drain(self, command):
        """点按改变目标；没有新按键时继续保持已有目标，不模拟松手事件。"""
        forward, turn = map(float, command)
        while True:
            try:
                key = self._keys.get_nowait()
            except Empty:
                break
            if key == KEY_UP:
                forward = self.forward_speed
            elif key == KEY_DOWN:
                forward = -self.forward_speed
            elif key == KEY_LEFT:
                turn = self.turn_speed
            elif key == KEY_RIGHT:
                turn = -self.turn_speed
            elif key == KEY_SPACE:
                forward = turn = 0.0
            elif key in (KEY_X, ord("x")):
                turn = 0.0
        target = (forward, turn)
        # command 来自 float32 数组，允许微小舍入差异，避免每帧重复打印。
        return None if np.allclose(target, command, rtol=0, atol=1e-7) else target
