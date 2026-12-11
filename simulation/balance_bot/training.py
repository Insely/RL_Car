"""训练途中做指令评估，配套保存策略、归一化统计和环境配置。"""

import json
from pathlib import Path
import shutil

from stable_baselines3.common.callbacks import BaseCallback

from .benchmark import benchmark_policy, STRESS_SCENARIOS


class CommandCheckpoint(BaseCallback):
    def __init__(self, output, env_factory, every=100000):
        super().__init__()
        self.output = Path(output)
        self.env_factory = env_factory
        self.every = every
        self.last_evaluation = 0
        self.best_score = float("inf")
        self.history = []

    def evaluate_now(self):
        report, _ = benchmark_policy(self.model, self.training_env, self.env_factory)
        stress, _ = benchmark_policy(
            self.model, self.training_env, self.env_factory, scenarios=STRESS_SCENARIOS
        )
        # 同时检查直接反向和长时间停车，避免只在常规序列中表现好。
        # 这两个分数仅用于挑选检查点，不作为 PPO 的训练奖励。
        report["regular_score"] = report["score"]
        report["stress"] = stress
        report["score"] += stress["score"]
        report["training_steps"] = self.num_timesteps
        folder = self.output / "checkpoints" / f"step_{self.num_timesteps}"
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save(folder / "policy.zip")
        self.training_env.save(folder / "vecnormalize.pkl")
        shutil.copy2(self.output / "run_config.json", folder / "run_config.json")
        (folder / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        row = {"training_steps": self.num_timesteps, "score": report["score"], **report["summary"]}
        self.history.append(row)
        (self.output / "checkpoint_history.json").write_text(json.dumps(self.history, indent=2) + "\n")
        if report["score"] < self.best_score:
            self.best_score = report["score"]
            best = self.output / "best"
            best.mkdir(exist_ok=True)
            for name in ("policy.zip", "vecnormalize.pkl", "run_config.json", "benchmark.json"):
                shutil.copy2(folder / name, best / name)
        self.last_evaluation = self.num_timesteps
        print("COMMAND_EVAL " + json.dumps(row), flush=True)

    def _on_step(self):
        if self.num_timesteps - self.last_evaluation >= self.every:
            self.evaluate_now()
        return True

    def _on_training_end(self):
        if self.num_timesteps != self.last_evaluation:
            self.evaluate_now()
