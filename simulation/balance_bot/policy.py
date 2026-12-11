"""根据策略的观测格式和保存配置，创建与训练时一致的环境。"""

from functools import partial
import json
from pathlib import Path

from .drive import DriveBotEnv
from .env import BalanceBotEnv
from .responsive import ResponsiveDriveEnv


def environment_factory(directory, observation_shape):
    metadata_path = Path(directory) / "run_config.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    if metadata.get("profile") == "proprio":
        from .proprio import ProprioDriveEnv
        if metadata.get('v57_training',{}).get('continuous_recovery'):
            from .continuous_recovery import ContinuousSupportPlant
            mode=metadata['v57_training'].get('collision_mode','v55')
            impact = metadata.get('v58_impact_context', {})
            impact_enabled = impact.get('enabled', False)
            supervisor = dict(enabled=True, mode=mode, backoff=mode == 'v55' or impact_enabled,
                              impact_context=impact_enabled,
                              impact_pitch_corroboration=impact.get('pitch_corroboration', False),
                              contact_age_feature=metadata.get('v58_contact_age', {}).get('enabled', False))
            return partial(ContinuousSupportPlant,config=metadata['environment'],controller=metadata['controller'],
                           mobility={'supervisor':supervisor,'bounded_wheel_speed':False,
                                     'firmware_wheel_measurement':metadata.get('v58_wheel_measurement', {}).get('enabled', False)},
                           bmi088_adc=metadata.get('v58_imu_adc', {}).get('enabled', False),
                           randomization=metadata.get('randomization'),reward_speed_frame='body')
        if metadata.get('v55_training'):
            from .mobility import MobilityDriveEnv
            supervised=metadata['v55_training'].get('supervisor_v55',False)
            return partial(MobilityDriveEnv,config=metadata['environment'],controller=metadata['controller'],
                           mobility={'supervisor':{'enabled':supervised,'mode':'v55' if supervised else 'v54',
                                                   'backoff':metadata['v55_training'].get('collision_backoff',False)},
                                     'bounded_wheel_speed':False},
                           randomization=metadata.get('randomization'),reward_speed_frame='body')
        if metadata.get('mobility_training'):
            from .mobility import MobilityDriveEnv
            return partial(MobilityDriveEnv,config=metadata['environment'],controller=metadata['controller'],
                           mobility=metadata['mobility_training'],randomization=metadata.get('randomization'),reward_speed_frame='body')
        if metadata.get('recovery_training'):
            from .recovery import RecoveryDriveEnv
            return partial(RecoveryDriveEnv, config=metadata['environment'], controller=metadata['controller'],
                           recovery=metadata['recovery_training']['failure'],
                           randomization=metadata.get('randomization'), reward_speed_frame='body')

        config = metadata
        if config.get("profile") != "proprio":
            raise ValueError("Policy requires the proprio sensor-history contract")
        if tuple(config["observation_shape"]) != tuple(observation_shape):
            raise ValueError("Declared sensor-history dimensions do not match the saved actor")
        return partial(ProprioDriveEnv, config=config["environment"], controller=config["controller"],
                       randomization=config.get("randomization"), frame_skip=1,
                       reward_speed_frame=config.get("reward_speed_frame", "rolling"))
    if observation_shape == (17,):
        return BalanceBotEnv
    if observation_shape == (19,):
        return DriveBotEnv
    if observation_shape == (15,):
        config_path = Path(directory) / "run_config.json"
        if not config_path.is_file():
            raise ValueError("改进版策略需要同目录的 run_config.json，不能只复制 policy.zip")
        config = json.loads(config_path.read_text())
        if config.get("profile") != "responsive":
            raise ValueError("策略配置 profile 不匹配")
        return partial(ResponsiveDriveEnv, config=config["environment"])
    if observation_shape in ((24,), (25,), (27,), (30,)):
        from .terrain_drive import TerrainDriveEnv

        config = json.loads((Path(directory) / "run_config.json").read_text())
        if config.get("profile") != "terrain":
            raise ValueError("地形策略需要配套的 terrain 配置")
        return partial(TerrainDriveEnv, config=config["environment"], include_entry_feature=observation_shape != (24,),
                       frame_skip=config.get("frame_skip", 5), command_limits=config.get("command_limits", [0.5, 0.8]),
                       command_rates=config.get("command_rates"), stopping=config.get("stopping"),
                       slope_forward_rate=config.get("slope_forward_rate"))
    raise ValueError(f"Unsupported policy observation shape: {observation_shape}")
