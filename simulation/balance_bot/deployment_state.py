"""不依赖 MuJoCo 的传感器/指令状态，供仿真与部署端使用同一观测定义。

输入均为实机可提供的量：IMU 重力方向、角速度、两轮转子机械角速度。
里程计是无滑移滚动近似，不是外部定位；触地、地形高度和仿真速度不进入状态。
"""

from collections import deque

import numpy as np


class DeploymentState:
    frame_size = 16

    def __init__(self, *, dt=0.002, radius=0.03, limits=(1.0, 1.5), history=5, stride=5,
                 forward_rate=1.5, brake_rate=3.0, turn_rate=6.0, tilted_rate=1.0,
                 output_tau=0.002885390081777927, tilt_rate_threshold_deg=10.0,
                 wait_for_measured_stop=True, include_integral_features=False, integral_leak_per_s=0.0,
                 integral_reference_tau=0.0, include_accelerometer=False, freefall_threshold_g=0.3,
                 imu_offset_from_com=(0.0, 0.0, 0.0), wheel_filter_tau=0.0, integrate_air_yaw=False,
                 history_offsets=None, include_landing_recovery=False, landing_recovery_s=1.0, landing_min_air_s=.08,
                 landing_reset_integral=False, landing_integral_blank_s=0.,
                 freefall_release_threshold_g=None, freefall_release_s=0., freefall_force_mode='norm',
                 hold_recovery_enabled=False,hold_recovery_trim_enabled=False,hold_recovery_resettle=False,hold_position_deadband=0.,hold_recovery_speed=.08,hold_recovery_rate=.35,
                 hold_recovery_angle_deg=5.,hold_recovery_stable_s=.35):
        self.dt, self.radius = float(dt), float(radius)
        self.limits = np.asarray(limits, dtype=float)
        self.history, self.stride = int(history), int(stride)
        self.forward_rate, self.brake_rate = float(forward_rate), float(brake_rate)
        self.turn_rate, self.tilted_rate, self.output_tau = float(turn_rate), float(tilted_rate), float(output_tau)
        self.tilt_rate_threshold = float(np.deg2rad(tilt_rate_threshold_deg))
        self.wait_for_measured_stop = bool(wait_for_measured_stop)
        self.include_integral_features = bool(include_integral_features)
        self.include_accelerometer = bool(include_accelerometer)
        self.integrate_air_yaw = bool(integrate_air_yaw)
        self.include_landing_recovery=bool(include_landing_recovery)
        self.hold_recovery_enabled=bool(hold_recovery_enabled)
        self.hold_recovery_trim_enabled=bool(hold_recovery_trim_enabled)
        self.hold_recovery_resettle=bool(hold_recovery_resettle)
        self.hold_position_deadband=float(hold_position_deadband)
        if not np.isfinite(self.hold_position_deadband) or not 0<=self.hold_position_deadband<=.05:
            raise ValueError('Invalid parking position deadband')
        self.hold_recovery_speed=float(hold_recovery_speed);self.hold_recovery_rate=float(hold_recovery_rate)
        self.hold_recovery_angle=float(np.deg2rad(hold_recovery_angle_deg))
        self.hold_recovery_stable_s=float(hold_recovery_stable_s)
        if not all(np.isfinite(x) and x>0 for x in (self.hold_recovery_speed,self.hold_recovery_rate,self.hold_recovery_angle,self.hold_recovery_stable_s)):
            raise ValueError('Invalid hold recovery thresholds')
        self.landing_recovery_s=float(landing_recovery_s);self.landing_min_air_s=float(landing_min_air_s)
        self.landing_reset_integral=bool(landing_reset_integral);self.landing_integral_blank_s=float(landing_integral_blank_s)
        if (not np.isfinite(self.landing_recovery_s) or self.landing_recovery_s<=0
                or not np.isfinite(self.landing_min_air_s) or self.landing_min_air_s<=0
                or (self.include_landing_recovery and not self.include_accelerometer)):
            raise ValueError('Landing memory requires valid durations and accelerometer input')
        if not np.isfinite(self.landing_integral_blank_s) or not 0<=self.landing_integral_blank_s<=self.landing_recovery_s:
            raise ValueError('Landing integral blanking must be within the recovery window')
        self.wheel_filter_tau = float(wheel_filter_tau)
        if not np.isfinite(self.wheel_filter_tau) or self.wheel_filter_tau < 0:
            raise ValueError("Invalid wheel-speed filter time constant")
        self.freefall_threshold_g = float(freefall_threshold_g)
        if freefall_force_mode not in ('norm','vertical'):
            raise ValueError('Unknown freefall force mode')
        self.freefall_force_mode=freefall_force_mode
        self.freefall_release_threshold_g=float(freefall_threshold_g if freefall_release_threshold_g is None else freefall_release_threshold_g)
        self.freefall_release_s=float(freefall_release_s)
        if (not np.isfinite(self.freefall_release_threshold_g) or
                not self.freefall_threshold_g<=self.freefall_release_threshold_g<=2. or
                not np.isfinite(self.freefall_release_s) or not 0<=self.freefall_release_s<=.05):
            raise ValueError('Invalid freefall release hysteresis')
        self.imu_offset_from_com = np.asarray(imu_offset_from_com, dtype=float)
        if self.imu_offset_from_com.shape != (3,) or not np.isfinite(self.imu_offset_from_com).all():
            raise ValueError("Invalid fixed IMU lever arm")
        self.compensate_imu_offset = bool(np.any(self.imu_offset_from_com))
        if not np.isfinite(self.freefall_threshold_g) or not 0 < self.freefall_threshold_g < 1:
            raise ValueError("Invalid freefall threshold")
        self.integral_leak_per_s = float(integral_leak_per_s)
        self.integral_reference_tau = float(integral_reference_tau)
        if (not np.isfinite(self.integral_leak_per_s) or self.integral_leak_per_s < 0
                or not np.isfinite(self.integral_reference_tau) or self.integral_reference_tau < 0):
            raise ValueError("Invalid integral leak")
        self.frame_size = (18 if self.include_integral_features else 16) + (4 if self.include_accelerometer else 0)+int(self.include_landing_recovery)
        if self.history < 1 or self.stride < 1 or self.dt <= 0 or self.radius <= 0:
            raise ValueError("Invalid deployment history or dimensions")
        offsets=list(reversed(range(self.history))) if history_offsets is None else list(history_offsets)
        if history_offsets is None:offsets=[i*self.stride for i in offsets]
        if (len(offsets)!=self.history or any(not np.isfinite(i) or i<0 or int(i)!=i for i in offsets)
                or offsets[-1]!=0):
            raise ValueError("History offsets must be nonnegative integer sample ages, end at zero, and match history length")
        self.history_offsets=tuple(int(i) for i in offsets)
        self.reset()

    def reset(self):
        self.filtered = np.zeros(2)
        self.requested = np.zeros(2)
        self.last_command = np.zeros(2)
        self.odometry = 0.0
        self.speed = 0.0
        self.velocity_integral = 0.0
        self.yaw_integral = 0.0
        self.integral_reference = 0.0
        self.freefall = False
        self.freefall_release_ticks=0
        self.air_ticks=0;self.recovery_ticks=0
        self.previous_gyro = np.zeros(3)
        self.angular_acceleration = np.zeros(3)
        self.gyro_initialized = False
        self.filtered_wheels = None
        self.hold_anchor = None
        self.hold_elapsed = 0.0
        self.hold_ticks = 0
        self.hold_recovering=False;self.hold_recovery_ticks=0
        self.park_valid=False;self.park_pitch=0.;self.park_integral=0.
        self.hold_reacquire_ticks=0
        self.frames = deque(maxlen=max(self.history_offsets)+1)
        self.last_frame = np.zeros(self.frame_size)
        self.last_frame[2] = 1

    def set_command(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all() or np.any(abs(command) > self.limits + 1e-6):
            raise ValueError("Invalid requested command")
        self.requested[:] = command
        if np.any(abs(command) > 1e-6):
            self.hold_anchor = None
            self.hold_elapsed = 0.0
            self.hold_ticks = 0
            self.last_frame[14:16] = 0
        self.last_frame[12:14] = self.requested / self.limits
        if self.frames:
            self.frames[-1] = self.last_frame.copy()

    def update(self, gravity, gyro, wheel_rad_s, *, advance=True, acceleration=None):
        gravity, gyro, wheels = [np.asarray(value, dtype=float) for value in (gravity, gyro, wheel_rad_s)]
        if (gravity.shape != (3,) or gyro.shape != (3,) or wheels.shape != (2,)
                or not all(np.isfinite(value).all() for value in (gravity, gyro, wheels))
                or np.linalg.norm(gravity) < 0.5):
            raise ValueError("Invalid IMU/encoder sample")
        gravity = gravity / np.linalg.norm(gravity)
        if self.filtered_wheels is None or self.wheel_filter_tau == 0:
            self.filtered_wheels = wheels.copy()
        elif advance:
            self.filtered_wheels += -np.expm1(-self.dt/self.wheel_filter_tau)*(wheels-self.filtered_wheels)
        wheels = self.filtered_wheels
        if self.include_accelerometer:
            acceleration = np.asarray(acceleration, dtype=float)
            if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
                raise ValueError("Accelerometer sample required")
            if advance or not self.gyro_initialized:
                self.angular_acceleration = (gyro-self.previous_gyro)/self.dt if advance and self.gyro_initialized else np.zeros(3)
                self.previous_gyro = gyro.copy()
                self.gyro_initialized = True
            # IMU 在质心上方，腾空时仍会测到转动的切向/向心加速度。
            # 杠杆臂使用固定 CAD 配置，不能读取随机化后的仿真质心。
            if self.compensate_imu_offset:
                r = self.imu_offset_from_com
                rotational = np.cross(self.angular_acceleration, r) + gyro * (gyro @ r) - r * (gyro @ gyro)
                com_force = acceleration - rotational
            else:
                com_force = acceleration
            force_g=float((np.linalg.norm(com_force) if self.freefall_force_mode=='norm' else abs(com_force@gravity))/9.81)
            if self.freefall_release_s==0:
                self.freefall=bool(force_g<self.freefall_threshold_g)
            elif not self.freefall:
                self.freefall=bool(force_g<self.freefall_threshold_g)
                self.freefall_release_ticks=0
            elif advance:
                self.freefall_release_ticks=self.freefall_release_ticks+1 if force_g>=self.freefall_release_threshold_g else 0
                if self.freefall_release_ticks>=max(1,round(self.freefall_release_s/self.dt)):
                    self.freefall=False;self.freefall_release_ticks=0
        self.speed = float(self.radius * (wheels.mean() + gyro[1]))
        pitch = float(np.arctan2(-gravity[0], gravity[2]))
        yaw_rate = float(gravity @ gyro)
        if advance:
            if self.include_landing_recovery:
                self.recovery_ticks=max(0,self.recovery_ticks-1)
                if self.freefall:self.air_ticks+=1
                else:
                    if self.air_ticks>=max(1,round(self.landing_min_air_s/self.dt)):
                        self.recovery_ticks=max(1,round(self.landing_recovery_s/self.dt))
                        if self.landing_reset_integral:self.velocity_integral=0.
                    self.air_ticks=0
            if not self.freefall:
                self.odometry += self.speed * self.dt
            target = self.requested.copy()
            rate = self.forward_rate
            if abs(pitch) > self.tilt_rate_threshold:
                rate = min(rate, self.tilted_rate)
            # 等实测轮式速度接近零再进入反向参考，避免仅等过滤器数值归零。
            if self.wait_for_measured_stop and target[0] * self.speed < 0 and abs(self.speed) > 0.08:
                target[0] = 0
            if self.filtered[0] * target[0] < 0:
                target[0] = 0
                rate = self.brake_rate
            elif abs(target[0]) < abs(self.filtered[0]):
                rate = self.brake_rate
            rates = np.array([rate, self.turn_rate])
            self.filtered += np.clip(target - self.filtered, -rates * self.dt, rates * self.dt)
            decay = np.exp(-self.integral_leak_per_s * self.dt)
            reference_alpha = 1 if self.integral_reference_tau <= 0 else -np.expm1(-self.dt / self.integral_reference_tau)
            self.integral_reference += reference_alpha * (self.filtered[0] - self.integral_reference)
            blank=(self.include_landing_recovery and self.landing_integral_blank_s>0 and
                   self.recovery_ticks>max(1,round(self.landing_recovery_s/self.dt))-round(self.landing_integral_blank_s/self.dt))
            if not self.freefall and not blank:
                self.velocity_integral = float(np.clip(decay * self.velocity_integral + (self.speed - self.integral_reference) * self.dt, -.5, .5))
            # Gyro remains a valid angular measurement in flight, unlike wheel odometry.
            if not self.freefall or self.integrate_air_yaw:
                self.yaw_integral = float(np.clip(decay * self.yaw_integral + (yaw_rate - self.filtered[1]) * self.dt, -1, 1))
            if self.hold_recovery_enabled:
                self.hold_reacquire_ticks=max(0,self.hold_reacquire_ticks-1)
                neutral=bool(np.all(abs(self.requested)<1e-6))
                if not neutral:
                    self.hold_recovering=False;self.hold_recovery_ticks=0;self.park_valid=False
                    self.hold_reacquire_ticks=0
                elif (self.hold_anchor is not None or (self.hold_recovery_resettle and self.park_valid)) and not self.hold_recovering:
                    if not self.park_valid:
                        self.park_pitch=pitch;self.park_integral=self.velocity_integral;self.park_valid=True
                    velocity_disturbed=(abs(self.speed)>self.hold_recovery_speed and
                                        (not self.hold_recovery_resettle or not self.hold_reacquire_ticks or abs(self.speed)>.25))
                    disturbed=(velocity_disturbed or abs(gyro[1])>self.hold_recovery_rate or
                               abs(pitch-self.park_pitch)>self.hold_recovery_angle)
                    if disturbed:
                        self.hold_recovering=True;self.hold_recovery_ticks=0
                    elif abs(self.speed)<.03 and abs(gyro[1])<.08:
                        self.park_pitch+=.002*(pitch-self.park_pitch)
                        self.park_integral=self.velocity_integral
                if self.hold_recovering:
                    # Retain the pre-disturbance trim, not the displacement caused
                    # by a hand push. Re-acquire a resting position after settling.
                    # Once the body is calm, allow slow bias rejection even if
                    # stiction/trim error keeps speed outside the parking gate.
                    adapting=(self.hold_recovery_trim_enabled and not self.freefall and
                              abs(self.speed)<2*self.hold_recovery_speed and abs(gyro[1])<1.5*self.hold_recovery_rate and
                              abs(pitch-self.park_pitch)<2*self.hold_recovery_angle)
                    if adapting:self.park_integral=self.velocity_integral
                    else:self.velocity_integral=self.park_integral
                    self.hold_anchor=None;self.hold_ticks=0
                    quiet=(not self.freefall and abs(self.speed)<(.12 if self.hold_recovery_resettle else .04) and abs(gyro[1])<.15 and
                           abs(pitch-self.park_pitch)<self.hold_recovery_angle)
                    self.hold_recovery_ticks=self.hold_recovery_ticks+1 if quiet else 0
                    if self.hold_recovery_ticks>=round(self.hold_recovery_stable_s/self.dt):
                        self.hold_recovering=False
                        if self.hold_recovery_resettle:
                            self.hold_anchor=None;self.hold_ticks=0;self.hold_reacquire_ticks=round(1./self.dt)
                        else:
                            self.hold_anchor=self.odometry;self.hold_ticks=round(.1/self.dt)
            if np.all(abs(self.requested) < 1e-6) and not self.hold_recovering and not self.hold_reacquire_ticks:
                if self.hold_anchor is None:
                    if not self.freefall and abs(self.speed) < 0.03 and abs(yaw_rate) < 0.08 and (not self.hold_recovery_resettle or abs(gyro[1])<.15):
                        self.hold_ticks += 1
                        self.hold_elapsed = self.hold_ticks * self.dt
                        if self.hold_ticks >= round(0.1 / self.dt):
                            self.hold_anchor = self.odometry
                    else:
                        self.hold_elapsed = 0.0
                        self.hold_ticks = 0
            else:
                self.hold_anchor = None
                self.hold_elapsed = 0.0
                self.hold_ticks = 0
        position_error = self.odometry - self.hold_anchor if self.hold_anchor is not None else 0.0
        position_error=np.sign(position_error)*max(0.,abs(position_error)-self.hold_position_deadband)
        frame = np.concatenate([gravity, gyro, wheels * self.radius, self.last_command,
                                self.filtered / self.limits, self.requested / self.limits,
                                [np.clip(position_error, -0.5, 0.5), float(self.hold_anchor is not None)]])
        if self.include_integral_features:
            frame = np.concatenate([frame, [self.velocity_integral, self.yaw_integral]])
        if self.include_landing_recovery:
            frame=np.concatenate([frame,[float(self.recovery_ticks>0)]])
        if self.include_accelerometer:
            frame = np.concatenate([frame, np.clip(acceleration / 9.81, -16, 16), [float(self.freefall)]])
        self.last_frame = frame
        if not self.frames:
            self.frames.extend(frame.copy() for _ in range(self.frames.maxlen))
        elif advance:
            self.frames.append(frame.copy())
        else:
            self.frames[-1] = frame.copy()
        return self.observation()

    def observation(self):
        if not self.frames:
            return np.tile(self.last_frame, self.history).astype(np.float32)
        return np.concatenate([self.frames[-1-age] for age in self.history_offsets]).astype(np.float32)

    def control_tick(self, gravity, gyro, wheel_rad_s, command, *, advance=True, acceleration=None):
        """硬件循环：先积分上一周期指令，再刷新当前时刻收到的新指令。"""
        if advance:
            self.update(gravity,gyro,wheel_rad_s,advance=True,acceleration=acceleration)
        self.set_command(command)
        return self.update(gravity,gyro,wheel_rad_s,advance=False,acceleration=acceleration)

    def motor_command(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid actor action")
        alpha = 1 if self.output_tau <= 0 else -np.expm1(-self.dt / self.output_tau)
        self.last_command += alpha * (np.clip(action, -1, 1) - self.last_command)
        return self.last_command.copy()
