"""生成可独立编译的传感器历史状态 C 实现，并验证与 Python 的时序一致性。"""

from pathlib import Path
import subprocess

import numpy as np

from .deployment_state import DeploymentState


def export_controller(output, config, compiler, sdk_flags):
    state = DeploymentState(**config)
    values = {"DT": state.dt, "RADIUS": state.radius, "FORWARD_LIMIT": state.limits[0],
              "TURN_LIMIT": state.limits[1], "FORWARD_RATE": state.forward_rate,
              "BRAKE_RATE": state.brake_rate, "TURN_RATE": state.turn_rate,
              "TILTED_RATE": state.tilted_rate, "OUTPUT_TAU": state.output_tau,
              "TILT_THRESHOLD": state.tilt_rate_threshold, "INTEGRAL_LEAK": state.integral_leak_per_s,
              "INTEGRAL_REFERENCE_TAU": state.integral_reference_tau, "FREEFALL_THRESHOLD": state.freefall_threshold_g}
    values["WHEEL_FILTER_TAU"] = state.wheel_filter_tau
    values['FREEFALL_RELEASE_THRESHOLD']=state.freefall_release_threshold_g
    values.update(HOLD_RECOVERY_SPEED=state.hold_recovery_speed,HOLD_RECOVERY_RATE=state.hold_recovery_rate,
                  HOLD_RECOVERY_ANGLE=state.hold_recovery_angle,HOLD_POSITION_DEADBAND=state.hold_position_deadband)
    values.update({f"IMU_OFFSET_{axis}": value for axis,value in zip("XYZ",state.imu_offset_from_com)})
    lines = ["#pragma once\n"]
    for key, value in values.items():
        text = f"{float(value):.10g}"
        if "." not in text and "e" not in text:
            text += ".0"
        lines.append(f"#define DS_{key} {text}f\n")
    lines.extend([f"#define DS_HISTORY {state.history}\n#define DS_STRIDE {state.stride}\n",
                  f"#define DS_FREEFALL_VERTICAL {int(state.freefall_force_mode=='vertical')}\n",
                  f"#define DS_BUFFER_CAPACITY {max(state.history_offsets)+1}\n",
                  'static const int DS_HISTORY_OFFSETS[DS_HISTORY]={'+','.join(map(str,state.history_offsets))+'};\n',
                  f"#define DS_HOLD_TICKS {round(.1/state.dt)}\n",
                  f"#define DS_HOLD_RECOVERY {int(state.hold_recovery_enabled)}\n",
                  f"#define DS_HOLD_RECOVERY_TRIM {int(state.hold_recovery_trim_enabled)}\n",
                  f"#define DS_HOLD_RECOVERY_RESETTLE {int(state.hold_recovery_resettle)}\n",
                  f"#define DS_HOLD_RECOVERY_STABLE_TICKS {round(state.hold_recovery_stable_s/state.dt)}\n",
                  f"#define DS_WAIT_FOR_STOP {int(state.wait_for_measured_stop)}\n",
                  f"#define DS_FRAME_SIZE {state.frame_size}\n#define DS_INTEGRAL_FEATURES {int(state.include_integral_features)}\n",
                  f"#define DS_INTEGRATE_AIR_YAW {int(state.integrate_air_yaw)}\n",
                  f"#define DS_LANDING_RECOVERY {int(state.include_landing_recovery)}\n",
                  f"#define DS_LANDING_MIN_AIR_TICKS {max(1,round(state.landing_min_air_s/state.dt))}\n",
                  f"#define DS_FREEFALL_RELEASE_TICKS {round(state.freefall_release_s/state.dt)}\n",
                  f"#define DS_LANDING_RECOVERY_TICKS {max(1,round(state.landing_recovery_s/state.dt))}\n",
                  f"#define DS_LANDING_RESET_INTEGRAL {int(state.landing_reset_integral)}\n",
                  f"#define DS_LANDING_BLANK_TICKS {round(state.landing_integral_blank_s/state.dt)}\n",
                  f"#define DS_ACCELEROMETER {int(state.include_accelerometer)}\n"])
    lines.append(Path(__file__).with_name("deployment_state_c.h").read_text())
    (output / "controller_state.h").write_text("".join(lines))
    (output / "check_controller.c").write_text(
        '#include <stdio.h>\n#include "controller_state.h"\n'
        'int main(void){DeploymentStateC s;ds_reset(&s);int advance;float g[3],w[3],r[2],t[2],a[2],acc[3],o[DS_HISTORY*DS_FRAME],c[2];'
        'while(scanf("%d",&advance)==1){for(int i=0;i<3;i++)if(scanf("%f",&g[i])!=1)return 2;'
        'for(int i=0;i<3;i++)if(scanf("%f",&w[i])!=1)return 2;'
        'for(int i=0;i<2;i++)if(scanf("%f",&r[i])!=1)return 2;'
        'for(int i=0;i<2;i++)if(scanf("%f",&t[i])!=1)return 2;'
        'for(int i=0;i<2;i++)if(scanf("%f",&a[i])!=1)return 2;'
        'for(int i=0;i<3;i++)if(scanf("%f",&acc[i])!=1)return 2;'
        'int ok=ds_update_with_acceleration(&s,g,w,r,t,acc,advance,o)&&ds_motor_command(&s,a,c);printf("%d",ok);'
        'for(int i=0;i<DS_HISTORY*DS_FRAME;i++)printf(" %.9g",o[i]);printf(" %.9g %.9g\\n",c[0],c[1]);}return 0;}\n')
    executable = (output / "check_controller").resolve()
    subprocess.run([compiler, *sdk_flags, "-O2", str(output / "check_controller.c"), "-lm", "-o", str(executable)], check=True)
    rng = np.random.default_rng(4011)
    rows, expected = [], []
    commands = [(0, 0), (1, 0), (-1, 0), (0, 0), (0, 1.5), (0, -1.5), (0, 0)]
    speed = 0.0
    for i in range(7000):
        time = i * state.dt
        command = commands[i // 1000]
        speed += .004 * (command[0] - speed)
        pitch = .25 * np.sin(time)
        gravity = np.array([-np.sin(pitch), 0, np.cos(pitch)])
        gyro = np.array([0, .25 * np.cos(time), 0])
        wheel = np.full(2, speed / state.radius - gyro[1])
        acceleration = gravity * 9.81 if not (3.2 < time < 3.5 or 10.2 < time < 10.4) else np.zeros(3)
        action = rng.uniform(-1, 1, 2)
        state.set_command(command)
        observation = state.update(gravity, gyro, wheel, advance=i > 0, acceleration=acceleration)
        motor = state.motor_command(action)
        expected.append(np.concatenate([observation, motor]))
        rows.append(str(int(i > 0)) + " " + " ".join(f"{float(x):.10g}" for x in np.concatenate([gravity, gyro, wheel, command, action, acceleration])))
    result = subprocess.run([str(executable)], input="\n".join(rows) + "\n", text=True, capture_output=True, check=True)
    actual = np.array([[float(x) for x in line.split()] for line in result.stdout.splitlines()])
    if not np.all(actual[:, 0] == 1):
        raise AssertionError("C sensor adapter rejected a valid test sample")
    error = float(np.max(abs(actual[:, 1:] - np.asarray(expected))))
    if error > 1e-4:
        index = np.unravel_index(np.argmax(abs(actual[:, 1:] - np.asarray(expected))), actual[:, 1:].shape)
        raise AssertionError(f"Sensor adapter mismatch: {error} at {index}")
    runtime_source=output/"check_control_tick.c"
    runtime_source.write_text((output/"check_controller.c").read_text().replace("ds_update_with_acceleration(","ds_control_tick("))
    runtime_executable=(output/"check_control_tick").resolve()
    subprocess.run([compiler,*sdk_flags,"-O2",str(runtime_source),"-lm","-o",str(runtime_executable)],check=True)
    runtime_state=DeploymentState(**config)
    runtime_expected=[]
    for row in rows:
        fields=row.split();advance=bool(int(fields[0]));values=np.asarray(fields[1:],dtype=float)
        observation=runtime_state.control_tick(values[:3],values[3:6],values[6:8],values[8:10],
                                                advance=advance,acceleration=values[12:15])
        motor=runtime_state.motor_command(values[10:12])
        runtime_expected.append(np.r_[observation,motor])
    result=subprocess.run([str(runtime_executable)],input="\n".join(rows)+"\n",text=True,capture_output=True,check=True)
    runtime_actual=np.asarray([[float(x) for x in line.split()] for line in result.stdout.splitlines()])
    runtime_error=float(np.max(abs(runtime_actual[:,1:]-np.asarray(runtime_expected))))
    if not np.all(runtime_actual[:,0]==1) or runtime_error>1e-4:
        raise AssertionError(f"Runtime control tick mismatch: {runtime_error}")
    return {"samples": len(rows), "max_absolute_state_or_command_error": error,
            "runtime_control_tick_samples":len(rows),"runtime_control_tick_max_error":runtime_error,
            "sources": ["IMU gravity", "IMU gyro rad/s", "signed rotor rad/s", "commands", "actor action"]
                       + (["IMU specific force m/s2"] if state.include_accelerometer else [])}
