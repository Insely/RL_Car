#!/usr/bin/env python3
"""Run native policy/safety tests and Python/C protocol tests; never access hardware."""
import importlib.util
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sdk',help='optional macOS SDK for native compiler')
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
env=os.environ.copy()
flags=['cc','-std=c11','-O2','-fno-fast-math','-Wall','-Wextra','-Werror']
if sys.platform=='darwin':
    sdk=a.sdk or env.get('SDKROOT') or subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip()
    env['SDKROOT']=sdk;flags+=['-isysroot',sdk]
with tempfile.TemporaryDirectory() as folder:
    binary=str(Path(folder)/'test_runtime')
    sources=['tests/test_runtime.c','User/RL/rl_protocol.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','User/RL/board_selftest.c']
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated']+sources+['-lm','-o',binary],cwd=root,env=env,check=True)
    subprocess.run([binary],cwd=root,check=True)
    shared_sources=['tests/test_shared_state.c','User/Hardware/Motor/motor.c',
                    'User/Hardware/IMU/IMU_updata.c','User/RL/rl_imu.c',
                    'User/RL/rl_protocol.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','User/Algorithm/pid.c']
    includes=['tests/shared_state_stubs','User/Hardware/Motor','User/Hardware/IMU',
              'User/RL','User/RL/generated','User/System','User/Algorithm','Drivers/Chip/bmi088','User/BSP']
    shared_binary=str(Path(folder)/'test_shared_state')
    subprocess.run(flags+['-DRL_BALANCE_BUILD=1']+['-I'+d for d in includes]+shared_sources+['-lm','-o',shared_binary],cwd=root,env=env,check=True)
    fixture=Path(folder)/'imu_telemetry.bin'
    subprocess.run([shared_binary,str(fixture)],cwd=root,check=True)
    spec=importlib.util.spec_from_file_location('rl_monitor',root/'tools/rl_monitor.py')
    monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)
    rows=monitor.TelemetryDecoder().feed(fixture.read_bytes());assert len(rows)==1
    row=rows[0]
    assert row['fault']==102 and row['flags']==1 and row['imu_status']==6 and row['imu_init_error']==0
    assert abs(row['gyro_x']-.175)<1e-6 and abs(row['gyro_y']+.05)<1e-6 and abs(row['gyro_z']-.285)<1e-6
    assert row['specific_z']==10 and row['imu_temp_c']==25 and row['up_z']==1
    assert row['protocol_version']==2
    print('IMU telemetry C-to-Python test passed: direct struct data survives invalid control read; validity remains false')
    diagnostic_binary=str(Path(folder)/'test_diagnostic')
    diagnostic_sources=['tests/test_diagnostic.c','User/RL/rl_car.c','User/RL/rl_protocol.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c']
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated']+diagnostic_sources+['-lm','-o',diagnostic_binary],cwd=root,env=env,check=True)
    fixture=Path(folder)/'diagnostic.bin'
    subprocess.run([diagnostic_binary,str(fixture)],cwd=root,check=True)
    rows=monitor.TelemetryDecoder().feed(fixture.read_bytes());assert len(rows)==1
    row=rows[0]
    assert row['protocol_version']==2 and row['flags']==0x303 and row['inference_count']==1020
    assert row['policy_us']==777 and row['max_complete_loop_us']==1500
    assert row['sent_left']==row['sent_right']==0
    assert abs(row['policy_torque_left_nm']-.06*row['raw_action_left'])<1e-6
    print('RLT2 diagnostic C-to-Python CRC/layout test passed')
    uart_binary=str(Path(folder)/'test_uart_transport')
    uart_sources=['tests/test_uart_transport.c','User/BSP/UART_data_txrx.c','User/RL/rl_protocol.c']
    uart_includes=['tests/uart_stubs','User/BSP','User/RL','User/System']
    subprocess.run(flags+['-DRL_BALANCE_BUILD=1']+['-I'+d for d in uart_includes]+uart_sources+['-o',uart_binary],cwd=root,env=env,check=True)
    subprocess.run([uart_binary],cwd=root,check=True)

    provisional_binary=str(Path(folder)/'test_provisional')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_provisional.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',provisional_binary],cwd=root,env=env,check=True)
    subprocess.run([provisional_binary],cwd=root,check=True)

    remote_binary=str(Path(folder)/'test_remote')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','-IUser/Hardware/Remote','tests/test_remote.c','User/RL/rl_remote.c','User/Hardware/Remote/DT7.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',remote_binary],cwd=root,env=env,check=True)
    subprocess.run([remote_binary],cwd=root,check=True)
    remote_uart=str(Path(folder)/'test_remote_uart')
    subprocess.run(flags+['-DRL_BALANCE_BUILD=1','-DRL_REMOTE_ENABLED=1']+['-I'+d for d in uart_includes]+['-IUser/Hardware/Remote']+uart_sources+['User/RL/rl_remote.c','User/Hardware/Remote/DT7.c','-lm','-o',remote_uart],cwd=root,env=env,check=True)
    subprocess.run([remote_uart],cwd=root,check=True)

    speed_binary=str(Path(folder)/'test_overspeed')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_overspeed.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',speed_binary],cwd=root,env=env,check=True)
    subprocess.run([speed_binary],cwd=root,check=True)

    wheel_measurement_binary=str(Path(folder)/'test_wheel_measurement')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_wheel_measurement.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',wheel_measurement_binary],cwd=root,env=env,check=True)
    subprocess.run([wheel_measurement_binary],cwd=root,check=True)

    can_startup_binary=str(Path(folder)/'test_can_startup')
    subprocess.run(flags+['-IUser/RL','tests/test_can_startup.c','User/RL/rl_can_startup.c','-o',can_startup_binary],cwd=root,env=env,check=True)
    subprocess.run([can_startup_binary],cwd=root,check=True)

    motion_binary=str(Path(folder)/'test_full_motion')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_full_motion.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',motion_binary],cwd=root,env=env,check=True)
    subprocess.run([motion_binary],cwd=root,check=True)

    math_binary=str(Path(folder)/'test_fast_math')
    subprocess.run(flags+['-IUser/RL','tests/test_fast_math.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',math_binary],cwd=root,env=env,check=True)
    subprocess.run([math_binary],cwd=root,check=True)


    attitude_binary=str(Path(folder)/'test_attitude_guard')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_attitude_guard.c','User/RL/rl_car.c','User/RL/rl_controller.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',attitude_binary],cwd=root,env=env,check=True)
    subprocess.run([attitude_binary],cwd=root,check=True)


    mobility_binary=str(Path(folder)/'test_mobility_runtime')
    subprocess.run(flags+['-IUser/RL','-IUser/RL/generated','tests/test_mobility_runtime.c','User/RL/rl_car.c','User/RL/rl_motion_dense.c','User/RL/rl_fast_math.c','-lm','-o',mobility_binary],cwd=root,env=env,check=True)
    subprocess.run([mobility_binary],cwd=root,check=True)


subprocess.run([sys.executable,'tools/check_actor_equivalence.py','--samples','2000'],cwd=root,env=env,check=True)

subprocess.run([sys.executable,'tools/check_state_reset.py','--steps','2000'],cwd=root,env=env,check=True)

subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'],cwd=root,env=env,check=True)
