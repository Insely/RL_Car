#!/usr/bin/env python3
"""UART1 telemetry logger and explicit, time-limited bench/velocity command source.
Install pyserial in a venv. Default operation sends DISARM and logs; it never arms.
"""
import argparse
import csv
import math
import struct
import time
import zlib
from pathlib import Path

WIRE_V1 = struct.Struct('<4s12I15f8h4B3I')
WIRE_V2 = struct.Struct('<4s12I15f8h4B2I4f5I')
WIRE = WIRE_V2
assert WIRE_V1.size == 144 and WIRE_V2.size == 176
LEGACY_FIELDS = ['sequence','time_us','fault','flags','loop_us','max_loop_us','period_us','stack_words',
          'imu_age_us','left_age_us','right_age_us','log_dropped',
          'up_x','up_y','up_z','gyro_x','gyro_y','gyro_z','specific_x','specific_y','specific_z',
          'wheel_left_rad_s','wheel_right_rad_s','requested_0','requested_1','imu_temp_c','selftest_error',
          'predicted_left','predicted_right','sent_left','sent_right','rpm_left','rpm_right',
          'feedback_current_left_raw','feedback_current_right_raw','temp_left_c','temp_right_c',
          'imu_status','imu_init_error','rx_count_left','rx_count_right','crc32']
DIAGNOSTIC_FIELDS = ['raw_action_left','raw_action_right','policy_torque_left_nm','policy_torque_right_nm',
                     'policy_us','inference_count','previous_complete_loop_us','max_complete_loop_us']
FIELDS = LEGACY_FIELDS[:-1] + DIAGNOSTIC_FIELDS + ['crc32','protocol_version']
assert len(LEGACY_FIELDS) == len(WIRE_V1.unpack(bytes(WIRE_V1.size))) - 1
assert len(FIELDS) == len(WIRE_V2.unpack(bytes(WIRE_V2.size)))
FAULTS = {0:'OK',1:'DISARMED',2:'CALIBRATION',3:'INPUT',4:'STALE_SENSOR',5:'HEARTBEAT',6:'TIMING',7:'TILT',8:'INFERENCE',
          100:'WAIT/DISARM',101:'SELFTEST',102:'IMU',103:'CAN',104:'WHEEL_STALE',105:'TEMPERATURE',106:'COMMAND',
          107:'OVERRUN',108:'RX_OVERFLOW',109:'CONFIG',110:'BENCH_DONE',111:'UART',112:'TRIAL_DONE',113:'TRIAL_SPEED',114:'REMOTE_LOST'}

# 0 means the two reserved bytes came from older firmware (no diagnosis available).
IMU_STATUSES = {0:'LEGACY/UNKNOWN',1:'INITIALIZING',2:'READY',3:'INIT_DRIVER',4:'INIT_SPI',
                5:'WAIT_DRDY',6:'STALE_DRDY',7:'SPI_READ',8:'CHIP_ID',9:'ACCEL_NORM',
                10:'AHRS_DT',11:'AHRS_UPDATE',12:'QUATERNION',13:'EULER',14:'HEATER_PWM'}

# Flags bits16..22 carry the current boot's normalized RCC reset-source bitmap.
# The low10 mode bits and the176-byte RLT2 format are unchanged.
def decode_boot_reset(flags):
    names=['IWDG','WWDG','SOFTWARE','PIN','POWER_ON','BROWN_OUT','LOW_POWER']
    bits=(flags>>16)&127
    return '+'.join(name for i,name in enumerate(names) if bits&(1<<i)) or 'UNKNOWN'

def command_packet(sequence, forward=0.0, turn=0.0, flags=0):
    if not math.isfinite(forward) or not math.isfinite(turn) or flags & ~15 or flags & 12 == 12:
        raise ValueError('invalid command')
    payload = struct.pack('<4sIffI', b'RLC1', sequence & 0xffffffff, forward, turn, flags)
    return payload + struct.pack('<I', zlib.crc32(payload))

class TelemetryDecoder:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        rows = []
        while True:
            offsets=[i for magic in (b'RLT1',b'RLT2') if (i:=self.buffer.find(magic))>=0]
            if not offsets:
                self.buffer[:] = self.buffer[-3:]
                break
            i=min(offsets)
            if i:
                del self.buffer[:i]
            version=1 if self.buffer[:4]==b'RLT1' else 2
            wire=WIRE_V1 if version==1 else WIRE_V2
            if len(self.buffer)<wire.size:
                break
            packet=bytes(self.buffer[:wire.size])
            if zlib.crc32(packet[:-4])!=struct.unpack_from('<I',packet,wire.size-4)[0]:
                del self.buffer[0]
                continue
            fields=LEGACY_FIELDS if version==1 else FIELDS[:-1]
            row=dict.fromkeys(FIELDS)
            row.update(zip(fields,wire.unpack(packet)[1:]))
            row['protocol_version']=version
            rows.append(row)
            del self.buffer[:wire.size]
        return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',required=True)
    parser.add_argument('--baud',type=int,default=921600,help='physical UART baud rate; must match firmware (default 921600)')
    parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--csv',type=Path,help='new CSV path; existing files are never overwritten')
    parser.add_argument('--diagnostic',action='store_true',help='500 Hz inference only, forced zero motor current; requires RLT2 firmware')
    parser.add_argument('--shadow',action='store_true',help='zero-output nominal-parameter full current-conversion path')
    parser.add_argument('--listen-only',action='store_true',help='passive UART logging: sends no command, including on exit')
    parser.add_argument('--trial',action='store_true',help='explicit protected5s zero-speed trial; requires trial firmware')
    parser.add_argument('--arm',action='store_true',help='explicitly request ARM+DEADMAN after a disarmed handshake')
    parser.add_argument('--forward',type=float,default=0)
    parser.add_argument('--turn',type=float,default=0)
    parser.add_argument('--bench-left-a',type=float)
    parser.add_argument('--bench-right-a',type=float)
    args=parser.parse_args()
    bench=args.bench_left_a is not None or args.bench_right_a is not None
    if sum(bool(v) for v in (args.diagnostic,args.arm,args.shadow,args.trial))>1:parser.error('select only one control mode')
    if (args.shadow or args.trial) and (bench or args.forward or args.turn):parser.error('shadow/trial accepts only zero-speed commands')
    wants_arm=args.arm or args.shadow or args.trial
    if args.listen_only and (wants_arm or args.diagnostic or bench or args.forward or args.turn):parser.error('--listen-only cannot send control commands')

    values=(args.forward,args.turn,args.seconds,args.bench_left_a or 0,args.bench_right_a or 0)
    if not all(math.isfinite(v) for v in values) or args.seconds<=0:
        parser.error('arguments must be finite; seconds must be positive')
    if args.diagnostic and (args.arm or bench): parser.error('--diagnostic cannot be combined with --arm or bench current')
    if bench and (args.forward or args.turn): parser.error('bench amperes and velocity commands are exclusive')
    if not (wants_arm or args.diagnostic) and any((args.forward,args.turn,bench)): parser.error('velocity requests require --diagnostic or --arm; bench currents require --arm')
    forward_limit,turn_limit=(1.,1.5) if args.diagnostic else (.25,.8)
    if abs(args.forward)>forward_limit or abs(args.turn)>turn_limit: parser.error(f'command limits: forward ±{forward_limit} m/s, turn ±{turn_limit} rad/s')
    try:
        import serial
    except ImportError:
        parser.error('install pyserial in your Python environment: python -m pip install pyserial')
    if args.baud<=0: parser.error('baud must be positive')
    if args.csv is None:
        kind='model_diagnostic' if args.diagnostic else 'monitor'
        args.csv=Path('logs')/f'{kind}_{time.time_ns()}.csv'
    if args.csv.exists(): parser.error(f'CSV already exists: {args.csv}; choose a new filename')
    args.csv.parent.mkdir(parents=True,exist_ok=True)
    decoder=TelemetryDecoder();sequence=time.monotonic_ns()&0xffffffff
    def send(port,forward=0,turn=0,flags=0):
        nonlocal sequence
        sequence=(sequence+1)&0xffffffff
        packet=command_packet(sequence,forward,turn,flags)
        if port.write(packet)!=len(packet): raise OSError('short serial command write')
    with serial.Serial(args.port,args.baud,bytesize=serial.EIGHTBITS,parity=serial.PARITY_NONE,stopbits=serial.STOPBITS_ONE,timeout=.005,write_timeout=.1,xonxoff=False,rtscts=False,dsrdtr=False) as port, args.csv.open('x',newline='') as output:
        port.reset_input_buffer()  # discard old adapter/OS frames before handshake
        writer=csv.DictWriter(output,fieldnames=FIELDS);writer.writeheader()
        start=time.monotonic();next_send=start;next_print=start
        # Require recent board telemetry before requesting any output. This also prevents
        # an already-running command source from rearming automatically after an MCU reset.
        last_board=None;last_board_us=None;board_generation_ok=True;arm_attempted=False
        diagnostic_capable=False;board_progress=0;last_flags=0;trial_finished=False
        try:
            while time.monotonic()-start<args.seconds:
                now=time.monotonic()
                for row in decoder.feed(port.read(port.in_waiting or 1)):
                    writer.writerow(row);last_board=now
                    if last_board_us is not None and ((row['time_us']-last_board_us)&0xffffffff)>0x80000000:
                        board_generation_ok=False
                    if last_board_us is not None and 0<((row['time_us']-last_board_us)&0xffffffff)<0x80000000:
                        board_progress+=1
                    last_board_us=row['time_us'];last_flags=row['flags']
                    diagnostic_capable=row['protocol_version']==2 and bool(last_flags&512)
                    if last_flags&4096 and (wants_arm or args.diagnostic):
                        raise RuntimeError('remote firmware: DT7 owns control; use --listen-only to log')
                    if args.diagnostic and not diagnostic_capable:
                        parser.error('firmware lacks zero-output diagnostic capability; flash the new diagnostic build first')
                    if args.diagnostic and row['fault'] not in (0,100):
                        name=FAULTS.get(row['fault'],str(row['fault']))
                        raise RuntimeError(f"diagnostic stopped: fault={name} ({row['fault']}); CSV saved: {args.csv}")
                    if args.shadow or args.trial:
                        if not last_flags&1024 or bool(last_flags&8)!=bool(args.trial):
                            raise RuntimeError('wrong firmware profile: shadow requires compiled zero output; trial requires bounded output profile')
                    if args.arm and not bench and last_flags&1024:
                        raise RuntimeError('provisional firmware: use --shadow or --trial explicitly')
                    if args.shadow and (row['sent_left'] or row['sent_right']):raise RuntimeError('shadow reported nonzero current')
                    if args.trial and row['fault']==112:trial_finished=True
                    if wants_arm and row['fault'] not in ((0,100,112) if args.trial else ((0,100,110) if bench else (0,100))):
                        name=FAULTS.get(row['fault'],str(row['fault']))
                        mode='trial' if args.trial else ('shadow' if args.shadow else ('bench' if bench else 'arm'))
                        raise RuntimeError(f"{mode} stopped: fault={name} ({row['fault']}); CSV saved: {args.csv}")
                    if args.diagnostic and last_flags&256 and (row['sent_left'] or row['sent_right']):
                        raise RuntimeError('diagnostic firmware reported nonzero motor current; stopped command stream')
                    if now>=next_print:
                        print(f"fault={FAULTS.get(row['fault'],row['fault'])} flags=0x{row['flags']:02x} "
                              f"boot={decode_boot_reset(row['flags'])} imu={IMU_STATUSES.get(row['imu_status'],row['imu_status'])} init_error=0x{row['imu_init_error']:02x} "
                              f"imu_age={row['imu_age_us']}us temp={row['imu_temp_c']:.2f}C "
                              f"rpm=({row['rpm_left']},{row['rpm_right']}) "
                              f"up=({row['up_x']:.3f},{row['up_y']:.3f},{row['up_z']:.3f}) "
                              f"current=({row['sent_left']},{row['sent_right']}) "
                              f"loop={row['loop_us']}us max={row['max_loop_us']}us dropped={row['log_dropped']}")
                        if row['protocol_version']==2:
                            print(f"  remote={bool(last_flags&4096)} air={bool(last_flags&(1<<23))} landing={bool(last_flags&(1<<24))} can_ready={bool(last_flags&32768)} speed_pending=({bool(last_flags&8192)},{bool(last_flags&16384)}) requested=({row['requested_0']:.3f},{row['requested_1']:.3f}) provisional={bool(last_flags&2048)} diagnostic={bool(last_flags&256)} inference_count={row['inference_count']} "
                                  f"predicted=({row['predicted_left']},{row['predicted_right']}) action=({row['raw_action_left']:.4f},{row['raw_action_right']:.4f}) "
                                  f"torque_nm=({row['policy_torque_left_nm']:.5f},{row['policy_torque_right_nm']:.5f}) "
                                  f"policy={row['policy_us']}us full_max={row['max_complete_loop_us']}us")
                        next_print=now+.5
                if now>=next_send and not args.listen_only:
                    healthy=last_board is not None and now-last_board<.15 and board_generation_ok and board_progress>=10
                    if arm_attempted and not healthy: board_generation_ok=False
                    if (wants_arm or args.diagnostic) and not trial_finished and now-start>=.3 and healthy and board_generation_ok:
                        a,b=(args.bench_left_a or 0,args.bench_right_a or 0) if bench else (args.forward,args.turn)
                        send(port,a,b,11 if args.diagnostic else (7 if bench else 3))
                        arm_attempted=True
                    else:
                        send(port)
                    next_send=now+.02
        except KeyboardInterrupt:
            pass
        finally:
            # Best effort; firmware independently expires the heartbeat after 200ms.
            for _ in range(0 if args.listen_only else 3):
                try: send(port)
                except (OSError,serial.SerialException): break
    print(f'CSV: {args.csv.resolve()}')
if __name__=='__main__': main()
