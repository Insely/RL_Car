"""导出确定性神经网络和归一化为 C99，并与 PyTorch 做逐点数值校验。

导出仅完成推理移植。传感器来源和裸机电流—扭矩标定仍需单独通过。
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from balance_bot.policy import environment_factory
from balance_bot.policies import InertialGatedActor


def c_array(name, array):
    flat = np.asarray(array, dtype=np.float32).ravel()
    def literal(value):
        text = f"{float(value):.9g}"
        if "." not in text and "e" not in text:
            text += ".0"
        return text + "f"
    return f"static const float {name}[{len(flat)}] = {{" + ",".join(map(literal, flat)) + "};\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-samples", type=int, default=1000)
    args = parser.parse_args()
    config = json.loads((args.policy / "run_config.json").read_text())
    torch.set_num_threads(1)
    model = PPO.load(args.policy / "policy.zip", device="cpu")
    factory = environment_factory(args.policy, model.observation_space.shape)
    normalizer = VecNormalize.load(args.policy / "vecnormalize.pkl", DummyVecEnv([lambda: factory(randomize_commands=False)]))
    normalizer.training = False
    normalizer.norm_reward = False
    try:
        gated = isinstance(model.policy.action_net, InertialGatedActor)
        modules = [] if gated else list(model.policy.mlp_extractor.policy_net) + list(model.policy.action_net)
        if (gated and len(model.policy.mlp_extractor.policy_net)) or len(modules) % 2 or any(not isinstance(modules[i], nn.Linear) or not isinstance(modules[i + 1], nn.Tanh)
                                  for i in range(0, len(modules), 2)):
            raise ValueError("Unsupported actor architecture")
        layers = [{"weight": layer.weight.detach().numpy(), "bias": layer.bias.detach().numpy()}
                  for layer in modules[::2]]
        mean = normalizer.obs_rms.mean
        inv_std = 1 / np.sqrt(normalizer.obs_rms.var + normalizer.epsilon)
        dimension = len(mean)
        max_width = max([dimension, *(len(layer["bias"]) for layer in layers)])
        output = args.output or args.policy / "c_actor"
        output.mkdir(parents=True, exist_ok=True)
        header = ["/* Generated actor inference only: sensor and actuator contracts are separate. */\n",
                  "#pragma once\n#include <math.h>\n#include <stddef.h>\n",
                  f"#define ACTOR_OBSERVATION_DIM {dimension}\n#define ACTOR_ACTION_DIM 2\n",
                  f"#define ACTOR_TORQUE_SCALE_NM {float(config['environment']['torque_limit']):.9f}f\n",
                  c_array("ACTOR_MEAN", mean), c_array("ACTOR_INV_STD", inv_std)]
        for i, layer in enumerate(layers):
            header.extend([c_array(f"ACTOR_W{i}", layer["weight"]), c_array(f"ACTOR_B{i}", layer["bias"])])
        if gated:
            net = model.policy.action_net
            for name in ("ground", "flight"):
                layer = getattr(net, name)
                header.extend([c_array(f"ACTOR_{name}_W", layer.weight.detach().numpy()),
                               c_array(f"ACTOR_{name}_B", layer.bias.detach().numpy())])
            residual_layers = []
            if hasattr(net, "residual"):
                residual_modules = list(net.residual)
                if any(not isinstance(residual_modules[i],nn.Linear) or not isinstance(residual_modules[i+1],nn.Tanh)
                       for i in range(0,len(residual_modules),2)):
                    raise ValueError("Unsupported residual actor")
                residual_layers = residual_modules[::2]
                for i,layer in enumerate(residual_layers):
                    header.extend([c_array(f"ACTOR_RES_W{i}",layer.weight.detach().numpy()),
                                   c_array(f"ACTOR_RES_B{i}",layer.bias.detach().numpy())])
            recovery_layers=[]
            if hasattr(net,'recovery_residual'):
                recovery_modules=list(net.recovery_residual)
                if any(not isinstance(recovery_modules[i],nn.Linear) or not isinstance(recovery_modules[i+1],nn.Tanh)
                       for i in range(0,len(recovery_modules),2)):raise ValueError('Unsupported recovery actor')
                recovery_layers=recovery_modules[::2]
                for i,layer in enumerate(recovery_layers):
                    header.extend([c_array(f'ACTOR_REC_W{i}',layer.weight.detach().numpy()),
                                   c_array(f'ACTOR_REC_B{i}',layer.bias.detach().numpy())])
            maneuver_layers=[]
            if hasattr(net,'contact_threshold'):
                header.append(c_array('ACTOR_CONTACT_THRESHOLD',net.contact_threshold.detach().cpu().numpy().reshape(1)))
            if hasattr(net,'contact_bias'):
                header.append(c_array('ACTOR_CONTACT_BIAS',net.contact_bias.detach().cpu().numpy()))
            if hasattr(net,'balance_zero'):
                header.append(c_array('ACTOR_BALANCE_ZERO',net.balance_zero.detach().cpu().numpy()))
            if hasattr(net,'heading_gains'):
                for name in ['gains','scale','offset']:
                    header.append(c_array('ACTOR_HEADING_'+name.upper(),getattr(net,'heading_'+name).detach().cpu().numpy()))
            if hasattr(net,'rate_damp_params'):
                for name in ['params','scale','offset']:
                    header.append(c_array('ACTOR_RATE_DAMP_'+name.upper(),getattr(net,'rate_damp_'+name).detach().cpu().numpy().reshape(-1)))
            if hasattr(net,'v51_moving_weight'):
                for name in ['weight','bias','params']:
                    header.append(c_array('ACTOR_V51_MOVING_'+name.upper(),getattr(net,'v51_moving_'+name).detach().cpu().numpy().reshape(-1)))
                if hasattr(net,'v51_yaw_bounds'):
                    header.append(c_array('ACTOR_V51_YAW_BOUNDS',net.v51_yaw_bounds.detach().cpu().numpy()))
                if hasattr(net,'v51_support_bounds'):
                    for name in ['scale','offset','bounds']:
                        header.append(c_array('ACTOR_V51_SUPPORT_'+name.upper(),getattr(net,'v51_support_'+name).detach().cpu().numpy()))
                if hasattr(net,'v51_air_history_scale'):
                    for name in ['scale','offset']:
                        header.append(c_array('ACTOR_V51_AIR_HISTORY_'+name.upper(),getattr(net,'v51_air_history_'+name).detach().cpu().numpy()))
            if hasattr(net,'air_rate_params'):
                header.append(c_array('ACTOR_AIR_RATE_PARAMS',net.air_rate_params.detach().cpu().numpy()))
            if hasattr(net,'innovation_params'):
                for name in ['weight','bias','params','command_scale','command_offset','sensor_scale','sensor_offset']:
                    header.append(c_array('ACTOR_INNOVATION_'+name.upper(),getattr(net,'innovation_'+name).detach().cpu().numpy().reshape(-1)))
            if hasattr(net,'ctx_weight'):
                for name in ['scale','offset','mean','std','weight','bias','bounds']:
                    header.append(c_array('ACTOR_CTX_'+name.upper(),getattr(net,'ctx_'+name).detach().cpu().numpy().reshape(-1)))
                header.append('''static inline float actor_ctx_decode(const float*a,int t,int c){
 static const int columns[6]={0,4,6,7,8,9};
 return a[t*23+columns[c]]*ACTOR_CTX_SCALE[t*6+c]+ACTOR_CTX_OFFSET[t*6+c];
}
static inline float actor_context_gain(const float*a){
 float f[16]={0},sum_sent=0,min_up=1e30f,max_up=-1e30f;
 for(int t=0;t<20;t++){
   float l=actor_ctx_decode(a,t,2),r=actor_ctx_decode(a,t,3),sl=actor_ctx_decode(a,t,4),sr=actor_ctx_decode(a,t,5);
   float gy=actor_ctx_decode(a,t,1),up=actor_ctx_decode(a,t,0);
   float sent=.5f*(sl+sr),wheel=.5f*(l+r),speed=wheel+.03f*gy,diff=.5f*(sl-sr);
   int still=fabsf(wheel)<.002f;
   f[0]+=.5f*(fabsf(sl)+fabsf(sr));f[1]+=sent*sent;sum_sent+=sent;
   f[3]+=fabsf(speed);f[4]+=speed*speed;f[5]+=gy*gy;
   f[7]+=.5f*(fabsf(l)+fabsf(r));f[8]+=still;f[9]+=fabsf(sent)*still;f[15]+=diff*diff;
   min_up=fminf(min_up,up);max_up=fmaxf(max_up,up);
 }
 float mean_sent=sum_sent/20.f;
 for(int t=0;t<20;t++){float delta=.5f*(actor_ctx_decode(a,t,4)+actor_ctx_decode(a,t,5))-mean_sent;f[2]+=delta*delta;}
 f[0]/=20.f;f[1]=sqrtf(f[1]/20.f+1e-12f);f[2]=sqrtf(f[2]/20.f);
 f[3]/=20.f;f[4]=sqrtf(f[4]/20.f+1e-12f);f[5]=sqrtf(f[5]/20.f+1e-12f);
 f[7]/=20.f;f[8]/=20.f;f[9]/=20.f;f[15]=sqrtf(f[15]/20.f+1e-12f);
 static const int order[19]={19,18,17,16,15,14,13,12,11,10,8,7,6,5,4,3,2,1,0};
 static const int ages[19]={0,1,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90};
 float previous_gyro=0,previous_speed=0,previous_sent=0;
 for(int i=0;i<19;i++){
   int t=order[i];float gy=actor_ctx_decode(a,t,1),speed=.5f*(actor_ctx_decode(a,t,2)+actor_ctx_decode(a,t,3))+.03f*gy;
   float sent=.5f*(actor_ctx_decode(a,t,4)+actor_ctx_decode(a,t,5));
   if(i){float dt=(ages[i]-ages[i-1])*.002f,dy=(gy-previous_gyro)/dt,dv=(speed-previous_speed)/dt,da=(sent-previous_sent)/dt;f[6]+=dy*dy;f[12]+=dv*dv;f[14]+=da*da;}
   previous_gyro=gy;previous_speed=speed;previous_sent=sent;
 }
 f[6]=sqrtf(f[6]/18.f+1e-12f);f[12]=sqrtf(f[12]/18.f+1e-12f)/(.01f+f[1]);f[14]=sqrtf(f[14]/18.f+1e-12f);
 f[10]=f[1]/(.02f+f[4]);f[11]=f[1]/(.05f+f[5]);f[13]=max_up-min_up;
 float z=ACTOR_CTX_BIAS[0];
 for(int i=0;i<16;i++)z+=ACTOR_CTX_WEIGHT[i]*fminf(12.f,fmaxf(-12.f,(f[i]-ACTOR_CTX_MEAN[i])/ACTOR_CTX_STD[i]));
 float probability=1.f/(1.f+expf(-fminf(60.f,fmaxf(-60.f,z))));
 return fminf(1.f,fmaxf(0.f,(probability-ACTOR_CTX_BOUNDS[0])/(ACTOR_CTX_BOUNDS[1]-ACTOR_CTX_BOUNDS[0])));
}
''')
            neutral_feedback=hasattr(net,'neutral_delta_weight')
            if neutral_feedback:
                neutral_weight=net.neutral_delta_weight.detach().cpu().numpy()
                if hasattr(net,'neutral_parameters'):
                    header.append(c_array('ACTOR_NEUTRAL_GAINS',net.neutral_parameters.detach().cpu().numpy()))
                    header.append('''static inline float actor_parking_delta(const float *a,float requested){
 if(fabsf(requested)>0.00001f)return 0;
 float yaw=a[450]/ACTOR_INV_STD[450]+ACTOR_MEAN[450];
 if(fabsf(yaw)>0.00001f)return 0;
 float extra=0;
 for(int k=0;k<460;k++)if(k%23==14||k%23==16){
   float gain=ACTOR_NEUTRAL_GAINS[k%23==14?0:1]-1.f;
   extra+=gain*.5f*(ACTOR_ground_W[k]+ACTOR_ground_W[460+k])*(a[k]+ACTOR_MEAN[k]*ACTOR_INV_STD[k]);
 }
 float gx=a[437]/ACTOR_INV_STD[437]+ACTOR_MEAN[437];
 float gy=a[441]/ACTOR_INV_STD[441]+ACTOR_MEAN[441];
 float last=.5f*(a[445]/ACTOR_INV_STD[445]+ACTOR_MEAN[445]+a[446]/ACTOR_INV_STD[446]+ACTOR_MEAN[446]);
 return extra-ACTOR_NEUTRAL_GAINS[2]*(gx+.006455661f)+ACTOR_NEUTRAL_GAINS[3]*gy+ACTOR_NEUTRAL_GAINS[4]*last;
}
''')
                else:
                    header.extend([c_array('ACTOR_NEUTRAL_DELTA_W',neutral_weight),
                                   c_array('ACTOR_NEUTRAL_DELTA_B',net.neutral_delta_bias.detach().cpu().numpy().reshape(1))])
            if hasattr(net,'maneuver'):
                maneuver_layers=list(net.maneuver)[::2]
                for i,layer in enumerate(maneuver_layers):
                    header.extend([c_array(f'ACTOR_MAN_W{i}',layer.weight.detach().numpy()),
                                   c_array(f'ACTOR_MAN_B{i}',layer.bias.detach().numpy())])
        buffers = f"float a[{max_width}];" if gated else f"float a[{max_width}], b[{max_width}];"
        header.append(f"static inline int actor_predict(const float *observation, float *action) {{\n"
                      f"  {buffers}\n  action[0]=action[1]=0.0f;\n")
        header.append(f"  for (int i=0;i<{dimension};++i) {{\n"
                      "    if (!isfinite(observation[i])) return 0;\n"
                      "    float value=(observation[i]-ACTOR_MEAN[i])*ACTOR_INV_STD[i];\n"
                      f"    a[i]=fminf({normalizer.clip_obs}f,fmaxf(-{normalizer.clip_obs}f,value));\n  }}\n")
        for i, layer in enumerate(layers):
            width, inputs = layer["weight"].shape
            header.append(f"  for(int j=0;j<{width};++j) {{\n    float value=ACTOR_B{i}[j];\n"
                          f"    for(int k=0;k<{inputs};++k) value+=ACTOR_W{i}[j*{inputs}+k]*a[k];\n"
                          "    b[j]=tanhf(value);\n  }\n"
                          f"  for(int j=0;j<{width};++j) a[j]=b[j];\n")
        if gated:
            scale, offset = float(net.gate_scale), float(net.gate_offset)
            header.append(f"  float gate=fminf(1.0f,fmaxf(0.0f,a[{net.gate_index}]*{scale:.9f}f+{offset:.9f}f));\n")
            # A zero command taper makes the entire residual correction irrelevant.
            # Branch on the SAME FP32 taper used below, before evaluating either MLP.
            # Observation validation/normalization and both linear experts still run.
            tapered = hasattr(net, 'motion_index') and hasattr(net, 'command_taper_low')
            hold_head = bool(getattr(net,'hold_recovery_head',False))
            differential_residual=bool(getattr(net,'differential_residual',False))
            header.append('  float correction=0.0f;\n')
            balanced_contact=hasattr(net,'balance_zero')
            if balanced_contact:header.append('  float contact_extra=0.f;\n')
            if differential_residual:header.append('  float differential_correction=0.0f;\n')
            if tapered:
                low,high=float(net.command_taper_low),float(net.command_taper_high)
                if not 0<=low<high:raise ValueError('Invalid residual command taper')
                header.append(f"  float requested=a[{net.motion_index}]*{float(net.motion_scale):.9f}f+{float(net.motion_offset):.9f}f;\n"
                              f"  float taper=fminf(1.0f,fmaxf(0.0f,(fabsf(requested)-{low:.9f}f)/{high-low:.9f}f));\n")
                if hasattr(net,'contact_taper_low'):
                    clo,chi=float(net.contact_taper_low),float(net.contact_taper_high)
                    header.append(f'  if(a[452]>ACTOR_CONTACT_THRESHOLD[0])taper=fminf(1.f,fmaxf(0.f,(fabsf(requested)-{clo:.9f}f)/{chi-clo:.9f}f));\n')
                if hasattr(net,'landing_taper_low'):
                    landing_low,landing_high=float(net.landing_taper_low),float(net.landing_taper_high)
                    if not 0<=landing_low<landing_high:raise ValueError('Invalid landing command taper')
                    header.append(f'  if((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>0.5f)'
                                  f' taper=fminf(1.0f,fmaxf(0.0f,(fabsf(requested)-{landing_low:.9f}f)/{landing_high-landing_low:.9f}f));\n')
                if hold_head:
                    header.append('  int neutral=fabsf(requested)<0.00001f;\n  if(taper>0.0f || neutral) {\n')
                else:header.append("  if(taper>0.0f) {\n")
            if residual_layers:
                def emit_mlp(layers,prefix,label):
                    for i,layer in enumerate(layers):
                        width,inputs=layer.weight.shape;previous='a' if i==0 else f'{label}{i-1}'
                        contact_shift=(f'    if(a[452]>ACTOR_CONTACT_THRESHOLD[0])value+=ACTOR_CONTACT_BIAS[j];\n' if prefix=='RES' and i==0 and hasattr(net,'contact_bias') else '')
                        header.append(f'  float {label}{i}[{width}];\n'
                            f'  for(int j=0;j<{width};j++) {{float value=ACTOR_{prefix}_B{i}[j];\n'
                            f'    for(int k=0;k<{inputs};k++) value+=ACTOR_{prefix}_W{i}[j*{inputs}+k]*{previous}[k];\n'
                            +contact_shift+
                            f'    {label}{i}[j]=tanhf(value);}}\n')
                    index='neutral?1:0' if hold_head and label=='recovery' else '0'
                    header.append(f'  correction={net.residual_scale:.9f}f*{label}{len(layers)-1}[{index}];\n')
                    if differential_residual:
                        diffscale=net.contact_differential_scale if label=='residual' and hasattr(net,'contact_common_scale') else net.differential_scale
                        header.append(f'  differential_correction={diffscale:.9f}f*{label}{len(layers)-1}[1];\n')
                    if label=='residual' and hasattr(net,'contact_common_scale'):
                        header.append(f'  if(a[452]>ACTOR_CONTACT_THRESHOLD[0])correction+={net.contact_common_scale/float(net.common_residual_gain):.9f}f*{label}{len(layers)-1}[2];\n')
                        if balanced_contact:header.append(f'  contact_extra={net.contact_common_scale:.9f}f*{label}{len(layers)-1}[2];\n')
                    if label=='recovery' and hasattr(net,'neutral_zero_references'):
                        with torch.no_grad():reference=net.recovery_residual(net.neutral_zero_references)[:,1].tolist()
                        header.append(f'  if(neutral){{float held=fminf(1.f,fmaxf(0.f,a[452]*{float(net.hold_scale):.9f}f+{float(net.hold_offset):.9f}f));\n'
                                      f'    correction-={net.residual_scale:.9f}f*({reference[0]:.9f}f+held*{reference[1]-reference[0]:.9f}f);}}\n')
                if recovery_layers:
                    header.append(f'  int recovery=(a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>0.5f;\n')
                    header.append('  if(recovery || neutral) {\n' if hold_head else '  if(recovery) {\n')
                    emit_mlp(recovery_layers,'REC','recovery');header.append('  } else {\n')
                emit_mlp(residual_layers,'RES','residual')
                if recovery_layers:header.append('  }\n')
            if hasattr(net,'motion_integral_gain'):
                header.append(('  if(!neutral)' if hold_head else '  ')+f' correction+={float(net.motion_integral_gain):.9f}f*(a[{net.velocity_integral_index}]*{float(net.motion_integral_scale):.9f}f+{float(net.motion_integral_offset):.9f}f);\n')
            if hasattr(net,'common_residual_gain'):
                header.append(f'  correction*={float(net.common_residual_gain):.9f}f;\n')
            if hasattr(net,"motion_index"):
                if not tapered:
                    header.append(f"  float requested=a[{net.motion_index}]*{float(net.motion_scale):.9f}f+{float(net.motion_offset):.9f}f;\n")
                if not hold_head:header.append("  if(fabsf(requested)<=0.00001f) correction=0.0f;\n")
                if tapered:
                    if differential_residual:header.append('  differential_correction*=taper;\n')
                    if hasattr(net,'contact_bias'):header.append(f'  if(!(a[452]>ACTOR_CONTACT_THRESHOLD[0]) && !((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f))differential_correction=0.f;\n')
                    header.append('  if(!neutral)correction*=taper;\n  }\n' if hold_head else '  correction*=taper;\n  }\n')
            if balanced_contact:
                header.append(f'''  int balancing_contact=a[452]>ACTOR_CONTACT_THRESHOLD[0] && fabsf(requested)>.05f && !((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f);
  float original_flight[2]={{ACTOR_flight_B[0],ACTOR_flight_B[1]}};
  for(int j=0;j<2;j++)for(int k=0;k<{dimension};k++)original_flight[j]+=ACTOR_flight_W[j*{dimension}+k]*a[k];
  if(balancing_contact){{
    for(int t=0;t<20;t++){{a[t*23+10]=ACTOR_BALANCE_ZERO[t*3];a[t*23+12]=ACTOR_BALANCE_ZERO[t*3+1];a[t*23+16]=ACTOR_BALANCE_ZERO[t*3+2];}}
    a[452]=ACTOR_BALANCE_ZERO[60];
    correction=contact_extra*taper;
  }}
''')
            output_loop=f"  for(int j=0;j<2;j++) {{float ground=ACTOR_ground_B[j],flight=ACTOR_flight_B[j];\n"
            output_loop+=(f"    for(int k=0;k<{dimension};k++) {{ground+=ACTOR_ground_W[j*{dimension}+k]*a[k];flight+=ACTOR_flight_W[j*{dimension}+k]*a[k];}}\n"
                          "    action[j]=(1-gate)*tanhf(ground+correction)+gate*tanhf(flight);}\n")
            if differential_residual:output_loop=output_loop.replace('ground+correction','ground+correction+(j==0?differential_correction:-differential_correction)')
            if balanced_contact:
                output_loop=output_loop.replace('flight=ACTOR_flight_B[j]','flight=original_flight[j]').replace(f'flight+=ACTOR_flight_W[j*{dimension}+k]*a[k];','')
            if neutral_feedback:
                if hasattr(net,'neutral_parameters'):
                    header.append('  float parking_delta=actor_parking_delta(a,balancing_contact?0.f:requested);\n' if balanced_contact else '  float parking_delta=actor_parking_delta(a,requested);\n')
                else:
                    header.append(f'  float parking_delta=0;\n  float requested_yaw=a[{net.motion_index+1}]*{float(net.neutral_yaw_scale):.9f}f+{float(net.neutral_yaw_offset):.9f}f;\n'
                              '  if(fabsf(requested)<=0.00001f && fabsf(requested_yaw)<=0.00001f){\n    parking_delta=ACTOR_NEUTRAL_DELTA_B[0];\n')
                    for k in np.flatnonzero(neutral_weight):
                        header.append(f'    parking_delta+=ACTOR_NEUTRAL_DELTA_W[{k}]*a[{k}];\n')
                    header.append('  }\n')
                output_loop=output_loop.replace('ground+correction','ground+correction+parking_delta')
            if hasattr(net,'heading_gains'):
                heading_turn='1.0f' if getattr(net,'heading_global',False) else f'fminf(1.f,fmaxf(0.f,(fabsf(a[450]*{float(net.neutral_yaw_scale):.9f}f+{float(net.neutral_yaw_offset):.9f}f)-.05f)/.35f))'
                header.append(f'  float heading_turn={heading_turn};\n'
                              f'  int heading_recovery=(a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f;\n'
                              '  float heading_correction=0.f;\n  if(heading_turn>0.f && !heading_recovery){\n    float h[5];\n')
                for i,k in enumerate(net.heading_indices):
                    header.append(f'    h[{i}]=a[{k}]*ACTOR_HEADING_SCALE[{i}]+ACTOR_HEADING_OFFSET[{i}];\n')
                header.append('    heading_correction=heading_turn*(ACTOR_HEADING_GAINS[0]*(h[0]-1.5f*h[1])+ACTOR_HEADING_GAINS[1]*h[2]+ACTOR_HEADING_GAINS[2]*.5f*(h[3]-h[4]));\n  }\n')
                output_loop=output_loop.replace('ground+correction','ground+correction+(j==0?heading_correction:-heading_correction)')
            if hasattr(net,'rate_damp_params'):
                damping_motion='fabsf(requested)' if getattr(net,'forward_only_damping',False) else 'fmaxf(fabsf(requested),fabsf(damping_yaw))'
                header.append('  float rate_damping_correction=0.f;\n')
                if not getattr(net,'forward_only_damping',False):
                    header.append(f'  float damping_yaw=a[450]*{float(net.neutral_yaw_scale):.9f}f+{float(net.neutral_yaw_offset):.9f}f;\n')
                header.append(f'''  if({damping_motion}>ACTOR_RATE_DAMP_PARAMS[4] && gate<.5f && !((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f)){{
    float rate=a[441]*ACTOR_RATE_DAMP_SCALE[0]+ACTOR_RATE_DAMP_OFFSET[0];
    float strength=fminf(1.f,fmaxf(0.f,(fabsf(rate)-ACTOR_RATE_DAMP_PARAMS[1])/(ACTOR_RATE_DAMP_PARAMS[2]-ACTOR_RATE_DAMP_PARAMS[1])));
    rate_damping_correction=ACTOR_RATE_DAMP_PARAMS[0]*fminf(ACTOR_RATE_DAMP_PARAMS[3],fmaxf(-ACTOR_RATE_DAMP_PARAMS[3],rate))*strength;
  }}
''')
                output_loop=output_loop.replace('ground+correction','ground+correction+rate_damping_correction')
                if getattr(net,'speed_ramp_damping',False):
                    header.append(f'  rate_damping_correction*=fminf(1.f,fmaxf(0.f,({damping_motion}-ACTOR_RATE_DAMP_PARAMS[4])/(1.f-ACTOR_RATE_DAMP_PARAMS[4])));\n')
            if hasattr(net,'v51_moving_weight'):
                header.append('  float v51_moving_correction=ACTOR_V51_MOVING_BIAS[0];\n')
                for k in np.flatnonzero(net.v51_moving_weight.detach().cpu().numpy()):
                    header.append(f'  v51_moving_correction+=ACTOR_V51_MOVING_WEIGHT[{k}]*a[{k}];\n')
                header.append('  v51_moving_correction*=ACTOR_V51_MOVING_PARAMS[0]*fminf(1.f,fmaxf(0.f,(fabsf(requested)-ACTOR_V51_MOVING_PARAMS[1])/(ACTOR_V51_MOVING_PARAMS[2]-ACTOR_V51_MOVING_PARAMS[1])));\n')
                if hasattr(net,'v51_yaw_bounds'):
                    header.append(f'  float v51_yaw=a[450]*{float(net.neutral_yaw_scale):.9f}f+{float(net.neutral_yaw_offset):.9f}f;\n')
                    header.append('  v51_moving_correction*=1.f-fminf(1.f,fmaxf(0.f,(fabsf(v51_yaw)-ACTOR_V51_YAW_BOUNDS[0])/(ACTOR_V51_YAW_BOUNDS[1]-ACTOR_V51_YAW_BOUNDS[0])));\n')
                if hasattr(net,'v51_support_bounds'):
                    header.append('  float v51_gx=a[440]*ACTOR_V51_SUPPORT_SCALE[0]+ACTOR_V51_SUPPORT_OFFSET[0];\n')
                    header.append('  float v51_gy=a[441]*ACTOR_V51_SUPPORT_SCALE[1]+ACTOR_V51_SUPPORT_OFFSET[1];\n')
                    header.append('  float v51_rate=sqrtf(v51_gx*v51_gx+v51_gy*v51_gy);\n')
                    header.append('  float v51_support=fminf(1.f,fmaxf(0.f,(ACTOR_V51_SUPPORT_BOUNDS[1]-v51_rate)/(ACTOR_V51_SUPPORT_BOUNDS[1]-ACTOR_V51_SUPPORT_BOUNDS[0])));\n')
                    header.append(f'  if((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f)v51_support=0.f;\n')
                    header.append('  v51_moving_correction*=v51_support*fminf(1.f,fmaxf(0.f,(.5f-gate)/.5f));\n')
                if hasattr(net,'v51_air_history_scale'):
                    header.append('  float v51_recent_air=0.f;\n  for(int t=0;t<20;t++)v51_recent_air=fmaxf(v51_recent_air,a[t*23+22]*ACTOR_V51_AIR_HISTORY_SCALE[t]+ACTOR_V51_AIR_HISTORY_OFFSET[t]);\n')
                    header.append('  v51_moving_correction*=fminf(1.f,fmaxf(0.f,(.1f-v51_recent_air)/.1f));\n')
                output_loop=output_loop.replace('ground+correction','ground+correction+v51_moving_correction')
            if hasattr(net,'air_rate_params'):
                header.append(f'''  float air_rate_correction=0.f;
  float air_yaw=a[450]*{float(net.neutral_yaw_scale):.9f}f+{float(net.neutral_yaw_offset):.9f}f;
  if(gate>=.5f && fmaxf(fabsf(requested),fabsf(air_yaw))>ACTOR_AIR_RATE_PARAMS[4] && !((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f)){{
    float rate=a[441]*ACTOR_RATE_DAMP_SCALE[0]+ACTOR_RATE_DAMP_OFFSET[0];
    float strength=fminf(1.f,fmaxf(0.f,(fabsf(rate)-ACTOR_AIR_RATE_PARAMS[1])/(ACTOR_AIR_RATE_PARAMS[2]-ACTOR_AIR_RATE_PARAMS[1])));
    air_rate_correction=ACTOR_AIR_RATE_PARAMS[0]*fminf(ACTOR_AIR_RATE_PARAMS[3],fmaxf(-ACTOR_AIR_RATE_PARAMS[3],rate))*strength;
  }}
''')
                output_loop=output_loop.replace('tanhf(flight)','tanhf(flight+air_rate_correction)')
            in_logits=hasattr(net,'maneuver_in_logits')
            if not in_logits:
                header.append(output_loop)
            else:
                header.append('  float maneuver_correction[2]={0,0};\n')
            if maneuver_layers:
                header.append('  if(fabsf(requested)>0.00001f) {\n' if in_logits else '  if(gate<1.0f && fabsf(requested)>0.00001f) {\n')
                for i,layer in enumerate(maneuver_layers):
                    width,inputs=layer.weight.shape
                    previous=f'(a+{dimension-net.maneuver_inputs})' if i==0 else f'maneuver{i-1}'
                    header.append(f'  float maneuver{i}[{width}];\n'
                                  f'  for(int j=0;j<{width};j++) {{float value=ACTOR_MAN_B{i}[j];\n'
                                  f'    for(int k=0;k<{inputs};k++) value+=ACTOR_MAN_W{i}[j*{inputs}+k]*{previous}[k];\n'
                                  f'    maneuver{i}[j]=tanhf(value);}}\n')
                if in_logits:
                    header.append(f'  for(int j=0;j<2;j++) maneuver_correction[j]={net.maneuver_scale:.9f}f*maneuver2[j];\n  }}\n')
                else:
                    header.append(f'  for(int j=0;j<2;j++) action[j]=fminf(1.0f,fmaxf(-1.0f,action[j]+(1-gate)*{net.maneuver_scale:.9f}f*maneuver2[j]));\n  }}\n')
            if in_logits:
                header.append(output_loop.replace('ground+correction','ground+correction+maneuver_correction[j]').replace('tanhf(flight)','tanhf(flight+maneuver_correction[j])'))
            if hasattr(net,'innovation_params'):
                context_multiplier='*actor_context_gain(a)' if hasattr(net,'ctx_weight') else ''
                # The balanced baseline virtualizes command history in a[];
                # that must not masquerade as an originally neutral request.
                original_neutral_guard=' && !balancing_contact' if balanced_contact else ''
                header.append(f'''  int innovation_neutral=1;
  for(int t=0;t<20;t++)for(int c=0;c<2;c++){{
    int i=t*2+c,k=t*23+12+c;
    if(fabsf(a[k]*ACTOR_INNOVATION_COMMAND_SCALE[i]+ACTOR_INNOVATION_COMMAND_OFFSET[i])>1e-5f)innovation_neutral=0;
  }}
  if(innovation_neutral{original_neutral_guard} && gate<.5f && !((a[{net.recovery_index}]*{float(net.recovery_scale):.9f}f+{float(net.recovery_offset):.9f}f)>.5f)){{
    float up=a[439]*ACTOR_INNOVATION_SENSOR_SCALE[0]+ACTOR_INNOVATION_SENSOR_OFFSET[0];
    float gy=a[441]*ACTOR_INNOVATION_SENSOR_SCALE[1]+ACTOR_INNOVATION_SENSOR_OFFSET[1];
    float vl=a[443]*ACTOR_INNOVATION_SENSOR_SCALE[2]+ACTOR_INNOVATION_SENSOR_OFFSET[2];
    float vr=a[444]*ACTOR_INNOVATION_SENSOR_SCALE[3]+ACTOR_INNOVATION_SENSOR_OFFSET[3];
    float speed=.5f*(vl+vr)+.03f*gy;
    float quiet=fminf(1.f,fmaxf(0.f,(up-ACTOR_INNOVATION_PARAMS[4])/fmaxf(1e-6f,.996194698f-ACTOR_INNOVATION_PARAMS[4])));
    quiet*=fminf(1.f,fmaxf(0.f,(ACTOR_INNOVATION_PARAMS[2]-fabsf(gy))/.5f));
    quiet*=fminf(1.f,fmaxf(0.f,(ACTOR_INNOVATION_PARAMS[3]-fabsf(speed))/.1f));
    float innovation=ACTOR_INNOVATION_BIAS[0];
    for(int k=0;k<460;k++)innovation+=ACTOR_INNOVATION_WEIGHT[k]*a[k];
    float extra=ACTOR_INNOVATION_PARAMS[0]*quiet{context_multiplier}*innovation/(ACTOR_INNOVATION_PARAMS[1]+fabsf(innovation));
    for(int j=0;j<2;j++)action[j]=fminf(1.f,fmaxf(-1.f,action[j]+extra));
  }}
''')
            header.append('  return isfinite(action[0]) && isfinite(action[1]);\n}\n')
        else:
            header.append("  action[0]=a[0]; action[1]=a[1]; return isfinite(a[0]) && isfinite(a[1]);\n}\n")
        (output / "actor.h").write_text("".join(header))
        (output / "check_actor.c").write_text(
            '#include <stdio.h>\n#include "actor.h"\nint main(void){float x[ACTOR_OBSERVATION_DIM],a[2];'
            'while(scanf("%f", &x[0])==1){for(int i=1;i<ACTOR_OBSERVATION_DIM;++i)if(scanf("%f",&x[i])!=1)return 2;'
            'int ok=actor_predict(x,a);printf("%d %.9g %.9g\\n",ok,a[0],a[1]);}return 0;}\n')
        compiler = shutil.which("cc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("A local C compiler is required to verify exported inference")
        executable = (output / "check_actor").resolve()
        sdk_flags = []
        if sys.platform == "darwin" and shutil.which("xcrun"):
            # 使用与所选 Xcode 工具链配套的 SDK，避免全局 SDKROOT 指到另一套 CLT。
            sdk = subprocess.run(["xcrun", "--sdk", "macosx", "--show-sdk-path"],
                                 check=True, capture_output=True, text=True).stdout.strip()
            sdk_flags = ["-isysroot", sdk]
        subprocess.run([compiler, *sdk_flags, "-O2", str(output / "check_actor.c"), "-lm", "-o", str(executable)], check=True)
        rng = np.random.default_rng(2042)
        samples = rng.normal(size=(args.check_samples, dimension)) * np.sqrt(normalizer.obs_rms.var) + mean
        samples = samples.astype(np.float32)
        if gated:
            samples[::4,net.gate_index]=0
            samples[1::4,net.gate_index]=1
            if hasattr(net,"motion_index"):
                samples[::4,net.motion_index]=0
                samples[1::4,net.motion_index]=1
                samples[2::4,net.motion_index]=-1
                if hasattr(net,'neutral_delta_weight'):
                    samples[::4,net.motion_index+1]=0
            if hasattr(net,'recovery_index'):
                samples[::2,net.recovery_index]=0;samples[1::2,net.recovery_index]=1
            if hasattr(net,'command_taper_low'):
                low,high=float(net.command_taper_low),float(net.command_taper_high)
                for index,value in enumerate((0.,low-.001,low,low+.001,(low+high)/2,high-.001,high,high+.001)):
                    samples[index*2: index*2+2,net.motion_index]=value
                    samples[16+index*2:18+index*2,net.motion_index]=-value
            if hasattr(net,'innovation_params'):
                # Random history almost never exercises forty neutral commands.
                for t in range(20):samples[::3,t*23+12:t*23+14]=0.
                samples[::3,455]=0.;samples[::3,459]=0.
                samples[::3,439]=1.;samples[::3,441]=.1;samples[::3,443:445]=.01
            if hasattr(net,'air_rate_params'):
                samples[::5,459]=1.;samples[::5,455]=0.;samples[::5,449]=.6
                samples[::5,441]=np.resize([-4.,4.],len(samples[::5]))
            if getattr(net,'speed_ramp_damping',False):
                samples[1::7,459]=0.;samples[1::7,455]=0.;samples[1::7,449]=1.;samples[1::7,450]=0.
                samples[1::7,441]=np.resize([-4.,4.],len(samples[1::7]))
            if hasattr(net,'v51_air_history_scale'):
                # Exercise both the active interpolation and recent-air veto;
                # independent random histories otherwise almost always veto it.
                ff=[t*23+22 for t in range(20)]
                for start in [2,3,4]:
                    ids=np.arange(start,len(samples),11)
                    samples[np.ix_(ids,ff)]=0.;samples[ids,455]=0.
                    samples[ids,449]=.6;samples[ids,450]=0.;samples[ids,440]=0.;samples[ids,441]=.2
                samples[3::11,22]=.8
                samples[4::11,440]=2.
            if hasattr(net,'contact_threshold'):
                ids=np.arange(5,len(samples),13)
                if hasattr(net,'ctx_weight') and hasattr(net,'balance_zero'):
                    fixture=np.load(args.policy/'selftest_context_inputs.npz')['observations']
                    samples[ids]=np.resize(fixture,(len(ids),dimension))
                    # Counterfactual moving-contact histories force the C
                    # virtual-neutral guard, including an active context gate.
                    for t in range(20):
                        samples[ids,t*23+12]=np.resize([.6,-.6,1.],len(ids))
                        samples[ids,t*23+13]=0.
                samples[ids,452]=np.resize([1.,2.,3.] if config.get('v58_contact_age',{}).get('enabled') else [1.],len(ids))
                samples[ids,449]=np.resize([.6,-.6],len(ids));samples[ids,450]=0.
                samples[ids,455]=samples[ids,459]=0.;samples[ids,439]=1.;samples[ids,441]=.1;samples[ids,443:445]=.01
                if hasattr(net,'ctx_weight') and hasattr(net,'balance_zero'):
                    samples[ids[2::3],449]=1.;samples[ids[2::3],441]=np.resize([-4.,4.],len(ids[2::3]))
        expected, _ = model.predict(normalizer.normalize_obs(samples), deterministic=True)
        text = "\n".join(" ".join(f"{float(x):.9g}" for x in row) for row in samples) + "\n"
        result = subprocess.run([str(executable)], input=text, text=True, capture_output=True, check=True)
        actual = np.array([[float(x) for x in line.split()] for line in result.stdout.splitlines()])
        assert np.all(actual[:, 0] == 1)
        error = float(np.max(np.abs(actual[:, 1:] - expected)))
        if error > 2e-5:
            raise AssertionError(f"Exported actor mismatch: {error}")
        invalid = " ".join(["nan"] + ["0"] * (dimension - 1)) + "\n"
        result = subprocess.run([str(executable)], input=invalid, text=True, capture_output=True, check=True)
        assert result.stdout.split() == ["0", "0", "0"]
        report = {"policy_sha256": hashlib.sha256((args.policy / "policy.zip").read_bytes()).hexdigest(),
                  "observation_dimension": dimension, "samples": args.check_samples, "max_absolute_action_error": error,
                  "nonfinite_input_rejected": True, "direct_hardware_use_approved": False,
                  "remaining_requirements": ["implementable observation sources", "calibrated torque-current conversion",
                                             "target-processor timing", "watchdog and sensor freshness checks"]}
        if config.get("profile") == "proprio":
            from balance_bot.export_controller import export_controller

            report["sensor_adapter_parity"] = export_controller(output, config["controller"], compiler, sdk_flags)
        report['artifact_hashes']={name:hashlib.sha256((args.policy/name).read_bytes()).hexdigest()
                                  for name in ('policy.zip','vecnormalize.pkl','run_config.json')}
        report['generated_hashes']={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                                   for name in ('actor.h','controller_state.h') if (output/name).is_file()}
        (output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        normalizer.close()


if __name__ == "__main__":
    main()
