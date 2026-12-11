"""Candidate identification features from the unchanged460 raw actor inputs."""
import numpy as np

FEATURES=['mean_abs_sent','rms_common_sent','std_common_sent','mean_abs_speed','rms_speed',
          'rms_gyro','rms_gyro_change','mean_abs_wheel','wheel_still_fraction','still_sent_effort',
          'effort_speed_ratio','effort_gyro_ratio','response_effort_ratio','up_x_range',
          'rms_sent_change','rms_differential_sent']
OFFSETS=np.array([90,80,70,60,50,40,30,20,10,0,9,8,7,6,5,4,3,2,1,0])
ORDER=np.array([19,18,17,16,15,14,13,12,11,10,8,7,6,5,4,3,2,1,0])
DT=np.diff(OFFSETS[ORDER])*.002


def context_features(raw):
    x=np.asarray(raw,dtype=np.float64).reshape(-1,20,23)
    sent=.5*(x[:,:,8]+x[:,:,9]);wheel=.5*(x[:,:,6]+x[:,:,7]);gyro=x[:,:,4]
    speed=wheel+.03*gyro;still=np.abs(wheel)<.002
    rms=lambda a:np.sqrt(np.mean(np.square(a),axis=1)+1e-12)
    effort=rms(sent);velocity=rms(speed);rate=rms(gyro)
    dy=np.diff(gyro[:,ORDER],axis=1)/DT;dv=np.diff(speed[:,ORDER],axis=1)/DT
    da=np.diff(sent[:,ORDER],axis=1)/DT
    return np.column_stack([np.mean(abs(x[:,:,[8,9]]),axis=(1,2)),effort,np.std(sent,axis=1),
        np.mean(abs(speed),axis=1),velocity,rate,rms(dy),np.mean(abs(x[:,:,[6,7]]),axis=(1,2)),
        np.mean(still,axis=1),np.mean(abs(sent)*still,axis=1),effort/(.02+velocity),
        effort/(.05+rate),rms(dv)/(.01+effort),np.ptp(x[:,:,0],axis=1),rms(da),rms(.5*(x[:,:,8]-x[:,:,9]))])


def context_features_tensor(x):
    """Same statistics from selected raw columns[upX,gyroY,wheelL/R,sentL/R]."""
    import torch
    sent=.5*(x[...,4]+x[...,5]);wheel=.5*(x[...,2]+x[...,3]);gyro=x[...,1]
    speed=wheel+.03*gyro;still=wheel.abs()<.002
    rms=lambda a:(a.square().mean(-1)+1e-12).sqrt()
    effort=rms(sent);velocity=rms(speed);rate=rms(gyro)
    order=torch.as_tensor(ORDER,device=x.device);dt=torch.as_tensor(DT,dtype=x.dtype,device=x.device)
    dy=torch.diff(gyro.index_select(-1,order),dim=-1)/dt
    dv=torch.diff(speed.index_select(-1,order),dim=-1)/dt
    da=torch.diff(sent.index_select(-1,order),dim=-1)/dt
    return torch.stack([x[...,[4,5]].abs().mean((-1,-2)),effort,sent.std(-1,unbiased=False),
        speed.abs().mean(-1),velocity,rate,rms(dy),x[...,[2,3]].abs().mean((-1,-2)),
        still.to(x.dtype).mean(-1),(sent.abs()*still).mean(-1),effort/(.02+velocity),
        effort/(.05+rate),rms(dv)/(.01+effort),x[...,0].amax(-1)-x[...,0].amin(-1),rms(da),rms(.5*(x[...,4]-x[...,5]))],dim=-1)
