"""限制策略的高斯动作均值，防止均值远超 [-1, 1] 后长期卡在极限扭矩。"""

from torch import nn
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


class BoundedMeanPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Tanh 没有新增可学习参数，原优化器仍管理同一组网络权重。
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())


class InertialGatedActor(nn.Module):
    """两支神经网络：门控只来自观测中的加速度失重估计，不读取仿真接触。"""
    def __init__(self, dimension):
        super().__init__()
        self.ground = nn.Linear(dimension, 2)
        self.flight = nn.Linear(dimension, 2)
        self.gate_index = dimension - 1
        self.register_buffer("gate_scale", torch.tensor(1.0))
        self.register_buffer("gate_offset", torch.tensor(0.0))

    def forward(self, observation):
        gate = (observation[..., self.gate_index:self.gate_index+1] * self.gate_scale + self.gate_offset).clamp(0, 1)
        return (1-gate) * torch.tanh(self.ground(observation)) + gate * torch.tanh(self.flight(observation))


class InertialGatedPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = InertialGatedActor(self.mlp_extractor.latent_dim_pi)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class ResidualInertialActor(InertialGatedActor):
    """固定平衡/转向基础；非线性残差只修正两轮的共同驱动力。"""
    residual_scale = 4.0

    def __init__(self, dimension):
        super().__init__(dimension)
        self.residual = nn.Sequential(nn.Linear(dimension, 64), nn.Tanh(),
                                      nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
        nn.init.zeros_(self.residual[4].weight)
        nn.init.zeros_(self.residual[4].bias)

    def forward(self, observation):
        gate = (observation[..., self.gate_index:self.gate_index+1] * self.gate_scale + self.gate_offset).clamp(0, 1)
        common = self.residual_scale * self.residual(observation)
        return (1-gate) * torch.tanh(self.ground(observation)+common) + gate * torch.tanh(self.flight(observation))


class ResidualInertialPolicy(InertialGatedPolicy):
    actor_class = ResidualInertialActor

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = self.actor_class(self.mlp_extractor.latent_dim_pi)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class MotionResidualInertialActor(ResidualInertialActor):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.motion_index = dimension - 22 + 12
        self.register_buffer("motion_scale", torch.tensor(1.0))
        self.register_buffer("motion_offset", torch.tensor(0.0))

    def forward(self, observation):
        gate = (observation[..., self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        requested = observation[..., self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        moving = (requested.abs()>1e-5).to(observation.dtype)
        common = moving*self.residual_scale*self.residual(observation)
        return (1-gate)*torch.tanh(self.ground(observation)+common)+gate*torch.tanh(self.flight(observation))


class MotionResidualInertialPolicy(ResidualInertialPolicy):
    actor_class = MotionResidualInertialActor


class LandingRecoveryActor(MotionResidualInertialActor):
    """地面与落地残差由两套固定网络提供；恢复状态来自 IMU 推断的失重计时。"""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.motion_index=dimension-23+12
        self.recovery_index=dimension-23+18
        self.recovery_residual=nn.Sequential(nn.Linear(dimension,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1),nn.Tanh())
        self.register_buffer('recovery_scale',torch.tensor(1.))
        self.register_buffer('recovery_offset',torch.tensor(0.))

    def motion_multiplier(self,requested):
        return (requested.abs()>1e-5).to(requested.dtype)

    def residual_correction(self,observation,recovery):
        return torch.where(recovery,self.recovery_residual(observation),self.residual(observation))*self.residual_scale

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        common=self.residual_correction(observation,recovery)
        common=common*self.motion_multiplier(requested)
        return (1-gate)*torch.tanh(self.ground(observation)+common)+gate*torch.tanh(self.flight(observation))


class LandingRecoveryPolicy(ResidualInertialPolicy):
    actor_class=LandingRecoveryActor


class CommandTaperedLandingActor(LandingRecoveryActor):
    """低速区保留基础网络，按请求速度逐渐启用坡面/落地残差。"""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('command_taper_low',torch.tensor(.3))
        self.register_buffer('command_taper_high',torch.tensor(.75))

    def motion_multiplier(self,requested):
        return ((requested.abs()-self.command_taper_low)/(self.command_taper_high-self.command_taper_low)).clamp(0,1)


class CommandTaperedLandingPolicy(ResidualInertialPolicy):
    actor_class=CommandTaperedLandingActor


class MotionIntegralLandingActor(CommandTaperedLandingActor):
    """行驶残差的积分权重单独调整，零指令保持基础分支不变。"""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.velocity_integral_index=dimension-23+16
        self.register_buffer('motion_integral_gain',torch.tensor(0.))
        self.register_buffer('motion_integral_scale',torch.tensor(1.))
        self.register_buffer('motion_integral_offset',torch.tensor(0.))

    def residual_correction(self,observation,recovery):
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        return super().residual_correction(observation,recovery)+self.motion_integral_gain*integral


class MotionIntegralLandingPolicy(ResidualInertialPolicy):
    actor_class=MotionIntegralLandingActor


class DampedMotionIntegralLandingActor(MotionIntegralLandingActor):
    """v51 experts with a saved common residual gain; no additional network."""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('common_residual_gain',torch.tensor(1.))

    def residual_correction(self,observation,recovery):
        return self.common_residual_gain*super().residual_correction(observation,recovery)


class DampedMotionIntegralLandingPolicy(ResidualInertialPolicy):
    actor_class=DampedMotionIntegralLandingActor


class ParkingFeedbackActor(DampedMotionIntegralLandingActor):
    """A saved common linear correction only while both commands are neutral.

    No hidden layer or terrain input is added. Moving, pivot and flight experts
    retain their original weights; the exporter emits only nonzero coefficients.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('neutral_delta_weight',torch.zeros(dimension))
        self.register_buffer('neutral_delta_bias',torch.tensor(0.))
        self.register_buffer('neutral_yaw_scale',torch.tensor(1.))
        self.register_buffer('neutral_yaw_offset',torch.tensor(0.))

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        yaw=observation[...,self.motion_index+1:self.motion_index+2]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        common=self.residual_correction(observation,recovery)*self.motion_multiplier(requested)
        delta=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        return (1-gate)*torch.tanh(self.ground(observation)+common+torch.where(neutral,delta,0.))+gate*torch.tanh(self.flight(observation))


class ParkingFeedbackPolicy(ResidualInertialPolicy):
    actor_class=ParkingFeedbackActor


class ParameterizedParkingFeedbackActor(ParkingFeedbackActor):
    """Retain the five fitted coefficients for matching the search C arithmetic."""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('neutral_parameters',torch.tensor([1.,1.,0.,0.,0.]))


class ParameterizedParkingFeedbackPolicy(ResidualInertialPolicy):
    actor_class=ParameterizedParkingFeedbackActor


class PhaseAwareHeadingActor(ParameterizedParkingFeedbackActor):
    """Turn damping on existing features, leaving straight/landing experts intact."""
    heading_indices=(442,448,454,445,446)
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('heading_gains',torch.zeros(3))
        self.register_buffer('heading_scale',torch.ones(5))
        self.register_buffer('heading_offset',torch.zeros(5))

    def ground_logits(self,observation):
        return self.ground(observation)

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        yaw=observation[...,self.motion_index+1:self.motion_index+2]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        common=self.residual_correction(observation,recovery)*self.motion_multiplier(requested)
        delta=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        raw=observation[...,list(self.heading_indices)]*self.heading_scale+self.heading_offset
        heading=(self.heading_gains[0]*(raw[...,0:1]-1.5*raw[...,1:2])+
                 self.heading_gains[1]*raw[...,2:3]+self.heading_gains[2]*.5*(raw[...,3:4]-raw[...,4:5]))
        turn=torch.ones_like(yaw) if getattr(self,'heading_global',False) else ((yaw.abs()-.05)/.35).clamp(0,1)
        heading=torch.where(recovery,0.,heading*turn)
        logits=self.ground_logits(observation)+common+torch.where(neutral,delta,0.)+torch.cat((heading,-heading),dim=-1)
        return (1-gate)*torch.tanh(logits)+gate*torch.tanh(self.flight(observation))


class PhaseAwareHeadingPolicy(ResidualInertialPolicy):
    actor_class=PhaseAwareHeadingActor


class MovingRecoveryDampedActor(PhaseAwareHeadingActor):
    """Additional body-rate damping during large supported moving disturbances.

    Original experts remain fixed; no extra hidden layer. Small rates, flight
    and landing retain source behavior. A negative request threshold also
    enables damping during neutral-command recovery.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('rate_damp_params',torch.tensor([0.,1.,3.,10.,.05]))
        self.register_buffer('rate_damp_scale',torch.tensor(1.))
        self.register_buffer('rate_damp_offset',torch.tensor(0.))

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        yaw=observation[...,self.motion_index+1:self.motion_index+2]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        common=self.residual_correction(observation,recovery)*self.motion_multiplier(requested)
        delta=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        raw=observation[...,list(self.heading_indices)]*self.heading_scale+self.heading_offset
        heading=(self.heading_gains[0]*(raw[...,0:1]-1.5*raw[...,1:2])+
                 self.heading_gains[1]*raw[...,2:3]+self.heading_gains[2]*.5*(raw[...,3:4]-raw[...,4:5]))
        heading=torch.where(recovery,0.,heading*((yaw.abs()-.05)/.35).clamp(0,1))
        logits=self.ground(observation)+common+torch.where(neutral,delta,0.)+torch.cat((heading,-heading),dim=-1)
        gyro=observation[...,441:442]*self.rate_damp_scale+self.rate_damp_offset
        gain,on,full,cap,minimum=self.rate_damp_params.unbind()
        strength=((gyro.abs()-on)/(full-on)).clamp(0,1)
        damping=gain*gyro.clamp(-cap,cap)*strength
        active=(torch.maximum(requested.abs(),yaw.abs())>minimum)&~recovery&(gate<.5)
        logits=torch.where(active,logits+damping,logits)
        return (1-gate)*torch.tanh(logits)+gate*torch.tanh(self.flight(observation))


class MovingRecoveryDampedPolicy(ResidualInertialPolicy):
    actor_class=MovingRecoveryDampedActor


class SpeedRampedRecoveryActor(MovingRecoveryDampedActor):
    """Increase additional rate feedback smoothly with requested motion.

    Low-speed terrain maneuvers preserve source behavior. The schedule changes
    torque feedback, never inference eligibility or electrical limits.
    """
    speed_ramp_damping=True

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        yaw=observation[...,self.motion_index+1:self.motion_index+2]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        common=self.residual_correction(observation,recovery)*self.motion_multiplier(requested)
        delta=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        raw=observation[...,list(self.heading_indices)]*self.heading_scale+self.heading_offset
        heading=(self.heading_gains[0]*(raw[...,0:1]-1.5*raw[...,1:2])+
                 self.heading_gains[1]*raw[...,2:3]+self.heading_gains[2]*.5*(raw[...,3:4]-raw[...,4:5]))
        heading=torch.where(recovery,0.,heading*((yaw.abs()-.05)/.35).clamp(0,1))
        logits=self.ground_logits(observation)+common+torch.where(neutral,delta,0.)+torch.cat((heading,-heading),dim=-1)
        gyro=observation[...,441:442]*self.rate_damp_scale+self.rate_damp_offset
        gain,on,full,cap,minimum=self.rate_damp_params.unbind()
        strength=((gyro.abs()-on)/(full-on)).clamp(0,1)
        motion=requested.abs() if getattr(self,'forward_only_damping',False) else torch.maximum(requested.abs(),yaw.abs())
        schedule=((motion-minimum)/(1.-minimum)).clamp(0,1)
        damping=gain*gyro.clamp(-cap,cap)*strength*schedule
        active=(motion>minimum)&~recovery&(gate<.5)
        logits=torch.where(active,logits+damping,logits)
        return (1-gate)*torch.tanh(logits)+gate*torch.tanh(self.flight(observation))


class SpeedRampedRecoveryPolicy(ResidualInertialPolicy):
    actor_class=SpeedRampedRecoveryActor


class AirRateDampedActor(MovingRecoveryDampedActor):
    """Reuse body-rate feedback during flight without a new hidden layer.

    Ground and landing branches remain the source rate-damped policy. This
    isolated experiment tests whether brief air phases underreact to an impact.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('air_rate_params',torch.tensor([0.,1.,3.,10.,-1.]))

    def forward(self,observation):
        action=super().forward(observation)
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,449:450]*self.motion_scale+self.motion_offset
        yaw=observation[...,450:451]*self.neutral_yaw_scale+self.neutral_yaw_offset
        gyro=observation[...,441:442]*self.rate_damp_scale+self.rate_damp_offset
        gain,on,full,cap,minimum=self.air_rate_params.unbind()
        extra=gain*gyro.clamp(-cap,cap)*((gyro.abs()-on)/(full-on)).clamp(0,1)
        flight=self.flight(observation)
        updated=action+gate*(torch.tanh(flight+extra)-torch.tanh(flight))
        active=(gate>=.5)&~recovery&(torch.maximum(requested.abs(),yaw.abs())>minimum)&(extra!=0)
        return torch.where(active,updated,action)


class AirRateDampedPolicy(ResidualInertialPolicy):
    actor_class=AirRateDampedActor


class NeutralInnovationActor(PhaseAwareHeadingActor):
    """Bounded quiet-body feedback without amplifying previous-action carry.

    The additional linear innovation excludes every previous-action feature.
    All source experts remain intact. This experiment adds no hidden layer.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('innovation_weight',torch.zeros(dimension))
        self.register_buffer('innovation_bias',torch.tensor(0.))
        self.register_buffer('innovation_params',torch.tensor([0.,.02,.8,.18,.965925826]))
        self.register_buffer('innovation_command_scale',torch.ones(40))
        self.register_buffer('innovation_command_offset',torch.zeros(40))
        self.register_buffer('innovation_sensor_scale',torch.ones(4))
        self.register_buffer('innovation_sensor_offset',torch.zeros(4))

    def forward(self,observation):
        action=super().forward(observation)
        indices=[t*23+c for t in range(20) for c in (12,13)]
        command=observation[...,indices]*self.innovation_command_scale+self.innovation_command_offset
        neutral=(command.abs()<=1e-5).all(-1,keepdim=True)
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        raw=observation[...,[439,441,443,444]]*self.innovation_sensor_scale+self.innovation_sensor_offset
        amp,eps,gyro_off,speed_off,up_off=self.innovation_params.unbind()
        speed=.5*(raw[...,2:3]+raw[...,3:4])+.03*raw[...,1:2]
        quiet=((raw[...,0:1]-up_off)/(.996194698-up_off).clamp_min(1e-6)).clamp(0,1)
        quiet=quiet*((gyro_off-raw[...,1:2].abs())/.5).clamp(0,1)
        quiet=quiet*((speed_off-speed.abs())/.1).clamp(0,1)
        innovation=(observation*self.innovation_weight).sum(-1,keepdim=True)+self.innovation_bias
        extra=amp*quiet*innovation/(eps+innovation.abs())
        extra=torch.where(neutral&~recovery&(gate<.5),extra,0.)
        return (action+extra).clamp(-1,1)


class NeutralInnovationPolicy(ResidualInertialPolicy):
    actor_class=NeutralInnovationActor


class ContextNeutralInnovationActor(NeutralInnovationActor):
    """A learned sensor-history gate chooses bounded neutral compensation.

    Uses16 fixed statistics and a linear logistic fit, without another MLP or a
    profile/terrain input. Source body/terrain/flight experts remain unchanged.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('ctx_scale',torch.ones(20,6))
        self.register_buffer('ctx_offset',torch.zeros(20,6))
        self.register_buffer('ctx_mean',torch.zeros(16))
        self.register_buffer('ctx_std',torch.ones(16))
        self.register_buffer('ctx_weight',torch.zeros(16))
        self.register_buffer('ctx_bias',torch.tensor(0.))
        self.register_buffer('ctx_bounds',torch.tensor([.25,.75]))

    def source_action(self,observation):
        return PhaseAwareHeadingActor.forward(self,observation)

    def forward(self,observation):
        from .friction_context import context_features_tensor
        action=self.source_action(observation)
        indices=[t*23+c for t in range(20) for c in (12,13)]
        command=observation[...,indices]*self.innovation_command_scale+self.innovation_command_offset
        neutral=(command.abs()<=1e-5).all(-1,keepdim=True)
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        raw=observation[...,[439,441,443,444]]*self.innovation_sensor_scale+self.innovation_sensor_offset
        amp,eps,gyro_off,speed_off,up_off=self.innovation_params.unbind()
        speed=.5*(raw[...,2:3]+raw[...,3:4])+.03*raw[...,1:2]
        quiet=((raw[...,0:1]-up_off)/(.996194698-up_off).clamp_min(1e-6)).clamp(0,1)
        quiet=quiet*((gyro_off-raw[...,1:2].abs())/.5).clamp(0,1)
        quiet=quiet*((speed_off-speed.abs())/.1).clamp(0,1)
        selected=observation.reshape(*observation.shape[:-1],20,23)[...,[0,4,6,7,8,9]]*self.ctx_scale+self.ctx_offset
        features=context_features_tensor(selected)
        z=((features-self.ctx_mean)/self.ctx_std).clamp(-12,12)
        probability=torch.sigmoid((z*self.ctx_weight).sum(-1,keepdim=True)+self.ctx_bias)
        context=((probability-self.ctx_bounds[0])/(self.ctx_bounds[1]-self.ctx_bounds[0])).clamp(0,1)
        innovation=(observation*self.innovation_weight).sum(-1,keepdim=True)+self.innovation_bias
        extra=amp*quiet*context*innovation/(eps+innovation.abs())
        extra=torch.where(neutral&~recovery&(gate<.5),extra,0.)
        return (action+extra).clamp(-1,1)


class ContextNeutralInnovationPolicy(ResidualInertialPolicy):
    actor_class=ContextNeutralInnovationActor


class CombinedAdaptiveActor(ContextNeutralInnovationActor):
    """Compose neutral adaptation and smooth fast-motion rate feedback.

    Both use the same source experts. Their request gates are disjoint, with no
    additional hidden layer, second expert evaluation or inference stop rule.
    """
    speed_ramp_damping=True

    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('rate_damp_params',torch.tensor([0.,1.,3.,10.,.75]))
        self.register_buffer('rate_damp_scale',torch.tensor(1.))
        self.register_buffer('rate_damp_offset',torch.tensor(0.))

    def source_action(self,observation):
        return SpeedRampedRecoveryActor.forward(self,observation)


class CombinedAdaptivePolicy(ResidualInertialPolicy):
    actor_class=CombinedAdaptiveActor


class ForwardAdaptiveActor(CombinedAdaptiveActor):
    """Schedule pitch damping by forward request, independently of yaw speed."""
    forward_only_damping=True


class ForwardAdaptivePolicy(ResidualInertialPolicy):
    actor_class=ForwardAdaptiveActor


class V51MovingAdaptiveActor(ForwardAdaptiveActor):
    """Ablate v51 common ground feedback during commanded translation.

    The current neutral, yaw, flight and residual expert weights are retained.
    A smooth request ramp avoids a torque discontinuity at joystick center.
    This experiment adds one linear common correction, no additional network.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('v51_moving_weight',torch.zeros(dimension))
        self.register_buffer('v51_moving_bias',torch.tensor(0.))
        self.register_buffer('v51_moving_params',torch.tensor([1.,.05,.3]))

    def ground_logits(self,observation):
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        gain,low,full=self.v51_moving_params.unbind()
        ramp=((requested.abs()-low)/(full-low)).clamp(0,1)
        correction=(observation*self.v51_moving_weight).sum(-1,keepdim=True)+self.v51_moving_bias
        return self.ground(observation)+gain*ramp*correction


class V51MovingAdaptivePolicy(ResidualInertialPolicy):
    actor_class=V51MovingAdaptiveActor


class V51StraightAdaptiveActor(V51MovingAdaptiveActor):
    """Restore v51 common feedback for straight travel; retain proven turning.

    Both continuous request ramps act on torque feedback. Neither changes the
    inference state machine, and yaw/request signals already exist on the car.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('v51_yaw_bounds',torch.tensor([.05,.4]))

    def ground_logits(self,observation):
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        yaw=observation[...,self.motion_index+1:self.motion_index+2]*self.neutral_yaw_scale+self.neutral_yaw_offset
        gain,low,full=self.v51_moving_params.unbind()
        ramp=((requested.abs()-low)/(full-low)).clamp(0,1)
        turn=((yaw.abs()-self.v51_yaw_bounds[0])/(self.v51_yaw_bounds[1]-self.v51_yaw_bounds[0])).clamp(0,1)
        correction=(observation*self.v51_moving_weight).sum(-1,keepdim=True)+self.v51_moving_bias
        return self.ground(observation)+gain*ramp*(1.-turn)*correction


class V51StraightAdaptivePolicy(ResidualInertialPolicy):
    actor_class=V51StraightAdaptiveActor


class V51SupportedAdaptiveActor(V51MovingAdaptiveActor):
    """Use restored common feedback in gentle motion; retain impact feedback.

    A continuous IMU-rate ramp blends back to the installed ground expert during
    large disturbances. Flight and landing use that original ground expert too.
    This is a feedback interpolation, never an inference termination condition.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('v51_support_scale',torch.ones(2))
        self.register_buffer('v51_support_offset',torch.zeros(2))
        self.register_buffer('v51_support_bounds',torch.tensor([.5,1.5]))

    def stability_gain(self,observation):
        rates=observation[...,[440,441]]*self.v51_support_scale+self.v51_support_offset
        rate=rates.square().sum(-1,keepdim=True).sqrt()
        support=((self.v51_support_bounds[1]-rate)/(self.v51_support_bounds[1]-self.v51_support_bounds[0])).clamp(0,1)
        flight=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        support=support*((.5-flight)/.5).clamp(0,1)*(~recovery).to(observation.dtype)
        return support

    def ground_logits(self,observation):
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        support=self.stability_gain(observation)
        gain,low,full=self.v51_moving_params.unbind()
        ramp=((requested.abs()-low)/(full-low)).clamp(0,1)
        correction=(observation*self.v51_moving_weight).sum(-1,keepdim=True)+self.v51_moving_bias
        return self.ground(observation)+gain*ramp*support*correction


class V51SupportedAdaptivePolicy(ResidualInertialPolicy):
    actor_class=V51SupportedAdaptiveActor


class V51HistorySupportedActor(V51SupportedAdaptiveActor):
    """Retain installed impact feedback until recent inferred air has decayed.

    The existing20 history frames cover180ms. No new sensor or persistent state
    is added, and large attitude/contact still never ends inference.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('v51_air_history_scale',torch.ones(20))
        self.register_buffer('v51_air_history_offset',torch.zeros(20))

    def stability_gain(self,observation):
        support=super().stability_gain(observation)
        air=observation[...,[t*23+22 for t in range(20)]]*self.v51_air_history_scale+self.v51_air_history_offset
        recent_air=air.amax(-1,keepdim=True)
        return support*((.1-recent_air)/.1).clamp(0,1)


class V51HistorySupportedPolicy(ResidualInertialPolicy):
    actor_class=V51HistorySupportedActor


class GlobalDampedHeadingActor(PhaseAwareHeadingActor):
    heading_global=True


class GlobalDampedHeadingPolicy(ResidualInertialPolicy):
    actor_class=GlobalDampedHeadingActor


class HoldRecoveryLandingActor(DampedMotionIntegralLandingActor):
    """Share landing hidden layers with an independent zero-initialized hold head.

    The existing terrain head, landing output and flight expert can be anchored
    during continuation. Worst-case inference gains one output neuron.
    """
    hold_recovery_head=True

    def __init__(self,dimension):
        super().__init__(dimension)
        previous=self.recovery_residual[4]
        self.recovery_residual[4]=nn.Linear(previous.in_features,2)
        with torch.no_grad():
            self.recovery_residual[4].weight[0].copy_(previous.weight[0])
            self.recovery_residual[4].bias[0].copy_(previous.bias[0])
            self.recovery_residual[4].weight[1].zero_()
            self.recovery_residual[4].bias[1].zero_()

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        neutral=requested.abs()<1e-5
        heads=self.recovery_residual(observation)
        correction=torch.where(recovery,heads[...,0:1],self.residual(observation))*self.residual_scale
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        correction=(correction+self.motion_integral_gain*integral)*self.motion_multiplier(requested)
        correction=torch.where(neutral,heads[...,1:2]*self.residual_scale,correction)*self.common_residual_gain
        return (1-gate)*torch.tanh(self.ground(observation)+correction)+gate*torch.tanh(self.flight(observation))


class HoldRecoveryLandingPolicy(ResidualInertialPolicy):
    actor_class=HoldRecoveryLandingActor


class EquilibriumHoldRecoveryActor(HoldRecoveryLandingActor):
    """Neutral correction is zero at the saved nominal resting equilibrium.

    Two small reference evaluations keep this constraint differentiable during
    training. Export folds their outputs to constants: no extra target network.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('neutral_zero_references',torch.zeros(2,dimension))
        self.register_buffer('hold_scale',torch.tensor(1.))
        self.register_buffer('hold_offset',torch.tensor(0.))

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        neutral=requested.abs()<1e-5
        heads=self.recovery_residual(observation)
        reference=self.recovery_residual(self.neutral_zero_references)[:,1]
        held=(observation[...,-23+15:-23+16]*self.hold_scale+self.hold_offset).clamp(0,1)
        zero=reference[0]+held*(reference[1]-reference[0])
        correction=torch.where(recovery,heads[...,0:1],self.residual(observation))*self.residual_scale
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        correction=(correction+self.motion_integral_gain*integral)*self.motion_multiplier(requested)
        correction=torch.where(neutral,(heads[...,1:2]-zero)*self.residual_scale,correction)*self.common_residual_gain
        return (1-gate)*torch.tanh(self.ground(observation)+correction)+gate*torch.tanh(self.flight(observation))


class EquilibriumHoldRecoveryPolicy(ResidualInertialPolicy):
    actor_class=EquilibriumHoldRecoveryActor


class ShortDropRecoveryActor(MotionIntegralLandingActor):
    """Allow landing expertise at walking speed without changing ground taper."""
    def __init__(self, dimension):
        super().__init__(dimension)
        self.register_buffer('landing_taper_low', torch.tensor(0.05))
        self.register_buffer('landing_taper_high', torch.tensor(0.3))

    def forward(self, observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        ground_taper=self.motion_multiplier(requested)
        landing_taper=((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1)
        common=self.residual_correction(observation,recovery)*torch.where(recovery,landing_taper,ground_taper)
        return (1-gate)*torch.tanh(self.ground(observation)+common)+gate*torch.tanh(self.flight(observation))


class ShortDropRecoveryPolicy(ResidualInertialPolicy):
    actor_class=ShortDropRecoveryActor


class ContinuousMotionActor(DampedMotionIntegralLandingActor):
    """Use the existing landing expert at low speed after confirmed short air.

    The healthy ground taper and neutral linear branch remain unchanged. This
    adds only two scalar buffers; the same hidden layers and sparse kernel run.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('landing_taper_low',torch.tensor(.05))
        self.register_buffer('landing_taper_high',torch.tensor(.3))
    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        landing=((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1)
        common=self.residual_correction(observation,recovery)*torch.where(recovery,landing,self.motion_multiplier(requested))
        return (1-gate)*torch.tanh(self.ground(observation)+common)+gate*torch.tanh(self.flight(observation))


class ContinuousMotionPolicy(ResidualInertialPolicy):
    actor_class=ContinuousMotionActor


class AdaptiveContactActor(ContinuousMotionActor):
    """Add one differential readout to each existing terrain encoder.

    No new hidden layer. Zero initialization preserves the original common
    expert; differential torque can then learn contact-conditioned steering.
    """
    differential_residual=True
    differential_scale=.25
    def __init__(self,dimension):
        super().__init__(dimension)
        for module in (self.residual,self.recovery_residual):
            previous=module[4];module[4]=nn.Linear(previous.in_features,2)
            with torch.no_grad():
                module[4].weight[0].copy_(previous.weight[0]);module[4].bias[0].copy_(previous.bias[0])
                module[4].weight[1].zero_();module[4].bias[1].zero_()
    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        taper=torch.where(recovery,((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1),self.motion_multiplier(requested))
        heads=torch.where(recovery,self.recovery_residual(observation),self.residual(observation))
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        common=(self.residual_scale*heads[...,0:1]+self.motion_integral_gain*integral)*self.common_residual_gain*taper
        differential=self.differential_scale*heads[...,1:2]*taper
        ground=self.ground(observation)+common+torch.cat((differential,-differential),dim=-1)
        return (1-gate)*torch.tanh(ground)+gate*torch.tanh(self.flight(observation))


class AdaptiveContactPolicy(ResidualInertialPolicy):
    actor_class=AdaptiveContactActor
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        actor=list(self.action_net.parameters())+[self.log_std]
        ids={id(p) for p in actor};critic=[p for p in self.parameters() if id(p) not in ids]
        self.optimizer=self.optimizer_class([{'params':actor},{'params':critic}],lr=lr_schedule(1),**self.optimizer_kwargs)


class AdaptiveContextActor(AdaptiveContactActor):
    """Preserve the healthy ground taper; enable low-speed expertise on contact."""
    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('contact_taper_low',torch.tensor(.08))
        self.register_buffer('contact_taper_high',torch.tensor(.4))
        self.register_buffer('contact_threshold',torch.tensor(.5))
    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        contact=observation[...,452:453]>self.contact_threshold
        low_speed=((requested.abs()-self.contact_taper_low)/(self.contact_taper_high-self.contact_taper_low)).clamp(0,1)
        ground_taper=torch.where(contact,low_speed,self.motion_multiplier(requested))
        landing=((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1)
        taper=torch.where(recovery,landing,ground_taper)
        heads=torch.where(recovery,self.recovery_residual(observation),self.residual(observation))
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        common=(self.residual_scale*heads[...,0:1]+self.motion_integral_gain*integral)*self.common_residual_gain*taper
        differential=self.differential_scale*heads[...,1:2]*taper
        return (1-gate)*torch.tanh(self.ground(observation)+common+torch.cat((differential,-differential),-1))+gate*torch.tanh(self.flight(observation))


class AdaptiveContextPolicy(AdaptiveContactPolicy):
    actor_class=AdaptiveContextActor


class RecoveryExplorationContextPolicy(AdaptiveContextPolicy):
    """Training-only SDE exploration in supported contact-recovery states.

    The deterministic actor/export is exactly AdaptiveContextActor. Scaling the
    SDE features in both sampling and log-probability evaluation keeps PPO's
    likelihood correct; healthy motion retains the original exploration scale.
    """
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.register_buffer('exploration_up_scale',torch.tensor(.1))
        self.register_buffer('exploration_up_offset',torch.tensor(.9886))

    def _get_action_dist_from_latent(self,latent_pi):
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        if not isinstance(self.action_dist,StateDependentNoiseDistribution):
            return super()._get_action_dist_from_latent(latent_pi)
        actor=self.action_net
        request=latent_pi[...,449:450]*actor.motion_scale+actor.motion_offset
        contact=latent_pi[...,452:453]>actor.contact_threshold
        up=latent_pi[...,439:440]*self.exploration_up_scale+self.exploration_up_offset
        recovering=contact&(request.abs()>.05)&(up<.93969262)
        scale=torch.where(recovering,8.,1.)
        return self.action_dist.proba_distribution(actor(latent_pi),self.log_std,latent_pi*scale)


class ContactLocalParkingActor(AdaptiveContextActor):
    """Contact-conditioned biases on the existing encoder; fixed healthy foundation.

    No new hidden layer:64 contact biases shift the existing64 first-layer
    preactivations only when the causal moving contact channel is set.
    """
    def __init__(self,dimension):
        super().__init__(dimension)
        self.contact_bias=nn.Parameter(torch.zeros(64))
        self.register_buffer('neutral_delta_weight',torch.zeros(dimension))
        self.register_buffer('neutral_delta_bias',torch.tensor(0.))
        self.register_buffer('neutral_yaw_scale',torch.tensor(1.))
        self.register_buffer('neutral_yaw_offset',torch.tensor(0.))
        self.register_buffer('neutral_parameters',torch.tensor([1.,1.,0.,0.,0.]))

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        contact=observation[...,452:453]>self.contact_threshold
        low_speed=((requested.abs()-self.contact_taper_low)/(self.contact_taper_high-self.contact_taper_low)).clamp(0,1)
        landing=((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1)
        taper=torch.where(recovery,landing,torch.where(contact,low_speed,self.motion_multiplier(requested)))
        hidden=self.residual[0](observation)+contact.to(observation.dtype)*self.contact_bias
        for layer in self.residual[1:]:hidden=layer(hidden)
        heads=torch.where(recovery,self.recovery_residual(observation),hidden)
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        common=(self.residual_scale*heads[...,0:1]+self.motion_integral_gain*integral)*self.common_residual_gain*taper
        differential=self.differential_scale*heads[...,1:2]*taper*(contact|recovery).to(observation.dtype)
        yaw=observation[...,450:451]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        parking=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        ground=self.ground(observation)+common+torch.where(neutral,parking,0.)+torch.cat((differential,-differential),-1)
        return (1-gate)*torch.tanh(ground)+gate*torch.tanh(self.flight(observation))


class ContactLocalParkingPolicy(RecoveryExplorationContextPolicy):
    actor_class=ContactLocalParkingActor


class ContactAuthorityActor(ContactLocalParkingActor):
    """Independent common contact readout on the frozen source terrain encoder.

    The old ±4 common residual alone cannot cancel a stalled full-forward
    reference near upright. A zero-initialized third output adds bounded logit
    authority only during causal moving contact, with no additional hidden layer.
    Phase-heading buffers retain the installed source's healthy steering.
    """
    contact_common_scale=6.
    contact_differential_scale=2.
    heading_indices=PhaseAwareHeadingActor.heading_indices

    def __init__(self,dimension):
        super().__init__(dimension)
        previous=self.residual[4]
        self.residual[4]=nn.Linear(previous.in_features,3)
        with torch.no_grad():
            self.residual[4].weight.zero_();self.residual[4].bias.zero_()
            self.residual[4].weight[:2].copy_(previous.weight)
            self.residual[4].bias[:2].copy_(previous.bias)
        self.register_buffer('heading_gains',torch.zeros(3))
        self.register_buffer('heading_scale',torch.ones(5))
        self.register_buffer('heading_offset',torch.zeros(5))

    def ground_logits(self,observation):
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        contact=observation[...,452:453]>self.contact_threshold
        low_speed=((requested.abs()-self.contact_taper_low)/(self.contact_taper_high-self.contact_taper_low)).clamp(0,1)
        landing=((requested.abs()-self.landing_taper_low)/(self.landing_taper_high-self.landing_taper_low)).clamp(0,1)
        taper=torch.where(recovery,landing,torch.where(contact,low_speed,self.motion_multiplier(requested)))
        hidden=self.residual[0](observation)+contact.to(observation.dtype)*self.contact_bias
        for layer in self.residual[1:]:hidden=layer(hidden)
        landing_heads=self.recovery_residual(observation)
        common_head=torch.where(recovery,landing_heads[...,0:1],hidden[...,0:1])
        integral=observation[...,self.velocity_integral_index:self.velocity_integral_index+1]*self.motion_integral_scale+self.motion_integral_offset
        common=(self.residual_scale*common_head+self.motion_integral_gain*integral)*self.common_residual_gain*taper
        active=contact&~recovery
        common+=self.contact_common_scale*hidden[...,2:3]*taper*active.to(observation.dtype)
        differential=torch.where(recovery,self.differential_scale*landing_heads[...,1:2],self.contact_differential_scale*hidden[...,1:2]*contact.to(observation.dtype))*taper
        yaw=observation[...,450:451]*self.neutral_yaw_scale+self.neutral_yaw_offset
        neutral=(requested.abs()<=1e-5)&(yaw.abs()<=1e-5)
        parking=(observation*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        raw=observation[...,list(self.heading_indices)]*self.heading_scale+self.heading_offset
        heading=(self.heading_gains[0]*(raw[...,0:1]-1.5*raw[...,1:2])+
                 self.heading_gains[1]*raw[...,2:3]+self.heading_gains[2]*.5*(raw[...,3:4]-raw[...,4:5]))
        heading=torch.where(recovery,0.,heading*((yaw.abs()-.05)/.35).clamp(0,1))
        differential+=heading
        return self.ground(observation)+common+torch.where(neutral,parking,0.)+torch.cat((differential,-differential),-1)

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        return (1-gate)*torch.tanh(self.ground_logits(observation))+gate*torch.tanh(self.flight(observation))


class ContactAuthorityPolicy(RecoveryExplorationContextPolicy):
    actor_class=ContactAuthorityActor


class ContactBalancedActor(ContactAuthorityActor):
    """Balance-first contact baseline with learned traversal readouts.

    Contact is causal IMU/encoder memory. The original user request still feeds
    the existing encoder, while the fixed linear contact baseline sees zero
    forward reference/integral. Normal motion, flight and landing stay unchanged.
    """
    balance_indices=tuple(t*23+k for t in range(20) for k in (10,12,16))+(452,)

    def __init__(self,dimension):
        super().__init__(dimension)
        self.register_buffer('balance_zero',torch.zeros(len(self.balance_indices)))

    def ground_logits(self,observation):
        normal=super().ground_logits(observation)
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        contact=observation[...,452:453]>self.contact_threshold
        active=contact&~recovery&(requested.abs()>.05)
        virtual=observation.clone();virtual[...,list(self.balance_indices)]=self.balance_zero
        yaw=observation[...,450:451]*self.neutral_yaw_scale+self.neutral_yaw_offset
        parking=(virtual*self.neutral_delta_weight).sum(-1,keepdim=True)+self.neutral_delta_bias
        raw=observation[...,list(self.heading_indices)]*self.heading_scale+self.heading_offset
        heading=(self.heading_gains[0]*(raw[...,0:1]-1.5*raw[...,1:2])+
                 self.heading_gains[1]*raw[...,2:3]+self.heading_gains[2]*.5*(raw[...,3:4]-raw[...,4:5]))*((yaw.abs()-.05)/.35).clamp(0,1)
        hidden=self.residual[0](observation)+contact.to(observation.dtype)*self.contact_bias
        for layer in self.residual[1:]:hidden=layer(hidden)
        taper=((requested.abs()-self.contact_taper_low)/(self.contact_taper_high-self.contact_taper_low)).clamp(0,1)
        common=self.contact_common_scale*hidden[...,2:3]*taper
        differential=heading+self.contact_differential_scale*hidden[...,1:2]*taper
        balanced=self.ground(virtual)+torch.where(yaw.abs()<=1e-5,parking,0.)+common+torch.cat((differential,-differential),-1)
        return torch.where(active,balanced,normal)


class ContactBalancedPolicy(RecoveryExplorationContextPolicy):
    actor_class=ContactBalancedActor


class AdaptiveContactBalancedActor(ContactBalancedActor):
    """Retain installed neutral/fast-motion corrections around trained recovery.

    The seventeen buffers add the same fixed arithmetic as ForwardAdaptiveActor.
    No neural layer is duplicated; contact/flight/landing parameters stay those
    of the immutable training snapshot. Runtime qualification remains required.
    """
    speed_ramp_damping=True
    forward_only_damping=True

    def __init__(self,dimension):
        super().__init__(dimension)
        template=ForwardAdaptiveActor(dimension)
        for name,value in template.named_buffers():
            if name.startswith(('innovation_','ctx_','rate_damp_')):
                self.register_buffer(name,value.detach().clone())

    def ground_logits(self,observation):
        logits=super().ground_logits(observation)
        requested=observation[...,449:450]*self.motion_scale+self.motion_offset
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        gyro=observation[...,441:442]*self.rate_damp_scale+self.rate_damp_offset
        gain,on,full,cap,minimum=self.rate_damp_params.unbind()
        damping=gain*gyro.clamp(-cap,cap)*((gyro.abs()-on)/(full-on)).clamp(0,1)*((requested.abs()-minimum)/(1.-minimum)).clamp(0,1)
        return torch.where((requested.abs()>minimum)&~recovery&(gate<.5),logits+damping,logits)

    def source_action(self,observation):
        return ContactAuthorityActor.forward(self,observation)

    def forward(self,observation):
        return ContextNeutralInnovationActor.forward(self,observation)


class AdaptiveContactBalancedPolicy(ResidualInertialPolicy):
    actor_class=AdaptiveContactBalancedActor


class ContactProbingBalancedPolicy(ContactBalancedPolicy):
    """Training-only exploration also reaches upright stalled contact states.

    Deterministic actor and exported arithmetic are ContactBalancedActor. The
    distribution remains identical on healthy, neutral, flight and landing states.
    """
    def _get_action_dist_from_latent(self,latent_pi):
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        if not isinstance(self.action_dist,StateDependentNoiseDistribution):
            return super()._get_action_dist_from_latent(latent_pi)
        actor=self.action_net
        request=latent_pi[...,449:450]*actor.motion_scale+actor.motion_offset
        contact=latent_pi[...,452:453]>actor.contact_threshold
        gate=(latent_pi[...,actor.gate_index:actor.gate_index+1]*actor.gate_scale+actor.gate_offset).clamp(0,1)
        recovery=(latent_pi[...,actor.recovery_index:actor.recovery_index+1]*actor.recovery_scale+actor.recovery_offset)>.5
        probing=contact&(request.abs()>.05)&(gate<.5)&~recovery
        scale=torch.where(probing,8.,1.)
        return self.action_dist.proba_distribution(actor(latent_pi),self.log_std,latent_pi*scale)


class CommonProbeBalancedPolicy(ContactProbingBalancedPolicy):
    """Same deterministic actor, coordinated two-wheel training exploration."""
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        from .common_exploration import CommonStateDependentNoise
        if isinstance(self.action_dist,StateDependentNoiseDistribution):
            old=self.action_dist
            distribution=CommonStateDependentNoise(2,full_std=old.full_std,use_expln=old.use_expln,
                squash_output=False,learn_features=old.learn_features,epsilon=old.epsilon,correlation=.95)
            distribution.latent_sde_dim=old.latent_sde_dim
            distribution.sample_weights(self.log_std)
            self.action_dist=distribution


class CommonRecoveryProbePolicy(CommonProbeBalancedPolicy):
    """Explore contact, short flight and landing with the same joint density.

    Training-only distribution change. The deterministic actor is unchanged;
    healthy and neutral motion retain the original exploration scale.
    """
    explores_flight_landing=True

    def _get_action_dist_from_latent(self,latent_pi):
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        if not isinstance(self.action_dist,StateDependentNoiseDistribution):
            return super()._get_action_dist_from_latent(latent_pi)
        actor=self.action_net
        request=latent_pi[...,449:450]*actor.motion_scale+actor.motion_offset
        contact=latent_pi[...,452:453]>actor.contact_threshold
        gate=(latent_pi[...,actor.gate_index:actor.gate_index+1]*actor.gate_scale+actor.gate_offset).clamp(0,1)
        recovery=(latent_pi[...,actor.recovery_index:actor.recovery_index+1]*actor.recovery_scale+actor.recovery_offset)>.5
        probing=(contact|(gate>.1)|recovery)&(request.abs()>.05)
        scale=torch.where(probing,8.,1.)
        return self.action_dist.proba_distribution(actor(latent_pi),self.log_std,latent_pi*scale)


class AdaptiveCommonRecoveryProbePolicy(CommonRecoveryProbePolicy):
    """Train recovery with the installed neutral/fast-motion buffers present."""
    actor_class=AdaptiveContactBalancedActor


class FlightRecoveryHybridPolicy(AdaptiveContactPolicy):
    """Train the exact hybrid actor's air/landing experts without a contact head.

    Deterministic actor layout is V51MovingAdaptiveActor. Exploration uses the
    existing inferred-air/recovery signals, including neutral-command flight.
    """
    actor_class=V51MovingAdaptiveActor

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        from .common_exploration import CommonStateDependentNoise
        if isinstance(self.action_dist,StateDependentNoiseDistribution):
            old=self.action_dist
            distribution=CommonStateDependentNoise(2,full_std=old.full_std,use_expln=old.use_expln,
                squash_output=False,learn_features=old.learn_features,epsilon=old.epsilon,correlation=.95)
            distribution.latent_sde_dim=old.latent_sde_dim;distribution.sample_weights(self.log_std)
            self.action_dist=distribution

    def _get_action_dist_from_latent(self,latent_pi):
        from stable_baselines3.common.distributions import StateDependentNoiseDistribution
        if not isinstance(self.action_dist,StateDependentNoiseDistribution):
            return super()._get_action_dist_from_latent(latent_pi)
        actor=self.action_net
        flight=(latent_pi[...,actor.gate_index:actor.gate_index+1]*actor.gate_scale+actor.gate_offset).clamp(0,1)
        recovery=(latent_pi[...,actor.recovery_index:actor.recovery_index+1]*actor.recovery_scale+actor.recovery_offset)>.5
        scale=torch.where((flight>.1)|recovery,8.,1.)
        return self.action_dist.proba_distribution(actor(latent_pi),self.log_std,latent_pi*scale)


class ManeuverRecoveryActor(MotionIntegralLandingActor):
    """Bounded independent wheel correction from the two most recent IMU frames.

    The historical terrain residual is common-mode only. This small branch can
    change differential torque during a combined turn or asymmetric impact.
    Zero initialization reproduces the source controller exactly.
    """
    maneuver_inputs = 46
    maneuver_scale = .15

    def __init__(self,dimension):
        super().__init__(dimension)
        self.maneuver=nn.Sequential(nn.Linear(self.maneuver_inputs,32),nn.Tanh(),
                                   nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2),nn.Tanh())
        nn.init.zeros_(self.maneuver[4].weight)
        nn.init.zeros_(self.maneuver[4].bias)

    def forward(self,observation):
        base=super().forward(observation)
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        moving=(requested.abs()>1e-5).to(observation.dtype)
        return (base+(1-gate)*moving*self.maneuver_scale*self.maneuver(observation[...,-self.maneuver_inputs:])).clamp(-1,1)


class ManeuverRecoveryPolicy(ResidualInertialPolicy):
    actor_class=ManeuverRecoveryActor


class ManeuverLogitRecoveryActor(ManeuverRecoveryActor):
    """Torque correction before saturation, so an impact can release a stalled wheel."""
    maneuver_scale=4.
    maneuver_in_logits=True

    def forward(self,observation):
        gate=(observation[...,self.gate_index:self.gate_index+1]*self.gate_scale+self.gate_offset).clamp(0,1)
        recovery=(observation[...,self.recovery_index:self.recovery_index+1]*self.recovery_scale+self.recovery_offset)>.5
        requested=observation[...,self.motion_index:self.motion_index+1]*self.motion_scale+self.motion_offset
        common=self.residual_correction(observation,recovery)*self.motion_multiplier(requested)
        moving=(requested.abs()>1e-5).to(observation.dtype)
        maneuver=moving*self.maneuver_scale*self.maneuver(observation[...,-self.maneuver_inputs:])
        return (1-gate)*torch.tanh(self.ground(observation)+common+maneuver)+gate*torch.tanh(self.flight(observation)+maneuver)


class ManeuverLogitRecoveryPolicy(ResidualInertialPolicy):
    actor_class=ManeuverLogitRecoveryActor
