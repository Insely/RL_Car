"""Training-only correlated SDE for coordinated two-wheel contact probes.

Sampling and PPO density use the same joint Gaussian. Deterministic inference
and actor export are unchanged. SB3's small variance floor is retained.
"""
import math

import torch
from stable_baselines3.common.distributions import StateDependentNoiseDistribution


class CommonStateDependentNoise(StateDependentNoiseDistribution):
    def __init__(self,*args,correlation=.95,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.action_dim==2 and 0<=correlation<1 and self.bijector is None
        self.correlation=float(correlation)

    def sample_weights(self,log_std,batch_size=1):
        super().sample_weights(log_std,batch_size)
        std=self.get_std(log_std);ratio=std[:,1]/std[:,0].clamp_min(1e-12)
        def correlated(value):
            return torch.stack((value[...,0],self.correlation*value[...,0]*ratio+
                math.sqrt(1-self.correlation**2)*value[...,1]),dim=-1)
        self.exploration_mat=correlated(self.exploration_mat)
        self.exploration_matrices=correlated(self.exploration_matrices)

    def proba_distribution(self,mean_actions,log_std,latent_sde):
        self._latent_sde=latent_sde if self.learn_features else latent_sde.detach()
        std=self.get_std(log_std);square=self._latent_sde.square()
        variance=square@std.square()+self.epsilon
        covariance=self.correlation*(square@(std[:,0]*std[:,1]))
        left=variance[:,0].sqrt();cross=covariance/left
        right=(variance[:,1]-cross.square()).clamp_min(self.epsilon*.1).sqrt()
        zeros=torch.zeros_like(left)
        lower=torch.stack((torch.stack((left,zeros),-1),torch.stack((cross,right),-1)),-2)
        self.distribution=torch.distributions.MultivariateNormal(mean_actions,scale_tril=lower)
        return self

    def log_prob(self,actions):
        return self.distribution.log_prob(actions)

    def entropy(self):
        return self.distribution.entropy()
