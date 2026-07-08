"""
lob_feature_extractor.py — Custom NN Feature Extractor for LOB data (V3).

V3 changes from V2:
- Critic dropout moved BETWEEN hidden layers, not after the last one (was
  dropping out the signal immediately before the V(s) projection — too lossy).
- Smaller default critic dropout (0.20 vs 0.30) — the value function is the
  bottleneck for PPO under gamma=1; over-regularizing it cripples the advantage.
- Cleaner separation: features_extractor handles 61-d obs → 128-d shared,
  LOBMlpExtractor handles 128 → 128-d pi/vf with asymmetric regularization.

Mathematical context:
- BatchNorm depends on batch statistics; PPO rollouts collect transitions one
  at a time (effectively batch_size=1 per step), making BN unstable. LayerNorm
  normalizes per-sample over features and is well-defined.
- Asymmetric dropout follows the intuition that overestimation bias in V(s)
  produces poor advantage estimates (cf. van Hasselt 2010, Double-Q rationale);
  applying more regularization on the critic than the actor mitigates this.
"""
import gymnasium as gym
import torch
import torch.nn as nn
from typing import List, Optional
from functools import partial

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy


class LOBFeatureExtractor(BaseFeaturesExtractor):
    """
    Shared 61 → 256 → features_dim extractor with LayerNorm + dropout.

    The first Linear layer's weight matrix [256, 61] maps directly from the
    named input features, enabling per-feature L2-norm inspection in W&B.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 128,
        dropout_rate: float = 0.10,
    ):
        super().__init__(observation_space, features_dim)
        input_dim = observation_space.shape[0]

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
            # NO trailing dropout — the next module (MlpExtractor) decides
            # actor vs critic regularization independently.
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class LOBMlpExtractor(nn.Module):
    """
    Custom MLP extractor with asymmetric dropout between actor and critic.

    Architecture per head (with hidden_dim from net_arch):
        feature_dim → Linear → LayerNorm → ReLU → Dropout → Linear → LayerNorm → ReLU
                                                                                  ^
                                                                  NO dropout before
                                                                  the output (SB3
                                                                  adds the final
                                                                  policy/value linear
                                                                  layer downstream)

    The CRITIC has heavier dropout placed BETWEEN hidden layers, so the final
    representation that gets projected to V(s) is dropout-free. This was the
    bug in V2 where Dropout(0.3) sat right before the value head's linear
    projection, dropping ~30% of the value signal at inference (in training mode).
    """

    def __init__(
        self,
        feature_dim: int,
        net_arch_pi: Optional[List[int]] = None,
        net_arch_vf: Optional[List[int]] = None,
        dropout_actor: float = 0.10,
        dropout_critic: float = 0.20,
    ):
        super().__init__()
        if net_arch_pi is None:
            net_arch_pi = [128, 128]
        if net_arch_vf is None:
            net_arch_vf = [128, 128]

        self.policy_net = self._build_head(feature_dim, net_arch_pi, dropout_actor)
        self.value_net = self._build_head(feature_dim, net_arch_vf, dropout_critic)
        self.latent_dim_pi = net_arch_pi[-1]
        self.latent_dim_vf = net_arch_vf[-1]

    @staticmethod
    def _build_head(
        in_dim: int, hidden_dims: List[int], dropout_p: float
    ) -> nn.Sequential:
        """
        Build [Linear, LN, ReLU, Dropout] × (k-1) blocks then a final
        [Linear, LN, ReLU] (NO trailing dropout — keeps the output clean).
        """
        layers: List[nn.Module] = []
        last = in_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(last, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if i < len(hidden_dims) - 1:  # dropout only between hidden layers
                layers.append(nn.Dropout(p=dropout_p))
            last = h
        return nn.Sequential(*layers)

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class LOBActorCriticPolicy(ActorCriticPolicy):
    """
    Custom ActorCriticPolicy that injects LOBMlpExtractor.

    Compatible with both Box and Discrete action spaces (SB3 handles the head).
    For V3 we use Discrete(11), so SB3 will append a Linear(latent_dim_pi, 11)
    + Categorical distribution.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        dropout_actor: float = 0.10,
        dropout_critic: float = 0.20,
        net_arch_pi: Optional[List[int]] = None,
        net_arch_vf: Optional[List[int]] = None,
        **kwargs,
    ):
        self._dropout_actor = dropout_actor
        self._dropout_critic = dropout_critic
        self._net_arch_pi = net_arch_pi or [128, 128]
        self._net_arch_vf = net_arch_vf or [128, 128]
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = LOBMlpExtractor(
            feature_dim=self.features_dim,
            net_arch_pi=self._net_arch_pi,
            net_arch_vf=self._net_arch_vf,
            dropout_actor=self._dropout_actor,
            dropout_critic=self._dropout_critic,
        )


def build_policy_kwargs(
    features_dim: int = 128,
    dropout_actor: float = 0.10,
    dropout_critic: float = 0.20,
    net_arch_pi: Optional[List[int]] = None,
    net_arch_vf: Optional[List[int]] = None,
    weight_decay: float = 1e-4,
) -> dict:
    """
    Wire up LOBActorCriticPolicy with the shared feature extractor and AdamW.
    """
    return dict(
        features_extractor_class=LOBFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=features_dim,
            dropout_rate=min(dropout_actor, dropout_critic),
        ),
        dropout_actor=dropout_actor,
        dropout_critic=dropout_critic,
        net_arch_pi=net_arch_pi or [128, 128],
        net_arch_vf=net_arch_vf or [128, 128],
        optimizer_class=torch.optim.AdamW,
        optimizer_kwargs=dict(weight_decay=weight_decay, eps=1e-5),
        ortho_init=True,
    )
