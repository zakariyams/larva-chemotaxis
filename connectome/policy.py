"""Connectome-constrained actor for Stable-Baselines3 PPO.

Only the actor differs between agents; the critic is the same 64x64 Tanh MLP as
the MLP baseline, and the shared log-odor sensory stage feeds both.

Actor dynamics (no memory between environment steps):
    u      = ORN drive: gain_i * log_odor(side of i) + bias_i on ORN nodes, 0 elsewhere
             (with receptor channels: log of ORN i's own receptor channel on its side)
    r_0    = 0
    r_k+1  = softplus(r_k @ W + u + b)        for k = 0 .. settle_steps-1
    latent = norm(r_K[readout])               -> SB3 action_net (linear) -> 3 action logits

W exists only on the graph's edges. For neurons with a known sign, an edge's
weight is sign * exp(theta) (Dale's law: it can grow or shrink but never flip);
for neurons with an unknown sign the weight is unconstrained. Edge weights start
at each edge's share of its target's synaptic input, so every neuron's input
weights initially sum to one. Activity is reset every step, so the network has
no memory, matching the memoryless MLP baseline.

Readout normalization (``readout_norm``, on for new runs): ``norm`` standardizes
the 70 readout PNs of each sample to zero mean and unit variance, with no
learned parameters. Without it the policy could not learn to steer: the PNs do
carry the left/right signal, but it was ~20x smaller than in the MLP's hidden
layer, while overall odor strength (distance), shared by all PNs, was ~100x
larger. Removing the shared component and rescaling leaves the pattern across
PNs, which carries both bearing (left vs right PNs) and odor identity (which
glomeruli respond). It plays the role of the antennal lobe's divisive gain
control of PN output (Olsen, Bhandawat & Wilson 2010) and is applied identically
to the biological and shuffled graphs, after the circuit, so wiring remains the
only difference. Checkpoints saved before it existed load with it off.

Softplus keeps firing rates non-negative without permanently silent units: with
ReLU, 20 of the 70 readout PNs of the biological graph were silent across the
default arena at initialisation and could never learn. Input gain 1 and bias 8
keep ORN drive positive for log-odor values down to about -8 (14 units away at
the default decay); both are learned per ORN.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class ConnectomeNet(nn.Module):
    def __init__(self, graph, settle_steps: int = 4, input_gain: float = 1.0, input_bias: float = 8.0,
                 readout_norm: bool = False):
        super().__init__()
        self.n, self.settle_steps, self.readout_norm = graph.n, int(settle_steps), bool(readout_norm)
        magnitudes = graph.init_magnitudes()
        signs = graph.signs[graph.pre]
        known = signs != 0
        self.register_buffer("pre", torch.as_tensor(graph.pre, dtype=torch.long))
        self.register_buffer("post", torch.as_tensor(graph.post, dtype=torch.long))
        self.register_buffer("edge_sign", torch.as_tensor(np.where(known, signs, 1), dtype=torch.float32))
        self.register_buffer("known", torch.as_tensor(known))
        self.register_buffer("readout", torch.as_tensor(graph.readout, dtype=torch.long))
        self.register_buffer("orn_left", torch.as_tensor(graph.orn_left, dtype=torch.long))
        self.register_buffer("orn_right", torch.as_tensor(graph.orn_right, dtype=torch.long))
        # theta: log-magnitude for known-sign edges, raw weight for unknown-sign edges.
        init = np.where(known, np.log(magnitudes), magnitudes)
        self.theta = nn.Parameter(torch.as_tensor(init, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.n))
        orns = len(graph.orn_left) + len(graph.orn_right)
        self.orn_gain = nn.Parameter(torch.full((orns,), float(input_gain)))
        self.orn_bias = nn.Parameter(torch.full((orns,), float(input_bias)))
        self.latent_dim = len(graph.readout)

    def edge_weights(self) -> torch.Tensor:
        return torch.where(self.known, self.edge_sign * torch.exp(self.theta), self.theta)

    def weight_matrix(self) -> torch.Tensor:
        W = torch.zeros(self.n, self.n, device=self.theta.device, dtype=self.theta.dtype)
        return W.index_put((self.pre, self.post), self.edge_weights())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (batch, 2) = [log odor left, log odor right], or (batch, 2R) receptor
        channels [left r=0..R-1, right r=0..R-1] with channel r driving the ORN of receptor r."""
        batch = features.shape[0]
        orn_idx = torch.cat([self.orn_left, self.orn_right])
        if features.shape[1] == 2:
            side_input = torch.cat([features[:, :1].expand(-1, len(self.orn_left)),
                                    features[:, 1:2].expand(-1, len(self.orn_right))], dim=1)
        else:
            side_input = features   # already in orn_left then orn_right order
        drive = torch.zeros(batch, self.n, device=features.device, dtype=features.dtype)
        drive[:, orn_idx] = self.orn_gain * side_input + self.orn_bias
        W = self.weight_matrix()
        rate = torch.zeros_like(drive)
        for _ in range(self.settle_steps):
            rate = nn.functional.softplus(rate @ W + drive + self.bias)
        latent = rate[:, self.readout]
        if self.readout_norm:
            latent = nn.functional.layer_norm(latent, (self.latent_dim,))
        return latent


class ConnectomeActorCritic(nn.Module):
    """SB3 mlp_extractor replacement: connectome actor, standard MLP critic."""

    def __init__(self, feature_dim: int, graph, settle_steps: int, readout_norm: bool = False):
        super().__init__()
        channels = len(graph.orn_left) + len(graph.orn_right)
        if feature_dim not in (2, channels) or len(graph.orn_left) != len(graph.orn_right):
            raise ValueError(f"Connectome agents expect two odor features (left, right) or one per ORN "
                             f"({channels}); got {feature_dim}.")
        self.policy_net = ConnectomeNet(graph, settle_steps, readout_norm=readout_norm)
        self.value_net = nn.Sequential(nn.Linear(feature_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.latent_dim_pi = self.policy_net.latent_dim
        self.latent_dim_vf = 64

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features):
        return self.policy_net(features)

    def forward_critic(self, features):
        return self.value_net(features)


class ConnectomePolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *, graph, settle_steps: int = 4,
                 readout_norm: bool = False, **kwargs):
        # readout_norm defaults to False so checkpoints saved before it existed keep their behavior;
        # new runs pass TrainingConfig.readout_norm (True by default).
        self.graph = graph
        self.settle_steps = settle_steps
        self.readout_norm = readout_norm
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = ConnectomeActorCritic(self.features_dim, self.graph, self.settle_steps,
                                                   readout_norm=self.readout_norm)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(graph=self.graph, settle_steps=self.settle_steps, readout_norm=self.readout_norm)
        return data
