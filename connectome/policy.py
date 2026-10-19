"""Connectome actor for Stable-Baselines3 PPO (report section 4.3).

Saved checkpoints refer to ``connectome.policy.ConnectomePolicy`` by this import
path and store its constructor arguments, so neither may change.

Only the actor differs between agents: the critic is the same 64x64 Tanh MLP as
in PPO-MLP, and both read the shared log-odor sensory stage (rl/sensory.py).

Actor dynamics, with no memory between environment steps:

    u      = gain_i * x_i + bias_i on ORN i, 0 on other neurons, where x_i is the
             log-odor reading of ORN i's receptor channel on its side of the head
    r_0    = 0
    r_k+1  = softplus(r_k @ W + u + b)        for k = 0 .. settle_steps-1
    latent = layer_norm(r_K[readout])          -> SB3 action layer (linear) -> 3 action logits

W is non-zero only on the graph's edges. A neuron with a known transmitter keeps
its sign (Dale's law): its outgoing weights are sign * exp(theta), so training can
scale them but never flip them. Edges of neurons with an unknown sign are
unconstrained. Each edge starts at its share of the target neuron's synaptic
input, so every neuron's input weights initially sum to one.

Readout normalization standardizes the 70 projection neurons of each sample to
zero mean and unit variance (no learned parameters). Without it the policy did
not learn to steer: overall odor strength, shared by all PNs, was about 100x
larger than the left/right pattern across them. It plays the role of the
antennal lobe's divisive gain control of PN output (Olsen, Bhandawat & Wilson
2010) and is applied identically to the biological and shuffled graphs, so
wiring remains the only difference between them.

Softplus keeps firing rates non-negative without permanently silent units (with
ReLU, 20 of the 70 PNs were silent at initialization). The initial ORN gain 1 and
bias 8 keep ORN drive positive down to log-odor -8; both are learned per ORN.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class ConnectomeNet(nn.Module):
    """The antennal-lobe circuit as a rate network; returns the readout PN activity."""

    def __init__(self, graph, settle_steps: int = 4, input_gain: float = 1.0, input_bias: float = 8.0,
                 readout_norm: bool = True):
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
        """features: (batch, 42) log-odor channels [left r=0..20, right r=0..20]; channel r of a
        side drives the ORN expressing receptor r on that side (orn_left/orn_right are in that order)."""
        batch = features.shape[0]
        orn_idx = torch.cat([self.orn_left, self.orn_right])
        drive = torch.zeros(batch, self.n, device=features.device, dtype=features.dtype)
        drive[:, orn_idx] = self.orn_gain * features + self.orn_bias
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

    def __init__(self, feature_dim: int, graph, settle_steps: int, readout_norm: bool = True):
        super().__init__()
        channels = len(graph.orn_left) + len(graph.orn_right)
        if feature_dim != channels:
            raise ValueError(f"Connectome agents expect one odor feature per ORN ({channels}); got {feature_dim}.")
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
    """PPO actor-critic policy whose actor is a ``ConnectomeNet`` on ``graph`` (a GraphSpec)."""

    def __init__(self, observation_space, action_space, lr_schedule, *, graph, settle_steps: int = 4,
                 readout_norm: bool = True, **kwargs):
        self.graph = graph
        self.settle_steps = settle_steps
        self.readout_norm = readout_norm
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = ConnectomeActorCritic(self.features_dim, self.graph, self.settle_steps,
                                                   readout_norm=self.readout_norm)

    def _get_constructor_parameters(self):
        # Saved with the checkpoint, so loading rebuilds the same graph without the raw tables.
        data = super()._get_constructor_parameters()
        data.update(graph=self.graph, settle_steps=self.settle_steps, readout_norm=self.readout_norm)
        return data
