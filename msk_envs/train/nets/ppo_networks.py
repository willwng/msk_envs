import math

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def build_mlp(
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        activation: str = "SiLU",
        use_layer_norm: bool = True,
        output_gain: float = 0.01,
        device: torch.device = None,
) -> nn.Sequential:
    """
    MLP of Linear -> (LayerNorm) -> activation blocks and a linear output. Weights are orthogonally initialized
    (gain sqrt(2) for hidden layers, [output_gain] for the output) with zero biases.
    """
    act_cls = getattr(nn, activation)
    layers: list[nn.Module] = []
    dims = [input_dim, *hidden_dims]
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        linear = nn.Linear(d_in, d_out, device=device)
        nn.init.orthogonal_(linear.weight, gain=np.sqrt(2.0))
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if use_layer_norm:
            layers.append(nn.LayerNorm(d_out, device=device))
        layers.append(act_cls())

    output = nn.Linear(dims[-1], output_dim, device=device)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


def _forward_mlp(net: nn.Sequential, obs: torch.Tensor, bf16: bool) -> torch.Tensor:
    if not bf16 or not obs.is_cuda:
        return net(obs)
    # Keep the output head and Gaussian probability calculations in FP32.
    x = obs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, layer in enumerate(net):
            if i == len(net) - 1:
                break
            x = layer(x)
    return net[-1](x.float())


class PPOActor(nn.Module):
    """ Gaussian policy with a state-independent log std (actions are not squashed) """

    def __init__(
            self,
            n_obs: int,
            n_act: int,
            hidden_dims: list[int],
            init_std: float,
            learnable_std: bool = True,
            activation: str = "SiLU",
            use_layer_norm: bool = True,
            device: torch.device = None,
            init_action_bias: float | torch.Tensor = 0.0,
            bf16: bool = False,
    ):
        super().__init__()
        self.bf16 = bf16
        self.actor = build_mlp(n_obs, hidden_dims, n_act, activation, use_layer_norm, output_gain=0.01, device=device)
        # Initial mean action, one value or one per action (e.g. -0.8 starts muscles near rest: excitation
        # (a + 1) / 2 = 0.1)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.as_tensor(init_action_bias, dtype=torch.float32))
        log_std = torch.full((n_act,), math.log(init_std), device=device)
        if learnable_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """ Deterministic action (distribution mean) """
        return _forward_mlp(self.actor, obs, self.bf16)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self(obs)
        return Normal(mean, self.log_std.exp().expand_as(mean), validate_args=not mean.is_cuda)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ Sample an action; returns (action, log_prob, mean, std) """
        dist = self.distribution(obs)
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), dist.mean, dist.stddev

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """ Re-evaluate stored actions; returns (log_prob, entropy, mean, std) """
        dist = self.distribution(obs)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), dist.mean, dist.stddev

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        """ Sampled action, as used for evaluation """
        return self.act(obs)[0]


class PPOCritic(nn.Module):
    """ State-value function V(s) """

    def __init__(
            self,
            n_obs: int,
            hidden_dims: list[int],
            activation: str = "SiLU",
            use_layer_norm: bool = True,
            device: torch.device = None,
            bf16: bool = False,
    ):
        super().__init__()
        self.bf16 = bf16
        self.critic = build_mlp(n_obs, hidden_dims, 1, activation, use_layer_norm, output_gain=0.01, device=device)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return _forward_mlp(self.critic, obs, self.bf16).squeeze(-1)
