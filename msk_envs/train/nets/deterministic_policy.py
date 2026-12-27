import torch
from torch import nn

from .mlp import hidden_layers


class DeterministicPolicy(nn.Module):
    def __init__(
            self,
            n_obs: int,
            n_act: int,
            num_envs: int,
            hidden_dim: int,
            std_min: float,
            std_max: float,
            use_layer_norm: bool = True,
            device: torch.device = None,
    ):
        super().__init__()
        widths = (hidden_dim, hidden_dim // 2, hidden_dim // 4)
        self.net = nn.Sequential(*hidden_layers(n_obs, widths[:2], use_layer_norm, device=device))
        self.fc_head = nn.Sequential(*hidden_layers(widths[1], widths[2:], use_layer_norm, device=device))
        self.fc_mu = nn.Sequential(nn.Linear(widths[2], n_act, device=device), nn.Tanh())
        nn.init.zeros_(self.fc_mu[0].weight)
        nn.init.zeros_(self.fc_mu[0].bias)

        noise_scales = torch.rand(num_envs, 1, device=device) * (std_max - std_min) + std_min
        self.register_buffer("noise_scales", noise_scales)
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.fc_mu(self.fc_head(self.net(obs)))

    def explore(self, obs: torch.Tensor, dones: torch.Tensor | None) -> torch.Tensor:
        if dones is not None and dones.any():
            scales = torch.rand_like(self.noise_scales) * (self.std_max - self.std_min) + self.std_min
            self.noise_scales.copy_(torch.where(dones.view(-1, 1).bool(), scales, self.noise_scales))

        actions = self(obs)
        return actions + torch.randn_like(actions) * self.noise_scales
