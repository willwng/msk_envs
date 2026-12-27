import torch
from torch import nn

from .mlp import hidden_layers


class DistributionalQNetwork(nn.Module):
    def __init__(self, n_obs, n_act, num_atoms, hidden_dim, use_layer_norm, device):
        super().__init__()
        widths = (hidden_dim, hidden_dim // 2, hidden_dim // 4)
        self.net = nn.Sequential(*hidden_layers(n_obs + n_act, widths[:2], use_layer_norm, device=device))
        self.fc_head = nn.Sequential(
            *hidden_layers(widths[1], widths[2:], use_layer_norm, device=device),
            nn.Linear(widths[2], num_atoms, device=device),
        )

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.fc_head(self.net(torch.cat((obs, actions), dim=-1)))


class DistributionalCritic(nn.Module):
    def __init__(
            self,
            n_obs: int,
            n_act: int,
            num_atoms: int,
            v_min: float,
            v_max: float,
            hidden_dim: int,
            use_layer_norm: bool,
            device: torch.device,
            num_q_networks: int = 2,
    ):
        super().__init__()

        if num_q_networks < 1:
            raise ValueError("Expected at least one Q network")
        if num_atoms < 2 or v_min >= v_max:
            raise ValueError("Expected at least two atoms and v_min < v_max")
        self.v_min = v_min
        self.v_max = v_max
        self.num_atoms = num_atoms
        self.qnets = nn.ModuleList(
            DistributionalQNetwork(n_obs, n_act, num_atoms, hidden_dim, use_layer_norm, device)
            for _ in range(num_q_networks)
        )
        self.register_buffer("q_support", torch.linspace(v_min, v_max, num_atoms, device=device))

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return torch.stack([net(obs, actions) for net in self.qnets])

    def projection(
            self,
            obs: torch.Tensor,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            bootstrap: torch.Tensor,
            discount: torch.Tensor,
    ) -> torch.Tensor:
        """ Project the Bellman targets onto the shared support of the Q networks. """
        target = rewards[:, None] + bootstrap[:, None] * discount[:, None] * self.q_support
        spacing = (self.v_max - self.v_min) / (self.num_atoms - 1)
        position = ((target - self.v_min) / spacing).clamp(0, self.num_atoms - 1)
        upper = position.ceil().long().clamp_min(1)
        lower = upper - 1
        probs = self(obs, actions).softmax(dim=-1, dtype=position.dtype)
        projected = torch.zeros_like(probs)
        projected.scatter_add_(-1, lower.expand_as(probs), probs * (upper - position))
        projected.scatter_add_(-1, upper.expand_as(probs), probs * (position - lower))
        return projected

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        return (probs * self.q_support).sum(dim=-1)

    def q_value(self, obs: torch.Tensor, actions: torch.Tensor, use_cdq: bool) -> torch.Tensor:
        values = self.get_value(self(obs, actions).softmax(dim=-1))
        return values.amin(dim=0) if use_cdq else values.mean(dim=0)
