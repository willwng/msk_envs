import torch
from torch import nn
from torch.distributions import Normal

from .mlp import hidden_layers


class GaussianPolicy(nn.Module):
    def __init__(
            self,
            n_obs: int,
            n_act: int,
            hidden_dims: tuple[int, ...],
            log_std_max: float,
            log_std_min: float,
            use_tanh: bool = True,
            use_layer_norm: bool = True,
            device: torch.device | str | None = None,
            action_scale: torch.Tensor | None = None,
            action_bias: torch.Tensor | None = None,
            norm_after_activation: bool = False,
            log_std_mode: str = "tanh",
            stable_tanh: bool = False,
            zero_std_head: bool = True,
    ):
        super().__init__()
        if log_std_mode not in ("tanh", "clamp"):
            raise ValueError(f"Unknown log std mode {log_std_mode}")
        self.log_std_mode = log_std_mode
        self.stable_tanh = stable_tanh
        self.log_std_max = log_std_max
        self.log_std_min = log_std_min
        self.use_tanh = use_tanh

        self.net = nn.Sequential(*hidden_layers(n_obs, hidden_dims, use_layer_norm, norm_after_activation, device))
        width = hidden_dims[-1] if hidden_dims else n_obs
        self.fc_mu = nn.Sequential(nn.Linear(width, n_act, device=device))
        self.fc_logstd = nn.Linear(width, n_act, device=device)
        nn.init.zeros_(self.fc_mu[0].weight)
        nn.init.zeros_(self.fc_mu[0].bias)
        if zero_std_head:
            nn.init.zeros_(self.fc_logstd.weight)
            nn.init.zeros_(self.fc_logstd.bias)

        scale = torch.ones(n_act, device=device) if action_scale is None else action_scale.to(device)
        bias = torch.zeros(n_act, device=device) if action_bias is None else action_bias.to(device)
        self.register_buffer("action_scale", scale)
        self.register_buffer("action_bias", bias)

    def _mean_log_std(self, obs):
        x = self.net(obs)
        mean = self.fc_mu(x)
        log_std = self.fc_logstd(x)
        if self.log_std_mode == "clamp":
            log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        else:
            log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(log_std) + 1)

        return mean, log_std

    def _action(self, raw):
        return raw.tanh() * self.action_scale + self.action_bias if self.use_tanh else raw

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self._mean_log_std(obs)
        return self._action(mean), mean, log_std

    def distribution(self, obs):
        mean, log_std = self._mean_log_std(obs)
        return Normal(mean, log_std.exp(), validate_args=not mean.is_cuda)

    def get_actions_and_log_probs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions, log_probs, _ = self.sample_with_std(obs)
        return actions, log_probs

    def sample_with_std(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        raw = dist.rsample()
        action = raw
        if self.use_tanh:
            squashed = raw.tanh()
            action = squashed * self.action_scale + self.action_bias
        log_prob = dist.log_prob(raw)
        if self.use_tanh:
            if self.stable_tanh:
                log_prob -= 2 * (0.6931471805599453 - raw - nn.functional.softplus(-2 * raw))
            else:
                log_prob -= torch.log(1 - squashed.square() + 1e-6)
            log_prob -= torch.log(self.action_scale + 1e-6)
        return action, log_prob.sum(-1), dist.stddev

    @torch.no_grad()
    def explore(self, obs: torch.Tensor, dones: torch.Tensor | None = None, deterministic: bool = False):
        if deterministic:
            return self(obs)[0]
        return self._action(self.distribution(obs).rsample())
