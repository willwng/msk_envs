import torch
import torch.distributed as dist
import torch.nn as nn


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, device, eps=1e-2, until=None):
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(shape, device=device).unsqueeze(0))
        self.register_buffer("_var", torch.ones_like(self._mean))
        self.register_buffer("_std", torch.ones_like(self._mean))
        self.register_buffer("count", torch.zeros((), dtype=torch.long, device=device))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    @torch.no_grad()
    def forward(
            self, x: torch.Tensor, center: bool = True, update: bool = True
    ) -> torch.Tensor:
        if x.shape[1:] != self._mean.shape[1:]:
            raise ValueError(
                f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}"
            )

        if self.training and update:
            self.update(x)
        return self.normalize(x, center)

    def normalize(self, x, center=True):
        """ Apply frozen statistics while keeping gradients through the input. """
        return (x - self._mean if center else x) / (self._std + self.eps)

    def _batch_stats(self, x):
        size = x.shape[0]
        if not (dist.is_available() and dist.is_initialized()):
            return size, x.mean(dim=0, keepdim=True), x.var(dim=0, keepdim=True, unbiased=False)

        size *= dist.get_world_size()
        shifted = x - self._mean
        sums = torch.stack((shifted.sum(0), shifted.square().sum(0)))
        dist.all_reduce(sums)
        mean = sums[0] / size
        return size, self._mean + mean, sums[1] / size - mean.square()

    @torch.no_grad()
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return

        size, mean, var = self._batch_stats(x)
        count = self.count + size
        delta = mean - self._mean
        self._mean.add_(delta * (size / count))
        m2 = self._var * self.count + var * size + delta.square() * (self.count * size / count)
        self._var.copy_((m2 / count).clamp_min_(0))
        self._std.copy_(self._var.sqrt())
        self.count.copy_(count)

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean


class RewardNormalizer(nn.Module):
    def __init__(
            self,
            gamma: float,
            device: torch.device,
            g_max: float = 10.0,
            epsilon: float = 1e-8,
    ):
        super().__init__()
        self.register_buffer("G", torch.zeros(1, device=device))
        self.register_buffer("G_r_max", torch.zeros(1, device=device))
        self.G_rms = EmpiricalNormalization(shape=1, device=device)
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon

    @torch.no_grad()
    def update_stats(self, rewards: torch.Tensor, dones: torch.Tensor):
        # dones refers to the previous transition, before this reward.
        self.G = self.gamma * (1 - dones) * self.G + rewards
        self.G_rms.update(self.G.view(-1, 1))

        local_max = torch.max(torch.abs(self.G))

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        self.G_r_max = torch.maximum(self.G_r_max, local_max)

    def forward(self, rewards: torch.Tensor) -> torch.Tensor:
        scale = torch.maximum(self.G_rms.std[0] + self.epsilon, self.G_r_max / self.g_max)
        return rewards / scale

    def stats_state_dict(self) -> dict:
        """ State to checkpoint: the return statistics, without the per-env running return G (restarts with the envs) """
        return {k: v for k, v in self.state_dict().items() if k != "G"}

    def load_stats_state_dict(self, state: dict) -> None:
        """ Restore the return statistics from stats_state_dict, restarting the running return G at 0 """
        self.load_state_dict({**state, "G": torch.zeros(1, device=self.G.device)})
