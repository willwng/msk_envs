import torch


class RolloutStorage:
    """
    On-policy storage for a single PPO rollout, batched over environments
    All tensors are shaped [num_steps, num_envs, ...]
    """

    def __init__(
            self,
            num_envs: int,
            num_steps: int,
            n_obs: int,
            n_act: int,
            device: torch.device,
    ):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device

        self.observations = torch.zeros(num_steps, num_envs, n_obs, device=device)
        self.actions = torch.zeros(num_steps, num_envs, n_act, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, device=device)
        self.dones = torch.zeros(num_steps, num_envs, device=device)
        self.values = torch.zeros(num_steps, num_envs, device=device)
        self.log_probs = torch.zeros(num_steps, num_envs, device=device)
        self.mus = torch.zeros(num_steps, num_envs, n_act, device=device)
        self.sigmas = torch.zeros(num_steps, num_envs, n_act, device=device)

        self.returns = torch.zeros(num_steps, num_envs, device=device)
        self.advantages = torch.zeros(num_steps, num_envs, device=device)

        self.step = 0

    def add(self, obs, actions, rewards, dones, values, log_probs, mus, sigmas):
        t = self.step
        self.observations[t].copy_(obs)
        self.actions[t].copy_(actions)
        self.rewards[t].copy_(rewards)
        self.dones[t].copy_(dones.float())
        self.values[t].copy_(values)
        self.log_probs[t].copy_(log_probs)
        self.mus[t].copy_(mus)
        self.sigmas[t].copy_(sigmas)
        self.step += 1

    def clear(self):
        self.step = 0

    @torch.no_grad()
    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        """ Generalized Advantage Estimation (truncations treated as done; see the trainer's truncation bootstrap).
        Advantages are normalized once over the whole rollout """
        advantage = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            next_values = last_values if t == self.num_steps - 1 else self.values[t + 1]
            next_not_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * next_not_terminal - self.values[t]
            advantage = delta + gamma * lam * next_not_terminal * advantage
            self.advantages[t] = advantage
        self.returns.copy_(self.advantages + self.values)
        std, mean = torch.std_mean(self.advantages, unbiased=self.advantages.numel() > 1)
        self.advantages.sub_(mean).div_(std + 1e-8)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
        """ Yield flattened minibatches for updates """
        batch_size = self.num_steps * self.num_envs
        if not 1 <= num_mini_batches <= batch_size:
            raise ValueError("Expected between 1 and batch_size minibatches")

        fields = {
            "observations": self.observations,
            "actions": self.actions,
            "values": self.values,
            "returns": self.returns,
            "advantages": self.advantages,
            "old_log_probs": self.log_probs,
            "old_mu": self.mus,
            "old_sigma": self.sigmas,
        }
        flat = {name: tensor.flatten(0, 1) for name, tensor in fields.items()}
        for _ in range(num_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for idx in perm.tensor_split(num_mini_batches):
                yield {name: tensor.index_select(0, idx) for name, tensor in flat.items()}
