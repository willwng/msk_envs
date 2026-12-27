from collections.abc import Callable

import torch
from tensordict import TensorDict


class SimpleReplayBuffer:
    def __init__(
            self,
            n_env: int,
            buffer_size: int,
            n_obs: int,
            n_act: int,
            n_steps: int,
            gamma: float,
            device: torch.device
    ):
        self.n_env = n_env
        self.buffer_size = buffer_size
        self.gamma = gamma
        if n_steps < 1:
            raise ValueError("n_steps must be positive")
        self.n_steps = n_steps
        self.device = device

        self.observations = torch.zeros((n_env, buffer_size, n_obs), device=device, dtype=torch.float)
        self.actions = torch.zeros((n_env, buffer_size, n_act), device=device, dtype=torch.float)
        self.rewards = torch.zeros((n_env, buffer_size), device=device, dtype=torch.float)
        self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.truncations = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.next_observations = torch.zeros((n_env, buffer_size, n_obs), device=device, dtype=torch.float)
        self.ptr = 0
        self._offsets = torch.arange(n_env, device=device).view(1, -1, 1) * buffer_size

    @torch.no_grad()
    def add(self, obs, actions, next_obs, rewards, terminated, truncations, info):
        terminated, truncations = terminated.bool(), truncations.bool()
        dones = terminated | truncations
        slot = self.ptr % self.buffer_size
        self.observations[:, slot] = obs
        self.actions[:, slot] = actions
        self.rewards[:, slot] = rewards
        self.dones[:, slot] = dones
        self.truncations[:, slot] = truncations & ~terminated
        self.next_observations[:, slot] = torch.where(dones[:, None], info["final_observation"], next_obs)
        self.ptr += 1

    @torch.no_grad()
    def sample(self, batch_size: int, num_updates: int = 1):
        """Draw batch_size samples per world per update, in [update, world, sample] order."""
        size = min(self.ptr, self.buffer_size)
        if not size:
            raise ValueError("Cannot sample an empty replay buffer")
        horizon = min(size, self.n_steps)
        starts = size if self.ptr >= self.buffer_size else size - horizon + 1
        slots = torch.randint(starts, (num_updates, self.n_env, batch_size), device=self.device)
        indices = (slots + self._offsets).flatten()

        def gather(field, idx):
            return field.flatten(0, 1).index_select(0, idx)

        if horizon == 1:
            last = indices
            rewards = gather(self.rewards, indices)
            lengths = torch.ones_like(indices)
        else:
            # Stop at the first episode boundary or the newest written transition.
            # Crossing the write head would append stale rewards from the oldest slots.
            steps = torch.arange(horizon, device=self.device)
            sequence = (slots.unsqueeze(-1) + steps) % self.buffer_size
            stop = sequence == (self.ptr - 1) % self.buffer_size
            sequence = (sequence + self._offsets.unsqueeze(-1)).view(-1, horizon)
            stop = stop.view_as(sequence) | self.dones.view(-1)[sequence].bool()
            stop |= self.truncations.view(-1)[sequence].bool()
            stop[:, -1] = True
            end = stop.int().argmax(dim=1)
            lengths = end + 1
            last = sequence.gather(1, end[:, None]).flatten()
            discounted = self.rewards.view(-1)[sequence] * (self.gamma ** steps)
            rewards = discounted.masked_fill(steps > end[:, None], 0).sum(dim=1)

        return TensorDict({
            "observations": gather(self.observations, indices),
            "actions": gather(self.actions, indices),
            "next": {
                "observations": gather(self.next_observations, last),
                "rewards": rewards,
                "dones": gather(self.dones, last),
                "truncations": gather(self.truncations, last),
                "effective_n_steps": lengths,
            },
        }, batch_size=[indices.numel()])

    def batches(self, batch_size: int, num_updates: int, normalize: Callable):
        data = self.sample(batch_size, num_updates)
        data["observations"] = normalize(data["observations"])
        data["next"]["observations"] = normalize(data["next"]["observations"])
        return data.split(batch_size * self.n_env)
