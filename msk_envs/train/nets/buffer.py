import torch
import torch.nn as nn

from tensordict import TensorDict
from typing import Callable


class SimpleReplayBuffer(nn.Module):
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
        super().__init__()

        self.n_env = n_env
        self.buffer_size = buffer_size
        self.n_obs = n_obs
        self.n_act = n_act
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
    def extend(self, tensor_dict: TensorDict):
        observations = tensor_dict["observations"]
        actions = tensor_dict["actions"]
        rewards = tensor_dict["next"]["rewards"]
        dones = tensor_dict["next"]["dones"]
        truncations = tensor_dict["next"]["truncations"]
        next_observations = tensor_dict["next"]["observations"]

        ptr = self.ptr % self.buffer_size
        self.observations[:, ptr] = observations
        self.actions[:, ptr] = actions
        self.rewards[:, ptr] = rewards
        self.dones[:, ptr] = dones
        self.truncations[:, ptr] = truncations
        self.next_observations[:, ptr] = next_observations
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


def collect_experience(
        rb: SimpleReplayBuffer,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncations: torch.Tensor,
        info: dict,
):
    dones = (terminated + truncations).bool()

    # Compute 'true' next_obs for saving
    true_next_obs = torch.where(dones[:, None] > 0, info["final_observation"], next_obs)

    transition = TensorDict(
        {
            "observations": obs,
            "actions": torch.as_tensor(actions, device=rb.device, dtype=torch.float),
            "next": {
                "observations": true_next_obs,
                "rewards": torch.as_tensor(rewards, device=rb.device, dtype=torch.float),
                "truncations": (truncations.bool() & ~terminated.bool()).long(),
                "dones": dones.long(),
            },
        },
        batch_size=(rb.n_env,),
        device=rb.device,
    )
    rb.extend(transition)
    return


def sample_and_prepare_batches(
        rb: SimpleReplayBuffer,
        obs_normalizer: Callable,
        num_updates: int,
        target_batch_size: int
) -> list[TensorDict]:
    """
    Sample a large batch once and split it into smaller batches for each update.
    This reduces sampling overhead by `num_updates` and normalization overhead by `num_updates`.
    """
    large_data = rb.sample(target_batch_size, num_updates)
    large_data["observations"] = obs_normalizer(large_data["observations"])
    large_data["next"]["observations"] = obs_normalizer(large_data["next"]["observations"])
    return list(large_data.split(target_batch_size * rb.n_env))
