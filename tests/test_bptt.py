import pytest
import torch

pytest.importorskip("bolt.differentiable")
import warp as wp

from msk_envs.train.bptt import SprintRollout, make_actor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.fixture
def sprint():
    torch.manual_seed(42)
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        yield SprintRollout.create(4, torch.device("cuda:0"))


def test_native_sprint_parity(sprint):
    env = sprint.env
    obs = env.reset()
    state = sprint.sim.state(env.d)
    actor = make_actor(env)
    for _ in range(2):
        action = actor(obs)
        state, reward, done = sprint.step(state, action)
        obs, native_reward, terminated, truncated, info = env.step(action.detach())
        torch.testing.assert_close(done, terminated.bool() | truncated.bool())
        torch.testing.assert_close(reward, native_reward, atol=1e-5, rtol=1e-4)
        # Compare the observation mapping at identical state. Independent adaptive
        # rollouts can choose slightly different substeps, especially in contact.
        assert not done.any()
        native = sprint.sim.state(env.d)
        terms, positions, rotations = sprint.reward_terms(native)
        for key, term in terms.items():
            torch.testing.assert_close(term, info["scaled_rewards"][key], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(env.lane_terminated(positions, rotations), terminated.bool())
        torch.testing.assert_close(sprint.observe(native), info["final_observation"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(state.q, native.q, atol=5e-4, rtol=1e-4)
        torch.testing.assert_close(state.v, native.v, atol=2e-2, rtol=1e-4)


def test_sprint_policy_gradient(sprint):
    actor = make_actor(sprint.env)
    actions = []

    def capture(module, inputs, output):
        output.retain_grad()
        actions.append(output)

    with actor.register_forward_hook(capture):
        loss = -sprint.objective(actor, 3)
    loss.backward()
    assert len(actions) == 3
    for action in actions:
        assert torch.isfinite(action.grad).all() and action.grad.norm() > 0
    assert torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True) > 0


def test_survival_inside_lane_boundaries(sprint):
    from msk_envs.train.bptt import lane_survival
    from msk_envs.geometry import UP_IDX, SIDE_IDX

    env = sprint.env
    positions = torch.zeros_like(env.body_positions)
    rotations = torch.zeros_like(env.body_rotations)
    rotations[..., 3] = 1
    positions[:, env.root_id, UP_IDX] = torch.tensor([1., .625, .59, 1.], device=positions.device)
    positions[3, env.toes_ids[0], SIDE_IDX] = env.lane_width - .025
    positions.requires_grad_()
    weight = lane_survival(env, positions, rotations)
    torch.testing.assert_close(weight, weight.new_tensor([1., .5, 0., .5]), atol=1e-5, rtol=1e-5)
    weight.sum().backward()
    assert positions.grad[1, env.root_id, UP_IDX] > 0
    assert positions.grad[3, env.toes_ids[0], SIDE_IDX] < 0
