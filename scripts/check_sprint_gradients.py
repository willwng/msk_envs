"""Compare sprint reward sensitivity at matched physical times with fixed controls."""
import argparse
import gc
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_map
import warp as wp

from bolt import differentiable as db
from msk_envs.train.bptt import SprintRollout


def isolate_contact(sim, mask):
    """Vary the pullback on one recorded trajectory, including inside a captured CUDA graph."""
    evaluate = sim.contacts.forces.evaluate
    stop_force, stop_damping = mask.unbind()

    def instrument(*args):
        force, update, damping = evaluate(*args)
        if force.requires_grad:
            force.register_hook(lambda g: g.masked_fill(stop_force, 0.))
        if damping is not None and damping.requires_grad:
            damping.register_hook(lambda g: g.masked_fill(stop_damping, 0.))
        return force, update, damping

    return patch.object(sim.contacts.forces, "evaluate", instrument)


def check(rollout, initial, hz, implicit, args):
    env = rollout.env
    model = replace(env.m, opt=replace(env.m.opt, linearly_implicit_fibers=implicit))
    if args.min_transition is not None:
        model = replace(model, geom_transition_velocity=wp.clone(model.geom_transition_velocity))
        wp.to_torch(model.geom_transition_velocity).clamp_min_(args.min_transition)
    n = initial.q.shape[0]
    rollout.sim = db.Simulator(model, n)
    env.delta_t = 1 / hz
    state = initial
    action = torch.zeros(n, env.num_actions(), device=env.device)
    action[:, :env.num_muscles] = -.8
    action.requires_grad_()
    label = f"seed={args.seed} hz={hz} implicit_fibers={implicit}"
    if args.min_transition is not None:
        label += f" min_transition={args.min_transition:g}"
    steps = hz * args.ms // 1000
    # Keep the mask storage fixed across backwards. The captured kernels read it at replay time.
    mask = torch.zeros(2, dtype=torch.bool, device=env.device)
    context = isolate_contact(rollout.sim, mask) if args.world is not None or args.peak else nullcontext()
    with context:
        for step in range(1, steps + 1):
            state, reward, done = rollout.step(state, action)
            if step % (hz // 10):
                continue
            if args.world is None and not args.peak:
                grad, = torch.autograd.grad(reward.sum(), action, retain_graph=step < steps)
                norms = grad.double().norm(dim=1)
                summary = (f"median={norms.median().item():.6g} max={norms.max().item():.6g} "
                           f"world={norms.argmax().item()} done={done.sum().item()}")
            else:
                world = args.world if model.opt.fused else 0
                results = []
                for name, force, damping in (("full", False, False), ("no_contact", True, True),
                                             ("no_wrench", True, False), ("no_damping", False, True)):
                    mask[0].fill_(force)
                    mask[1].fill_(damping)
                    grad, = torch.autograd.grad(reward.sum(), action, retain_graph=True)
                    norms = grad.double().norm(dim=1)
                    if args.peak and name == "full":
                        world = norms.argmax().item()
                    results.append(f"{name}={norms[world].item():.6g}")
                summary = f"world={world if args.peak else args.world} " + " ".join(results)
            print(f"{label} seconds={step/hz:g} {summary}", flush=True)


def main(args):
    rollout = SprintRollout.create(64, torch.device(args.device))
    torch.manual_seed(args.seed)
    rollout.env.reset()
    initial = rollout.sim.state(rollout.env.d)
    if args.world is not None and not rollout.env.m.opt.fused:
        initial = tree_map(lambda x: x[[args.world]], initial)
    for hz in args.hz:
        for mode in args.fibers:
            gc.collect()  # Release old graphs outside CUDA capture.
            check(rollout, initial, hz, mode == "implicit", args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--hz", type=int, nargs="+", choices=(30, 100), default=[30, 100])
    parser.add_argument("--fibers", nargs="+", choices=("implicit", "explicit"), default=["implicit"])
    parser.add_argument("--min-transition", type=float, help="Minimum friction transition speed in m/s")
    parser.add_argument("--ms", type=int, choices=(100, 200), default=200)
    parser.add_argument("--seed", type=int, default=1)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--peak", action="store_true", help="Trace the largest full gradient at each horizon")
    trace.add_argument("--world", type=int, help="Trace contact derivatives for one world (0–63)")
    args = parser.parse_args()
    if args.world is not None and not 0 <= args.world < 64:
        parser.error("world must be between 0 and 63")
    if args.min_transition is not None and not 0 < args.min_transition < float("inf"):
        parser.error("min-transition must be positive and finite")
    wp.set_device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(1)
        main(args)
    else:
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            main(args)
