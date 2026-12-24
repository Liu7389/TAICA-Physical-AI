"""Success check, reset event and progress log of the ordered three-cup stacking task.

The order is part of the task: ``STACK_ORDER`` lists the cups from bottom to
top. The success check is therefore a chain of pairwise checks, each cup on the
one before it, and a tower with two cups exchanged is a failure.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import TerminationTermCfg as DoneTerm

from simulator.utils.domain_randomization import _episode_rng, _rollout_episode_id, reset_objects_apart

STACK_ORDER = ("pink_cup", "blue_cup", "green_cup")
"""Bottom to top."""

XY_TOLERANCE = 0.02
Z_RANGE = (0.08, 0.105)
"""Root-to-root height of a cup standing on another. Measured: about 0.093 m."""
RELEASE_DISTANCE = 0.115
"""Smallest hand-to-top-cup distance that counts as released. The fingertips are 0.103 m from the
``panda_hand`` origin, so at this distance they are above the top cup and cannot hold it."""
MAX_TOP_SPEED = 0.05


def cup_on_cup(env, upper: str, lower: str) -> torch.Tensor:
    """(num_envs,) bool: ``upper`` stands on ``lower``."""
    offset = env.scene[upper].data.root_pos_w - env.scene[lower].data.root_pos_w
    done = torch.all(torch.abs(offset[:, :2]) <= XY_TOLERANCE, dim=1)
    return done & (offset[:, 2] >= Z_RANGE[0]) & (offset[:, 2] <= Z_RANGE[1])


def hand_released(env, name: str) -> torch.Tensor:
    """(num_envs,) bool: the hand has let go of ``name`` and the cup is at rest."""
    robot = env.scene["robot"]
    hand = robot.data.body_pos_w[:, robot.data.body_names.index("panda_hand")]
    cup = env.scene[name].data
    released = torch.linalg.norm(hand - cup.root_pos_w, dim=1) >= RELEASE_DISTANCE
    return released & (torch.linalg.norm(cup.root_lin_vel_w, dim=1) <= MAX_TOP_SPEED)


def stacked_in_order(env, order: tuple[str, ...] = STACK_ORDER) -> torch.Tensor:
    """Success: every cup stands on its predecessor in ``order``, and the top cup is released and at rest."""
    done = hand_released(env, order[-1])
    for lower, upper in zip(order, order[1:]):
        done = done & cup_on_cup(env, upper, lower)
    return done


def reset_cups_and_sides(env, env_ids, pose_ranges, min_distance, max_retries, swap_objects, swap_probability):
    """Randomize the cups like the course tasks, then exchange the two side cups with ``swap_probability``.

    With the sides exchanged at random, a cup's place no longer tells which cup it
    is: the policy has to use the colour to follow the order. In rollout the draw is
    keyed by the counted episode id, so auto-resets restore it.
    """
    reset_objects_apart(env, env_ids, pose_ranges, min_distance, max_retries)
    if not hasattr(env, "_cup_side_rng"):
        env._cup_side_rng = random.Random(f"{env.cfg.seed if env.cfg.seed is not None else 0}:cup_sides")
    swapped = []
    for env_id in env_ids.tolist():
        episode_id = _rollout_episode_id(env, env_id)
        rng = env._cup_side_rng if episode_id is None else _episode_rng(env, "cup_sides", episode_id)
        if rng.random() < swap_probability:
            swapped.append(env_id)
    if not swapped:
        return
    ids = torch.tensor(swapped, device=env.device, dtype=env_ids.dtype)
    first, second = (env.scene[name] for name in swap_objects)
    pose_first, pose_second = first.data.root_pose_w[ids].clone(), second.data.root_pose_w[ids].clone()
    first.write_root_pose_to_sim(pose_second, env_ids=ids)
    second.write_root_pose_to_sim(pose_first, env_ids=ids)


def randomize_cups_and_sides(pose_ranges, min_distance, swap_objects, swap_probability=0.5, max_retries=20) -> EventTerm:
    return EventTerm(
        func=reset_cups_and_sides,
        mode="reset",
        params={
            "pose_ranges": pose_ranges,
            "min_distance": min_distance,
            "max_retries": max_retries,
            "swap_objects": swap_objects,
            "swap_probability": swap_probability,
        },
    )


class StackProgress(ManagerTermBase):
    """Never ends an episode; logs how far each one got, for failure analysis.

    One JSON line per finished episode: the counted episode id and the first step
    of each milestone (null when not reached). ``wrong_order`` is any pair of cups
    stacked against the order.
    """

    LIFT_HEIGHT = 0.05

    def __init__(self, cfg: DoneTerm, env):
        super().__init__(cfg, env)
        order = STACK_ORDER
        self._pairs = {f"{upper}_on_{lower}": (upper, lower) for lower, upper in zip(order, order[1:])}
        self._wrong = [(a, b) for a in order for b in order if a != b and (a, b) not in self._pairs.values()]
        self._names = [f"{name}_lifted" for name in order[1:]] + list(self._pairs) + ["wrong_order", "success"]
        self._first = {name: torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device) for name in self._names}
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._ids = [None] * env.num_envs
        self._path = Path(cfg.params["path"])
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _mark(self, name: str, reached: torch.Tensor) -> None:
        first = self._first[name]
        first[reached & (first < 0)] = self._steps[reached & (first < 0)]

    def __call__(self, env, path: str) -> torch.Tensor:
        self._steps += 1
        self._ids = list(getattr(env, "_rollout_episode_ids", [None] * env.num_envs))
        base = env.scene[STACK_ORDER[0]].data.root_pos_w[:, 2]
        for name in STACK_ORDER[1:]:
            # The cups are dropped onto the counter at the start; skip that half second.
            up = env.scene[name].data.root_pos_w[:, 2] > base + self.LIFT_HEIGHT
            self._mark(f"{name}_lifted", up & (self._steps > 30))
        for name, (upper, lower) in self._pairs.items():
            self._mark(name, cup_on_cup(env, upper, lower))
        wrong = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for upper, lower in self._wrong:
            wrong |= cup_on_cup(env, upper, lower)
        self._mark("wrong_order", wrong)
        self._mark("success", stacked_in_order(env))
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None) -> None:
        ids = range(self.num_envs) if env_ids is None or isinstance(env_ids, slice) else [int(i) for i in env_ids]
        with self._path.open("a") as file:
            for i in ids:
                steps = int(self._steps[i])
                if steps > 1:
                    record = {"episode": self._ids[i], "steps": steps}
                    record.update({n: (int(v[i]) if int(v[i]) >= 0 else None) for n, v in self._first.items()})
                    file.write(json.dumps(record) + "\n")
                self._steps[i] = 0
                for value in self._first.values():
                    value[i] = -1
