"""State machine for ordered three-cup stacking.

The same nine phases move each cup of ``STACK_ORDER`` after the first onto the
cup before it. The arm control (differential IK, gripper-down orientation) is
inherited from the cup-stacking state machine.
"""

from __future__ import annotations

import torch

from simulator.datagen.state_machine.cup_stacking import (
    _GRIPPER_CLOSE,
    _GRIPPER_OPEN,
    CupStackingStateMachine,
    _constant_gripper,
)
from simulator.tasks.three_cup_stacking.mdp import STACK_ORDER, cup_on_cup, stacked_in_order

_LEVEL_HEIGHT = 0.093  # root-to-root height of two stacked cups, measured in simulation

# Hand height above the root of the cup it refers to (m).
_HOVER_Z = 0.15
_GRASP_Z = 0.07
_LIFT_Z = 0.25
_CARRY_Z = 0.23  # above the support cup; a carried cup hangs about 0.16 m below the hand
_PRESS_Z = 0.004  # how far below contact the lowering target is, so that the cup is set down
_RETREAT_Z = 0.25
_MAX_GRIP_OFFSET = 0.03
_MIN_LIFT = 0.05

# A phase listed here goes on past its steps until the hand is this close to its target (m), for at most
# _MAX_EXTRA_STEPS, so that a long way to the cup never turns into a grasp above it.
_ARRIVE = {"hover": 0.03, "approach": 0.006, "transfer": 0.006}
_MAX_EXTRA_STEPS = 150

# Phase -> minimum steps (60 Hz). The hand moves at most about 0.14 m/s.
_PHASES = (
    ("hover", 185),
    ("approach", 70),
    ("grasp", 30),
    ("lift", 85),
    ("raise", 45),
    ("transfer", 120),
    ("lower", 60),
    ("release", 40),
    ("retreat", 50),
)


class ThreeCupStackingStateMachine(CupStackingStateMachine):
    """Scripted policy: blue on pink, then green on blue."""

    MAX_STEPS: int = 2 * (sum(steps for _, steps in _PHASES) + len(_ARRIVE) * _MAX_EXTRA_STEPS)

    def __init__(self) -> None:
        super().__init__()
        self._moves = list(zip(STACK_ORDER[1:], STACK_ORDER))  # (cup, support)
        self._events_dt = [steps for _ in self._moves for _, steps in _PHASES]
        self._phase_start_ee: torch.Tensor | None = None
        self._phase_start_cup: torch.Tensor | None = None
        self._cup_start_z: torch.Tensor | None = None
        self._grip: torch.Tensor | None = None
        self._target_error: float = 0.0
        self._extra_steps: int = 0
        self._trace: list[str] = []

    @property
    def phase(self) -> tuple[int, str]:
        """(move index, phase name)."""
        event = min(self._event, len(self._events_dt) - 1)
        return event // len(_PHASES), _PHASES[event % len(_PHASES)][0]

    def success_mask(self, env) -> torch.Tensor:
        mask = stacked_in_order(env)
        if not bool(mask.all()):
            stages = [f"{cup} on {support}: {int(cup_on_cup(env, cup, support).sum())}/{env.num_envs}" for cup, support in self._moves]
            print(f"[three-cup] ended in move {self.phase[0]} phase '{self.phase[1]}'; " + "; ".join(stages), flush=True)
            print("[three-cup] offsets at phase starts (env 0, m): " + "; ".join(self._trace), flush=True)
        return mask

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        move, phase = self.phase
        cup, support = (env.scene[name].data.root_pos_w.clone() for name in self._moves[move])
        hand = self._ee_pos_w(robot)
        up = torch.tensor([0.0, 0.0, 1.0], device=env.device)

        if self._step_count == 0:
            self._phase_start_ee = hand.clone()
            self._phase_start_cup = cup.clone()
            offset = ", ".join(f"{v:+.3f}" for v in (hand - cup)[0].tolist())
            on_support = ", ".join(f"{v:+.3f}" for v in (cup - support)[0].tolist())
            self._trace.append(f"{move}:{phase} hand-cup ({offset}) cup-support ({on_support})")
            if phase == "hover":
                self._cup_start_z = None
            if phase == "grasp":
                self._cup_start_z = cup[:, 2].clone()
            if phase == "raise":
                if not bool((cup[:, 2] - self._cup_start_z > _MIN_LIFT).any()):
                    # Nothing was lifted in any env: no point in playing the rest.
                    self._episode_done = True
                self._grip = (hand - cup).clone()
                self._grip[:, :2] = self._grip[:, :2].clamp(-_MAX_GRIP_OFFSET, _MAX_GRIP_OFFSET)

        gripper = _GRIPPER_CLOSE
        if phase == "hover":
            # Sideways first, down later, so that the open hand clears a cup it has just released.
            s = min(self._step_count / (0.85 * dict(_PHASES)["hover"]), 1.0)
            along, down = (s, s) if move == 0 else (min(s / 0.7, 1.0), min(max((s - 0.4) / 0.6, 0.0), 1.0))
            goal = cup + _HOVER_Z * up
            target = self._phase_start_ee.clone()
            target[:, :2] += along * (goal - target)[:, :2]
            target[:, 2] += down * (goal - target)[:, 2]
            gripper = _GRIPPER_OPEN
        elif phase == "approach":
            target, gripper = cup + _GRASP_Z * up, _GRIPPER_OPEN
        elif phase == "grasp":
            target = cup + _GRASP_Z * up
        elif phase == "lift":
            target = self._phase_start_cup + _LIFT_Z * up
        elif phase == "raise":
            # Up to carrying height and back to the support's y, away from the wall cabinets.
            target = support + _CARRY_Z * up
            target[:, 0] = self._phase_start_ee[:, 0]
        elif phase == "transfer":
            target = support + _CARRY_Z * up
            target[:, :2] += self._grip[:, :2]
        elif phase == "lower":
            target = support + (_LEVEL_HEIGHT - _PRESS_Z) * up + self._grip
        elif phase == "release":
            target, gripper = self._phase_start_ee, _GRIPPER_OPEN
        else:
            target, gripper = self._phase_start_ee.clone(), _GRIPPER_OPEN
            target[:, 2] = support[:, 2] + _RETREAT_Z

        self._target_error = float(torch.linalg.norm(target - hand, dim=1).max())
        target_quat = self._gripper_down_quat_w(robot, env.num_envs, env.device, robot.data.root_quat_w.dtype)
        return self._joint_position_franka_action(env, target, target_quat, _constant_gripper(env.num_envs, env.device, gripper))

    def advance(self) -> None:
        phase = self.phase[1]
        last_step = self._step_count >= self._events_dt[self._event] - 1 if not self._episode_done else False
        if last_step and self._target_error > _ARRIVE.get(phase, float("inf")) and self._extra_steps < _MAX_EXTRA_STEPS:
            self._extra_steps += 1
            return
        if last_step:
            self._extra_steps = 0
        super().advance()

    def reset(self) -> None:
        super().reset()
        self._target_error, self._extra_steps, self._trace = 0.0, 0, []
        self._phase_start_ee = self._phase_start_cup = self._cup_start_z = self._grip = None
