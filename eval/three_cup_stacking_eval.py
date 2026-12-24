"""Evaluation of ordered three-cup stacking (docs/three_cup_stacking.md).

Same scene, start areas and success check as recording, with the evaluation seed.
Milestones of every episode are appended to outputs/rollout/three_cup_progress.jsonl.
"""

import gymnasium as gym
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.three_cup_stacking import mdp
from simulator.tasks.three_cup_stacking.three_cup_stacking_env_cfg import TerminationsCfg, ThreeCupStackingEnvCfg

configure_seed(42)


@configclass
class EvalTerminationsCfg(TerminationsCfg):
    progress = DoneTerm(func=mdp.StackProgress, params={"path": "outputs/rollout/three_cup_progress.jsonl"})


@configclass
class ThreeCupStackingEvalEnvCfg(ThreeCupStackingEnvCfg):
    terminations: EvalTerminationsCfg = EvalTerminationsCfg()


TASK_ID = "Public-ThreeCupStacking-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ThreeCupStackingEvalEnvCfg"},
)
