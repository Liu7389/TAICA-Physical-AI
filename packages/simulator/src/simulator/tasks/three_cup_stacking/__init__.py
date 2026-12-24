import gymnasium as gym


gym.register(
    id="HCIS-ThreeCupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.three_cup_stacking_env_cfg:ThreeCupStackingEnvCfg",
    },
)
