"""Ordered three-cup stacking: pink at the bottom, blue in the middle, green on top.

An original task built on the kitchen scene and the two cups of the cup-stacking
task. The third cup is the blue cup's mesh with a green material.

    HCIS-ThreeCupStacking-SingleArm-v0

Guide: docs/three_cup_stacking.md
"""

import math

import isaaclab.sim as sim_utils

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.kitchen import KITCHEN_CFG, KITCHEN_USD_PATH
from simulator.utils.domain_randomization import choose_object_reference_forms, randomize_light_conditions

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

from . import mdp

KITCHEN_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "kitchen" / "objects"

# Start areas (m, env-local). The side cups start 0.22 m left and right of the base cup: at least 0.16 m
# between any two cups, so that the 0.2 m wide hand fits beside a tower that is already two cups high.
BASE_POS = (9.00, 6.42)
SIDE_OFFSET_X = 0.22
SIDE_Y = 6.46
BASE_JITTER = {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)}
SIDE_JITTER = {"x": (-0.03, 0.03), "y": (-0.05, 0.05), "z": (0.0, 0.0)}
MIN_CUP_DISTANCE = 0.15

# Course default after use_joint_position_actions(): 200 N and damping 10. The fingers then squeeze a 0.1 kg cup
# with about 66 N and snap open undamped, which knocks a tower over on release. 100 is the asset's own damping.
GRIPPER_FORCE = 20.0
GRIPPER_DAMPING = 100.0

LIGHT_INTENSITY = (2500.0, 8000.0)
LIGHT_TEMPERATURE = (3000.0, 6500.0)


def _cup(name: str, asset: str, xy: tuple[float, float], color: tuple[float, float, float] | None = None) -> RigidObjectCfg:
    material = None if color is None else sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5)
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(KITCHEN_OBJECTS_ROOT / asset / f"{asset}.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
            visual_material=material,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*xy, 1.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class ThreeCupStackingSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = KITCHEN_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    pink_cup: RigidObjectCfg = _cup("pink_cup", "PinkCup", BASE_POS)
    blue_cup: RigidObjectCfg = _cup("blue_cup", "BlueCup", (BASE_POS[0] - SIDE_OFFSET_X, SIDE_Y))
    green_cup: RigidObjectCfg = _cup("green_cup", "BlueCup", (BASE_POS[0] + SIDE_OFFSET_X, SIDE_Y), color=(0.03, 0.45, 0.10))


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=mdp.stacked_in_order, params={"order": mdp.STACK_ORDER})


@configclass
class ThreeCupStackingEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: ThreeCupStackingSceneCfg = ThreeCupStackingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = ""  # set from the template
    tracked_object_names: list[str] = ["pink_cup", "blue_cup", "green_cup"]
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = {
        "pink_cup": {"name": "pink cup", "color": "pink object"},
        "blue_cup": {"name": "blue cup", "color": "blue object"},
        "green_cup": {"name": "green cup", "color": "green object"},
    }
    reference_weights: dict[str, float] = {"name": 1.0, "color": 0.0}
    task_description_template: str = "stack the {blue_cup} on the {pink_cup}, then the {green_cup} on the {blue_cup}."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 40  # the scripted demonstration takes about 22 s

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (9.0, 6.0, 0.9)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        # The cup-stacking camera looks along x, the line the three cups stand on, so they would hide each
        # other. This one looks down from the arm's left: (8.42, 6.02, 1.45) to (9.0, 6.36, 1.06).
        self.scene.front.offset.pos = (8.42, 6.02, 1.45)
        self.scene.front.offset.rot = (0.75187, 0.43307, -0.24812, -0.43078)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 21.0

        parse_usd_and_create_subassets(KITCHEN_USD_PATH, self)

        domain_randomization(
            self,
            random_options=[
                mdp.randomize_cups_and_sides(
                    pose_ranges={"pink_cup": BASE_JITTER, "blue_cup": SIDE_JITTER, "green_cup": SIDE_JITTER},
                    min_distance=MIN_CUP_DISTANCE,
                    swap_objects=("blue_cup", "green_cup"),
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=LIGHT_INTENSITY,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=LIGHT_TEMPERATURE,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )

    def use_joint_position_actions(self) -> None:
        """As in the template, with a softer gripper. Recording and rollout both call this."""
        super().use_joint_position_actions()
        hand = self.scene.robot.actuators["panda_hand"]
        self.scene.robot.actuators["panda_hand"] = hand.replace(effort_limit_sim=GRIPPER_FORCE, damping=GRIPPER_DAMPING)
