"""Original Unitree H1 (19-DOF, no hands) configuration for SONIC training.

The H1 URDF tree is traversed breadth-first by Isaac Lab while the H1 MJCF
tree is depth-first.  The mapping below was derived from the collision-only
assets committed with this module.  Validate the reported Isaac Lab body and
joint order on the training host before running a long experiment.
"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils

ASSET_DIR = "gear_sonic/data/assets"


def _permutation(source: list[str], target: list[str]) -> list[int]:
    """Return indices that reorder source into target."""
    if len(source) != len(target) or set(source) != set(target):
        raise ValueError("H1 Isaac Lab and MuJoCo body lists must contain the same names.")
    return [source.index(name) for name in target]


def _inverse_permutation(permutation: list[int]) -> list[int]:
    """Return the inverse of an index permutation."""
    inverse = [0] * len(permutation)
    for output_index, input_index in enumerate(permutation):
        inverse[input_index] = output_index
    return inverse


# Isaac Lab's expected articulation traversal order for h1.urdf.  The first
# entry is the floating-base body; all remaining entries are actuated links.
H1_ISAACLAB_JOINTS = [
    "pelvis",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_ankle_link",
    "right_ankle_link",
    "left_elbow_link",
    "right_elbow_link",
]

# MuJoCo serializes bodies in XML (depth-first) order.
H1_MUJOCO_BODIES = [
    "pelvis",
    "left_hip_yaw_link",
    "left_hip_roll_link",
    "left_hip_pitch_link",
    "left_knee_link",
    "left_ankle_link",
    "right_hip_yaw_link",
    "right_hip_roll_link",
    "right_hip_pitch_link",
    "right_knee_link",
    "right_ankle_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
]

H1_ISAACLAB_TO_MUJOCO_DOF = _permutation(H1_ISAACLAB_JOINTS[1:], H1_MUJOCO_BODIES[1:])
H1_MUJOCO_TO_ISAACLAB_DOF = _inverse_permutation(H1_ISAACLAB_TO_MUJOCO_DOF)
H1_ISAACLAB_TO_MUJOCO_BODY = _permutation(H1_ISAACLAB_JOINTS, H1_MUJOCO_BODIES)
H1_MUJOCO_TO_ISAACLAB_BODY = _inverse_permutation(H1_ISAACLAB_TO_MUJOCO_BODY)

# Original H1 lower body is two 5-DOF legs.  Keep the torso out of this
# teleoperation feature; it follows the leg joints in the MJCF order.
H1_LOWER_JOINT_INDICES_MUJOCO = list(range(10))

H1_ISAACLAB_TO_MUJOCO_MAPPING = {
    "robot_type": "h1",
    "isaaclab_joints": H1_ISAACLAB_JOINTS,
    "mujoco_bodies": H1_MUJOCO_BODIES,
    "isaaclab_to_mujoco_dof": H1_ISAACLAB_TO_MUJOCO_DOF,
    "mujoco_to_isaaclab_dof": H1_MUJOCO_TO_ISAACLAB_DOF,
    "isaaclab_to_mujoco_body": H1_ISAACLAB_TO_MUJOCO_BODY,
    "mujoco_to_isaaclab_body": H1_MUJOCO_TO_ISAACLAB_BODY,
    "lower_joint_indices_mujoco": H1_LOWER_JOINT_INDICES_MUJOCO,
}


# These initial PD values match Unitree's public Isaac Lab H1 configuration.
# They are a simulation baseline, not calibrated sim-to-real gains: tune them
# with the target H1's calibration, latency, contact, and tracking data.
H1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/robot_description/urdf/h1/h1.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.1),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.2,
            ".*_elbow_joint": 0.32,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
            ],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=150.0,
            damping=2.0,
            armature=0.01,
        ),
        "knees": ImplicitActuatorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit_sim=300.0,
            velocity_limit_sim=14.0,
            stiffness=200.0,
            damping=4.0,
            armature=0.01,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=9.0,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
        "torso": ImplicitActuatorCfg(
            joint_names_expr=["torso_joint"],
            effort_limit_sim=200.0,
            velocity_limit_sim=23.0,
            stiffness=300.0,
            damping=6.0,
            armature=0.01,
        ),
        "shoulder_pitch_roll": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=9.0,
            stiffness=100.0,
            damping=2.0,
            armature=0.01,
        ),
        "shoulder_yaw_elbow": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_yaw_joint", ".*_elbow_joint"],
            effort_limit_sim=18.0,
            velocity_limit_sim=20.0,
            stiffness=50.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)


# Map normalized actions to conservative joint-position offsets.  The policy
# action is additionally multiplied by 0.25 to leave headroom during bring-up.
H1_ACTION_SCALE = {}
for actuator in H1_CFG.actuators.values():
    effort_limit = actuator.effort_limit_sim
    stiffness = actuator.stiffness
    joint_names = actuator.joint_names_expr
    if not isinstance(effort_limit, dict):
        effort_limit = dict.fromkeys(joint_names, effort_limit)
    if not isinstance(stiffness, dict):
        stiffness = dict.fromkeys(joint_names, stiffness)
    for joint_name in joint_names:
        if joint_name in effort_limit and joint_name in stiffness and stiffness[joint_name]:
            H1_ACTION_SCALE[joint_name] = 0.25 * effort_limit[joint_name] / stiffness[joint_name]
