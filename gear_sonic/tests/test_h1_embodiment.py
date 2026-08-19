"""Static checks for the original 19-DOF H1 training assets.

These checks intentionally avoid importing Isaac Lab so they run on a normal
development machine.  An Isaac Lab one-environment smoke test is still required
to verify the runtime articulation order after URDF conversion.
"""

import ast
from collections import deque
from pathlib import Path
import re
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
H1_URDF_PATH = REPO_ROOT / "gear_sonic/data/assets/robot_description/urdf/h1/h1.urdf"
H1_MJCF_PATH = REPO_ROOT / "gear_sonic/data/assets/robot_description/mjcf/h1.xml"
H1_CONFIG_PATH = REPO_ROOT / "gear_sonic/envs/manager_env/robots/h1.py"
H1_EXPERIMENT_PATH = (
    REPO_ROOT / "gear_sonic/config/exp/manager/universal_token/all_modes/sonic_h1.yaml"
)


def _literal_list_from_module(path: Path, constant_name: str) -> list[str]:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for statement in module.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id == constant_name:
                    return ast.literal_eval(statement.value)
    raise AssertionError(f"{constant_name} not found in {path}")


def _urdf_breadth_first_body_names() -> list[str]:
    robot = ET.parse(H1_URDF_PATH).getroot()
    children_by_parent = {}
    child_links = set()
    for joint in robot.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        children_by_parent.setdefault(parent, []).append(child)
        child_links.add(child)

    root_link = next(link.get("name") for link in robot.findall("link") if link.get("name") not in child_links)
    queue = deque([root_link])
    traversal = []
    while queue:
        link = queue.popleft()
        traversal.append(link)
        queue.extend(children_by_parent.get(link, []))
    return traversal


def _mjcf_depth_first_body_names() -> list[str]:
    worldbody = ET.parse(H1_MJCF_PATH).getroot().find("worldbody")
    root_body = worldbody.find("body")
    traversal = []

    def visit(body):
        traversal.append(body.get("name"))
        for child in body.findall("body"):
            visit(child)

    visit(root_body)
    return traversal


def test_h1_assets_have_matching_19_dof_body_trees():
    urdf = ET.parse(H1_URDF_PATH).getroot()
    mjcf = ET.parse(H1_MJCF_PATH).getroot()

    assert len([joint for joint in urdf.findall("joint") if joint.get("type") == "revolute"]) == 19
    assert len(mjcf.find("worldbody").findall(".//joint")) == 19
    # MotionLib's mesh loader unconditionally queries this element, even when
    # no visual meshes are needed for a collision-only training asset.
    assert mjcf.find("asset") is not None
    assert not mjcf.findall(".//geom[@type='mesh']")


def test_h1_documented_orders_and_mappings_are_permutations():
    isaaclab_bodies = _literal_list_from_module(H1_CONFIG_PATH, "H1_ISAACLAB_JOINTS")
    mujoco_bodies = _literal_list_from_module(H1_CONFIG_PATH, "H1_MUJOCO_BODIES")

    assert isaaclab_bodies == _urdf_breadth_first_body_names()
    assert mujoco_bodies == _mjcf_depth_first_body_names()

    isaaclab_to_mujoco_dof = [
        isaaclab_bodies[1:].index(name) for name in mujoco_bodies[1:]
    ]
    mujoco_to_isaaclab_dof = [0] * len(isaaclab_to_mujoco_dof)
    for output_index, input_index in enumerate(isaaclab_to_mujoco_dof):
        mujoco_to_isaaclab_dof[input_index] = output_index

    isaaclab_to_mujoco_body = [isaaclab_bodies.index(name) for name in mujoco_bodies]
    mujoco_to_isaaclab_body = [0] * len(isaaclab_to_mujoco_body)
    for output_index, input_index in enumerate(isaaclab_to_mujoco_body):
        mujoco_to_isaaclab_body[input_index] = output_index

    assert sorted(isaaclab_to_mujoco_dof) == list(range(19))
    assert sorted(mujoco_to_isaaclab_dof) == list(range(19))
    assert sorted(isaaclab_to_mujoco_body) == list(range(20))
    assert sorted(mujoco_to_isaaclab_body) == list(range(20))
    assert all(
        mujoco_to_isaaclab_dof[isaaclab_to_mujoco_dof[index]] == index
        for index in range(19)
    )
    assert all(
        mujoco_to_isaaclab_body[isaaclab_to_mujoco_body[index]] == index
        for index in range(20)
    )


def test_h1_experiment_uses_h1_asset_and_existing_body_names():
    experiment = H1_EXPERIMENT_PATH.read_text(encoding="utf-8")
    isaaclab_bodies = set(_literal_list_from_module(H1_CONFIG_PATH, "H1_ISAACLAB_JOINTS"))
    configured_body_names = set(re.findall(r'"([A-Za-z0-9_]+_link)"', experiment))

    assert "type: h1" in experiment
    assert 'assetFileName: "h1.xml"' in experiment
    assert "left_foot_body_idx: [5]" in experiment
    assert "right_foot_body_idx: [10]" in experiment
    assert configured_body_names <= isaaclab_bodies
    assert not any("wrist" in name or "ankle_roll" in name for name in configured_body_names)
