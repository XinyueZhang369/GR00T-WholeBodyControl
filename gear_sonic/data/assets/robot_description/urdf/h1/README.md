# Unitree H1 training asset

This directory contains a collision-only, 19-DOF H1 URDF for SONIC training.

It is derived from Unitree's `unitree_ros/robots/h1_description/urdf/h1.urdf`
at commit `daadf41ee9afce8f90fdc09a98506012691fa122` (BSD-3-Clause). The
kinematic tree, inertial values, joint limits, and primitive collision shapes
are retained. Visual mesh references and fixed sensor links are removed so the
asset can load without vendoring binary STL files.

For visual fidelity, obtain the matching Unitree H1 meshes under their license
and restore the original visual mesh blocks. Do not substitute H1-2 or
`h1_with_hand` assets: those are different embodiments and need separate
joint mappings and policy/action semantics.

## Motion-data contract

The H1 recipe expects retargeted motion-library PKLs with 19 values in `dof`
and 20 bodies in `pose_aa` (including the pelvis root). The DOF order is the
depth-first body order in `mjcf/h1.xml`: left leg, right leg, torso, left arm,
then right arm. The canonical lists and bidirectional Isaac Lab/MuJoCo mapping
are in `gear_sonic/envs/manager_env/robots/h1.py`.

`gear_sonic/data_process/convert_soma_csv_to_motion_lib.py` remains a G1
29-DOF converter. Do not pass H1 CSVs to it: retarget/convert the data using
the H1 order above, or add a converter after confirming the source CSV/PKL
schema. The training recipe intentionally starts with `smpl_motion_file:
dummy`; replace it with paired SMPL data once available.
