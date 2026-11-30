import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.kine.anaik as orbka
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir

    # UR3e kinematics from Universal_Robots_ROS2_Description:
    # config/ur3e/default_kinematics.yaml (nominal values)
    shoulder_xyz = np.array([0.0, 0.0, 0.15185], dtype=np.float32)
    upper_arm_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    forearm_xyz = np.array([-0.24355, 0.0, 0.0], dtype=np.float32)
    wrist1_xyz = np.array([-0.2132, 0.0, 0.13105], dtype=np.float32)
    wrist2_xyz = np.array([0.0, -0.08535, 0.0], dtype=np.float32)
    wrist3_xyz = np.array([0.0, 0.0921, 0.0], dtype=np.float32)
    shoulder_rpy = (0.0, 0.0, 0.0)
    upper_arm_rpy = (np.pi / 2.0, 0.0, 0.0)
    forearm_rpy = (0.0, 0.0, 0.0)
    wrist1_rpy = (0.0, 0.0, 0.0)
    wrist2_rpy = (np.pi / 2.0, 0.0, 0.0)
    wrist3_rpy = (np.pi / 2.0, np.pi, np.pi)

    # mesh offsets (config/ur3e/visual_parameters.yaml)
    meshes = [  # file, position, rpy
        ("base.dae", (0.0, 0.0, 0.0), (0.0, 0.0, np.pi)),
        ("shoulder.dae", (0.0, 0.0, 0.0), (0.0, 0.0, np.pi)),
        ("upperarm.dae", (0.0, 0.0, 0.12), (np.pi / 2.0, 0.0, -np.pi / 2.0)),
        ("forearm.dae", (0.0, 0.0, 0.027), (np.pi / 2.0, 0.0, -np.pi / 2.0)),
        ("wrist1.dae", (0.0, 0.0, -0.104), (np.pi / 2.0, 0.0, 0.0)),
        ("wrist2.dae", (0.0, 0.0, -0.08535), (0.0, 0.0, 0.0)),
        ("wrist3.dae", (0.0, 0.0, -0.0921), (np.pi / 2.0, 0.0, 0.0)),
    ]
    # visuals: the vendor DAE with its material colours; collision: convex hull of each DAE
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL,
                                 loc_pos=np.array(pos, dtype=np.float32), loc_rotmat=oum.rotmat_from_euler(*rpy))
            for f, pos, rpy in meshes]

    joints = [(shoulder_xyz, shoulder_rpy), (upper_arm_xyz, upper_arm_rpy), (forearm_xyz, forearm_rpy),
              (wrist1_xyz, wrist1_rpy), (wrist2_xyz, wrist2_rpy), (wrist3_xyz, wrist3_rpy)]
    jnts = [orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                        axis=ouc.StandardAxis.Z, pos=xyz, rotmat=oum.rotmat_from_euler(*rpy),
                        lmt_lo=-2.0 * np.pi, lmt_up=2.0 * np.pi)
            for i, (xyz, rpy) in enumerate(joints)]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for jnt in jnts:
        structure.add_jnt(jnt)
    # adjacent links are ignored in compile(); MJCollider's auto ACM adds rest-pose contacts
    structure.compile()
    return structure


class UR3e(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        super().__init__(
            rotmat=rotmat, pos=pos, is_floating=False,
            home_qs=[0, -np.pi / 2, np.pi / 2, 0, 0, 0]
        )
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0],
                       solver=orbka.P234X56)
        self.add_tcp('flange', self.runtime_lnks[-1])


if __name__ == "__main__":
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop
    import builtins

    base = ovw.World(cam_pos=(1.2, 0.8, 0.8), cam_lookat_pos=(0, 0, 0.3))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    robot = UR3e()
    robot.fk(qs=robot.home_qs)
    robot.attach_to(base.scene)
    base.run()
