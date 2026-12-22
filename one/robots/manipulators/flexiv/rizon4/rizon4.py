import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    """Flexiv Rizon 4. Kinematics, joint limits and visual meshes from Flexiv's flexiv_description
    (github.com/flexivrobotics/flexiv_description, Apache-2.0): config/Rizon4/default_kinematics.yaml and
    joint_limits.yaml, meshes/Rizon4/visual. The OBJ meshes were converted to DAE with their two materials
    (tools/obj_to_dae.py); the thin rings at the joints are left out."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    files = [f"link{i}.dae" for i in range(8)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL)
            for f in files]
    H, PI = np.pi / 2, np.pi
    # joint: position and rpy in the parent link frame, axis, limits
    joints = [((0, 0, 0.155), (0, 0, PI), (0, 0, 1), (-2.8798, 2.8798)),
              ((0, 0.03, 0.21), (0, 0, 0), (0, 1, 0), (-2.3562, 2.3562)),
              ((0, 0.035, 0.205), (0, 0, 0), (0, 0, 1), (-3.0543, 3.0543)),
              ((-0.02, -0.03, 0.19), (0, 0, PI), (0, 1, 0), (-1.9548, 2.7751)),
              ((-0.02, 0.025, 0.195), (0, 0, PI), (0, 0, 1), (-3.0543, 3.0543)),
              ((0, 0.03, 0.19), (0, 0, 0), (0, 1, 0), (-1.4835, 4.6251)),
              ((-0.015, 0.073, 0.11), (0, -H, 0), (0, 0, 1), (-3.0543, 3.0543))]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, rpy, ax, (lo, up)) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=np.array(ax, dtype=np.float32), pos=np.array(pos, dtype=np.float32),
                                      rotmat=oum.rotmat_from_euler(*rpy), lmt_lo=lo, lmt_up=up))
    structure.compile()
    return structure


class Rizon4(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        # home: the vendor's initial positions (config/Rizon4/initial_positions.yaml)
        super().__init__(rotmat=rotmat, pos=pos, is_floating=False,
                         home_qs=[0.0, -0.69813, 0.0, 1.570796, 0.0, 0.69813, 0.0])
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0])
        # flange 0.081 m beyond J7, turned by pi about its axis, as the description's link7_to_flange
        self.add_tcp('flange', self.runtime_lnks[-1],
                     loc_tf=oum.tf_from_pos_rotmat(np.array([0, 0, 0.081]), oum.rotmat_from_euler(0, 0, np.pi)))


if __name__ == "__main__":
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(1.6, 1.0, 1.0), cam_lookat_pos=(0, 0, 0.4))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    robot = Rizon4()
    robot.fk(qs=robot.home_qs)
    robot.attach_to(base.scene)
    base.run()
