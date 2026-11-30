import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    """UFACTORY xArm7. Visual meshes from xarm_ros, xarm_description/meshes/xarm7/visual (BSD-3);
    kinematics as in the vendor URDF (same values as wrs' XArm7)."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    white, gray = (0.92, 0.92, 0.92), (0.45, 0.46, 0.48)
    files = ["link_base.stl"] + [f"link{i}.stl" for i in range(1, 8)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL,
                                 rgb=gray if f == "link7.stl" else white)
            for f in files]
    H = np.pi / 2
    # joint: position and rpy in the parent link frame (all axes are the local z)
    joints = [((0, 0, 0.267), (0, 0, 0), np.pi),
              ((0, 0, 0), (-H, 0, 0), 2.18),
              ((0, -0.293, 0), (H, 0, 0), np.pi),
              ((0.0525, 0, 0), (H, 0, 0), np.pi),
              ((0.0775, -0.3425, 0), (H, 0, 0), np.pi),
              ((0, 0, 0), (H, 0, 0), np.pi),
              ((0.076, 0.097, 0), (-H, 0, 0), np.pi)]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, rpy, lim) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=ouc.StandardAxis.Z, pos=np.array(pos, dtype=np.float32),
                                      rotmat=oum.rotmat_from_euler(*rpy), lmt_lo=-lim, lmt_up=lim))
    structure.compile()
    return structure


class XArm7(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        super().__init__(rotmat=rotmat, pos=pos, is_floating=False, home_qs=[0] * 7)
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0])
        self.add_tcp('flange', self.runtime_lnks[-1])


if __name__ == "__main__":
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(1.6, 1.0, 1.0), cam_lookat_pos=(0, 0, 0.4))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    XArm7().attach_to(base.scene)
    base.run()
