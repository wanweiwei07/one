import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    """Tianji (Gento Robotics) Marvin M6-S-CCS-809 V4.0, left arm. Kinematics and meshes from the vendor
    URDF (docs.gentorobotics.ai, resources/downloads, simulation models): upper arm 0.400, elbow offset
    0.018, forearm 0.314, flange 0.095 (reach 809 mm); J5, J6 and J7 meet at one point."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    white, gray = (0.92, 0.92, 0.92), (0.30, 0.31, 0.33)
    files = ["base.stl"] + [f"link{i}.stl" for i in range(1, 8)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL,
                                 rgb=gray if f in ("base.stl", "link7.stl") else white)
            for f in files]
    H, PI = np.pi / 2, np.pi
    # joint: position and rpy in the parent link frame (all axes are the local z), limits
    joints = [((0, 0, 0.1745), (0, 0, 0), (-3.1067, 3.1067)),
              ((0, 0, 0), (H, 0, 0), (-2.0944, 2.0944)),
              ((0, 0.4, 0), (-H, 0, 0), (-3.1067, 3.1067)),
              ((0.018, 0, 0), (-H, 0, PI), (-2.5307, 1.0472)),
              ((0.018, -0.314, 0), (-H, 0, PI), (-3.1067, 3.1067)),
              ((0, 0, 0), (H, -H, 0), (-1.0472, 1.0472)),
              ((0, 0, 0), (H, -H, 0), (-1.5708, 1.5708))]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, rpy, (lo, up)) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=ouc.StandardAxis.Z, pos=np.array(pos, dtype=np.float32),
                                      rotmat=oum.rotmat_from_euler(*rpy), lmt_lo=lo, lmt_up=up))
    structure.compile()
    return structure


class MarvinM6S(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        super().__init__(rotmat=rotmat, pos=pos, is_floating=False, home_qs=[0] * 7)
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0])
        # flange 0.095 m beyond J7, as the URDF's TCP_Link
        self.add_tcp('flange', self.runtime_lnks[-1],
                     loc_tf=oum.tf_from_pos_rotmat(np.array([0, -0.095, 0]),
                                                   oum.rotmat_from_euler(np.pi / 2, -np.pi / 2, 0)))


if __name__ == "__main__":
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(1.6, 1.0, 1.0), cam_lookat_pos=(0, 0, 0.4))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    MarvinM6S().attach_to(base.scene)
    base.run()
