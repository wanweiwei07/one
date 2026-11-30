import os
import numpy as np

import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    """KUKA LBR iiwa 14 R820. Visual meshes (coloured DAE) from ROS-Industrial kuka_experimental,
    kuka_lbr_iiwa_support (Apache-2.0). Joint positions are KUKA's nominal values (0.36, 0.42, 0.40,
    flange 0.126); the URDF's 0.44 mm x-offsets at A2 and A4 are left out."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    files = ["base_link.dae"] + [f"link_{i}.dae" for i in range(1, 8)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL)
            for f in files]
    # joint: position in the parent link frame, axis, limit
    joints = [((0, 0, 0), (0, 0, 1), 2.9668),
              ((0, 0, 0.36), (0, 1, 0), 2.0942),
              ((0, 0, 0), (0, 0, 1), 2.9668),
              ((0, 0, 0.42), (0, -1, 0), 2.0942),
              ((0, 0, 0), (0, 0, 1), 2.9668),
              ((0, 0, 0.40), (0, 1, 0), 2.0942),
              ((0, 0, 0), (0, 0, 1), 3.0541)]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, ax, lim) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=np.array(ax, dtype=np.float32), pos=np.array(pos, dtype=np.float32),
                                      rotmat=np.eye(3, dtype=np.float32), lmt_lo=-lim, lmt_up=lim))
    structure.compile()
    return structure


class LBRiiwa14(orbmb.MechBase, SingleArmManipulation):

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

    base = ovw.World(cam_pos=(1.8, 1.0, 1.2), cam_lookat_pos=(0, 0, 0.6))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    LBRiiwa14().attach_to(base.scene)
    base.run()
