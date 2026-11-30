import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation


def prepare_mechstruct():
    """ABB IRB 140. Kinematics and visual meshes from the abb_irb140_support URDF
    (github.com/FreddyMartinez/abb_irb140_support; meshes rescaled to metres). The kinematics match
    the ABB product specification: d1 = 0.352, a1 = 0.070, a2 = 0.360, d4 = 0.380, d6 = 0.065."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    orange, gray = (0.93, 0.45, 0.10), (0.45, 0.46, 0.48)   # classic ABB orange
    # link: mesh file, mesh origin in the link frame (the meshes are given in base coordinates), colour
    links = [("base_link.stl", (0.0, 0.0, 0.0), orange),
             ("link_1.stl", (0.0, 0.0, 0.0), orange),
             ("link_2.stl", (-0.070, 0.0, -0.352), orange),
             ("link_3.stl", (-0.070, 0.065, -0.712), orange),
             ("link_4.stl", (-0.309, 0.0, -0.712), orange),
             ("link_5.stl", (-0.450, 0.0, -0.712), orange),
             ("link_6.stl", (-0.515, 0.0, -0.712), gray)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), collision_type=ouc.CollisionType.CVXHULL,
                                 loc_pos=np.array(pos, dtype=np.float32), rgb=rgb)
            for f, pos, rgb in links]
    # joint: position in the parent link frame, axis, limits
    joints = [((0.0, 0.0, 0.0), (0, 0, 1), 3.1416),
              ((0.070, 0.0, 0.352), (0, 1, 0), 1.7453),
              ((0.0, -0.065, 0.360), (0, 1, 0), 2.4434),
              ((0.239, 0.065, 0.0), (1, 0, 0), 3.49),
              ((0.141, 0.0, 0.0), (0, 1, 0), 2.0071),
              ((0.065, 0.0, 0.0), (1, 0, 0), 6.9813)]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, ax, lim) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=np.array(ax, dtype=np.float32), pos=np.array(pos, dtype=np.float32),
                                      rotmat=np.eye(3, dtype=np.float32), lmt_lo=-lim, lmt_up=lim))
    # adjacent links are ignored in compile(); MJCollider's auto ACM adds rest-pose contacts
    structure.compile()
    return structure


class IRB140(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        super().__init__(rotmat=rotmat, pos=pos, is_floating=False, home_qs=[0, 0, 0, 0, 0, 0])
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0])
        self.add_tcp('flange', self.runtime_lnks[-1])


if __name__ == "__main__":
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(1.6, 1.0, 1.0), cam_lookat_pos=(0.2, 0, 0.4))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    IRB140().attach_to(base.scene)
    base.run()
