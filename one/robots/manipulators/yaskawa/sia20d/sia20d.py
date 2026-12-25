import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
from one.manipulation.arm import SingleArmManipulation

_BLUE, _WHITE, _DARK = (0.12, 0.33, 0.68), (0.93, 0.93, 0.93), (0.35, 0.35, 0.38)
_FLANGE = 0.0159  # flange face beyond the origin of link_t, along its y axis (m)


def prepare_mechstruct():
    """Yaskawa Motoman SIA20D, a seven-axis industrial arm (joints S, L, E, U, R, B, T). Meshes (exported from the
    CAD model) and joint frames from github.com/harumo11/sia20, sia20_description (BSD in its package.xml; commit
    8dbbac9). Joint limits from ROS-Industrial motoman_sia20d_support (U is +-130 deg there, +-170 deg in the
    former). Link lengths agree with ROS-Industrial: 0.41, 0.49, 0.42 and 0.18 m to the flange face."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    files = [("base_link.stl", _BLUE), ("link_s.stl", _WHITE), ("link_l.stl", _BLUE), ("link_e.stl", _WHITE),
             ("link_u.stl", _BLUE), ("link_r.stl", _WHITE), ("link_b.stl", _BLUE), ("link_t.stl", _DARK)]
    lnks = [orbms.Link.from_file(os.path.join(mesh_dir, f), rgb=c, collision_type=ouc.CollisionType.CVXHULL)
            for f, c in files]
    H = np.pi / 2
    # joint: position and rpy in the parent link frame, axis, limit (+- rad)
    joints = [((0, 0, 0.112), (H, 0, 0), (0, 1, 0), 3.1415),
              ((0, 0.298, 0), (0, 0, 0), (0, 0, 1), 1.9198),
              ((0, 0.247135547651375, 0), (0, 0, 0), (0, 1, 0), 2.9670),
              ((0, 0.242864452348634, 0), (0, 0, 0), (0, 0, 1), 2.2689),
              ((0, 0.23899999999989, 0), (0, 0, 0), (0, 1, 0), 3.1415),
              ((0, 0.181, 0), (0, 0, 0), (0, 0, 1), 1.9198),
              ((0, 0.164069662461231, 0.0015), (0, 0, 0), (0, 1, 0), 3.1415)]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for i, (pos, rpy, ax, lim) in enumerate(joints):
        structure.add_jnt(orbms.Joint(jnt_type=ouc.JntType.REVOLUTE, parent_lnk=lnks[i], child_lnk=lnks[i + 1],
                                      axis=np.array(ax, dtype=np.float32), pos=np.array(pos, dtype=np.float32),
                                      rotmat=oum.rotmat_from_euler(*rpy), lmt_lo=-lim, lmt_up=lim))
    structure.compile()
    return structure


class SIA20D(orbmb.MechBase, SingleArmManipulation):

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None):
        # home: all joints at zero, the arm straight up
        super().__init__(rotmat=rotmat, pos=pos, is_floating=False, home_qs=[0.0] * 7)
        c = self.structure.compiled
        self.add_chain('main', c.root_lnk, c.tip_lnks[0])
        # flange: on the face of link_t, z out of the flange (the y axis of link_t)
        self.add_tcp('flange', self.runtime_lnks[-1],
                     loc_tf=oum.tf_from_pos_rotmat(np.array([0, _FLANGE, 0]), oum.rotmat_from_euler(-np.pi / 2, 0, 0)))


if __name__ == "__main__":
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(2.4, 1.5, 1.4), cam_lookat_pos=(0, 0, 0.6))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    robot = SIA20D()
    robot.fk(qs=np.array([0.0, 0.6, 0.0, -1.2, 0.0, 0.9, 0.0], dtype=np.float32))
    robot.attach_to(base.scene)
    base.run()
