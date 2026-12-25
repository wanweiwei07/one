import os
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
import one.robots.end_effectors.ee_mixins as oreb

# In the mesh frame x points out of the mounting face and the neck bends in the x-z plane. Measured on the mesh:
_NOZZLE_END = np.array([0.3805, 0.0, -0.0957])  # centre of the nozzle opening (m)
_NOZZLE_AXIS = np.array([0.7071068, 0.0, -0.7071068])  # out of the nozzle, 45 deg from the mounting axis
# mesh frame -> root link frame (z out of the mounting face)
_MESH_ROTMAT = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)


def prepare_mechstruct():
    """Arc welding torch of the Yaskawa Motoman MA1400. Mesh (exported from the CAD model) from
    github.com/kleinma/ma1400_sim, meshes/ma1400/tip_link.stl (MIT in its package.xml; commit 81e39ee).

    Collision: three convex pieces along the torch (meshes/torch_col_*.stl), each the convex hull of the mesh
    vertices of one stretch (x < 0.12, 0.10 to 0.27, beyond 0.25 m in the mesh frame). The last 5 mm of the nozzle
    are left out, so a torch at its working distance does not count as touching the workpiece."""
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    lnk = orbms.Link.from_file(os.path.join(mesh_dir, "torch.stl"), loc_rotmat=_MESH_ROTMAT,
                               collision_type=ouc.CollisionType.CVXHULL, rgb=(0.30, 0.30, 0.32),
                               auto_make_collision=False)
    for k in range(3):
        lnk.add_collision_from_file(os.path.join(mesh_dir, f"torch_col_{k}.stl"), loc_rotmat=_MESH_ROTMAT)
    structure.add_lnk(lnk)
    structure.compile()
    return structure


class MA1400Torch(orbmb.MechBase, oreb.PointMixin):
    """Arc welding torch (one rigid body). The root frame is the mounting face, z out of it: mount with the
    flange pose of the arm, ``arm.mount(torch, arm.runtime_lnks[-1], arm.tcp('flange').loc_tf)``.

    'tip' is the end of the wire, ``stickout`` beyond the nozzle opening; its z axis points out of the nozzle
    (towards the workpiece) and its x axis lies in the plane of the bent neck. ``activate`` / ``deactivate``
    stand for arc on / off (a flag only)."""

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, stickout=0.015):
        super().__init__()
        self.stickout = stickout
        y = np.array([0.0, 1.0, 0.0])
        rotmat = _MESH_ROTMAT @ np.stack([np.cross(y, _NOZZLE_AXIS), y, _NOZZLE_AXIS], axis=1)
        pos = _MESH_ROTMAT @ (_NOZZLE_END + stickout * _NOZZLE_AXIS)
        self.add_tcp('tip', self.runtime_root_lnk, oum.tf_from_pos_rotmat(pos, rotmat))
        self._is_activated = False


if __name__ == '__main__':
    import builtins
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop
    import one.robots.manipulators.yaskawa.sia20d.sia20d as sia20d

    base = ovw.World(cam_pos=(2.4, 1.5, 1.4), cam_lookat_pos=(0, 0, 0.6))
    builtins.base = base
    ossop.frame().attach_to(base.scene)
    robot = sia20d.SIA20D()
    robot.attach_to(base.scene)
    torch = MA1400Torch()
    robot.mount(torch, robot.runtime_lnks[-1], robot.tcp('flange').loc_tf, update=True)
    robot.fk(qs=np.array([0.0, 0.6, 0.0, -1.2, 0.0, 0.9, 0.0], dtype=np.float32))
    _tf = torch.tcp('tip').tf
    ossop.frame(pos=_tf[:3, 3], rotmat=_tf[:3, :3], color_mat=ouc.CoordColor.MYC).attach_to(base.scene)
    base.run()
