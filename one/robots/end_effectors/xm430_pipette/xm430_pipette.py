import os
import json
import itertools
import numpy as np

import one.utils.math as oum
import one.utils.constant as ouc
import one.robots.base.mech_structure as orbms
import one.robots.base.mech_base as orbmb
import one.robots.end_effectors.ee_mixins as oreb

# Dimensions of the v5 mirrored prototype, written by prepare_meshes_v5.py from
# the Onshape assembly. They are in the "linkage frame" the meshes are authored
# in: origin O1 (crank axis), +y from O1 to O2 (towards the buttons), z along
# the joint axes. 'flange_to_link' is the pose of that frame on the robot flange.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'assembly.json')) as _f:
    _ASM = json.load(_f)
_LINKAGE_TF = np.array(_ASM['flange_to_link'], dtype=np.float32)
_FOURBARS = [_ASM['fourbar'][k] for k in ('1', '2')]
# crank arm angles at the CAD pose, i.e. at crank q = 0 (rad)
_THETA_CAD = [np.deg2rad(_ASM[k]['theta_cad_deg']) for k in ('fb1', 'fb2')]


def _crank_range():
    """The optimised motor stroke, relative to the CAD pose (rad)."""
    motor = _ASM['motor']
    start = motor['theta0'] - _THETA_CAD[0]
    # dirn is stored as a continuous variable, only its sign counts
    end = start + np.copysign(motor['range'], motor['dirn'])
    return np.array(sorted((start, end)), dtype=np.float32)


def prepare_ms():
    structure = orbms.MechStruct()
    mesh_dir = structure.default_mesh_dir
    linkage_pos, linkage_rotmat = _LINKAGE_TF[:3, 3], _LINKAGE_TF[:3, :3]

    # pivots in the linkage frame (m)
    o1, o2, a1, a2 = (
        np.array(p, dtype=np.float32) / 1000.0 for p in
        (_ASM['O1'], _ASM['O2']['1'], _ASM['A']['1'], _ASM['A']['2']))
    crank_range = _crank_range()

    # the root link frame is the flange-mating frame
    base_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'base.stl'),
        loc_rotmat=linkage_rotmat,
        loc_pos=linkage_pos,
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.DIM_GRAY,
    )
    d405_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'd405.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.MOON_GRAY,
    )
    crank_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'crank.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.STEEL_BLUE,
    )
    coupler1_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'b1.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.SALMON_PINK,
    )
    coupler2_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'b2.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.SALMON_PINK,
    )
    rocker1_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'c1.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.STEEL_BLUE,
    )
    rocker2_lnk = orbms.Link.from_file(
        os.path.join(mesh_dir, 'c2.stl'),
        collision_type=ouc.CollisionType.MESH,
        rgb=ouc.ExtendedColor.STEEL_BLUE,
    )

    jnt_crank = orbms.Joint(
        jnt_type=ouc.JntType.REVOLUTE,
        parent_lnk=base_lnk,
        child_lnk=crank_lnk,
        axis=ouc.StandardAxis.Z,
        rotmat=linkage_rotmat,
        pos=linkage_rotmat @ o1 + linkage_pos,
        lmt_lo=crank_range[0],
        lmt_up=crank_range[1],
    )
    # The couplers and rockers follow the crank nonlinearly, which mmc (linear)
    # cannot express: they are joints of their own, set by set_crank.
    jnt_coupler1 = orbms.Joint(
        jnt_type=ouc.JntType.REVOLUTE,
        parent_lnk=crank_lnk,
        child_lnk=coupler1_lnk,
        axis=ouc.StandardAxis.Z,
        pos=a1 - o1,
    )
    jnt_coupler2 = orbms.Joint(
        jnt_type=ouc.JntType.REVOLUTE,
        parent_lnk=crank_lnk,
        child_lnk=coupler2_lnk,
        axis=ouc.StandardAxis.Z,
        pos=a2 - o1,
    )
    jnt_rocker1 = orbms.Joint(
        jnt_type=ouc.JntType.REVOLUTE,
        parent_lnk=base_lnk,
        child_lnk=rocker1_lnk,
        axis=ouc.StandardAxis.Z,
        rotmat=linkage_rotmat,
        pos=linkage_rotmat @ o2 + linkage_pos,
    )
    jnt_rocker2 = orbms.Joint(
        jnt_type=ouc.JntType.REVOLUTE,
        parent_lnk=base_lnk,
        child_lnk=rocker2_lnk,
        axis=ouc.StandardAxis.Z,
        rotmat=linkage_rotmat,
        pos=linkage_rotmat @ o2 + linkage_pos,
    )
    jnt_d405 = orbms.Joint(
        jnt_type=ouc.JntType.FIXED,
        parent_lnk=base_lnk,
        child_lnk=d405_lnk,
        axis=ouc.StandardAxis.Z,
        rotmat=linkage_rotmat,
        pos=linkage_pos,
    )

    lnks = [base_lnk, crank_lnk, coupler1_lnk, coupler2_lnk,
            rocker1_lnk, rocker2_lnk, d405_lnk]
    for lnk in lnks:
        structure.add_lnk(lnk)
    for jnt in [jnt_crank, jnt_coupler1, jnt_coupler2,
                jnt_rocker1, jnt_rocker2, jnt_d405]:
        structure.add_jnt(jnt)
    # A one-dof linkage whose parts touch by design (pins, pressed buttons):
    # no internal pair is worth checking.
    for lnk_a, lnk_b in itertools.combinations(lnks, 2):
        structure.ignore_collision(lnk_a, lnk_b)
    structure.compile()
    return structure


def _solve_fourbar(fourbar, theta):
    """Coupler and rocker directions (rad) of a four-bar at crank arm angle
    ``theta``: circle-circle intersection on the assembled branch."""
    o2 = np.array([0.0, fourbar['f']])
    a = fourbar['a'] * np.array([np.cos(theta), np.sin(theta)])
    d = np.linalg.norm(o2 - a)
    u = (o2 - a) / d
    along = (fourbar['b'] ** 2 - fourbar['c'] ** 2 + d * d) / (2.0 * d)
    across = np.sqrt(max(fourbar['b'] ** 2 - along ** 2, 0.0))
    b = (a + along * u + np.copysign(across, fourbar['sigma'])
         * np.array([-u[1], u[0]]))
    return (np.arctan2(b[1] - a[1], b[0] - a[0]),
            np.arctan2(b[1] - o2[1], b[0] - o2[0]))


class XM430Pipette(orbmb.MechBase, oreb.PointMixin):
    """A pipette worked by one XM430 servo: the crank drives two four-bars, one
    way presses the plunger, the other way the tip ejector. 'tip' is the end of
    the pipette shaft (no disposable tip), z pointing out along the shaft.

    The crank is the only input: use ``set_crank`` (or ``activate`` /
    ``deactivate`` / ``eject``), not ``fk`` with joint values of your own."""

    @classmethod
    def _build_structure(cls):
        return prepare_ms()

    def __init__(self):
        super().__init__()
        tcp_pos = np.array([0.15755, 0.01425, 0.0385], dtype=np.float32)
        tcp_rotmat = oum.rotmat_from_axangle(ouc.StandardAxis.Y, np.pi / 2)
        self.add_tcp('tip', self.runtime_root_lnk,
                     oum.tf_from_pos_rotmat(tcp_pos, tcp_rotmat))
        self.crank_range = _crank_range()
        self._is_activated = False

    def set_crank(self, q):
        """Turn the crank to ``q`` (rad): 0 clears both buttons,
        ``crank_range[0]`` presses the plunger, ``crank_range[1]`` the tip
        ejector."""
        if q < self.crank_range[0] or q > self.crank_range[1]:
            raise ValueError(f'crank {q} out of range {self.crank_range}')
        couplers, rockers = [], []
        for fourbar, theta in zip(_FOURBARS, _THETA_CAD):
            coupler0, rocker0 = _solve_fourbar(fourbar, theta)
            coupler, rocker = _solve_fourbar(fourbar, theta + q)
            couplers.append(coupler - coupler0 - q)
            rockers.append(rocker - rocker0)
        follow = np.array(couplers + rockers)
        follow = (follow + np.pi) % (2.0 * np.pi) - np.pi
        qs = np.zeros(self.structure.compiled.n_jnts, dtype=np.float32)
        qs[0] = q
        qs[1:5] = follow
        self.fk(qs=qs)

    def eject(self):
        """Press the tip ejector; ``deactivate`` returns to the clear pose."""
        self._is_activated = False
        self.set_crank(self.crank_range[1])

    def _set_activation_state(self, state):
        """Activated: plunger pressed. Deactivated: both buttons clear."""
        super()._set_activation_state(state)
        self.set_crank(self.crank_range[0] if state else 0.0)

    def clone(self):
        new = super().clone()
        new.crank_range = self.crank_range.copy()
        new._is_activated = self._is_activated
        return new


if __name__ == '__main__':
    import builtins
    import one.scene.scene_object_primitive as ossop
    import one.viewer.world as ovw

    base = ovw.World(cam_pos=(0.05, 0.35, -0.2), cam_lookat_pos=(0.03, 0.0, 0.03))
    pipette = XM430Pipette()
    pipette.attach_to(base.scene)
    ossop.frame().attach_to(base.scene)
    builtins.base = base
    builtins.pipette = pipette

    t = [0.0]
    mid = pipette.crank_range.mean()
    amp = 0.5 * np.ptp(pipette.crank_range)

    def update(dt, t):
        t[0] += dt
        pipette.set_crank(np.clip(mid + amp * np.sin(t[0]),
                                  *pipette.crank_range))

    base.schedule_interval(update, interval=1.0 / 60.0, t=t)
    base.run()
