"""COBOTTA (CVR038) with the XM430 pipette: aspirate at one point, dispense at
another, eject the tip at a third, and back -- planned against the robot, the
pipette and the ground, then looped in the viewer.

The 'tip' tcp points straight down at every point; its yaw is free and is
chosen by the planner. Transits are RRT-Connect, strokes are straight lines.

    py -3.12 examples/test_cvr038_mount_xm430pipette.py
"""
import builtins
import numpy as np

import one.utils.math as oum
import one.viewer.world as ovw
import one.scene.scene_object_primitive as ossop
import one.collider.mj_collider as ocm
import one.motion.core.planning_context as omppc
import one.motion.probabilistic.rrt as ompr
import one.motion.interpolation.cartesian as omic
import one.motion.trajectory.totg as omttg
import one.robots.manipulators.denso.cvr038 as ormdc
import one.robots.end_effectors.xm430_pipette as orexp

HOME_QS = np.array([0.0, 0.0, 1.6, 0.0, 0.0, 0.0], dtype=np.float32)
ASPIRATE_POS = np.array([0.22, -0.12, 0.03], dtype=np.float32)
DISPENSE_POS = np.array([0.22, 0.12, 0.03], dtype=np.float32)
EJECT_POS = np.array([0.10, 0.22, 0.06], dtype=np.float32)
HOVER = np.array([0.0, 0.0, 0.06], dtype=np.float32)
DT = 1.0 / 60.0                         # s per frame
V_MAX = np.full(6, 1.0)                 # rad/s
A_MAX = np.full(6, 2.0)                 # rad/s^2
CRANK_SPEED = 1.0                       # rad/s


class Planner:
    """Appends (arm qs, crank q) frames, one per DT, from the last one on."""

    def __init__(self, robot, pipette):
        self.robot, self.pipette = robot, pipette
        self.qs, self.crank = HOME_QS, 0.0
        robot.fk(qs=self.qs)
        collider = ocm.MJCollider(robot, fixtures=[ossop.plane()])
        collider.compile()
        self.ctx = omppc.PlanningContext(collider=collider,
                                         cd_step_size=np.deg2rad(1.0))
        self.rrt = ompr.RRTConnectPlanner(pln_ctx=self.ctx,
                                          extend_step_size=np.deg2rad(5.0))
        self.frames = [(self.qs, self.crank)]

    def _run(self, path):
        _, qs_seq, _, _ = omttg.retime(np.asarray(path), V_MAX, A_MAX, dt=DT)
        self.frames += [(qs, self.crank) for qs in qs_seq]
        self.qs = np.asarray(path[-1], dtype=np.float32)

    def press(self, crank):
        n = int(np.ceil(abs(crank - self.crank) / CRANK_SPEED / DT))
        self.frames += [(self.qs, c)
                        for c in np.linspace(self.crank, crank, n + 1)[1:]]
        self.crank = float(crank)
        self.pipette.set_crank(self.crank)
        self.ctx.clear_cache()          # the collider sees the new linkage

    def move_to(self, qs):
        path = self.rrt.solve(self.qs, qs, max_iters=20000)
        if path is None:
            raise RuntimeError('no transit path')
        self._run(path)

    def stroke(self, pos):
        """The stroke hover -> pos, at the yaw nearest the current joints."""
        tcp = self.pipette.tcp('tip')
        starts = []
        for yaw in np.arange(-np.pi, np.pi, np.deg2rad(15.0)):
            rotmat = (oum.rotmat_from_axangle((0, 0, 1), yaw)
                      @ oum.rotmat_from_axangle((1, 0, 0), np.pi))
            starts += [(np.abs(qs - self.qs).max(), qs, rotmat)
                       for qs in self.robot.ik(pos + HOVER, rotmat, tcp=tcp)
                       if self.ctx.is_state_valid(qs)]
        for _, qs, rotmat in sorted(starts, key=lambda s: s[0]):
            path, _ = omic.linear_to_jpath(
                self.robot, rotmat, pos + HOVER, rotmat, pos,
                pos_step=0.005, ref_qs=qs, tcp=tcp, ctx=self.ctx)
            if path is not None:
                return path
        raise RuntimeError(f'no tool-down stroke to {pos}')

    def down(self, pos):
        path = self.stroke(pos)
        self.move_to(path[0])
        self._run(path)
        return path[::-1]


def plan(robot, pipette):
    """One cycle from home to home, as a list of (arm qs, crank q) frames."""
    press, eject = pipette.crank_range
    planner = Planner(robot, pipette)
    planner.press(press)
    up = planner.down(ASPIRATE_POS)
    planner.press(0.0)                  # plunger back up: aspirate
    planner._run(up)
    up = planner.down(DISPENSE_POS)
    planner.press(press)                # dispense
    planner._run(up)
    planner.press(0.0)
    up = planner.down(EJECT_POS)
    planner.press(eject)
    planner.press(0.0)
    planner._run(up)
    planner.move_to(HOME_QS)
    return planner.frames


if __name__ == '__main__':
    base = ovw.World(cam_pos=(1.0, 0.7, 0.7), cam_lookat_pos=(0.1, 0.0, 0.2))
    builtins.base = base
    ossop.plane().attach_to(base.scene)
    robot = ormdc.CVR038()
    pipette = orexp.XM430Pipette()
    robot.mount(pipette, robot.runtime_lnks[-1], update=True)
    robot.attach_to(base.scene)
    builtins.robot = robot

    frames = plan(robot, pipette)
    print(f'{len(frames)} frames, {len(frames) * DT:.1f} s')
    counter = [0]

    def update(dt):
        qs, crank = frames[counter[0]]
        pipette.set_crank(crank)
        robot.fk(qs=qs)
        counter[0] = (counter[0] + 1) % len(frames)

    base.schedule_interval(update, interval=DT)
    base.run()
