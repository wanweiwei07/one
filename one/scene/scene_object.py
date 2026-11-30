import one.utils.constant as ouc
import one.geom.loader as ogl
import one.scene.render_model as osrm
import one.scene.scene_node as ossn
import one.scene.collision_shape as osc


class SceneObject(ossn.SceneNode):

    @classmethod
    def from_file(cls, path,
                  loc_rotmat=None, loc_pos=None,  # render model offset
                  collision_type=None, is_floating=False,
                  rgb=None, alpha=1.0, auto_make_collision=True):
        """only allows changing local pose of the visual model.
        auto_make_collision False: keep collision_type but build no collision
        from this file (add it with ``add_collision_from_file``)."""
        instance = cls(collision_type=collision_type,
                       is_floating=is_floating)
        instance.file_path = path
        whole = osrm.RenderModel(geom=ogl.load_geometry(path),
                                 rotmat=loc_rotmat, pos=loc_pos,
                                 rgb=rgb, alpha=alpha)
        parts = (ogl.load_dae_parts(path)
                 if rgb is None and path.lower().endswith(".dae") else [])
        if len({None if c is None else tuple(c) for _, _, c in parts}) > 1:
            # multi-colored DAE: one visual per material, collision from the whole mesh
            for vs, fs, c in parts:
                instance.add_visual(
                    osrm.RenderModel(geom=(vs, fs), rotmat=loc_rotmat, pos=loc_pos,
                                     rgb=c, alpha=alpha),
                    auto_make_collision=False)
            if auto_make_collision:
                instance._auto_make_collision_from_model(whole)
        else:
            instance.add_visual(whole, auto_make_collision=auto_make_collision)
        return instance

    def __init__(self, collision_type=None, is_floating=False, name=None):
        super().__init__()
        self.name = name
        self.file_path = None
        self.visuals = []
        self.collisions = []
        self.toggle_render_collision = False
        self._inrtmat = None
        self._com = None
        self._mass = None
        self._is_floating = is_floating
        self._collision_type = collision_type
        # _collision_type = None: no auto collider generation
        self._seed_collision_role()   # two-way default from is_floating, then sticky

    def attach_to(self, target):
        """Attach to a Scene, or to another SceneObject/Link/MechBase as a
        child node. In the latter case this object is reparented so it follows
        the host; the local pose is interpreted relative to the host."""
        from one.scene.scene import Scene
        from one.robots.base.mech_base import MechBase
        if isinstance(target, Scene):
            target.add(self)
        elif isinstance(target, MechBase):
            # MechBase has no node; default to the last runtime link (flange)
            self.attach_to(target.runtime_lnks[-1])
        elif isinstance(target, SceneObject):
            self.set_parent(target)
        else:
            raise TypeError(f"Unsupported attach target: {type(target)}")

    def detach_from(self, target):
        from one.scene.scene import Scene
        from one.robots.base.mech_base import MechBase
        if isinstance(target, Scene):
            target.remove(self)
        elif isinstance(target, MechBase):
            self.detach_from(target.runtime_lnks[-1])
        elif isinstance(target, SceneObject):
            self.set_parent(None)
        else:
            raise TypeError(f"Unsupported detach target: {type(target)}")

    def add_visual(self, model, auto_make_collision=True):
        self.visuals.append(model)
        if auto_make_collision:
            self._auto_make_collision_from_model(model)

    def add_collision(self, model):
        self.collisions.append(model)

    def add_collision_from_file(self, path, loc_rotmat=None, loc_pos=None):
        """Collision from a mesh file other than the visual one (e.g. a URDF
        <collision> mesh), shaped by this object's collision_type exactly like
        the auto collision of ``from_file`` (use that with
        auto_make_collision=False). loc_rotmat/loc_pos: the file's pose in the
        object frame (URDF <collision><origin>)."""
        m = osrm.RenderModel(geom=ogl.load_geometry(path),
                             rotmat=loc_rotmat, pos=loc_pos)
        self._auto_make_collision_from_model(m, file_path=path)

    def clone(self, postfix="(clone)"):
        """DOES NOT clone the affiliated scene."""
        new = self.__class__(collision_type=self._collision_type,
                             is_floating=self.is_floating)
        new.name = self.name
        new.toggle_render_collision = self.toggle_render_collision
        new.file_path = self.file_path
        new.set_pos_rotmat(pos=self.pos,
                           rotmat=self.rotmat)
        new.set_inertia(self._inrtmat, self._com, self._mass)
        # clone all visuals
        for m in self.visuals:
            new.add_visual(m.clone(), auto_make_collision=False)
        # clone collisions if needed
        for c in self.collisions:
            new.add_collision(c.clone())
        return new

    def set_inertia(self, inrtmat=None, com=None, mass=None):
        if inrtmat is not None:
            self._inrtmat = inrtmat.copy()
        if com is not None:
            self._com = com.copy()
        if mass is not None:
            self._mass = mass

    @property
    def collision_group(self):
        return self._collision_group

    @collision_group.setter
    def collision_group(self, group):
        # The collision ROLE (ACTIVE / STATIC) is INDEPENDENT of is_floating: it is
        # seeded once at construction (floating -> ACTIVE, fixed -> STATIC), then
        # sticky. is_floating is physics only (free joint vs welded), so
        # grasping/mounting a body must NOT reclassify it -- a held object stays
        # ACTIVE and still collides with walls. A free body deliberately pinned as
        # a static obstacle declares STATIC explicitly, e.g.
        # ``obj.collision_group = CollisionGroup.STATIC``.
        self._collision_group = group

    @property
    def collision_affinity(self):
        return int(ouc.CollisionMatrix.DEFAULT[self.collision_group])

    @property
    def is_floating(self):
        return self._is_floating

    @is_floating.setter
    def is_floating(self, flag):
        # physics only (free joint vs welded). The collision role is decoupled --
        # see collision_group -- so this does NOT reclassify the body.
        self._is_floating = flag

    @property
    def rgb(self):
        if not self.visuals:
            return None
        return self.visuals[0].rgb

    @rgb.setter
    def rgb(self, value):
        for model in self.visuals:
            model.rgb = value

    @property
    def alpha(self):
        if not self.visuals:
            return None
        return self.visuals[0].alpha

    @alpha.setter
    def alpha(self, value):
        for model in self.visuals:
            model.alpha = value

    @property
    def rgba(self):
        if not self.visuals:
            return None
        m = self.visuals[0]
        return (*m.rgb, m.alpha)

    @rgba.setter
    def rgba(self, value):
        r, g, b, a = value
        for model in self.visuals:
            model.rgb = (r, g, b)
            model.alpha = a

    @property
    def inrtmat(self):
        if self._inrtmat is None:
            return None
        return self._inrtmat.copy()

    @property
    def com(self):
        if self._com is None:
            return None
        return self._com.copy()

    @property
    def mass(self):
        if self._mass is None:
            return None
        return self._mass

    def _auto_make_collision_from_model(self, m, file_path=None):
        """file_path: the file m was read from (default: this object's file)."""
        file_path = self.file_path if file_path is None else file_path
        if self._collision_type is None:
            print("Auto collision generation skipped for collision_type None.")
            return
        # if self.collisions: TODO: this check seems unnecessary?
        #     print("Auto collision generation skipped because collisions "
        #           "already exist.")
        #     return
        if self._collision_type == ouc.CollisionType.MESH:
            shape = osc.MeshCollisionShape(file_path=file_path,
                                           geom=m.geom,
                                           rotmat=m.rotmat, pos=m.pos)
        elif self._collision_type == ouc.CollisionType.CVXHULL:
            shape = osc.CvxHullCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos, file_path=file_path)
        elif self._collision_type == ouc.CollisionType.SPHERE:
            shape = osc.SphereCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        elif self._collision_type == ouc.CollisionType.CAPSULE:
            shape = osc.CapsuleCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        elif self._collision_type == ouc.CollisionType.CYLINDER:
            shape = osc.CylinderCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        elif self._collision_type == ouc.CollisionType.AABB:
            shape = osc.AABBCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        elif self._collision_type == ouc.CollisionType.OBB:
            shape = osc.OBBCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        elif self._collision_type == ouc.CollisionType.PLANE:
            shape = osc.PlaneCollisionShape.fit_from_geom(
                m.geom, m.rotmat, m.pos)
        self.add_collision(shape)

    def _seed_collision_role(self):
        # Seed the collision role ONCE at construction from is_floating: a free body is
        # a manipulable ACTIVE object, a fixed body is STATIC scenery. This is a
        # smart two-way default -- it spares both objects and scenery an explicit
        # call. The role is then independent of is_floating (it does not re-run on
        # is_floating changes) and can be overridden via the collision_group setter.
        if self._is_floating:
            self._collision_group = ouc.CollisionGroup.ACTIVE
        else:
            self._collision_group = ouc.CollisionGroup.STATIC
