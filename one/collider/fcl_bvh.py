"""CPU triangle-mesh collision detection with an FCL bounding-volume hierarchy.

Drop-in alternative to ``cpu_simd`` (same ``create_detector`` / ``build_batch`` /
``detect_collision[_batch]`` interface and return values) for machines without a
GPU, e.g. CPU-only cluster nodes. ``cpu_simd`` compares every triangle pair of
two meshes, so its cost grows with the product of their triangle counts; FCL
walks a BVH built once per mesh and only tests nearby triangles, which keeps the
check exact while scaling to dense meshes.

Requires the optional dependency ``python-fcl`` (``pip install python-fcl``).
"""
import numpy as np

import one.collider.collision_batch as occb

try:
    import fcl
except ImportError:  # optional dependency
    fcl = None


def available():
    """True when python-fcl can be imported."""
    return fcl is not None


class FCLDetector:
    def __init__(self, max_points=200):
        if fcl is None:
            raise ImportError('fcl_bvh needs python-fcl: pip install python-fcl')
        self.max_points = max_points
        self._models = {}  # key -> (vs, fs, BVHModel); arrays kept alive for id()

    def _model(self, vs, fs):
        key = (id(vs), id(fs))
        hit = self._models.get(key)
        if hit is not None and hit[0] is vs and hit[1] is fs:
            return hit[2]
        m = fcl.BVHModel()
        m.beginModel(len(vs), len(fs))
        m.addSubModel(np.ascontiguousarray(vs, dtype=np.float64),
                      np.ascontiguousarray(fs, dtype=np.int32))
        m.endModel()
        self._models[key] = (vs, fs, m)
        return m

    def _collide(self, model_a, tf_a, model_b, tf_b):
        tf_a = np.asarray(tf_a, dtype=np.float64)
        tf_b = np.asarray(tf_b, dtype=np.float64)
        obj_a = fcl.CollisionObject(model_a, fcl.Transform(tf_a[:3, :3], tf_a[:3, 3]))
        obj_b = fcl.CollisionObject(model_b, fcl.Transform(tf_b[:3, :3], tf_b[:3, 3]))
        req = fcl.CollisionRequest(num_max_contacts=self.max_points, enable_contact=True)
        res = fcl.CollisionResult()
        if fcl.collide(obj_a, obj_b, req, res) == 0:
            return None
        return np.array([c.pos for c in res.contacts], dtype=np.float32).reshape(-1, 3)

    def detect_collision(self, vs_a, fs_a, tf_a, vs_b, fs_b, tf_b):
        """Contact points (n, 3) of two triangle meshes at the given poses, or None.
        BVHs are cached per (vs, fs) array pair, so pass the same arrays to reuse them."""
        return self._collide(self._model(vs_a, fs_a), tf_a, self._model(vs_b, fs_b), tf_b)

    def detect_collision_batch(self, batch):
        """Same contract as ``cpu_simd.CPUDetector.detect_collision_batch``:
        ``(points (n, 3) float32, pair ids (n,) uint32)`` or None."""
        if batch is None or batch.pairs is None or len(batch.pairs) == 0:
            return None
        batch.update_transforms()
        wd_min, wd_max = occb.compute_wd_aabb_batch(batch.aabb_mins, batch.aabb_maxs, batch.tfs)
        ia, ib = batch.pairs[:, 0], batch.pairs[:, 1]
        overlap = ((wd_min[ia] <= wd_max[ib]).all(axis=1) &
                   (wd_max[ia] >= wd_min[ib]).all(axis=1))
        models = getattr(batch, '_fcl_models', None)
        if models is None:
            models = batch._fcl_models = {}
        points_out, pair_ids_out = [], []
        for pid in np.where(overlap)[0]:
            i, j = batch.pairs[pid]
            ms = []
            for k in (i, j):
                if k not in models:
                    v_off, v_cnt, f_off, f_cnt = batch.geom_descs[k]
                    if f_cnt == 0:
                        models[k] = None
                    else:
                        vs = batch.vss[v_off:v_off + v_cnt]
                        fs = batch.fss[f_off:f_off + f_cnt] - v_off
                        models[k] = self._model(vs, fs)
                        self._models.pop((id(vs), id(fs)), None)  # batch owns it
                ms.append(models[k])
            if ms[0] is None or ms[1] is None:
                continue
            pts = self._collide(ms[0], batch.tfs[i], ms[1], batch.tfs[j])
            if pts is None:
                continue
            for p in pts[:self.max_points - len(points_out)]:
                points_out.append(p)
                pair_ids_out.append(pid)
            if len(points_out) >= self.max_points:
                break
        if not points_out:
            return None
        return (np.asarray(points_out, np.float32),
                np.asarray(pair_ids_out, np.uint32))


def create_detector(max_points=200, **_):
    return FCLDetector(max_points=max_points)


def build_batch(items, pairs):
    return occb.CollisionBatch(items, pairs)
