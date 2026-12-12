"""IK through ufca_ik (``pip install ufca-ik``): all solutions of a 6R chain,
any geometry (W. Wan, K. Harada, *Unified, fast, and complete algebraic inverse
kinematics for 6R manipulators*).

A chain of 6 revolute joints is solved directly (MechBase's default for such
chains). A chain of 7 revolute joints -- opt-in, ``add_chain(...,
solver=lambda c: UfcaIKSolver(c, fallback=...))``; 7R chains default to the
numerical SELIK solver -- is solved with one joint held (``lock_idx``, default the 3rd active joint) at
its value in ``ref_qs``, else the mech's current value; if that gives no
solution, at nearby values (``LOCK_STEPS``), and only then by the numerical
fallback. ``ik_partial`` always goes to the
numerical fallback.

The C++ solver (``UfcaIKC``, precompiled in the package) is used by default;
``use_cpp=False``, or a package without the compiled library, uses the NumPy
one (``UfcaIK``).
"""
import numpy as np

import one.utils.constant as ouc
import one.utils.math as oum

import ufca_ik as _ufca

try:
    from ufca_ik import UfcaIKC as _UfcaIKC
except (ImportError, OSError):              # no compiled library for this platform
    _UfcaIKC = None


def _frame_on_axis(o, h):
    """a frame at o with z = h"""
    h = h / np.linalg.norm(h)
    x = np.cross(h, [1.0, 0.0, 0.0] if abs(h[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    G = np.eye(4)
    G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = x, np.cross(h, x), h, o
    return G


def _orthonormal(T):
    """float32 poses are ~1e-7 off SO(3): project the rotation back"""
    T = np.array(T, dtype=float)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


def _revolute_ids(chain):
    """indices into chain.jnts of the active (non-fixed) joints, all revolute"""
    act = [i for i, j in enumerate(chain.jnts) if j.jtype != ouc.JntType.FIXED]
    if not all(chain.jnts[i].jtype == ouc.JntType.REVOLUTE for i in act):
        return None
    return act


class UfcaIKSolver:
    """All IK solutions of a 6R chain (or a 7R chain with one joint held).

    ``fallback``: zero-argument callable building a numerical solver (e.g.
    ``lambda: SELIKSolver(chain, data_dir)``), used for ik_partial and for a
    7R target with no solution at the held angle."""

    # MechBase.ik passes the chain's current active qs as ``cur_qs``
    wants_cur_qs = True
    # 7R: offsets (rad) of the held angle tried in turn when it gives no solution
    LOCK_STEPS = (0.0, 0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.8, -0.8)

    def __init__(self, chain, joint_limits=None, fallback=None,
                 lock_idx=2, use_cpp=True):
        self.chain = chain
        self.joint_limits = (chain.lmt_lo, chain.lmt_up) if joint_limits is None else joint_limits
        self._fallback_factory, self._fallback = fallback, None
        self._rev = _revolute_ids(chain)
        if self._rev is None or len(self._rev) not in (6, 7):
            raise ValueError("UfcaIKSolver needs 6 or 7 revolute joints")
        self.n = len(self._rev)
        self.lock_idx = lock_idx if self.n == 7 else None
        self._cls = _UfcaIKC if (use_cpp and _UfcaIKC is not None) else _ufca.UfcaIK
        self._solver = self._make(None) if self.n == 6 else None
        self._locked_at = None                                      # 7R: the held angle of _solver

    @staticmethod
    def is_applicable(chain, dofs=(6, 7)):
        """all active joints revolute, and as many as one of ``dofs``"""
        rev = _revolute_ids(chain)
        return rev is not None and len(rev) in dofs

    def chain_to_BF(self, locked_q=None):
        """B, F1..F6 with FK = B Rz(q1) F1 ... Rz(q6) F6 (tip in the chain base
        frame), from the home pose; the held joint (7R) turned to ``locked_q``"""
        tf, G, k = np.eye(4), [], 0
        for j in self.chain.jnts:
            tf = tf @ np.asarray(j.zero_tf, float)
            if j.jtype == ouc.JntType.FIXED:
                continue
            if k == self.lock_idx:
                tf = tf @ np.asarray(j.motion_tf(locked_q), float)
            else:
                G.append(_frame_on_axis(tf[:3, 3].copy(), tf[:3, :3] @ np.asarray(j.ax, float)))
            k += 1
        tf = _orthonormal(tf)
        Fs = [np.linalg.inv(G[i]) @ G[i + 1] for i in range(5)] + [np.linalg.inv(G[5]) @ tf]
        return G[0], Fs

    def _make(self, locked_q):
        return self._cls(*self.chain_to_BF(locked_q))

    def ik_all(self, tgt_tf_in_root, locked_q=None, **kwargs):
        T = _orthonormal(tgt_tf_in_root)
        if self.n == 6:
            return [q.astype(np.float32) for q in self._solver.ik(T)]
        if self._locked_at is None or self._locked_at != locked_q:
            self._solver, self._locked_at = self._make(locked_q), locked_q
        out = []
        for q in self._solver.ik(T):
            out.append(np.insert(q, self.lock_idx, locked_q).astype(np.float32))
        return out

    def ik(self, root_rotmat, root_pos, tgt_rotmat, tgt_pos,
           max_solutions=8, ref_qs=None, cur_qs=None, **kwargs):
        args = dict(root_rotmat=root_rotmat, root_pos=root_pos,
                    tgt_rotmat=tgt_rotmat, tgt_pos=tgt_pos,
                    max_solutions=max_solutions, ref_qs=ref_qs)
        if self.n == 6:
            return self._solve(**args, **kwargs)
        src = ref_qs if ref_qs is not None else cur_qs
        if src is None:
            src = (self.chain.lmt_lo + self.chain.lmt_up) * 0.5
        q_ref = float(np.asarray(src)[self.lock_idx])
        lo, hi = self.chain.lmt_lo[self.lock_idx], self.chain.lmt_up[self.lock_idx]
        sols = []
        for d in self.LOCK_STEPS:                                    # the held angle, then nearby ones
            locked_q = q_ref + d
            if not lo <= locked_q <= hi:
                continue
            sols = self._solve(**args, locked_q=locked_q, **kwargs)
            if sols:
                break
        if not sols and self._fallback_factory is not None:
            return self._get_fallback().ik(**args, **kwargs)
        return sols

    def _solve(self, root_rotmat, root_pos, tgt_rotmat, tgt_pos,
               max_solutions=8, ref_qs=None, **kwargs):
        """all solutions in the joint limits, nearest to ``ref_qs`` first"""
        root_tf = oum.tf_from_pos_rotmat(root_pos, root_rotmat)
        tgt_tf = oum.tf_from_pos_rotmat(tgt_pos, tgt_rotmat)
        sols = self._fit_limits(self.ik_all(np.linalg.inv(root_tf) @ tgt_tf, **kwargs))
        if sols and ref_qs is not None:
            ref_qs = np.asarray(ref_qs, dtype=np.float32)
            # rank by 2pi-wrapped (physical) joint distance, then unwrap each
            # solution toward ref so the trajectory has no spurious 2pi jumps
            order = np.argsort([self._wrapped_dist(q, ref_qs) for q in sols])
            sols = [self._unwrap_to_ref(sols[i], ref_qs) for i in order]
        return sols if max_solutions is None else sols[:max_solutions]

    @staticmethod
    def _wrapped_dist(q, ref_qs):
        """physical joint distance, each difference wrapped into [-pi, pi]"""
        d = (q - ref_qs + np.pi) % (2.0 * np.pi) - np.pi
        return float(np.linalg.norm(d))

    def _unwrap_to_ref(self, q, ref_qs):
        """shift each joint by the multiple of 2pi nearest to ref_qs, unless
        that crosses its limits"""
        qu = q + np.round((ref_qs - q) / (2.0 * np.pi)) * (2.0 * np.pi)
        if self.joint_limits is not None:
            lo, hi = self.joint_limits
            qu = np.where((qu < lo) | (qu > hi), q, qu)
        return qu.astype(np.float32)

    def _fit_limits(self, qs_list, tol=1e-6):
        """keep the solutions inside the joint limits; a joint outside its
        range first tries its 2pi equivalent (ik_all gives angles near
        [-pi, pi], a range may lie elsewhere, e.g. [0, 2pi])"""
        if self.joint_limits is None:
            return qs_list
        lo = np.asarray(self.joint_limits[0], dtype=np.float64)
        hi = np.asarray(self.joint_limits[1], dtype=np.float64)
        out = []
        for q in qs_list:
            q = np.asarray(q, dtype=np.float64)
            outside = (q < lo - tol) | (q > hi + tol)
            fitted = np.where(outside, lo + np.mod(q - lo, 2.0 * np.pi), q)
            if np.all(fitted <= hi + tol) and np.all(fitted >= lo - tol):
                out.append(np.clip(fitted, lo, hi).astype(np.float32))
        return out

    def _get_fallback(self):
        if self._fallback is None:
            if self._fallback_factory is None:
                raise NotImplementedError("UfcaIKSolver: needs a numerical fallback solver")
            self._fallback = self._fallback_factory()
        return self._fallback

    def ik_partial(self, *args, **kwargs):
        """under-constrained targets: the numerical fallback"""
        kwargs.pop('cur_qs', None)
        return self._get_fallback().ik_partial(*args, **kwargs)
