"""Numerical IK: NumIKSolver (damped least squares from given seeds) and
SELIKSolver (seeds from a CVT database of the chain's workspace)."""
import os
import time
import numpy as np
import one.utils.math as oum
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
import one.utils.constant as ouc


class NumIKSolver:
    """Solver for one chain"""

    def __init__(self, chain):
        self._chain = chain
        self._jnts = chain.jnts
        # active subset mapping: chain-index -> active-index
        self._active_pos_in_chain = np.nonzero(
            chain.active_mask)[0].astype(np.int32)

    def fk(self, qs_active, root_tf):
        _, _, tip_tf = self._forward(qs_active, root_tf)
        return tip_tf

    def ik(self, root_rotmat, root_pos, tgt_rotmat, tgt_pos,
           qs_active_init=None, max_iter=50, **kwargs):
        qs, info = self._backward(
            root_rotmat, root_pos, tgt_rotmat,
            tgt_pos, qs_active_init, max_iter)
        if not info["converged"]:
            return []
        else:
            return [qs]

    def ik_partial(self, root_rotmat, root_pos, tgt_pos=None,
                   axis_constraints=None, loc_tf=None,
                   qs_active_init=None, max_iter=50,
                   return_infos=False, **kwargs):
        qs, info = self._backward_partial(
            root_rotmat, root_pos, tgt_pos, axis_constraints, loc_tf,
            qs_active_init=qs_active_init, max_iter=max_iter, **kwargs)
        if not info["converged"]:
            return ([], [info]) if return_infos else []
        return ([qs], [info]) if return_infos else [qs]

    def _backward(self, root_rotmat, root_pos, tgt_rotmat, tgt_pos,
                  qs_active_init=None, max_iter=50,
                  tol_pos=1e-4, tol_rot=1e-3, step_scale=1.0,
                  pos_err_max=0.1, rot_err_max=0.3):
        root_tf = oum.tf_from_pos_rotmat(root_pos, root_rotmat)
        tgt_tf = oum.tf_from_pos_rotmat(tgt_pos, tgt_rotmat)
        if qs_active_init is None:
            qs = (self._chain.lmt_lo + self._chain.lmt_up) * 0.5
        else:
            qs = np.array(qs_active_init, dtype=np.float32)
            assert qs.shape[0] == self._chain.n_active_jnts
        prev_err_norm = np.inf
        for it in range(int(max_iter)):
            _, jacmat, cur_tfmat = self._forward(qs, root_tf)
            delta_p = tgt_tf[:3, 3] - cur_tfmat[:3, 3]
            delta_theta = oum.delta_rotvec_between_rotmats(
                cur_tfmat[:3, :3], tgt_tf[:3, :3])
            delta_x = np.concatenate(
                [delta_p, delta_theta]).astype(np.float32)
            pos_err = np.linalg.norm(delta_p)
            rot_err = np.linalg.norm(delta_theta)
            if pos_err <= tol_pos and rot_err <= tol_rot:
                # if qs out of limits, treat as not converged
                lmt_lo = self._chain.lmt_lo
                lmt_up = self._chain.lmt_up
                if (np.any(qs < lmt_lo - 1e-5)
                        or np.any(qs > lmt_up + 1e-5)):
                    return qs, {"converged": False,
                                "iters": it, "err": delta_x,
                                "reason": "joint_limits_exceeded"}
                return qs, {"converged": True,
                            "iters": it, "err": delta_x}
            # check error increase
            err_norm = np.linalg.norm(delta_x)
            if err_norm > prev_err_norm:
                return qs, {"converged": False,
                            "iters": it, "err": delta_x,
                            "reason": "error_increased"}
            # trust region scaling
            if pos_err > pos_err_max:
                delta_p = delta_p / pos_err * pos_err_max
            if rot_err > rot_err_max:
                delta_theta = delta_theta / rot_err * rot_err_max
            delta_x = np.concatenate(
                [delta_p, delta_theta]).astype(np.float32)
            delta_q = np.linalg.lstsq(jacmat, delta_x, rcond=1e-4)[0]
            # null space optimization
            if self._chain.n_active_jnts > 6:
                J_pinv = np.linalg.pinv(jacmat)
                N = np.eye(self._chain.n_active_jnts) - J_pinv @ jacmat
                # subjective: stay in the middle of joint limits
                q_mid = (self._chain.lmt_lo + self._chain.lmt_up) * 0.5
                k_null = 0.2  # null space gain
                delta_q_secondary = k_null * (q_mid - qs)
                delta_q_null = N @ delta_q_secondary
                delta_q = delta_q + delta_q_null
            qs = qs + step_scale * delta_q
            # # debug purposes
            # new_robot=robot.clone()
            # new_robot.fk(qs)
            # new_robot.attach_to(base.scene)
            # print(delta_x)
        return qs, {"converged": False, "iters": max_iter,
                    "err": delta_x, "reason": "max_iters_reached"}

    def _backward_partial(self, root_rotmat, root_pos, tgt_pos=None,
                          axis_constraints=None, loc_tf=None,
                          qs_active_init=None, max_iter=50,
                          tol_pos=1e-4, tol_axis=1e-3,
                          step_scale=1.0, pos_err_max=0.1,
                          axis_err_max=0.3, pos_weight=1.0,
                          axis_weight=0.2):
        if tgt_pos is None and axis_constraints is None:
            raise ValueError("tgt_pos or axis_constraints must be provided")
        root_tf = oum.tf_from_pos_rotmat(root_pos, root_rotmat)
        loc_tf = oum.ensure_tf(loc_tf)
        loc_pos = loc_tf[:3, 3]
        loc_rotmat = loc_tf[:3, :3]
        tgt_pos = None if tgt_pos is None else np.asarray(
            tgt_pos, dtype=np.float32)
        axis_constraints = oum.parse_axis_constraints(axis_constraints)
        if qs_active_init is None:
            qs = (self._chain.lmt_lo + self._chain.lmt_up) * 0.5
        else:
            qs = np.array(qs_active_init, dtype=np.float32)
            assert qs.shape[0] == self._chain.n_active_jnts
        lmt_lo = self._chain.lmt_lo
        lmt_up = self._chain.lmt_up
        delta_x = np.zeros(0, dtype=np.float32)
        for it in range(int(max_iter)):
            _, jacmat, cur_tip_tf = self._forward(qs, root_tf, local_point=loc_pos)
            cur_pos = cur_tip_tf[:3, :3] @ loc_pos + cur_tip_tf[:3, 3]
            cur_rotmat = cur_tip_tf[:3, :3] @ loc_rotmat
            deltas = []
            jac_rows = []
            pos_err = 0.0
            if tgt_pos is not None:
                delta_p = tgt_pos - cur_pos
                pos_err = np.linalg.norm(delta_p)
                if pos_err > pos_err_max:
                    delta_p = delta_p / pos_err * pos_err_max
                deltas.append(pos_weight * delta_p)
                jac_rows.append(pos_weight * jacmat[:3])
            axis_err = 0.0
            for local_axis, target_axis in axis_constraints:
                cur_axis = oum.unit_vec(
                    cur_rotmat @ local_axis, return_length=False)
                angle = float(oum.axis_angle_error(cur_axis, target_axis))
                axis_err = max(axis_err, angle)
                delta_theta = np.cross(cur_axis, target_axis)
                delta_norm = np.linalg.norm(delta_theta)
                if delta_norm > axis_err_max:
                    delta_theta = delta_theta / delta_norm * axis_err_max
                deltas.append(axis_weight * delta_theta)
                jac_rows.append(axis_weight * jacmat[3:6])
            if pos_err <= tol_pos and axis_err <= tol_axis:
                if (np.any(qs < lmt_lo - 1e-5)
                        or np.any(qs > lmt_up + 1e-5)):
                    return qs, {"converged": False,
                                "iters": it, "err": delta_x,
                                "reason": "joint_limits_exceeded",
                                "pos_err": pos_err,
                                "axis_err": axis_err}
                return qs, {"converged": True,
                            "iters": it, "err": delta_x,
                            "pos_err": pos_err,
                            "axis_err": axis_err}
            delta_x = np.concatenate(deltas).astype(np.float32)
            task_jac = np.vstack(jac_rows).astype(np.float32)
            delta_q = np.linalg.lstsq(task_jac, delta_x, rcond=1e-4)[0]
            qs = np.clip(qs + step_scale * delta_q, lmt_lo, lmt_up)
        return qs, {"converged": False, "iters": max_iter,
                    "err": delta_x, "reason": "max_iters_reached",
                    "pos_err": pos_err, "axis_err": axis_err}

    def _forward(self, qs_active, root_tf, local_point=None):
        if qs_active.shape[0] != self._chain.n_active_jnts:
            raise ValueError(
                f"Expected {self._chain.n_active_jnts} active joints, "
                f"got {len(qs_active)}")
        # embed active qs into full chain qs
        q_chain = np.zeros(self._chain.n_jnts, dtype=np.float32)
        q_chain[self._active_pos_in_chain] = qs_active
        n = self._chain.n_jnts
        # world link frames along chain (base + each joint)
        wd_lnk_tfarr = np.empty((n + 1, 4, 4), dtype=np.float32)
        wd_lnk_tfarr[0] = root_tf
        # world joint frames
        wd_jnt_tfarr = np.empty((n, 4, 4), dtype=np.float32)
        for k in range(n):
            wd_jnt_tfarr[k] = wd_lnk_tfarr[k] @ self._jnts[k].zero_tf
            wd_lnk_tfarr[k + 1] = (
                    wd_jnt_tfarr[k] @ self._jnts[k].motion_tf(q_chain[k]))
        # tip position
        if local_point is None:
            wd_p_tip = wd_lnk_tfarr[-1, :3, 3]
        else:
            wd_p_tip = (wd_lnk_tfarr[-1, :3, :3] @ local_point +
                        wd_lnk_tfarr[-1, :3, 3])
        # Jacobian (6 x n_active)
        jacmat = np.zeros((6, self._chain.n_active_jnts), dtype=np.float32)
        for col, k in enumerate(self._active_pos_in_chain):
            wd_ax_k = wd_jnt_tfarr[k, :3, :3] @ self._jnts[k].ax
            wd_p_k = wd_jnt_tfarr[k, :3, 3]
            if self._jnts[k].jtype == ouc.JntType.REVOLUTE:
                jacmat[3:6, col] = wd_ax_k
                jacmat[0:3, col] = np.cross(wd_ax_k, wd_p_tip - wd_p_k)
            elif self._jnts[k].jtype == ouc.JntType.PRISMATIC:
                jacmat[0:3, col] = wd_ax_k
        return wd_p_tip, jacmat, wd_lnk_tfarr[-1]


class SELIKSolver(NumIKSolver):

    def __init__(self, chain, data_dir,
                 n_cvt=2048, n_pool=200000, n_iter=20):
        super().__init__(chain)
        self.n_cvt = n_cvt
        self.n_pool = n_pool
        self.n_iter = n_iter
        self._k = 16
        # data directory
        self._data_dir = data_dir
        os.makedirs(self._data_dir, exist_ok=True)
        # file prefix
        self._q_path = os.path.join(self._data_dir, "cvt_q.npy")
        self._tf_path = os.path.join(self._data_dir, "cvt_tf.npy")
        self._feat_path = os.path.join(self._data_dir, "cvt_feat.npy")
        self._tree_path = os.path.join(self._data_dir, "cvt_tree.pkl")
        self._jinv_path = os.path.join(self._data_dir, "cvt_jinv.npy")
        # CVT data
        self._cvt_q = None
        self._cvt_tf = None
        self._feat = None
        self._tree = None
        self._cvt_jinv = None
        # try load or build
        if not self._try_load_database():
            print("[CVT] database not found, building ...")
            self.build_and_save_cvt_database()

    def build_and_save_cvt_database(self):
        print("[CVT] building database ...")
        self._build_cvt_database()
        self._save_cvt_database()

    def query_seeds(self, tgt_tf, k=16):
        p = tgt_tf[:3, 3]
        r = oum.rotvec_from_rotmat(tgt_tf[:3, :3])
        feat = np.concatenate([p, r]).astype(np.float32)
        # Widen the KDTree candidate pool, then rerank by linearized
        # joint-space distance ||J^-1 @ (target - seed_tcp)|| so the first
        # seeds passed to the backbone solver actually land in its basin
        # of attraction. Same number (k) of seeds returned to ik().
        k_max = min(self.n_cvt, max(k * 10, 200))
        _, ids = self._tree.query(feat, k=k_max)
        seed_tcp = self._feat[ids]                          # (k_max, 6)
        seed_jinv = self._cvt_jinv[ids]                     # (k_max, n_dof, 6)
        diff = (feat - seed_tcp).astype(np.float32)         # (k_max, 6)
        dq = np.einsum('ijk,ik->ij', seed_jinv, diff)       # (k_max, n_dof)
        score = np.sum(dq * dq, axis=1)
        order = np.argsort(score)
        return self._cvt_q[ids[order[:k]]]

    def ik(self, root_rotmat, root_pos,
           tgt_rotmat, tgt_pos, max_solutions=8,
           ref_qs=None, max_iter=12, **kwargs):
        if self._tree is None:
            raise RuntimeError("CVT database not loaded.")
        root_tf = oum.tf_from_pos_rotmat(root_pos, root_rotmat)
        tgt_tf = oum.tf_from_pos_rotmat(tgt_pos, tgt_rotmat)
        seeds = self.query_seeds(
            np.linalg.inv(root_tf) @ tgt_tf, k=self._k)
        if ref_qs is not None:
            prefer_qs = np.asarray(ref_qs, dtype=np.float32)
            if prefer_qs.shape[0] != self._chain.n_active_jnts:
                raise ValueError(
                    f"prefer_qs must have {self._chain.n_active_jnts} elements "
                    f"(active joints), got {prefer_qs.shape[0]}")
            distances = np.linalg.norm(
                seeds - prefer_qs[np.newaxis, :], axis=1)
            sorted_indices = np.argsort(distances)
            seeds = seeds[sorted_indices]
        sols = []
        for qs0 in seeds:
            qs, info = self._backward(
                root_rotmat, root_pos, tgt_rotmat, tgt_pos,
                qs_active_init=qs0, max_iter=max_iter)
            if not info.get("converged", False):
                # if info.get("reason", "") == "joint_limits_exceeded":
                #     tmp_lft_arm = robot.lft_arm.clone()
                #     tmp_lft_arm.fk(qs=qs)
                #     tmp_lft_arm.attach_to(base.scene)
                #     print(qs)
                #     base.run()
                continue
            sols.append(qs)
            if len(sols) >= max_solutions:
                break
        return sols

    def ik_partial(self, root_rotmat, root_pos, tgt_pos=None,
                   axis_constraints=None, loc_tf=None,
                   tgt_rotmat_hint=None, max_solutions=8,
                   ref_qs=None, max_iter=12, seed_count=None,
                   return_infos=False, **kwargs):
        if self._tree is None:
            raise RuntimeError("CVT database not loaded.")
        loc_tf = oum.ensure_tf(loc_tf)
        root_tf = oum.tf_from_pos_rotmat(root_pos, root_rotmat)
        if tgt_pos is None:
            if ref_qs is None:
                ref_qs = (self._chain.lmt_lo + self._chain.lmt_up) * 0.5
            cur_tip_tf = self.fk(np.asarray(ref_qs, dtype=np.float32), root_tf)
            tgt_pos = (cur_tip_tf @ loc_tf)[:3, 3]
        if tgt_rotmat_hint is None:
            tgt_rotmat_hint = oum.rotmat_from_axis_constraints(
                axis_constraints)
        tgt_frame_tf = oum.tf_from_pos_rotmat(tgt_pos, tgt_rotmat_hint)
        tgt_tip_tf = tgt_frame_tf @ oum.tf_inverse(loc_tf)
        if seed_count is None:
            seed_count = self._k
        seeds = self.query_seeds(
            np.linalg.inv(root_tf) @ tgt_tip_tf, k=max(1, int(seed_count)))
        if ref_qs is not None:
            prefer_qs = np.asarray(ref_qs, dtype=np.float32)
            if prefer_qs.shape[0] != self._chain.n_active_jnts:
                raise ValueError(
                    f"prefer_qs must have {self._chain.n_active_jnts} elements "
                    f"(active joints), got {prefer_qs.shape[0]}")
            distances = np.linalg.norm(
                seeds - prefer_qs[np.newaxis, :], axis=1)
            seeds = seeds[np.argsort(distances)]
        sols = []
        infos = []
        best_info = None
        best_cost = np.inf
        for qs0 in seeds:
            qs, info = self._backward_partial(
                root_rotmat, root_pos, tgt_pos, axis_constraints, loc_tf,
                qs_active_init=qs0, max_iter=max_iter, **kwargs)
            if not info.get("converged", False):
                cost = float(np.linalg.norm(info.get("err", np.inf)))
                if cost < best_cost:
                    best_cost = cost
                    best_info = info
                continue
            sols.append(qs)
            infos.append(info)
            if len(sols) >= max_solutions:
                break
        if not sols and best_info is not None:
            infos.append(best_info)
        return (sols, infos) if return_infos else sols

    def _try_load_database(self):
        if (not os.path.exists(self._q_path) or
                not os.path.exists(self._tf_path) or
                not os.path.exists(self._feat_path) or
                not os.path.exists(self._tree_path)):
            return False
        try:
            self._cvt_q = np.load(self._q_path)
            self._cvt_tf = np.load(self._tf_path)
            self._feat = np.load(self._feat_path)
            import pickle
            self._tree = pickle.load(open(self._tree_path, "rb"))
            if os.path.exists(self._jinv_path):
                self._cvt_jinv = np.load(self._jinv_path)
            else:
                # backfill J^-1 cache for legacy DBs without rebuilding CVT
                print("[CVT] cvt_jinv not found, computing from existing centroids ...")
                self._cvt_jinv = self._compute_cvt_jinv(self._cvt_q)
                np.save(self._jinv_path, self._cvt_jinv)
            print(f"[CVT] database loaded from {self._data_dir}")
            return True
        except Exception as e:
            print(f"[CVT] load failed: {e}")
            return False

    def _compute_cvt_jinv(self, centroids):
        n = centroids.shape[0]
        n_act = self._chain.n_active_jnts
        jinv = np.empty((n, n_act, 6), dtype=np.float32)
        eye4 = np.eye(4, dtype=np.float32)
        for i in range(n):
            _, jacmat, _ = self._forward(centroids[i], root_tf=eye4)
            jinv[i] = np.linalg.pinv(jacmat, rcond=1e-4)
        return jinv

    def _build_cvt_database(self):
        l = self._chain.lmt_lo.astype(np.float32)
        u = self._chain.lmt_up.astype(np.float32)
        dim = self._chain.n_active_jnts
        pool = l + np.random.rand(self.n_pool, dim).astype(np.float32) * (u - l)
        init = l + np.random.rand(self.n_cvt, dim).astype(np.float32) * (u - l)
        centroids, _ = kmeans2(pool, init, iter=self.n_iter, minit='matrix')
        self._cvt_q = centroids.astype(np.float32)
        self._cvt_tf = np.empty((self.n_cvt, 4, 4), dtype=np.float32)
        self._feat = np.empty((self.n_cvt, 6), dtype=np.float32)
        self._cvt_jinv = np.empty((self.n_cvt, dim, 6), dtype=np.float32)
        eye4 = np.eye(4, dtype=np.float32)
        for i in range(self.n_cvt):
            _, jacmat, tf = self._forward(self._cvt_q[i], root_tf=eye4)
            self._cvt_tf[i] = tf
            self._feat[i, :3] = tf[:3, 3]
            self._feat[i, 3:] = oum.rotvec_from_rotmat(tf[:3, :3])
            self._cvt_jinv[i] = np.linalg.pinv(jacmat, rcond=1e-4)
        self._tree = cKDTree(self._feat)
        print(f"[CVT] database built: {self.n_cvt} samples")

    def _save_cvt_database(self):
        np.save(self._q_path, self._cvt_q)
        np.save(self._tf_path, self._cvt_tf)
        np.save(self._feat_path, self._feat)
        np.save(self._jinv_path, self._cvt_jinv)
        import pickle
        pickle.dump(self._tree, open(self._tree_path, "wb"))
        print(f"[CVT] database saved to {self._data_dir}")
