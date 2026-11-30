"""General 6R analytic IK: elimination (Raghavan-Roth) + DFT + eigenproblems, one variable at a time.

Works for any chain of 6 revolute joints -- no special structure (spherical wrist,
parallel axes, ...) is assumed. Returns all solutions (up to 16).

Outline (see documents/slides/fft_ik_explained.pdf for the full story)
    FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6        (B, F_i built from the chain)
    1. q6 drops out of columns 3, 4 of  A3 A4 A5 = A2^-1 A1^-1 T F6^-1 Rz(-q6)
    2. 14 Raghavan-Roth quantities r of those columns; the right side
       r(q1, q2) = Q m12 + q0 -> Q, q0 by a 3x3-grid 2-D DFT; N = left null space of Q (SVD)
    3. N (left side - q0) = 0: 6 equations in q3, q4, q5; with z = e^{iq} and one extra
       copy times z4 they form Sigma(q3) v = 0, Sigma 12x12, v = (1, z5, z5^2, z4, ..., z4^3 z5^2)
    4. Sigma(q3) = S- e^{-iq3} + S0 + S+ e^{iq3}: S from 3 values of q3 (3-point DFT);
       (S+ z^2 + S0 z + S-) v = 0 -> 24x24 eigenproblem, keep |z| = 1 -> q3
    5. per root: q4 from a 6x6 eigenproblem, q5 from a quadratic (so solutions sharing q3, e.g. a
       wrist flip, need no special care);  q3, q4, q5 -> m12 -> q1, q2;  rest -> q6;  Newton polish
The 12 cyclic / reversed write-ups of the loop ("routes") are equivalent, but on special geometry
(spherical wrist, parallel axes, ...) some lose solutions: Sigma singular for every q3, or Q of
rank < 8 so q1, q2 cannot be recovered. Which ones depends only on the geometry, so the route(s)
are chosen once per chain (select_routes: rank tests + an FK -> IK round trip) and reused.
"""
import math
import time

import numpy as np

import one.robots.base.kine.anaik as orbka
import one.utils.constant as ouc


_SHIFTS = (0.31 + 0.47j, -0.53 + 0.29j, 0.17 - 0.61j)              # fixed, off the unit circle


def eigvals_pencil(A, B):
    """finite eigenvalues l of A x = l B x with NumPy only (replaces scipy.linalg.eigvals(A, B)).
    Shift and invert: for a shift s with A - s B regular, the eigenvalues m of (A - s B)^-1 B give
    l = s + 1/m, and m = 0 marks an infinite eigenvalue (singular B), which is dropped."""
    for s in _SHIFTS:
        M = A - s * B
        if np.linalg.cond(M) < 1e10:
            break
    m = np.linalg.eigvals(np.linalg.solve(M, B))
    m = m[np.abs(m) > 1e-12 * max(np.abs(m).max(), 1e-300)]
    return s + 1 / m


# ---------------------------------------------------------------- small helpers
def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def _rz_b(t):
    """Rz for an array of angles: (n,) -> (n, 4, 4)"""
    t = np.asarray(t, float)
    m = np.zeros(t.shape + (4, 4))
    c, s = np.cos(t), np.sin(t)
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -s, s, c
    m[..., 2, 2] = m[..., 3, 3] = 1.0
    return m


def _fk_batch(Q, Fs, B, frames=False):
    """FK of many configurations: Q (n, k) -> (n, 4, 4); frames: also world joint axes / origins (n, k, 3)"""
    Q = np.atleast_2d(Q)
    M = np.broadcast_to(B, (len(Q), 4, 4)).copy()
    k = Q.shape[1]
    if frames:
        W, O = np.empty((len(Q), k, 3)), np.empty((len(Q), k, 3))
    for j in range(k):
        if frames:
            W[:, j], O[:, j] = M[:, :3, 2], M[:, :3, 3]
        M = M @ _rz_b(Q[:, j]) @ Fs[j]
    return (M, W, O) if frames else M


def _pose_res_batch(Q, Fs, B, T):
    M = _fk_batch(Q, Fs, B)
    return np.concatenate([M[:, :3, 3] - T[:3, 3], (M[:, :3, :3] - T[:3, :3]).reshape(len(M), 9)], 1)


def _polish_batch(Q, Fs, B, T, iters=6, tol=2e-15):
    """Newton on the 12 pose residuals, all configurations at once, analytic Jacobian:
    joint k turns the rest of the chain about world axis w_k through o_k, so
    dp/dq_k = w_k x (p - o_k),  dR/dq_k = [w_k]x R."""
    Q = np.array(Q, float)
    for _ in range(iters):
        M, W, O = _fk_batch(Q, Fs, B, frames=True)
        p, Rm = M[:, :3, 3], M[:, :3, :3]
        r = np.concatenate([p - T[:3, 3], (Rm - T[:3, :3]).reshape(len(Q), 9)], 1)
        act = np.abs(r).max(1) >= tol
        if not act.any():
            break
        W, O, p, Rm, r = W[act], O[act], p[act], Rm[act], r[act]
        d = p[:, None, :] - O
        J = np.empty((len(r), 12, 6))
        J[:, 0] = W[..., 1] * d[..., 2] - W[..., 2] * d[..., 1]
        J[:, 1] = W[..., 2] * d[..., 0] - W[..., 0] * d[..., 2]
        J[:, 2] = W[..., 0] * d[..., 1] - W[..., 1] * d[..., 0]
        Sk = np.zeros(W.shape[:2] + (3, 3))                          # [w_k]x
        Sk[..., 0, 1], Sk[..., 0, 2], Sk[..., 1, 2] = -W[..., 2], W[..., 1], -W[..., 0]
        Sk[..., 1, 0], Sk[..., 2, 0], Sk[..., 2, 1] = W[..., 2], -W[..., 1], W[..., 0]
        J[:, 3:] = (Sk @ Rm[:, None]).reshape(len(r), 6, 9).transpose(0, 2, 1)
        dq = (np.linalg.pinv(J) @ r[..., None])[..., 0]
        Q[act] -= dq
        if np.abs(dq).max() < 1e-15:
            break
    return Q


def _q14(M):
    """the 14 Raghavan-Roth quantities of a 4x4 matrix or a stack (..., 4, 4) -> (..., 14)"""
    l, p = M[..., :3, 2], M[..., :3, 3]
    pp, pl = np.sum(p * p, -1), np.sum(p * l, -1)
    px = np.stack([p[..., 1] * l[..., 2] - p[..., 2] * l[..., 1],
                   p[..., 2] * l[..., 0] - p[..., 0] * l[..., 2],
                   p[..., 0] * l[..., 1] - p[..., 1] * l[..., 0]], -1)
    return np.concatenate([l, p, pp[..., None], pl[..., None], px, pp[..., None] * l - 2 * pl[..., None] * p], -1)


# every quantity is degree 1 in each of its two angles: a 3x3 grid + 2-D DFT gives the coefficients exactly
_G = 2 * np.pi * np.arange(3) / 3
_RZ_NEG = np.array([_rz(-a) for a in _G])


def _coeffs_from_grid(Y):
    """(3, 3, 14) values on the grid -> C (14 x 9) for the monomials
    s_a s_b, s_a c_b, c_a s_b, c_a c_b, s_a, c_a, s_b, c_b, 1"""
    c = np.fft.fft2(Y, axes=(0, 1)) / 9                          # c[k_a, k_b], k = 0, 1, -1 (index 2)
    pp, pm, p0, q0_ = c[1, 1], c[1, 2], c[1, 0], c[0, 1]
    return np.stack([-2 * (pp - pm).real, -2 * (pp + pm).imag, -2 * (pp - pm).imag, 2 * (pp + pm).real,
                     -2 * p0.imag, 2 * p0.real, -2 * q0_.imag, 2 * q0_.real, c[0, 0].real], axis=1)


def _unique(qs, tol=1e-4):
    out = []
    for q in qs:
        if all(np.linalg.norm((q - u + np.pi) % (2 * np.pi) - np.pi) > tol for u in out):
            out.append(q)
    return out


# ---------------------------------------------------------------- one elimination route
class _Route:
    """IK of B Rz(q1)F1 ... Rz(q6)F6 = T, eliminating q3."""

    def __init__(self, Fs, B, T, full_rank=False):
        self.Fs, self.B, self.T = Fs, B, T
        Ti = np.linalg.inv(B) @ T @ np.linalg.inv(Fs[5])           # Rz(q6) drops out of cols 3, 4
        F1i, F2i = np.linalg.inv(Fs[0]), np.linalg.inv(Fs[1])
        M1 = np.einsum('ij,ajk,kl->ail', F1i, _RZ_NEG, Ti)          # F1^-1 Rz(-q1) Ti   (a: q1)
        M2 = np.einsum('ij,bjk->bik', F2i, _RZ_NEG)                  # F2^-1 Rz(-q2)      (b: q2)
        Q = _coeffs_from_grid(_q14(np.einsum('bij,ajk->abik', M2, M1)))
        self.Q8, self.qc = Q[:, :8], Q[:, 8]
        U, _, _ = np.linalg.svd(self.Q8)
        self.N = U[:, 8:].T                                          # 6 x 14, N Q8 = 0
        G4 = np.array([_rz(a) @ Fs[3] for a in _G])
        G5 = np.array([_rz(b) @ Fs[4] for b in _G])
        self.G45 = np.einsum('aij,bjk->abik', G4, G5)                # (3, 3, 4, 4), independent of q3
        self.F6i = np.linalg.inv(Fs[5])
        self._S = None
        self.r = 12 if full_rank else None

    def sigma(self, t3):
        """12x12 Sigma(t3) in the basis z4^i z5^j"""
        Y = _q14(np.einsum('ij,abjk->abik', _rz(t3) @ self.Fs[2], self.G45))
        c = np.fft.fft2(Y, axes=(0, 1)) / 9
        c[0, 0] -= self.qc
        Hz = np.einsum('rk,abk->rab', self.N, c)[:, [2, 0, 1]][:, :, [2, 0, 1]]
        Sig = np.zeros((12, 4, 3), complex)
        Sig[:6, :3, :] = Hz
        Sig[6:, 1:, :] = Hz                                          # the copy times z4
        return Sig.reshape(12, 12)

    def raw_S(self):
        if self._S is None:
            t = 2 * np.pi * np.arange(3) / 3
            c = np.fft.fft(np.array([self.sigma(x) for x in t]), axis=0) / 3
            self._S = (c[2], c[0], c[1])                             # S_-, S_0, S_+
        return self._S

    def setup_rank(self, rel_tol=1e-9, seed=5):
        rng = np.random.default_rng(seed)
        Sm, S0, Sp = self.raw_S()
        svs = [np.linalg.svd(Sm * np.exp(-1j * t) + S0 + Sp * np.exp(1j * t), compute_uv=False)
               for t in rng.uniform(-np.pi, np.pi, 3)]
        self.r = int(min(np.sum(sv / sv[0] > rel_tol) for sv in svs))
        return self.r

    def roots_q3(self, root_tol=2e-3, same=1e-9):
        """distinct real roots t3 of det Sigma: unit-circle eigenvalues of the 24x24 linearization of
        z Sigma = S+ z^2 + S0 z + S-  (QZ when S+ is ill-conditioned)"""
        Sm, S0, Sp = self.raw_S()
        sc = max(np.abs(Sm).max(), np.abs(S0).max(), np.abs(Sp).max())
        A, Bm, Cm = Sp / sc, S0 / sc, Sm / sc
        I, Z = np.eye(12), np.zeros((12, 12))
        if np.linalg.cond(A) < 1e8:
            z = np.linalg.eigvals(np.block([[Z, I], [-np.linalg.solve(A, Cm), -np.linalg.solve(A, Bm)]]))
        else:
            z = eigvals_pencil(np.block([[Z, I], [-Cm, -Bm]]), np.block([[I, Z], [Z, A]]))
        th = np.sort(np.angle(z[np.isfinite(z) & (np.abs(np.abs(z) - 1) < root_tol)]))
        return th[np.r_[True, np.diff(th) > same]] if len(th) else th

    _R3 = np.random.default_rng(7).standard_normal((3, 6))           # fixed random 3x6 projection

    def roots_q4q5(self, t3, root_tol=2e-3, sing_tol=1e-6):
        """Sequential, for all roots t3 at once.  For a known t3 the six equations H(t3) y = 0 read
        C(z4) (1, z5, z5^2)^T = 0, C (6x3) quadratic in z4.  q4: det(R C(z4)) = 0 with a fixed random
        3x6 R, a 6x6 eigenproblem (stacked over the roots); C(z4) must then be singular.  q5: the dominant
        row combination of C(z4) is a quadratic in z5; both roots are candidates (two solutions may share
        q3 and q4) and must satisfy all six equations.  Returns (t3, t4, t5) arrays of candidates."""
        t3 = np.asarray(t3, float)
        m = len(t3)
        Sm, S0, Sp = self.raw_S()
        e = np.exp(1j * t3)[:, None, None]
        Hz = (Sm[:6, :9] / e + S0[:6, :9] + Sp[:6, :9] * e).reshape(m, 6, 3, 3)   # [., row, z4^a, z5^b]
        C0, C1, C2 = Hz[:, :, 0, :], Hz[:, :, 1, :], Hz[:, :, 2, :]
        A0, A1, A2 = self._R3 @ C0, self._R3 @ C1, self._R3 @ C2
        I, Z = np.eye(3), np.zeros((3, 3))
        z4 = np.full((m, 6), np.nan, complex)
        good = np.linalg.cond(A2) < 1e8
        if good.any():
            Ai = np.linalg.inv(A2[good])
            M = np.zeros((int(good.sum()), 6, 6), complex)
            M[:, :3, 3:] = I
            M[:, 3:, :3] = -Ai @ A0[good]
            M[:, 3:, 3:] = -Ai @ A1[good]
            z4[good] = np.linalg.eigvals(M)
        for i in np.where(~good)[0]:
            z = eigvals_pencil(np.block([[Z, I], [-A0[i], -A1[i]]]), np.block([[I, Z], [Z, A2[i]]]))
            z4[i, :len(z)] = z
        idx, col = np.where(np.isfinite(z4) & (np.abs(np.abs(z4) - 1) < root_tol))
        if not len(idx):
            return np.zeros(0), np.zeros(0), np.zeros(0)
        z = z4[idx, col] / np.abs(z4[idx, col])
        Cz = C0[idx] + C1[idx] * z[:, None, None] + C2[idx] * (z * z)[:, None, None]
        U, s, _ = np.linalg.svd(Cz)
        keep = s[:, -1] <= sing_tol * s[:, 0]                             # else a root of the projection only
        idx, z, Cz, U, s = idx[keep], z[keep], Cz[keep], U[keep], s[keep]
        c = np.einsum('ni,nij->nj', U[:, :, 0].conj(), Cz)                # coefficients of 1, z5, z5^2
        disc = np.sqrt(c[:, 1] ** 2 - 4 * c[:, 2] * c[:, 0])
        with np.errstate(divide='ignore', invalid='ignore'):
            W = np.stack([(-c[:, 1] + disc) / (2 * c[:, 2]), (-c[:, 1] - disc) / (2 * c[:, 2])], 1)
        rows, k = np.where(np.isfinite(W) & (np.abs(np.abs(W) - 1) < root_tol))
        w = W[rows, k] / np.abs(W[rows, k])
        y = np.stack([np.ones_like(w), w, w * w], 1)
        fine = np.linalg.norm(np.einsum('nij,nj->ni', Cz[rows], y), axis=1) <= 1e-6 * s[rows, 0] * np.sqrt(3)
        rows, w = rows[fine], w[fine]
        return t3[idx[rows]], np.angle(z[rows]), np.angle(w)

    def _complete(self, t3, t4, t5):
        """q1, q2 from the 14 equations (linear in m8), q6 from the rest, Newton polish"""
        n = len(t3)
        F = self.Fs
        rhs = _q14(_rz_b(t3) @ F[2] @ _rz_b(t4) @ F[3] @ _rz_b(t5) @ F[4]) - self.qc
        if not hasattr(self, "Q8p"):
            self.Q8p = np.linalg.pinv(self.Q8)
        m12 = rhs @ self.Q8p.T
        Q = np.stack([np.arctan2(m12[:, 4], m12[:, 5]), np.arctan2(m12[:, 6], m12[:, 7]), t3, t4, t5,
                      np.zeros(n)], 1)
        A15 = _fk_batch(Q[:, :5], F[:5], self.B)
        R6 = A15[:, :3, :3].transpose(0, 2, 1) @ (self.T @ self.F6i)[:3, :3]
        Q[:, 5] = np.arctan2(R6[:, 1, 0], R6[:, 0, 0])
        return list(_polish_batch(Q, F, self.B, self.T))

    def solve(self):
        t3, t4, t5 = self.roots_q4q5(self.roots_q3())
        return self._complete(t3, t4, t5) if len(t3) else []


def _routes(Fs, B, T):
    """12 equivalent write-ups of the loop. Each: (Fs', B', T', back(q') -> q)"""
    I4 = np.eye(4)
    out = []
    for rev in (False, True):
        if not rev:
            G, Bg, Tg, back = list(Fs), B, T, (lambda q: q)
        else:
            Finv = [np.linalg.inv(F) for F in Fs]
            G = [Finv[4 - i] for i in range(5)] + [np.linalg.inv(B)]
            Bg, Tg, back = Finv[5], np.linalg.inv(T), (lambda q: -np.asarray(q)[::-1])
        for k in range(6):
            if k == 0:
                out.append((G, Bg, Tg, back))
                continue
            Gk = G[k:][:-1] + [G[5] @ np.linalg.inv(Tg) @ Bg] + G[:k]
            perm = list(range(k, 6)) + list(range(k))

            def back_k(q, perm=perm, back=back):
                qo = np.empty(6)
                qo[perm] = q
                return back(qo)
            out.append((Gk, I4, I4, back_k))
    order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]                 # (fwd,0) (rev,0) (fwd,1) ...
    return [out[i] for i in order]


def _frame_on_axis(o, h):
    h = h / np.linalg.norm(h)
    x = np.cross(h, [1.0, 0.0, 0.0] if abs(h[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    G = np.eye(4)
    G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = x, np.cross(h, x), h, o
    return G


class TrigoIK(orbka.AnaIKBase):
    """Analytic IK for any 6R chain (all solutions, up to 16).

    ik_partial is not analytic: it is forwarded to a numerical solver built lazily by
    ``fallback`` (a zero-argument callable, e.g. lambda: SELIKSolver(chain, data_dir))."""

    def __init__(self, chain, joint_limits=None, fallback=None, tol=1e-8):
        super().__init__(chain, joint_limits=joint_limits)
        self._fallback_factory, self._fallback = fallback, None
        self.tol = tol
        self.B, self.Fs = self.chain_to_F(chain)
        self._routes_sel = None                                      # route(s) chosen once per chain
        self._degenerate = False                                     # no usable route at all

    @staticmethod
    def is_applicable(chain):
        """6 active joints, all revolute"""
        act = [j for j in chain.jnts if j.jtype != ouc.JntType.FIXED]
        return len(act) == 6 and all(j.jtype == ouc.JntType.REVOLUTE for j in act)

    @staticmethod
    def chain_to_F(chain):
        """B, F1..F6 with FK = B Rz(q1) F1 ... Rz(q6) F6 (tip link in the chain base frame), from the
        home pose: rotating about axis h through o by q is G Rz(q) G^-1 for a frame G at o with z = h"""
        tf = np.eye(4)
        G = []
        for j in chain.jnts:
            tf = tf @ np.asarray(j.zero_tf, float)
            if j.jtype == ouc.JntType.REVOLUTE:
                G.append(_frame_on_axis(tf[:3, 3].copy(), tf[:3, :3] @ np.asarray(j.ax, float)))
        if len(G) != 6:
            raise ValueError(f"TrigoIK needs 6 revolute joints, got {len(G)}")
        U, _, Vt = np.linalg.svd(tf[:3, :3])                         # float32 data: re-orthonormalise
        tf[:3, :3] = U @ Vt
        Fs = [np.linalg.inv(G[i]) @ G[i + 1] for i in range(5)] + [np.linalg.inv(G[5]) @ tf]
        return G[0], Fs

    def _fk(self, q):
        return _fk_batch(np.asarray(q, float)[None], self.Fs, self.B)[0]

    def _solve_routes(self, T, idx):
        rts = _routes(self.Fs, self.B, T)
        cand = []
        for j in idx:
            G, Bg, Tg, back = rts[j]
            cand += [back(q) for q in _Route(G, Bg, Tg, full_rank=True).solve()]
        if not cand:
            return []
        ok = np.abs(_pose_res_batch(np.array(cand), self.Fs, self.B, T)).max(1) < self.tol
        return _unique([(q + np.pi) % (2 * np.pi) - np.pi for q, g in zip(cand, ok) if g])

    def select_routes(self, n_samples=60, seed=0):
        """Choose the route(s) once for this chain (depends only on the geometry, not on the target).
        Candidates: Sigma full rank (12) and Q full rank (8), else solutions are lost. Each candidate is
        then verified: FK of random joint values -> IK must give those joint values back. Among the routes
        passing every sample the fastest is used alone; if none does, a few routes are united."""
        rng = np.random.default_rng(seed)
        qs = rng.uniform(-np.pi, np.pi, (n_samples, 6))
        Ts = [self._fk(q) for q in qs]
        cands = []
        for j, (G, Bg, Tg, _) in enumerate(_routes(self.Fs, self.B, Ts[0])):
            rt = _Route(G, Bg, Tg)
            if rt.setup_rank() == 12 and np.linalg.matrix_rank(rt.Q8, 1e-9 * np.abs(rt.Q8).max()) == 8:
                cands.append(j)
        hit, cost = {}, {}
        for j in cands:
            t0 = time.perf_counter()
            hit[j] = np.array([any(np.linalg.norm((s - q + np.pi) % (2 * np.pi) - np.pi) < 1e-4
                                   for s in self._solve_routes(T, [j])) for q, T in zip(qs, Ts)])
            cost[j] = time.perf_counter() - t0
        full = [j for j in cands if hit[j].all()]
        if full:
            self._routes_sel = [min(full, key=lambda j: cost[j])]
            return self._routes_sel
        sel, covered = [], np.zeros(n_samples, bool)                 # greedy union
        for j in sorted(hit, key=lambda j: -hit[j].sum()):
            if (hit[j] & ~covered).any():
                sel.append(j)
                covered |= hit[j]
        self._routes_sel = sel
        self._degenerate = not sel                                   # e.g. a chain with self-motion
        return sel

    def ik_all(self, tgt_tf_in_root, **kwargs):
        if self._routes_sel is None:
            self.select_routes()
        if self._degenerate:
            return []
        T = np.array(tgt_tf_in_root, dtype=float)
        U, _, Vt = np.linalg.svd(T[:3, :3])                          # float32 poses are ~1e-7 off SO(3)
        T[:3, :3] = U @ Vt
        return [q.astype(np.float32) for q in self._solve_routes(T, self._routes_sel)]

    def ik(self, *args, **kwargs):
        sols = super().ik(*args, **kwargs)
        if self._degenerate and self._fallback_factory is not None:  # geometry TrigoIK cannot handle
            return self._get_fallback().ik(*args, **kwargs)
        return sols

    def _get_fallback(self):
        if self._fallback is None:
            if self._fallback_factory is None:
                raise NotImplementedError("TrigoIK: needs a numerical fallback solver")
            self._fallback = self._fallback_factory()
        return self._fallback

    def ik_partial(self, *args, **kwargs):
        """under-constrained targets are not analytic: forwarded to the numerical fallback"""
        return self._get_fallback().ik_partial(*args, **kwargs)
