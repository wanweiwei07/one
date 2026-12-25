import numpy as np
import one.geom.geometry as ogg


def convex_hull(geom):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(geom.vs)
    vs = geom.vs
    fs = hull.simplices.astype(np.uint32)
    # ensure outward normals
    # TODO: extract function?
    center = vs.mean(axis=0)
    v0 = vs[fs[:, 0]]
    v1 = vs[fs[:, 1]]
    v2 = vs[fs[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    p = (v0 + v1 + v2) / 3.0
    mask = np.einsum('ij,ij->i', p - center, n) < 0
    fs[mask] = fs[mask][:, [0, 2, 1]]
    return ogg.gen_geom_from_raw(vs, fs)


def fit_plane_from_pts(pts):
    c = pts.mean(axis=0)
    cov = (pts - c).T @ (pts - c) / max(len(pts), 1)
    w, v = np.linalg.eigh(cov)
    n = v[:, 0]  # smallest eigenvalue
    n = n / (np.linalg.norm(n) + 1e-12)
    d = -np.dot(n, c)
    return n.astype(np.float32), float(d)


def _min_area_rect(pts2d, dirs2d=None):
    """Smallest-area rectangle around 2-D points (rotating calipers).

    The best rectangle has one side on an edge of the convex hull of the
    points, so every hull edge direction is tried. ``dirs2d`` gives those
    directions when the caller knows them (e.g. a projected silhouette);
    otherwise they come from the 2-D hull.

    Parameters
    ----------
    pts2d : (N, 2) float array, must contain the hull vertices
    dirs2d : (E, 2) float array or None, candidate side directions

    Returns
    -------
    area : float
    axis : (2,) unit vector along the side that lies on a hull edge
    lo, hi : (2,) bounds of the points in the frame (axis, perp(axis))
    """
    from scipy.spatial import ConvexHull, QhullError
    h = pts2d
    if dirs2d is None:
        try:
            h = pts2d[ConvexHull(pts2d).vertices]
        except QhullError:  # collinear points: a segment
            pass
        dirs2d = np.roll(h, -1, axis=0) - h  # one direction per hull edge
    n = np.linalg.norm(dirs2d, axis=1)
    d = dirs2d[n > 1e-12] / n[n > 1e-12, None]
    if len(d) == 0:
        d = np.array([[1.0, 0.0]])
    a = h @ d.T  # (H, E) coordinates along each edge
    b = h @ np.stack([-d[:, 1], d[:, 0]], axis=1).T  # along each normal
    areas = (a.max(0) - a.min(0)) * (b.max(0) - b.min(0))
    k = int(np.argmin(areas))
    lo = np.array([a[:, k].min(), b[:, k].min()])
    hi = np.array([a[:, k].max(), b[:, k].max()])
    return float(areas[k]), d[k], lo, hi


def fit_obb(vs):
    """Oriented bounding box of points, tight for boxes and symmetric shapes.

    Each face normal of the convex hull is tried as one box axis; the other
    two come from the smallest rectangle around the points projected onto the
    plane normal to it. The box of least volume is kept; normals are tried
    in order of a lower bound (thickness x projected hull area) and the search
    stops once that bound exceeds the best volume. For a box, prism or
    any shape with a hull face on its smallest box the result is exact; it
    does not depend on principal axes, so square or round sections give no
    arbitrary turn (area-weighted PCA does). Flat point sets give a box of
    zero thickness.

    Parameters
    ----------
    vs : (N, 3) float array

    Returns
    -------
    center : (3,) float64
    rotmat : (3, 3) float64, columns are the box axes, det = +1
    half_extents : (3,) float64, along the columns of rotmat
    """
    from scipy.spatial import ConvexHull, QhullError
    vs = np.asarray(vs, dtype=np.float64)
    try:
        hull = ConvexHull(vs)
        pts = vs[hull.vertices]
        normals = hull.equations[:, :3]
        normals, first = np.unique(np.round(normals, 9), axis=0, return_index=True)
        normals = hull.equations[first, :3]  # coplanar facets once
        facet_n = hull.equations[:, :3]
        # lower bound per normal: thickness x area of the projected hull
        # (a rectangle covers the projection; the projected area of a convex
        # body is half the sum of |n . n_f| A_f over its facets)
        tri = vs[hull.simplices]
        fa = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        zs = pts @ normals.T
        lower = (zs.max(0) - zs.min(0)) * 0.5 * (np.abs(normals @ hull.equations[:, :3].T) @ fa)
        order = np.argsort(lower)
    except QhullError:  # flat or degenerate: the normal of the best plane
        hull = None
        pts = vs
        c = vs - vs.mean(axis=0)
        normals = np.linalg.svd(c, full_matrices=False)[2][2:3]
        lower = np.zeros(1)
        order = np.zeros(1, dtype=int)
    best = None
    for i in order:
        if best is not None and lower[i] >= best[0]:
            break  # no remaining normal can give a smaller box
        nz = normals[i] / np.linalg.norm(normals[i])
        t = np.array([1.0, 0.0, 0.0]) if abs(nz[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(nz, t)
        u /= np.linalg.norm(u)
        v = np.cross(nz, u)
        z = pts @ nz
        dz = z.max() - z.min()
        if hull is None:
            area, ax, lo, hi = _min_area_rect(np.stack([pts @ u, pts @ v], axis=1))
        else:
            # the outline of the projection is the projection of the edges
            # between facets facing nz and facets not facing it
            front = facet_n @ nz > 0.0
            f, k = np.nonzero(front[:, None] & ~front[hull.neighbors])
            e0 = hull.simplices[f, (k + 1) % 3]
            e1 = hull.simplices[f, (k + 2) % 3]
            sil = vs[np.unique(np.concatenate([e0, e1]))]
            ev = vs[e1] - vs[e0]
            area, ax, lo, hi = _min_area_rect(
                np.stack([sil @ u, sil @ v], axis=1),
                np.stack([ev @ u, ev @ v], axis=1))
        vol = area * dz
        if best is None or vol < best[0] - 1e-15:
            ex = ax[0] * u + ax[1] * v
            ey = np.cross(nz, ex)
            c2 = (lo + hi) * 0.5
            center = c2[0] * ex + c2[1] * ey + (z.max() + z.min()) * 0.5 * nz
            half = np.array([(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, dz * 0.5])
            best = (vol, center, np.stack([ex, ey, nz], axis=1), half)
    return best[1], best[2], best[3]
