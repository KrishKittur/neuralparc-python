"""Small 2D convex-polygon helpers. Polygons are (N, 2) vertex arrays, CCW."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError


def hull(points):
    """Convex hull of a point cloud as a CCW vertex array (None if degenerate)."""
    points = np.asarray(points, dtype=float)
    try:
        h = ConvexHull(points)
    except QhullError:
        return None
    return points[h.vertices]


def minkowski(P, Q):
    """Minkowski sum of two convex polygons given by vertices."""
    return hull((P[:, None, :] + Q[None, :, :]).reshape(-1, 2))


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]],
                     [hi[0], hi[1]], [lo[0], hi[1]]])


def chebyshev_center(A, b):
    """Largest inscribed ball in {x : A x <= b}. Returns (center, radius)."""
    norms = np.linalg.norm(A, axis=1)
    n = A.shape[1]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=np.hstack([A, norms[:, None]]), b_ub=b,
                  bounds=[(None, None)] * n + [(0, None)], method='highs')
    if res.status != 0:
        return None, -np.inf
    return res.x[:n], res.x[-1]


def halfspace_vertices(A, b, interior):
    """Vertices (CCW) of the bounded 2D polygon {x : A x <= b}."""
    hs = HalfspaceIntersection(np.hstack([A, -b[:, None]]), interior)
    return hull(hs.intersections)


def clip(P, a, b):
    """Clip convex polygon P to the half-plane a . x <= b (Sutherland-Hodgman)."""
    out = []
    n = len(P)
    for i in range(n):
        cur, nxt = P[i], P[(i + 1) % n]
        fc, fn = a @ cur - b, a @ nxt - b
        if fc <= 0:
            out.append(cur)
        if fc * fn < 0:
            out.append(cur + (nxt - cur) * (fc / (fc - fn)))
    if len(out) < 3:
        return None
    return hull(np.array(out))


def polygon_sweep(length, width, n):
    """Circumscribed n-gon around the car's bounding circle (polygon_sweep.m)."""
    r = np.hypot(length, width) / 2
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    A = np.stack([np.cos(th), np.sin(th)], axis=1)
    return halfspace_vertices(A, r * np.ones(n), np.zeros(2))
