"""Offline step: enumerate the affine regions of the ReLU network over K.

Port of Reachable Polyhedral Marching from NeuralPARC/utils/neuralparc.m and
utils/rpm/. Within one activation pattern the network is affine, y = C k + d,
on the polygon {k : A k <= b}. None of this depends on obstacles or the goal,
so it is computed once and cached.

Difference from the MATLAB: instead of flipping activations with tolerance
comparisons, a neighbour's pattern is found by stepping just across each facet
and running a forward pass. In 2D this is simpler and more robust.
"""
import numpy as np

from geometry import chebyshev_center, halfspace_vertices

EPS = 1e-6  # same tolerance as get_hyperplanes.m


def activation_pattern(Ws, ws, x):
    """get_ap_from_input.m"""
    ap = []
    for W, b in zip(Ws[:-1], ws[:-1]):
        pre = W @ x + b
        ap.append(pre > 0)
        x = np.maximum(pre, 0.0)
    return ap


def pwa_from_pattern(Ws, ws, ap):
    """get_pwa_from_ap.m: region constraints A k <= b and affine map C, d."""
    n_in = Ws[0].shape[1]
    M = np.eye(n_in + 1)
    A_rows, b_rows = [], []
    for W, bias, a in zip(Ws[:-1], ws[:-1], ap):
        W_h = np.block([[W, bias[:, None]], [np.zeros((1, W.shape[1])), 1]])
        M = W_h @ M
        A_bar, b_bar = M[:-1, :-1], -M[:-1, -1]
        norm = np.linalg.norm(A_bar, axis=1)
        live = norm >= EPS
        sign = 1 - 2 * a.astype(float)
        A_i = np.zeros_like(A_bar)
        b_i = np.zeros_like(b_bar)
        A_i[live] = (sign[live, None] * A_bar[live]) / norm[live, None]
        b_i[live] = sign[live] * b_bar[live] / norm[live]
        A_rows.append(A_i)
        b_rows.append(b_i)
        M = np.diag(np.append(a.astype(float), 1.0)) @ M
    W_h = np.block([[Ws[-1], ws[-1][:, None]],
                    [np.zeros((1, Ws[-1].shape[1])), 1]])
    M = W_h @ M
    return np.vstack(A_rows), np.concatenate(b_rows), M[:-1, :-1], M[:-1, -1]


def enumerate_regions(Ws, ws, k_lo, k_hi, seed=None, verbose=True):
    n_k = len(k_lo)
    A_K = np.vstack([np.eye(n_k), -np.eye(n_k)])
    b_K = np.concatenate([k_hi, -k_lo])
    scale = np.linalg.norm(k_hi - k_lo)
    step = 1e-7 * scale

    if seed is None:
        seed = (k_lo + k_hi) / 2
    key = lambda ap: np.concatenate(ap).tobytes()

    queue = [activation_pattern(Ws, ws, seed)]
    visited = {key(queue[0])}
    regions = []
    while queue:
        ap = queue.pop(0)
        A_raw, b_raw, C, d = pwa_from_pattern(Ws, ws, ap)
        live = np.linalg.norm(A_raw, axis=1) > 0
        A = np.vstack([A_raw[live], A_K])
        b = np.concatenate([b_raw[live], b_K])
        center, radius = chebyshev_center(A, b)
        if radius <= 1e-9 * scale:  # empty or lower-dimensional region
            continue
        verts = halfspace_vertices(A, b, center)
        if verts is None:
            continue
        regions.append({'ap': ap, 'A': A, 'b': b, 'verts': verts,
                        'C': C, 'd': d})

        # Neighbours: step across every edge that lies inside K
        n_v = len(verts)
        for i in range(n_v):
            v0, v1 = verts[i], verts[(i + 1) % n_v]
            mid = (v0 + v1) / 2
            edge = v1 - v0
            normal = np.array([edge[1], -edge[0]])  # outward for CCW
            normal /= np.linalg.norm(normal)
            probe = mid + step * normal
            if np.any(probe > k_hi) or np.any(probe < k_lo):
                continue
            nap = activation_pattern(Ws, ws, probe)
            nk = key(nap)
            if nk not in visited:
                visited.add(nk)
                queue.append(nap)
        if verbose and len(regions) % 50 == 0:
            print(f'  {len(regions)} regions, {len(queue)} queued')
    return regions


def polygon_area(V):
    x, y = V[:, 0], V[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
