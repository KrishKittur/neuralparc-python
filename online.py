"""Online step: reach-avoid sets for given obstacles and goal.

Port of NeuralPARC/utils/compute_bras.m + find_safe_sample.m, specialised to
a 2D workspace with a goal that is a box in (x, y, heading).

In each affine region r (parameter polygon K_r, map p_t = p_0 + C_t k + d_t):
  BRS_r (workspace projection) = {p_0 : exists k in K_r with final state in G~}
                               = G~_xy (+) (-C_f K'_r) - d_f,
      where K'_r = K_r clipped so the final heading lands in G~_heading.
  BAS_r,j,t = {p_0 : exists k in K_r with p_t or p_t+1 in O~_j,t}, convex-
      hulled over the (t, t+1) pair, exactly as in compute_bras.m.
Any p_0 in BRS_r minus every BAS_r,j,t is safe, and any k from K'_r taking it
to the goal is a certified plan. The MATLAB code samples points from these
sets and tests them with LPs; in 2D the sets are built directly as polygons
(Minkowski sums), which is what makes interactive updates possible.

Translation is cheap: if an obstacle moves by c, its avoid sets move by c. So
avoid sets are cached per obstacle *shape* (centred at the origin) and only
translated when an obstacle is dragged.
"""
import time

import numpy as np
from scipy.optimize import linprog
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

import geometry as geo


class NeuralPARC:
    def __init__(self, regions, e_t_f, e_tilde_ts, car_poly, n_p=2):
        self.regions = regions
        self.e_t_f = e_t_f  # (n_p + n_q,) final-state error bound
        self.e_tilde_ts = e_tilde_ts  # (n_t - 1, n_p) per-step error bound
        self.car_poly = car_poly
        self.n_p = n_p
        self.n_pairs = e_tilde_ts.shape[0]
        self._bas_cache = {}
        self._brs_cache = {}

    # ---- trajectory map helpers -------------------------------------------
    def _block(self, r, t):
        """Rows of (C, d) for position at timestep t (t = 0 is p_0 itself)."""
        if t == 0:
            return np.zeros((self.n_p, r['C'].shape[1])), np.zeros(self.n_p)
        rows = slice(self.n_p * (t - 1), self.n_p * t)
        return r['C'][rows], r['d'][rows]

    # ---- goal ---------------------------------------------------------------
    def _brs_shapes(self, goal_size, heading_lo, heading_hi):
        """Per-region BRS for a goal box of given size centred at the origin."""
        key = (tuple(np.round(goal_size, 6)), round(heading_lo, 6),
               round(heading_hi, 6))
        if key in self._brs_cache:
            return self._brs_cache[key]
        half = np.asarray(goal_size) / 2 - self.e_t_f[:self.n_p]
        h_lo = heading_lo + self.e_t_f[self.n_p]
        h_hi = heading_hi - self.e_t_f[self.n_p]
        out = []
        if np.all(half > 0) and h_lo < h_hi:
            G_xy = geo.box(-half, half)
            for r in self.regions:
                c_q, d_q = r['C'][-1], r['d'][-1]
                K_r = geo.clip(r['verts'], c_q, h_hi - d_q)
                if K_r is not None:
                    K_r = geo.clip(K_r, -c_q, d_q - h_lo)
                if K_r is None:
                    out.append(None)
                    continue
                C_f = r['C'][-1 - self.n_p:-1]
                d_f = r['d'][-1 - self.n_p:-1]
                V = geo.minkowski(G_xy, -(K_r @ C_f.T) - d_f)
                out.append(None if V is None else
                           {'poly': Polygon(V), 'K': K_r})
        else:
            out = [None] * len(self.regions)
        self._brs_cache[key] = out
        return out

    # ---- obstacles ----------------------------------------------------------
    def _bas_shapes(self, obs_size, active):
        """Per-region avoid set for one obstacle box centred at the origin."""
        key = tuple(np.round(obs_size, 6))
        cache = self._bas_cache.setdefault(key, {})
        half = np.asarray(obs_size) / 2
        O_B = geo.minkowski(geo.box(-half, half), self.car_poly)
        for i in active:
            if i in cache:
                continue
            r = self.regions[i]
            V_r = r['verts']
            # Position images of the parameter polygon, one per timestep
            imgs = []
            for t in range(self.n_pairs + 1):
                C_t, d_t = self._block(r, t)
                imgs.append(-(V_r @ C_t.T) - d_t)
            parts = []
            for i_pair in range(self.n_pairs):
                e = self.e_tilde_ts[i_pair]
                O_t = geo.minkowski(O_B, geo.box(-e, e))
                pts = np.vstack([imgs[i_pair], imgs[i_pair + 1]])
                V = geo.minkowski(O_t, pts)  # = O_t (+) hull(pts)
                if V is not None:
                    parts.append(Polygon(V))
            cache[i] = unary_union(parts)
        return cache

    # ---- main entry ---------------------------------------------------------
    def compute(self, obstacles, goal, heading_lo, heading_hi):
        """obstacles: list of {'center', 'size'}; goal: {'center', 'size'}."""
        t0 = time.perf_counter()
        gc = np.asarray(goal['center'], float)
        brs = self._brs_shapes(goal['size'], heading_lo, heading_hi)
        active = [i for i, b in enumerate(brs) if b is not None]
        t1 = time.perf_counter()

        bas_by_obs = [self._bas_shapes(o['size'], active) for o in obstacles]
        t2 = time.perf_counter()

        safe_parts, brs_parts = [], []
        per_region = []
        for i in active:
            b = affinity.translate(brs[i]['poly'], *gc)
            brs_parts.append(b)
            avoid = [affinity.translate(bas[i], *o['center'])
                     for bas, o in zip(bas_by_obs, obstacles)]
            safe = b.difference(unary_union(avoid)) if avoid else b
            if not safe.is_empty:
                safe_parts.append(safe)
                per_region.append((i, safe))
        safe_all = unary_union(safe_parts) if safe_parts else Polygon()
        brs_all = unary_union(brs_parts) if brs_parts else Polygon()
        t3 = time.perf_counter()

        self._last = {'per_region': per_region, 'goal': goal,
                      'heading': (heading_lo, heading_hi)}
        return {
            'safe': safe_all, 'brs': brs_all,
            'n_regions': len(self.regions), 'n_reach_regions': len(active),
            'timing_ms': {'brs': 1e3 * (t1 - t0), 'bas_cache': 1e3 * (t2 - t1),
                          'combine': 1e3 * (t3 - t2)},
        }

    def plan(self, p0):
        """Certified trajectory parameter k for start p0 from the last compute()."""
        from shapely.geometry import Point
        pt = Point(*p0)
        goal = self._last['goal']
        h_lo, h_hi = self._last['heading']
        half = np.asarray(goal['size']) / 2 - self.e_t_f[:self.n_p]
        gc = np.asarray(goal['center'], float)
        for i, safe in self._last['per_region']:
            if not safe.contains(pt):
                continue
            r = self.regions[i]
            C_f = r['C'][-1 - self.n_p:-1]
            d_f = r['d'][-1 - self.n_p:-1]
            c_q, d_q = r['C'][-1], r['d'][-1]
            # Feasibility LP over k: region, goal box, heading interval;
            # maximise the slack so the chosen k sits well inside.
            A = np.vstack([r['A'], C_f, -C_f, c_q, -c_q])
            b = np.concatenate([
                r['b'],
                gc + half - p0 - d_f, -(gc - half - p0 - d_f),
                [h_hi - self.e_t_f[self.n_p] - d_q],
                [-(h_lo + self.e_t_f[self.n_p] - d_q)]])
            k, rad = geo.chebyshev_center(A, b)
            if k is None or rad < 0:
                continue
            traj = np.vstack([p0, p0 + (r['C'][:-1] @ k + r['d'][:-1])
                              .reshape(-1, self.n_p)])
            heading = float(c_q @ k + d_q)
            return {'k': k, 'traj': traj, 'heading': heading, 'region': i}
        return None
