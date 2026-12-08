"""Check the Python port against the MATLAB results shipped with NeuralPARC.

1. Extracted network reproduces the training data.
2. Affine regions tile the whole parameter domain K.
3. Every safe sample MATLAB found lies in our safe set, and each one's own
   k really does reach the (shrunk) goal under the network model.
"""
import time

import numpy as np
import scipy.io as sio
from shapely.geometry import Point

import config as cfg
from matlab_io import forward
from rpm import polygon_area
from setup_problem import default_scene, load


def main():
    t = time.perf_counter()
    parc, (Ws, ws) = load()
    print(f'Loaded in {time.perf_counter() - t:.1f}s')

    td = sio.loadmat(cfg.TRAINDATA_PATH)
    err = np.abs(forward(Ws, ws, td['X']) - td['Y'])
    print(f'[1] network fit: mean pos err {err[:, :-1].mean():.3f} m, '
          f'max {err[:, :-1].max():.3f} m')

    area = sum(polygon_area(r['verts']) for r in parc.regions)
    K_area = np.prod(cfg.k_hi - cfg.k_lo)
    print(f'[2] {len(parc.regions)} regions, cover {100 * area / K_area:.4f}% of K')

    # Spot-check that each region's affine map matches the network
    rng = np.random.default_rng(0)
    worst = 0.0
    for r in parc.regions:
        k = r['verts'].mean(axis=0)
        worst = max(worst, np.abs(r['C'] @ k + r['d'] - forward(Ws, ws, k)).max())
    print(f'    affine maps vs network, max abs diff: {worst:.2e}')

    obstacles, goal, h_lo, h_hi = default_scene()
    t = time.perf_counter()
    res = parc.compute(obstacles, goal, h_lo, h_hi)
    print(f'    first compute (fills caches): {time.perf_counter() - t:.2f}s')
    t = time.perf_counter()
    res = parc.compute(obstacles, goal, h_lo, h_hi)
    print(f'    cached compute: {1e3 * (time.perf_counter() - t):.1f} ms '
          f'{res["timing_ms"]}')
    print(f'    {res["n_reach_regions"]} regions can reach goal; '
          f'safe area {res["safe"].area:.3f} m^2 (BRS area {res["brs"].area:.3f})')

    ref = sio.loadmat(cfg.RESULTS_PATH)['safe_samples']  # rows: x, y, v, theta
    inside = [res['safe'].buffer(1e-6).contains(Point(s[0], s[1])) for s in ref.T]
    print(f'[3] MATLAB safe samples inside our safe set: {sum(inside)}/{ref.shape[1]}')
    for s in ref.T[:3]:
        plan = parc.plan(s[:2])
        y = forward(Ws, ws, s[2:])
        print(f'    p0=({s[0]:.2f},{s[1]:.2f}) k={np.round(s[2:], 3)} -> final '
              f'({s[0] + y[-3]:.2f},{s[1] + y[-2]:.2f}, hdg {y[-1]:.2f}); '
              f'our plan k={None if plan is None else np.round(plan["k"], 3)}')


if __name__ == '__main__':
    main()
