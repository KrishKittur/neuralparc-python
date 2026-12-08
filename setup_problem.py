"""Build (and cache) everything the online step needs for the drifting demo."""
import os
import pickle

import numpy as np

import config as cfg
import geometry as geo
from matlab_io import load_errors, load_network
from online import NeuralPARC
from rpm import enumerate_regions


def load(verbose=True):
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    cache = os.path.join(cfg.CACHE_DIR, 'regions.pkl')
    Ws, ws = load_network(cfg.NETWORK_PATH, cfg.TRAINDATA_PATH)
    if os.path.exists(cache):
        with open(cache, 'rb') as f:
            regions = pickle.load(f)
    else:
        if verbose:
            print('Enumerating affine regions of the network (one-time)...')
        regions = enumerate_regions(Ws, ws, cfg.k_lo, cfg.k_hi, verbose=verbose)
        with open(cache, 'wb') as f:
            pickle.dump(regions, f)
    e_t_f, e_tilde_ts = load_errors(cfg.ERROR_PATH)
    car = geo.polygon_sweep(cfg.car_length, cfg.car_width, cfg.car_sweep_sides)
    return NeuralPARC(regions, e_t_f, e_tilde_ts, car), (Ws, ws)


def default_scene():
    obstacles = [{'center': ((o['lo'] + o['hi']) / 2).tolist(),
                  'size': (o['hi'] - o['lo']).tolist()} for o in cfg.obstacles]
    goal = {'center': ((cfg.goal_lo[:2] + cfg.goal_hi[:2]) / 2).tolist(),
            'size': (cfg.goal_hi[:2] - cfg.goal_lo[:2]).tolist()}
    return obstacles, goal, float(cfg.goal_lo[2]), float(cfg.goal_hi[2])
