"""Drift-parking setup, copied from NeuralPARC/drifting/init_drifting.m."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'NeuralPARC', 'drifting', 'data')
CACHE_DIR = os.path.join(HERE, 'cache')

DEMO = 'drifting'
NETWORK_PATH = os.path.join(DATA_DIR, f'{DEMO}_network.mat')
TRAINDATA_PATH = os.path.join(DATA_DIR, f'{DEMO}_traindata.mat')
ERROR_PATH = os.path.join(DATA_DIR, f'{DEMO}_error.mat')
RESULTS_PATH = os.path.join(DATA_DIR, f'{DEMO}_results.mat')

# Timing
dt = 0.1
t_f = 7.8
n_t = int(round(t_f / dt)) + 1  # 79

# Trajectory parameters: k = [v (drift entry speed), theta_beta (brake angle)]
k_lo = np.array([9.0, np.pi / 6])
k_hi = np.array([11.0, 2 * np.pi / 9])

n_p = 2  # workspace dims (x, y)
n_q = 1  # extra goal state (final heading)

# Goal: x in [29.7, 31.3], y in [-16.8, -15.2], heading in [-7pi/6, -5pi/6]
goal_lo = np.array([29.7, -16.8, -7 * np.pi / 6])
goal_hi = np.array([31.3, -15.2, -5 * np.pi / 6])

# Obstacles (axis-aligned boxes): the two parked cars around the spot
obstacles = [
    {'lo': np.array([22.9665, -16.994]), 'hi': np.array([27.2335, -15.006])},
    {'lo': np.array([33.7665, -16.994]), 'hi': np.array([38.0335, -15.006])},
]

# Car footprint: circumscribed 10-gon around a 4.267 x 1.988 m car
car_length, car_width, car_sweep_sides = 4.267, 1.988, 10
