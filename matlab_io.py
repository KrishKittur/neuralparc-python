"""Load NeuralPARC's MATLAB data files without MATLAB.

scipy can read the plain-array .mat files (traindata, error, results), but the
trained network is saved as a MATLAB dlnetwork object, which scipy only sees
as an opaque blob. extract_float_matrices() scans the raw bytes (including
zlib-compressed chunks) for MAT v5 numeric matrices and returns them in file
order, which for dlnetwork is [W1, b1, W2, b2, ...].
"""
import struct
import zlib

import numpy as np
import scipy.io as sio

_MI_MATRIX = 14
_MI_COMPRESSED = 15
_FLOAT_TYPES = {9: '<f8', 7: '<f4'}  # miDOUBLE, miSINGLE
_FLOAT_CLASSES = {6, 7}  # mxDOUBLE_CLASS, mxSINGLE_CLASS


def _inflate_all(buf):
    """Return buf plus every zlib-compressed chunk nested inside it."""
    out = [buf]
    for i in range(len(buf) - 8):
        tag, n = struct.unpack_from('<II', buf, i)
        if tag == _MI_COMPRESSED and 0 < n <= len(buf) - i - 8:
            try:
                out += _inflate_all(zlib.decompress(buf[i + 8:i + 8 + n]))
            except zlib.error:
                pass
    return out


def _try_parse_matrix(buf, i):
    """Parse a numeric miMATRIX element at offset i, or return None."""
    tag, _ = struct.unpack_from('<II', buf, i)
    if tag != _MI_MATRIX:
        return None
    flag_type, flag_n, flags, _ = struct.unpack_from('<IIII', buf, i + 8)
    if flag_type != 6 or flag_n != 8 or (flags & 0xFF) not in _FLOAT_CLASSES:
        return None
    dim_type, dim_n = struct.unpack_from('<II', buf, i + 24)
    if dim_type != 5 or dim_n not in (8, 12, 16):
        return None
    dims = struct.unpack_from('<%di' % (dim_n // 4), buf, i + 32)
    j = i + 32 + ((dim_n + 7) // 8) * 8
    name_type, name_n = struct.unpack_from('<II', buf, j)
    if name_type & 0xFFFF0000:  # small-element names are never used here
        return None
    j += 8 + ((name_n + 7) // 8) * 8
    val_type, val_n = struct.unpack_from('<II', buf, j)
    small = bool(val_type >> 16)
    if small:
        val_n, val_type = val_type >> 16, val_type & 0xFFFF
    fmt = _FLOAT_TYPES.get(val_type)
    if fmt is None:
        return None
    count = val_n // np.dtype(fmt).itemsize
    if count != int(np.prod(dims)):
        return None
    arr = np.frombuffer(buf, dtype=fmt, count=count,
                        offset=j + (4 if small else 8))
    return arr.reshape(dims, order='F').astype(float)


def extract_float_matrices(path, min_size=8):
    data = open(path, 'rb').read()
    found, seen = [], set()
    for buf in _inflate_all(data):
        for i in range(len(buf) - 48):
            try:
                arr = _try_parse_matrix(buf, i)
            except struct.error:
                continue
            if arr is None or arr.size < min_size:
                continue
            key = (arr.shape, arr.tobytes()[:64])
            if key not in seen:
                seen.add(key)
                found.append(arr)
    return found


def load_network(network_path, traindata_path):
    """Return unnormalized weights Ws and biases ws (lists, one per layer).

    Mirrors the "Unnormalize" block in NeuralPARC/main/step_04_main.m so the
    network maps raw trajectory parameters k to raw outputs.
    """
    mats = extract_float_matrices(network_path)
    if len(mats) % 2:
        raise ValueError(f'Expected weight/bias pairs, got {len(mats)} arrays')
    Ws = [mats[i] for i in range(0, len(mats), 2)]
    ws = [mats[i + 1].ravel() for i in range(0, len(mats), 2)]

    td = sio.loadmat(traindata_path)
    X_mean, X_std = td['X_mean'].ravel(), td['X_std'].ravel()
    Y_mean, Y_std = td['Y_mean'].ravel(), td['Y_std'].ravel()

    ws[0] = ws[0] - Ws[0] @ (X_mean / X_std)
    Ws[0] = Ws[0] / X_std
    Ws[-1] = Y_std[:, None] * Ws[-1]
    ws[-1] = Y_std * ws[-1] + Y_mean
    return Ws, ws


def forward(Ws, ws, x):
    """Evaluate the ReLU network on x of shape (n_in,) or (N, n_in)."""
    h = np.asarray(x, dtype=float)
    for W, b in zip(Ws[:-1], ws[:-1]):
        h = np.maximum(h @ W.T + b, 0.0)
    return h @ Ws[-1].T + ws[-1]


def load_errors(error_path):
    """Return (e_t_f, e_tilde_ts) for the single-bin case."""
    e = sio.loadmat(error_path)
    e_t_f = e['e_t_f'].reshape(e['e_t_f'].shape[0], -1)[:, 0]
    e_tilde_ts = e['e_tilde_ts']
    if e_tilde_ts.ndim == 3:
        e_tilde_ts = e_tilde_ts[:, :, 0]
    return e_t_f, e_tilde_ts
