"""Files written by scripts/benchmark.py and read by the figure scripts.

    benchmark.csv    metrics and computation times
    iq_SR<p>.npz     complex IQ blocks [Z, X, Y, T] at p % sampling, one array per method
    panels_SR<p>.npz envelopes of the centre volume and the geometry of the grid
"""

import os

import numpy as np

# (array name in the .npz files, name in the paper)
METHODS = (("sparse", "Sparse DAS"),
           ("Nearest4D", "Nearest neighbour (4D)"),
           ("HaLRTC", "HaLRTC"),
           ("HTNN_FFT", "HTNN-FFT"),
           ("HTNN XY p48", "Patch-wise HTNN-FFT"))
REFERENCE = ("gt", "Reference")
NAMES = dict((REFERENCE,) + METHODS)


def iq_path(folder, percent):
    return os.path.join(folder, f"iq_SR{percent}.npz")


def panels_path(folder, percent):
    return os.path.join(folder, f"panels_SR{percent}.npz")


def load_iq(folder, percent):
    path = iq_path(folder, percent)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run scripts/benchmark.py with --save-iq")
    return np.load(path)


def axes_mm(folder, percent):
    """Pixel positions (z, x, y) in mm."""
    p = np.load(panels_path(folder, percent))
    nz, nx, ny = p["gt"].shape
    dz, dx, dy = p["spacing_m"] * 1e3
    x0, y0, z0 = p["origin_m"] * 1e3
    return z0 + dz * np.arange(nz), x0 + dx * np.arange(nx), y0 + dy * np.arange(ny)
