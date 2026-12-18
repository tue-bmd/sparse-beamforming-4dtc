"""Full and sparse pixel-wise DAS beamforming with the zea toolbox."""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time

import jax
import numpy as np
import zea
from zea.ops import ApplyWindow, Beamform, Demodulate


def load_channel_data(path, n_frames, start=0):
    """Channel data [T, tx, samples, elements, 1] and parameters of a zea .hdf5 file."""
    with zea.File(path, mode="r") as f:
        return np.asarray(f.data.raw_data[start:start + n_frames]), f.load_parameters()


def set_grid(params, xlims_mm, ylims_mm, zlims_mm, grid):
    """Set the reconstruction grid; `grid` is (Nx, Ny, Nz)."""
    params.xlims, params.ylims, params.zlims = (np.array(v) * 1e-3 for v in (xlims_mm, ylims_mm, zlims_mm))
    params.grid_size_x, params.grid_size_y, params.grid_size_z = grid
    return params


def sampling_mask(shape, ratio, n_frames, seed=2):
    """Random mask [Z, X, Y, T]: every pixel of every volume is beamformed
    independently with probability `ratio`, Eq. (3)."""
    nz, nx, ny = shape
    draws = np.random.default_rng(seed).random((nx, ny, nz, n_frames))
    return (draws < ratio).transpose(2, 0, 1, 3)


class Beamformer:
    """DAS on all pixels of the grid, or on a subset of them.

    For sparse DAS only the selected pixel positions are passed to the beamformer,
    so the other pixels are never computed.
    """

    def __init__(self, params):
        self._pipeline = zea.Pipeline(
            [ApplyWindow(), Demodulate(), Beamform(beamformer="delay_and_sum")], with_batch_dim=False)
        self._inputs = self._pipeline.prepare_parameters(params)
        self._pixels = np.asarray(self._inputs["flatgrid"])     # [N_pix, 3], metres
        grid = np.asarray(self._inputs["grid"])                 # [Z, X, Y, 3]
        self.shape = grid.shape[:3]
        self.origin_m = tuple(float(v) for v in grid[0, 0, 0])  # (x, y, z)
        self.spacing_m = (float(grid[1, 0, 0, 2] - grid[0, 0, 0, 2]),   # (dz, dx, dy)
                          float(grid[0, 1, 0, 0] - grid[0, 0, 0, 0]),
                          float(grid[0, 0, 1, 1] - grid[0, 0, 0, 1]))

    def _run(self, rf, pixels=None):
        inputs = dict(self._inputs)
        if pixels is not None:
            points = jax.device_put(self._pixels[pixels])
            inputs["flatgrid"], inputs["grid"] = points, points
        start = time.perf_counter()
        out = jax.block_until_ready(self._pipeline(data=rf, **inputs)["data"])
        seconds = time.perf_counter() - start
        out = np.asarray(out).reshape(-1, 2)
        return out[:, 0] + 1j * out[:, 1], seconds

    def full(self, rf):
        """DAS of every pixel. rf: sequence of T volumes already on the device.
        Returns IQ [Z, X, Y, T] and the seconds per volume (compilation excluded)."""
        self._run(rf[0])
        iq, seconds = zip(*(self._run(volume) for volume in rf))
        return np.stack([v.reshape(self.shape) for v in iq], -1).astype(np.complex64), np.array(seconds)

    def sparse(self, rf, mask):
        """DAS of the pixels selected by mask [Z, X, Y, T], zeros elsewhere.
        Returns IQ [Z, X, Y, T] and the seconds per volume (compilation excluded)."""
        n_frames = mask.shape[-1]
        selected = [np.flatnonzero(mask[..., t]) for t in range(n_frames)]
        # The number of pixels differs slightly between volumes. Padding to the largest
        # count keeps the input shape, and hence the compiled beamformer, the same.
        n_max = max(len(s) for s in selected)
        padded = [np.concatenate([s, np.full(n_max - len(s), s[-1])]) for s in selected]
        self._run(rf[0], padded[0])
        iq = np.zeros((int(np.prod(self.shape)), n_frames), np.complex64)
        seconds = np.zeros(n_frames)
        for t in range(n_frames):
            values, seconds[t] = self._run(rf[t], padded[t])
            iq[selected[t], t] = values[:len(selected[t])]
        return iq.reshape(mask.shape), seconds
