"""Baselines: 4D nearest-neighbour filling (JAX) and HaLRTC (TensorFlow).

Both take and return [Z, X, Y, T] tensors, like `completion.complete`.
"""

import itertools
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


# ---------------------------------------------------------------------------
# Nearest neighbour
# ---------------------------------------------------------------------------
def _offsets(reach):
    """All 4D offsets within `reach`, closest first (fixed order for ties)."""
    r = range(-reach, reach + 1)
    offsets = np.array(list(itertools.product(r, r, r, r)), np.int32)
    d2 = (offsets ** 2).sum(1)
    keep = (d2 > 0) & (d2 <= reach ** 2)
    offsets, d2 = offsets[keep], d2[keep]
    return offsets[np.argsort(d2, kind="stable")]


@partial(jax.jit, static_argnames="reach")
def _fill(values, known, offsets, reach):
    """Fill from shifted copies of the zero-padded block, closest offset first."""
    shape = tuple(n - 2 * reach for n in values.shape)

    def step(carry, offset):
        out, filled = carry
        start = tuple(reach + offset[i] for i in range(4))
        take = lax.dynamic_slice(known, start, shape) & ~filled
        return (jnp.where(take, lax.dynamic_slice(values, start, shape), out), filled | take), None

    start = (jnp.zeros(shape, values.dtype), jnp.zeros(shape, bool))
    return lax.scan(step, start, offsets)[0][0]


def nearest_neighbour(observed, mask, reach=5):
    """Copy the IQ value of the nearest beamformed pixel in (z, x, y, t).

    Distances are in samples, one volume counting as one sample. Pixels without a
    beamformed pixel within `reach` remain zero.
    """
    values = jnp.asarray(np.pad(observed, reach), jnp.complex64)
    known = jnp.asarray(np.pad(mask, reach))
    filled = np.asarray(_fill(values, known, jnp.asarray(_offsets(reach)), reach))
    return np.where(mask, observed, filled).astype(np.complex64)


# ---------------------------------------------------------------------------
# HaLRTC
# ---------------------------------------------------------------------------
def halrtc(observed, mask, rho=0.1, tol=1e-6, max_iter=20):
    """High-accuracy low-rank tensor completion with uniform mode weights.

    J. Liu et al., "Tensor Completion for Estimating Missing Values in Visual
    Data", IEEE TPAMI 35(1), 2013. Returns the completed tensor and the number of
    iterations. Requires TensorFlow.
    """
    import tensorflow as tf

    order = (1, 2, 0, 3)  # [X, Y, Z, T]
    obs = tf.convert_to_tensor(np.transpose(observed, order), tf.complex64)
    msk = tf.convert_to_tensor(np.transpose(mask, order), tf.bool)
    shape = obs.shape.as_list()
    n_modes = len(shape)
    tau = tf.constant(1.0 / n_modes / rho, tf.float32)
    rho_c = tf.constant(rho, tf.complex64)

    def shrink_unfolding(x, mode):
        """Singular-value thresholding of the mode-`mode` unfolding."""
        perm = [mode] + [d for d in range(n_modes) if d != mode]
        unfolded = tf.reshape(tf.transpose(x, perm), [shape[mode], -1])
        s, u, v = tf.linalg.svd(unfolded, full_matrices=False)
        s = tf.cast(tf.maximum(s - tau, 0.0), x.dtype)
        low_rank = u @ tf.linalg.diag(s) @ tf.linalg.adjoint(v)
        return tf.transpose(tf.reshape(low_rank, [shape[d] for d in perm]), np.argsort(perm))

    @tf.function
    def iterate(x, duals):
        m = [shrink_unfolding(x + duals[n] / rho_c, n) for n in range(n_modes)]
        x_new = tf.add_n([m[n] - duals[n] / rho_c for n in range(n_modes)]) / n_modes
        x_new = tf.where(msk, obs, x_new)
        duals = [duals[n] - rho_c * (m[n] - x_new) for n in range(n_modes)]
        return x_new, duals, tf.abs(tf.norm(x_new - x)) / (tf.abs(tf.norm(x)) + 1e-12)

    mean = tf.reduce_sum(tf.where(msk, obs, 0)) / tf.cast(tf.math.count_nonzero(msk), tf.complex64)
    x = tf.where(msk, obs, tf.fill(shape, mean))
    duals = [tf.zeros(shape, tf.complex64) for _ in range(n_modes)]
    for k in range(1, max_iter + 1):
        x, duals, change = iterate(x, duals)
        if float(change) < tol:
            break
    return np.transpose(x.numpy(), np.argsort(order)), k
