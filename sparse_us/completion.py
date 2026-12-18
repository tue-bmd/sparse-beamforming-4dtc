"""HTNN-FFT tensor completion of complex 4D ultrasound data (Algorithm 1), in JAX.

All tensors are [Z, X, Y, T]: depth, lateral, elevation, slow time. The solver
minimizes the high-order tensor nuclear norm (HTNN) subject to reproducing the
beamformed pixels,

    min_X ||X||_HTNN   s.t.   M * X = M * Y,

where the HTNN is the mean nuclear norm of the Nx-by-Ny slices obtained by a
Fourier transform along depth and slow time.

The HTNN and its ADMM solver follow W. Qin et al., "Low-Rank High-Order Tensor
Completion With Applications in Visual Data", IEEE TIP 31, 2022, extended here
to complex-valued data.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# ADMM parameters used for all datasets and sampling ratios in the paper.
ADMM = dict(mu=1e-3, mu_max=1e8, rho_mu=1.2, tol=1e-6, max_iter=20)

# Patch-wise completion: axial patch length (samples) and fractional overlap.
PATCH_Z = 48
OVERLAP = 0.25

# Largest batch, in matrix elements, passed to one eigendecomposition. It bounds
# the GPU workspace and does not change the result.
MAX_EIGH_ELEMENTS = 1 << 23

_HIGHEST = lax.Precision.HIGHEST  # the GPU default for matmul is less accurate


def normalization_scale(observed, mask, percentile=99.5):
    """Amplitude scale of a sparse block, from its beamformed pixels only."""
    return max(float(np.percentile(np.abs(observed[mask]), percentile)), 1e-12)


# ---------------------------------------------------------------------------
# Proximal operator
# ---------------------------------------------------------------------------
def _adjoint(a):
    return jnp.conj(jnp.swapaxes(a, -1, -2))


def _eigenvectors(gram):
    """Eigenvectors of a batch of Hermitian matrices, computed in chunks."""
    n = gram.shape[-1]
    batch = int(np.prod(gram.shape[:-2]))
    chunk = max(1, MAX_EIGH_ELEMENTS // (n * n))
    if batch <= chunk:
        return jnp.linalg.eigh(gram)[1]
    vectors = lax.map(lambda g: jnp.linalg.eigh(g)[1], gram.reshape(batch, n, n), batch_size=chunk)
    return vectors.reshape(gram.shape)


def singular_value_threshold(a, tau):
    """Soft-threshold the singular values of every matrix in a[..., m, n], Eq. (10).

    The right singular vectors V are the eigenvectors of the smaller Gram matrix,
    which is much faster than a batched SVD on a GPU. The singular values are the
    column norms of A V, and the removed part is subtracted from A, so that
    rounding errors stay proportional to tau.
    """
    wide = a.shape[-2] < a.shape[-1]
    if wide:
        a = _adjoint(a)
    v = _eigenvectors(jnp.matmul(_adjoint(a), a, precision=_HIGHEST))
    av = jnp.matmul(a, v, precision=_HIGHEST)
    s = jnp.linalg.norm(av, axis=-2)
    removed = jnp.where(s > tau, tau / jnp.where(s > 0, s, 1.0), 1.0)
    out = a - jnp.matmul(av * removed[..., None, :], _adjoint(v), precision=_HIGHEST)
    return _adjoint(out) if wide else out


def prox_htnn(x, tau):
    """Proximal operator of tau * HTNN for x in [Z, T, X, Y] layout, Eqs. (6)-(10)."""
    spectrum = jnp.fft.fftn(x, axes=(0, 1))
    return jnp.fft.ifftn(singular_value_threshold(spectrum, tau), axes=(0, 1)).astype(x.dtype)


# ---------------------------------------------------------------------------
# ADMM
# ---------------------------------------------------------------------------
def _admm(observed, mask, mu, mu_max, rho_mu, tol, max_iter):
    """Algorithm 1 for one tensor in [Z, T, X, Y] layout. Returns (X, iterations)."""

    def project(z):  # Eq. (12): beamformed pixels keep their measured values
        return jnp.where(mask, observed, z)

    def keep_going(state):
        k, _, _, _, change = state
        return (k < max_iter) & (change >= tol)

    def iterate(state):
        k, x, dual, mu, _ = state
        q = project(x + dual / mu)
        x_new = prox_htnn(q - dual / mu, 1.0 / mu)
        residual = x_new - project(x_new + dual / mu)
        change = jnp.maximum(jnp.max(jnp.abs(x_new - x)), jnp.max(jnp.abs(residual)))
        return k + 1, x_new, dual + mu * residual, jnp.minimum(rho_mu * mu, mu_max), change

    zeros = jnp.zeros_like(observed)
    start = (jnp.int32(0), zeros, zeros, jnp.float32(mu), jnp.float32(jnp.inf))
    k, x, _, _, _ = lax.while_loop(keep_going, iterate, start)
    return x, k


_admm_single = jax.jit(_admm)


@partial(jax.jit, static_argnames="group")
def _admm_batch(observed, mask, mu, mu_max, rho_mu, tol, max_iter, group):
    """Solve a batch of equally sized tensors, each with its own stopping rule."""
    return lax.map(lambda p: _admm(p[0], p[1], mu, mu_max, rho_mu, tol, max_iter),
                   (observed, mask), batch_size=group)


def complete(observed, mask, **admm):
    """Full-volume HTNN-FFT.

    observed : complex [Z, X, Y, T], the beamformed pixels (other entries are ignored),
               normalized by `normalization_scale`
    mask     : bool [Z, X, Y, T], True where a pixel was beamformed
    admm     : overrides of the parameters in ADMM

    Returns the completed block (complex64) and the number of iterations.
    """
    p = {**ADMM, **admm}
    obs = jnp.asarray(np.transpose(observed, (0, 3, 1, 2)), jnp.complex64)
    msk = jnp.asarray(np.transpose(mask, (0, 3, 1, 2)), bool)
    x, k = _admm_single(obs, msk, p["mu"], p["mu_max"], p["rho_mu"], p["tol"], p["max_iter"])
    return np.asarray(jnp.transpose(x, (0, 2, 3, 1))), int(k)


def axial_patches(nz, length, overlap):
    """Start indices, length and blending weights of overlapping axial patches.

    The last patch is aligned with the end of the volume.
    """
    if length >= nz:
        return [0], nz, np.ones(nz, np.float32)
    n_overlap = int(round(overlap * length))
    starts = list(range(0, nz - length + 1, max(1, length - n_overlap)))
    if starts[-1] != nz - length:
        starts.append(nz - length)
    ramp = np.minimum(np.arange(1, length + 1), np.arange(length, 0, -1))
    return starts, length, np.minimum(ramp / (n_overlap + 1), 1.0).astype(np.float32)


def complete_patchwise(observed, mask, patch_z=PATCH_Z, overlap=OVERLAP, **admm):
    """Patch-wise HTNN-FFT: overlapping axial patches, completed independently in one
    batched call and combined by weighted averaging.

    Arguments and return values as `complete`; the iteration count is the largest of
    all patches.
    """
    p = {**ADMM, **admm}
    nz, nx, ny, nt = observed.shape
    starts, length, weights = axial_patches(nz, patch_z, overlap)
    obs = np.stack([observed[z:z + length].transpose(0, 3, 1, 2) for z in starts]).astype(np.complex64)
    msk = np.stack([mask[z:z + length].transpose(0, 3, 1, 2) for z in starts])

    # number of patches solved at once, limited by the eigendecomposition batch
    n = min(nx, ny)
    per_patch = min(length * nt, max(1, MAX_EIGH_ELEMENTS // (n * n))) * n * n
    group = int(min(len(starts), max(1, MAX_EIGH_ELEMENTS // per_patch)))
    x, k = _admm_batch(jnp.asarray(obs), jnp.asarray(msk), p["mu"], p["mu_max"], p["rho_mu"],
                       p["tol"], p["max_iter"], group=group)
    x = np.asarray(jnp.transpose(x, (0, 1, 3, 4, 2)))

    out = np.zeros(observed.shape, np.complex64)
    total = np.zeros(nz, np.float32)
    for z, patch in zip(starts, x):
        out[z:z + length] += patch * weights[:, None, None, None]
        total[z:z + length] += weights
    return out / total[:, None, None, None], int(np.max(k))
