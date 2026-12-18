import numpy as np
import pytest

from sparse_us import baselines, completion


def complex_noise(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def relative_error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("shape", [(5, 12, 8), (5, 8, 12)])
def test_threshold_matches_svd(shape):
    a = complex_noise(np.random.default_rng(0), shape)
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    expected = (u * np.maximum(s - 2.0, 0)[:, None, :]) @ vh
    assert relative_error(np.asarray(completion.singular_value_threshold(a, 2.0)), expected) < 1e-5


def low_rank_block(rng, shape=(24, 20, 16, 8), rank=1):
    """Rank-`rank` Nx-by-Ny slices, with depth- and time-dependent weights."""
    z, x, y, t = shape
    a, b, c = complex_noise(rng, (x, rank)), complex_noise(rng, (y, rank)), complex_noise(rng, (z, t, rank))
    return np.einsum("xr,yr,ztr->zxyt", a, b, c)


@pytest.mark.parametrize("solver", [completion.complete,
                                    lambda y, m, **kw: completion.complete_patchwise(y, m, patch_z=12, **kw)])
def test_recovers_low_rank_block(solver):
    rng = np.random.default_rng(1)
    x = low_rank_block(rng)
    mask = rng.random(x.shape) < 0.5
    y = np.where(mask, x, 0)
    scale = completion.normalization_scale(y, mask)
    rec, iterations = solver(y / scale, mask, mu=1e-2, rho_mu=1.05, max_iter=300)
    assert iterations <= 300
    assert relative_error(rec * scale, x) < 1e-2


def test_single_patch_equals_full_volume():
    rng = np.random.default_rng(2)
    x = low_rank_block(rng)
    mask = rng.random(x.shape) < 0.3
    y = np.where(mask, x, 0)
    full, _ = completion.complete(y, mask)
    patch, _ = completion.complete_patchwise(y, mask, patch_z=x.shape[0])
    assert relative_error(patch, full) < 1e-4


def test_patches_cover_the_depth_axis():
    starts, length, weights = completion.axial_patches(195, 48, 0.25)
    covered = np.zeros(195)
    for z in starts:
        covered[z:z + length] += weights
    assert starts[-1] + length == 195 and covered.min() > 0


def test_scale_uses_only_beamformed_pixels():
    y = np.array([1.0, 2.0, 100.0], np.complex64)
    assert completion.normalization_scale(y, np.array([True, True, False]), 100) == pytest.approx(2.0)


def test_nearest_neighbour_matches_exhaustive_search():
    rng = np.random.default_rng(3)
    x = complex_noise(rng, (6, 5, 5, 4))
    mask = rng.random(x.shape) < 0.3
    rec = baselines.nearest_neighbour(np.where(mask, x, 0), mask)
    known = np.argwhere(mask)
    assert np.array_equal(rec[mask], x[mask])
    for p in np.argwhere(~mask):
        distance = ((known - p) ** 2).sum(1)
        nearest = known[distance == distance.min()]
        assert any(rec[tuple(p)] == x[tuple(q)] for q in nearest)


def test_halrtc_keeps_the_beamformed_pixels():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(4)
    x = low_rank_block(rng, (8, 8, 8, 4))
    mask = rng.random(x.shape) < 0.5
    rec, _ = baselines.halrtc(np.where(mask, x, 0), mask)
    assert np.allclose(rec[mask], x[mask])
