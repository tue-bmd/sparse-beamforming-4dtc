"""Image-quality metrics. Every function takes one volume [Z, X, Y]."""

import numpy as np
from skimage.metrics import structural_similarity


def ssim_envelope(ref, rec):
    """SSIM of the envelope, averaged over the three orthogonal central planes."""
    a, b = np.abs(ref).astype(np.float32), np.abs(rec).astype(np.float32)
    data_range = max(float(a.max() - a.min()), 1e-12)
    cz, cx, cy = (n // 2 for n in a.shape)
    planes = [(a[cz], b[cz]), (a[:, cx], b[:, cx]), (a[:, :, cy], b[:, :, cy])]
    return float(np.mean([structural_similarity(p, q, data_range=data_range) for p, q in planes]))


def psnr_iq(ref, rec):
    """PSNR of the complex IQ data over all pixels in dB, Eq. (15)."""
    mse = float(np.mean(np.abs(rec - ref) ** 2))
    return 10 * np.log10(float(np.abs(ref).max()) ** 2 / mse) if mse > 0 else float("inf")


def phase_error_map(ref, rec):
    """Absolute wrapped phase error per pixel (rad).

    The phase of a zero-filled pixel is defined as 0, so its error is the absolute
    phase of the reference. This is set explicitly because np.angle returns +-pi for
    a zero whose real part has a negative sign.
    """
    phase = np.where(rec == 0, 0.0, np.angle(rec))
    return np.abs(np.angle(np.exp(1j * (phase - np.angle(ref)))))


def unobserved_region(ref, mask):
    """Pixels that were not beamformed, inside the imaged region (non-zero reference)."""
    return ~mask & (np.abs(ref) > 0)


def phase_error(ref, rec, mask):
    """Mean absolute phase error over the unobserved pixels (rad), Eq. (16)."""
    region = unobserved_region(ref, mask)
    return float(phase_error_map(ref[region], rec[region]).mean())


def evaluate_block(ref, rec, mask):
    """Per-volume metrics of a block [Z, X, Y, T], as arrays of length T."""
    frames = range(ref.shape[-1])
    return dict(
        SSIM=np.array([ssim_envelope(ref[..., t], rec[..., t]) for t in frames]),
        PSNR_IQ_dB=np.array([psnr_iq(ref[..., t], rec[..., t]) for t in frames]),
        phase_error_rad=np.array([phase_error(ref[..., t], rec[..., t], mask[..., t]) for t in frames]))
