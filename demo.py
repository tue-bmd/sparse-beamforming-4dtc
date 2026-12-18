"""Demo: sparse beamforming and 4D tensor completion of a small simulated rotating ring.

Simulates channel data, beamforms all pixels (reference) and a random subset of them,
completes the missing pixels, and compares B-mode, phase and Doppler velocity. No
data download is needed.

    python demo.py
"""

import argparse
import time

from sparse_us import baselines, beamforming, completion, metrics
from sparse_us.doppler import axial_velocity, remove_clutter
from sparse_us.phantom import RotatingRing

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ratio", type=float, default=0.20, help="fraction of the pixels that is beamformed")
ap.add_argument("--frames", type=int, default=20, help="number of volumes")
ap.add_argument("--out", default="demo.png", help="output figure")
a = ap.parse_args()

# 1. Channel data: a smaller array, fewer transmits and fewer scatterers than in the paper
ring = RotatingRing(n_elements=16, pitch=0.6e-3, angles_deg=(-6, 6), ring_density=2.0, background_density=0.2)
print(f"Simulating {a.frames} volumes ...")
rf = ring.simulate(a.frames)

# 2. Beamforming: all pixels (reference) and a random subset per volume
params = beamforming.set_grid(ring.parameters(), (-9, 9), (-6, 6), (9, 27), (64, 48, 96))
beamformer = beamforming.Beamformer(params)
mask = beamforming.sampling_mask(beamformer.shape, a.ratio, a.frames)
reference, full_s = beamformer.full(rf)
sparse, sparse_s = beamformer.sparse(rf, mask)
print(f"DAS of {mask[..., 0].size:,} pixels: {full_s.mean() * 1e3:.0f} ms per volume; "
      f"of {mask.mean():.0%} of them: {sparse_s.mean() * 1e3:.0f} ms")

# 3. Completion of the complex IQ data
scale = completion.normalization_scale(sparse, mask)
observed = sparse / scale
reconstructions = {"Reference": reference, f"Sparse DAS ({a.ratio:.0%})": sparse}
for name, complete in (("Nearest neighbour", lambda y, m: (baselines.nearest_neighbour(y, m), None)),
                       ("HTNN-FFT", completion.complete),
                       ("Patch-wise HTNN-FFT", completion.complete_patchwise)):
    start = time.perf_counter()
    reconstructions[name] = complete(observed, mask)[0] * scale
    print(f"{name}: {time.perf_counter() - start:.1f} s for {a.frames} volumes (including compilation)")

# 4. Evaluation against fully sampled DAS
print(f"\n{'':<22}{'SSIM':>7}{'PSNR_IQ (dB)':>14}{'phase error (rad)':>19}")
for name, rec in list(reconstructions.items())[1:]:
    m = {k: v.mean() for k, v in metrics.evaluate_block(reference, rec, mask).items()}
    print(f"{name:<22}{m['SSIM']:7.3f}{m['PSNR_IQ_dB']:14.2f}{m['phase_error_rad']:19.3f}")

# 5. Figure: central x-z plane of the centre volume
frame, iy = a.frames // 2, reference.shape[2] // 2
extent = (-9, 9, 27, 9)
peak = np.abs(reference[:, :, iy, frame]).max()
limit = np.ceil(ring.nyquist_fraction * ring.nyquist_velocity * 100)
acquisition = (ring.sound_speed, ring.center_frequency, ring.volume_rate)
_, power = axial_velocity(remove_clutter(reference), *acquisition)
moving = power[:, :, iy] > 1e-2 * power[:, :, iy].max()

fig, axes = plt.subplots(3, len(reconstructions), figsize=(2.3 * len(reconstructions), 6.6), sharex=True,
                         sharey=True, layout="constrained")
for j, (name, rec) in enumerate(reconstructions.items()):
    ref_plane, plane = reference[:, :, iy, frame], rec[:, :, iy, frame]
    bmode = 20 * np.log10(np.maximum(np.abs(plane) / peak, 1e-6))
    velocity, _ = axial_velocity(remove_clutter(rec), *acquisition)
    images = (
        axes[0, j].imshow(bmode, cmap="gray", vmin=-50, vmax=0, extent=extent),
        axes[1, j].imshow(metrics.phase_error_map(ref_plane, plane), cmap="magma", vmin=0, vmax=np.pi / 2,
                          extent=extent),
        axes[2, j].imshow(np.where(moving, velocity[:, :, iy] * 100, np.nan), cmap="RdBu_r", vmin=-limit,
                          vmax=limit, extent=extent))
    if name == "Reference":
        axes[1, j].set_visible(False)
    axes[0, j].set_title(name, fontsize=10)
    axes[2, j].set_xlabel("x (mm)")
for ax, image, label in zip(axes, images, ("B-mode (dB)", "Phase error (rad)", "Axial velocity (cm/s)")):
    ax[0].set_ylabel("Depth (mm)")
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
fig.savefig(a.out, dpi=150)
print(f"\nsaved {a.out}")
