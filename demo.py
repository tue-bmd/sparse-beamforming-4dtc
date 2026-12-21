"""Demo: sparse beamforming and 4D tensor completion of a small simulated rotating ring.

Simulates channel data, beamforms all pixels (reference) and a random subset of them,
completes the missing pixels, and compares B-mode, phase and Doppler velocity in
rotating 3D renderings (GIF). No data download is needed.

    python demo.py
"""

import argparse
import time

from sparse_us import baselines, beamforming, completion, gif, metrics, rendering
from sparse_us.doppler import axial_velocity, remove_clutter
from sparse_us.phantom import RotatingRing

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ratio", type=float, default=0.20, help="fraction of the pixels that is beamformed")
ap.add_argument("--frames", type=int, default=20, help="number of volumes")
ap.add_argument("--out", default="demo.gif", help="output GIF")
ap.add_argument("--views", type=int, default=40, help="images per turn")
ap.add_argument("--size", type=int, default=200, help="panel size in pixels")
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

# 5. Rotating 3D renderings of the centre volume. Phase error and velocity are shown where
#    the reference has sufficient Doppler power, i.e. in the ring.
frame = a.frames // 2
axes = [np.linspace(*limits, n) for limits, n in zip(((9, 27), (-9, 9), (-6, 6)), reference.shape)]
peak = np.abs(reference[..., frame]).max()
limit = np.ceil(ring.nyquist_fraction * ring.nyquist_velocity * 100)
acquisition = (ring.sound_speed, ring.center_frequency, ring.volume_rate)
_, power = axial_velocity(remove_clutter(reference), *acquisition)
moving = power > 1e-2 * power.max()
ROWS = (("B-mode (dB)", (-60, 0), "gray"),
        ("Phase error (rad)", (0, np.pi / 2), "viridis"),
        ("Axial velocity (cm/s)", (-limit, limit), "RdBu_r"))
n_cols = len(reconstructions) + 1               # the last column holds the colour bars


def panels():
    for label, limits, cmap in ROWS:
        for name, rec in reconstructions.items():
            if label.startswith("Phase") and rec is reference:
                yield None
                continue
            panel = rendering.Panel(axes, window=(2 * a.size, 2 * a.size))
            if label.startswith("B-mode"):
                intensity = rendering.envelope_to_intensity(np.abs(rec[..., frame]), peak)
                if rec is sparse:
                    panel.add_points(intensity, size=3)
                else:
                    panel.add_volume(intensity, rendering.OPACITY)
            else:
                if label.startswith("Phase"):
                    values = metrics.phase_error_map(reference[..., frame], rec[..., frame])
                else:
                    values = axial_velocity(remove_clutter(rec), *acquisition)[0] * 100
                panel.add_coloured_volume(np.where(moving, values, np.nan), limits, cmap)
            yield name if label.startswith("B-mode") else "", panel
        yield None


print("\nRendering ...")
background = gif.blank(len(ROWS), n_cols, a.size)
for i, (label, limits, cmap) in enumerate(ROWS):
    background.paste(gif.colour_bar(limits, label, a.size, cmap), gif.cell((i + 1) * n_cols - 1, n_cols, a.size))
gif.save(gif.rotate(panels(), background, n_cols, a.size, a.views), a.out, seconds=6,
         cmaps=[cmap for _, _, cmap in ROWS])
