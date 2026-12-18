"""Fig. 6: axial Doppler velocity of the simulated ring (top) and the carotid (bottom).

    python scripts/fig6_doppler.py --ring results/ring --carotid results/carotid \
        --carotid-data data/carotid.hdf5

All methods show the same pixels, selected from the fully sampled reference.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from scipy.ndimage import binary_erosion

from sparse_us import rendering, results
from sparse_us.doppler import axial_velocity, read_acquisition, remove_clutter
from sparse_us.phantom import RotatingRing

COLUMNS = (results.REFERENCE,) + results.METHODS[1:]


def ring_region(axes_mm, power):
    """Ring wall, eroded by one pixel, where the reference has sufficient power; peak true speed."""
    ring = RotatingRing()
    z, x, y = (axis * 1e-3 for axis in axes_mm)
    zz, xx, yy = np.meshgrid(z, x, y, indexing="ij")
    points = np.stack([xx, yy, zz], -1)
    region = binary_erosion(ring.in_wall(points), np.ones((3, 3, 1), bool))
    region &= 10 * np.log10(power / power[region].max() + 1e-30) > -20
    return region, np.abs(ring.velocity_towards_probe(points)[region]).max()


def _ring_display(axes, power, velocity):
    region, speed = ring_region(axes, power)
    return region, float(np.ceil(speed * 100))


def _carotid_display(axes, power, velocity):
    region = 10 * np.log10(power / np.percentile(power, 99.9) + 1e-30) > -25
    return region, float(np.percentile(np.abs(velocity[region]), 99))


def _velocity_maps(folder, percent, acquisition, unit, display):
    """Velocity [Z, X, Y] per method, NaN outside the displayed region; colour limit; axes (mm)."""
    data = results.load_iq(folder, percent)
    axes = results.axes_mm(folder, percent)
    maps = {}
    for key, _ in COLUMNS:
        velocity, power = axial_velocity(remove_clutter(data[key]), *acquisition)
        velocity = velocity * unit
        if key == "gt":
            region, limit = display(axes, power, velocity)
        maps[key] = np.where(region, velocity, np.nan)
    return maps, limit, axes


def ring_velocity(folder, percent):
    """Velocity maps of the simulated ring in cm/s."""
    ring = RotatingRing()
    return _velocity_maps(folder, percent, (ring.sound_speed, ring.center_frequency, ring.volume_rate), 100,
                          _ring_display)


def carotid_velocity(folder, percent, data_file):
    """Velocity maps of the carotid in mm/s."""
    return _velocity_maps(folder, percent, read_acquisition(data_file), 1000, _carotid_display)


def render_row(folder, maps, limit, axes):
    images = []
    for key, name in COLUMNS:
        panel = rendering.Panel(axes)
        panel.add_xz_planes(maps[key], (-limit, limit))
        images.append(panel.screenshot(show_depth=key == "gt"))
        print(f"  {folder}: rendered {name}")
    return rendering.crop_together(images), limit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ring", required=True, help="benchmark folder of the simulated ring")
    ap.add_argument("--carotid", help="benchmark folder of the carotid (omit to draw the ring only)")
    ap.add_argument("--carotid-data", help="zea .hdf5 of the carotid")
    ap.add_argument("--percent", type=int, default=20, help="sampling ratio in %%")
    ap.add_argument("--out", default="fig6")
    a = ap.parse_args()
    if bool(a.carotid) != bool(a.carotid_data):
        ap.error("--carotid and --carotid-data go together")

    rows = [("Simulated", "$v$ (cm/s)", *render_row(a.ring, *ring_velocity(a.ring, a.percent)))]
    if a.carotid:
        rows.append(("In vivo", "$v$ (mm/s)", *render_row(
            a.carotid, *carotid_velocity(a.carotid, a.percent, a.carotid_data))))

    left, right, title = 0.03, 0.915, 0.2
    ratios = [images[0].shape[0] / images[0].shape[1] for _, _, images, _ in rows]
    height = 7.16 * (right - left) / len(COLUMNS) * sum(ratios) * 1.02 + title
    fig = plt.figure(figsize=(7.16, height))
    grid = fig.add_gridspec(len(rows), len(COLUMNS), left=left, right=right, top=1 - title / height, bottom=0,
                            wspace=0.02, hspace=0.02, height_ratios=ratios)
    for i, (name, label, images, limit) in enumerate(rows):
        for j, image in enumerate(images):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(image)
            ax.axis("off")
            if i == 0:
                ax.set_title(COLUMNS[j][1], fontsize=7, pad=2)
            if j == 0:
                ax.text(-0.04, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7)
        box = ax.get_position()
        cax = fig.add_axes([right + 0.012, box.y0 + 0.15 * box.height, 0.011, 0.7 * box.height])
        bar = fig.colorbar(cm.ScalarMappable(colors.Normalize(-limit, limit), "RdBu_r"), cax=cax)
        bar.set_label(label, fontsize=6, labelpad=2)
        bar.ax.tick_params(labelsize=5, length=2)
    for extension in ("pdf", "png"):
        fig.savefig(f"{a.out}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"saved {a.out}.pdf / .png")


if __name__ == "__main__":
    main()
