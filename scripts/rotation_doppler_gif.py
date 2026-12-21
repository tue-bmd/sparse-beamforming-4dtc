"""Rotating 3D renderings of the axial Doppler velocity, all methods side by side (GIF).

    python scripts/rotation_doppler_gif.py results/ring --limit 8 --out doppler_ring.gif
    python scripts/rotation_doppler_gif.py results/carotid --data data/carotid.hdf5 \
        --unit mm/s --limit 2 --out doppler_carotid.gif

Without --data, the folder is taken to be that of the simulated ring. All methods
show the same pixels, selected from the fully sampled reference.
"""

import argparse

import numpy as np
from scipy.ndimage import binary_erosion

from rotation_gif import N_COLS, add_gif_options
from sparse_us import gif, rendering, results
from sparse_us.doppler import axial_velocity, read_acquisition, remove_clutter
from sparse_us.phantom import RotatingRing

COLUMNS = (results.REFERENCE,) + results.METHODS[1:]
UNITS = {"cm/s": 100, "mm/s": 1000}


def ring_region(axes_mm, power):
    """Ring wall, eroded by one pixel, where the reference has sufficient power."""
    z, x, y = (axis * 1e-3 for axis in axes_mm)
    zz, xx, yy = np.meshgrid(z, x, y, indexing="ij")
    region = binary_erosion(RotatingRing().in_wall(np.stack([xx, yy, zz], -1)), np.ones((3, 3, 1), bool))
    return region & (10 * np.log10(power / power[region].max() + 1e-30) > -20)


def power_region(power, threshold_db):
    """Pixels where the reference has sufficient power."""
    return 10 * np.log10(power / np.percentile(power, 99.9) + 1e-30) > threshold_db


def velocity_maps(a, axes):
    """Velocity [Z, X, Y] per method in a.unit, NaN outside the displayed region."""
    if a.data:
        acquisition = read_acquisition(a.data)
    else:
        ring = RotatingRing()
        acquisition = ring.sound_speed, ring.center_frequency, ring.volume_rate
    data = results.load_iq(a.folder, a.percent)
    maps = {}
    for key, _ in COLUMNS:
        velocity, power = axial_velocity(remove_clutter(data[key], a.svd_cut), *acquisition, a.kernel)
        if key == "gt":
            region = power_region(power, a.power_db) if a.data else ring_region(axes, power)
        maps[key] = np.where(region, velocity * UNITS[a.unit], np.nan)
    return maps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="benchmark folder, made with --save-iq")
    ap.add_argument("--data", help="zea .hdf5 of the recording")
    ap.add_argument("--percent", type=int, default=20, help="sampling ratio in %%")
    ap.add_argument("--svd-cut", type=int, default=2, help="singular components removed by the clutter filter")
    ap.add_argument("--kernel", type=int, nargs=3, default=(1, 1, 1), metavar=("NZ", "NX", "NY"),
                    help="averaging window in pixels (default: none)")
    ap.add_argument("--power-db", type=float, default=-25, help="power threshold of the displayed pixels (with --data)")
    ap.add_argument("--unit", choices=UNITS, default="cm/s")
    ap.add_argument("--limit", type=float, help="colour limit (default: 99th percentile of the reference)")
    add_gif_options(ap)
    a = ap.parse_args()

    axes = results.axes_mm(a.folder, a.percent)
    maps = velocity_maps(a, axes)
    limit = a.limit or float(np.nanpercentile(np.abs(maps["gt"]), 99))

    def panels():
        for key, name in COLUMNS:
            panel = rendering.Panel(axes, window=(2 * a.size, 2 * a.size))
            panel.add_coloured_volume(maps[key], (-limit, limit), "RdBu_r")
            yield name, panel

    background = gif.blank(2, N_COLS, a.size)
    background.paste(gif.colour_bar((-limit, limit), f"Axial velocity ({a.unit})", a.size),
                     gif.cell(len(COLUMNS), N_COLS, a.size))
    gif.save(gif.rotate(panels(), background, N_COLS, a.size, a.views), a.out, a.seconds, cmaps=("RdBu_r",))


if __name__ == "__main__":
    main()
