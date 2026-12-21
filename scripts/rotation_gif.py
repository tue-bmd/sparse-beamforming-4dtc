"""Rotating 3D renderings of the centre volume, all methods side by side (GIF).

    python scripts/rotation_gif.py results/ring --out ring.gif
    python scripts/rotation_gif.py results/phantom --speckle --out phantom.gif
"""

import argparse

import numpy as np

from sparse_us import gif, rendering, results

COLUMNS = (results.REFERENCE,) + results.METHODS
N_COLS = 3


def add_gif_options(ap):
    ap.add_argument("--views", type=int, default=60, help="images per turn")
    ap.add_argument("--seconds", type=float, default=6, help="duration of one turn")
    ap.add_argument("--size", type=int, default=320, help="panel size in pixels")
    ap.add_argument("--out", default="rotation.gif")


def panels(a):
    envelopes = np.load(results.panels_path(a.folder, a.percent))
    axes = results.axes_mm(a.folder, a.percent)
    reference_max = float(envelopes["gt"].max())
    for key, name in COLUMNS:
        panel = rendering.Panel(axes, window=(2 * a.size, 2 * a.size))
        intensity = rendering.envelope_to_intensity(envelopes[key], reference_max)
        if key == "sparse":
            panel.add_points(intensity, size=2)
            name = f"{name} ({a.percent}%)"
        else:
            panel.add_volume(intensity, rendering.OPACITY_SPECKLE if a.speckle else rendering.OPACITY)
        yield name, panel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="benchmark folder")
    ap.add_argument("--percent", type=int, default=10, help="sampling ratio in %%")
    ap.add_argument("--speckle", action="store_true", help="opacity curve that emphasizes speckle")
    add_gif_options(ap)
    a = ap.parse_args()
    frames = gif.rotate(panels(a), gif.blank(2, N_COLS, a.size), N_COLS, a.size, a.views)
    gif.save(frames, a.out, a.seconds)


if __name__ == "__main__":
    main()
