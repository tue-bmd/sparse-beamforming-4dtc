"""Rotating 3D renderings of the axial Doppler velocity of Fig. 6 (GIF).

    python scripts/rotation_doppler_gif.py results/ring --out doppler_ring.gif
    python scripts/rotation_doppler_gif.py results/carotid --data data/carotid.hdf5 --out doppler_carotid.gif

Without --data, the folder is taken to be that of the simulated ring.
"""

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from PIL import Image

from fig6_doppler import COLUMNS, carotid_velocity, ring_velocity
from rotation_gif import N_COLS, TITLE_HEIGHT, add_gif_options, rotate, save_gif
from sparse_us import rendering


def colour_bar(limit, label, size):
    """Horizontal colour bar, white on black, as a square image."""
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100, facecolor="black")
    bar = fig.colorbar(cm.ScalarMappable(colors.Normalize(-limit, limit), "RdBu_r"),
                       cax=fig.add_axes([0.15, 0.5, 0.7, 0.05]), orientation="horizontal")
    bar.set_label(label, color="white", fontsize=11)
    bar.ax.tick_params(colors="white", labelsize=10)
    bar.outline.set_edgecolor("white")
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def common_palette(frames):
    """One palette for the whole turn, so that the colours do not flicker: black, the
    colour bar, and the most representative colours of the renderings."""
    pixels = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames[::max(1, len(frames) // 6)]])
    coloured = Image.fromarray(pixels[pixels.max(1) > 20][None]).quantize(191)
    bar = matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 64), bytes=True)[:, :3]
    entries = [0, 0, 0] + bar.ravel().tolist() + coloured.getpalette()[:3 * 191]
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries)
    return palette


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="benchmark folder")
    ap.add_argument("--data", help="zea .hdf5 of the carotid")
    ap.add_argument("--percent", type=int, default=20, help="sampling ratio in %%")
    add_gif_options(ap)
    a = ap.parse_args()

    if a.data:
        (maps, limit, axes), unit = carotid_velocity(a.folder, a.percent, a.data), "mm/s"
    else:
        (maps, limit, axes), unit = ring_velocity(a.folder, a.percent), "cm/s"

    def panels():
        for key, name in COLUMNS:
            panel = rendering.Panel(axes, window=(2 * a.size, 2 * a.size))
            panel.add_velocity_volume(maps[key], (-limit, limit))
            yield name, panel

    background = Image.new("RGB", (N_COLS * a.size, 2 * (a.size + TITLE_HEIGHT)))
    background.paste(colour_bar(limit, f"Axial velocity ({unit})", a.size),
                     ((N_COLS - 1) * a.size, a.size + 2 * TITLE_HEIGHT))
    frames = rotate(panels(), a, background)

    palette = common_palette(frames)
    save_gif([f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames], a)


if __name__ == "__main__":
    main()
