"""Rotating 3D renderings on a grid of panels, saved as a GIF."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from PIL import Image, ImageDraw, ImageFont

from . import rendering

TITLE_HEIGHT = 26


def blank(n_rows, n_cols, size):
    """Black image for a grid of square panels with a title above each."""
    return Image.new("RGB", (n_cols * size, n_rows * (size + TITLE_HEIGHT)))


def cell(index, n_cols, size):
    """Upper left corner of a panel, below its title."""
    return index % n_cols * size, index // n_cols * (size + TITLE_HEIGHT) + TITLE_HEIGHT


def rotate(panels, background, n_cols, size, views):
    """Rotate the panels in step and place them on the background, row by row.

    panels: iterable of (title, rendering.Panel), drawn at twice the final size, or
    None for a cell that is left as it is. Returns one image per view.
    """
    azimuths = rendering.AZIMUTH_DEG + np.arange(views) * 360 / views
    frames = [background.copy() for _ in azimuths]
    font = ImageFont.load_default(16)
    for i, item in enumerate(panels):
        if item is None:
            continue
        title, panel = item
        left, top = cell(i, n_cols, size)
        for frame, image in zip(frames, panel.rotate(azimuths)):
            frame.paste(Image.fromarray(image).resize((size, size), Image.Resampling.LANCZOS), (left, top))
            ImageDraw.Draw(frame).text((left + size / 2, top - TITLE_HEIGHT / 2), title, fill="white",
                                       font=font, anchor="mm")
    return frames


def colour_bar(limits, label, size, cmap="RdBu_r"):
    """Horizontal colour bar, white on black, as a square image."""
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100, facecolor="black")
    bar = fig.colorbar(cm.ScalarMappable(colors.Normalize(*limits), cmap),
                       cax=fig.add_axes([0.15, 0.5, 0.7, 0.05]), orientation="horizontal")
    bar.set_label(label, color="white", fontsize=11)
    bar.ax.tick_params(colors="white", labelsize=10)
    bar.outline.set_edgecolor("white")
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def common_palette(frames, cmaps=("RdBu_r",)):
    """One palette for the whole turn, so that the colours do not flicker: black, the
    colour bars, and the most representative colours of the renderings."""
    pixels = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames[::max(1, len(frames) // 6)]])
    n_bar = max(64 // len(cmaps), 40)
    n_free = 255 - n_bar * len(cmaps)
    coloured = Image.fromarray(pixels[pixels.max(1) > 20][None]).quantize(n_free)
    entries = [0, 0, 0]
    for cmap in cmaps:
        entries += matplotlib.colormaps[cmap](np.linspace(0, 1, n_bar), bytes=True)[:, :3].ravel().tolist()
    palette = Image.new("P", (1, 1))
    palette.putpalette(entries + coloured.getpalette()[:3 * n_free])
    return palette


def save(frames, path, seconds, cmaps=None):
    """Save one turn of `seconds` as an endless GIF. Without `cmaps`, the images are gray."""
    if cmaps is None:
        frames = [f.convert("L") for f in frames]
    else:
        palette = common_palette(frames, cmaps)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 * seconds / len(frames)),
                   loop=0)
    print(f"saved {path}")
