"""Rotating 3D renderings of the centre volume, all methods side by side (GIF).

    python scripts/rotation_gif.py results/ring --out ring.gif
    python scripts/rotation_gif.py results/phantom --speckle --out phantom.gif
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sparse_us import rendering, results

COLUMNS = (results.REFERENCE,) + results.METHODS
N_COLS = 3
TITLE_HEIGHT = 26


def add_gif_options(ap):
    ap.add_argument("--views", type=int, default=60, help="images per turn")
    ap.add_argument("--seconds", type=float, default=6, help="duration of one turn")
    ap.add_argument("--size", type=int, default=320, help="panel size in pixels")
    ap.add_argument("--out", default="rotation.gif")


def rotate(panels, a, background=None):
    """Rotate the panels in step and place them on a grid with titles.

    panels: iterable of (title, rendering.Panel), drawn at twice the final size.
    """
    azimuths = rendering.AZIMUTH_DEG + np.arange(a.views) * 360 / a.views
    if background is None:
        background = Image.new("RGB", (N_COLS * a.size, 2 * (a.size + TITLE_HEIGHT)))
    frames = [background.copy() for _ in azimuths]
    font = ImageFont.load_default(16)
    for i, (title, panel) in enumerate(panels):
        left, top = i % N_COLS * a.size, i // N_COLS * (a.size + TITLE_HEIGHT)
        for frame, image in zip(frames, panel.rotate(azimuths)):
            frame.paste(Image.fromarray(image).resize((a.size, a.size), Image.Resampling.LANCZOS),
                        (left, top + TITLE_HEIGHT))
            ImageDraw.Draw(frame).text((left + a.size / 2, top + TITLE_HEIGHT / 2), title, fill="white",
                                       font=font, anchor="mm")
        print(f"  rendered {title}", flush=True)
    return frames


def save_gif(frames, a):
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=round(1000 * a.seconds / a.views),
                   loop=0)
    print(f"saved {a.out}")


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
    # gray images share one palette: the renderings have no colour
    save_gif([frame.convert("L") for frame in rotate(panels(a), a)], a)


if __name__ == "__main__":
    main()
