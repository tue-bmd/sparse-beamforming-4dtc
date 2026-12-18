"""Fig. 3: 3D renderings, B-mode projections and phase-error maps of the centre volume.

    python scripts/fig3_reconstructions.py results/ring results/phantom results/carotid
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from sparse_us import metrics, rendering, results

TITLE, LABEL, SMALL, TICK = 7, 6, 5.5, 6     # font sizes (pt)
WIDTH, GAP = 7.16, 0.03                      # figure width and panel gap (in)
COLUMNS = (results.REFERENCE,) + results.METHODS


def render(folder, percent, azimuth, opacity):
    """3D rendering of every column."""
    envelopes = np.load(results.panels_path(folder, percent))
    axes = results.axes_mm(folder, percent)
    reference_max = float(envelopes["gt"].max())
    rendering.AZIMUTH_DEG = azimuth
    images = []
    for key, name in COLUMNS:
        panel = rendering.Panel(axes)
        intensity = rendering.envelope_to_intensity(envelopes[key], reference_max)
        if key == "sparse":
            panel.add_points(intensity)
        else:
            panel.add_volume(intensity, opacity)
        images.append(panel.screenshot(tick_font=40))
        print(f"  {folder}: rendered {name}")
    return rendering.crop_together(images, pad=12)


def projections(folder, percent):
    """Per column: envelope in dB and phase error, averaged over y, with PSNR_IQ and mean phase error."""
    data = results.load_iq(folder, percent)
    ref = data["gt"]
    centre = ref.shape[-1] // 2
    ref = ref[..., centre]
    mask = data["sparse"][..., centre] != 0
    inside = np.abs(ref) > 0

    def mean_over_y(values):
        with np.errstate(invalid="ignore"):
            return np.where(inside, values, 0).sum(2) / np.where(inside.any(2), inside.sum(2), np.nan)

    out = []
    for key, name in COLUMNS:
        rec = data[key][..., centre]
        with np.errstate(divide="ignore"):
            envelope = np.clip(20 * np.log10(mean_over_y(np.abs(rec)) / np.abs(ref).max()), -60, 0)
        if key == "gt":
            out.append((envelope, None, None, None))
            continue
        psnr, error = metrics.psnr_iq(ref, rec), metrics.phase_error(ref, rec, mask)
        print(f"  {folder}: {name:<24} PSNR_IQ {psnr:5.1f} dB, phase error {error:.2f} rad")
        out.append((envelope, mean_over_y(metrics.phase_error_map(ref, rec)), psnr, error))
    return out


def draw_projection(ax, entry, axes, x_label, z_label):
    """Envelope (left half) and phase error (right half); the reference shows the envelope only."""
    envelope, error, psnr, mean_error = entry
    z, x, _ = axes
    dx, dz = x[1] - x[0], z[1] - z[0]
    left, right, top, bottom = x[0] - dx / 2, x[-1] + dx / 2, z[0] - dz / 2, z[-1] + dz / 2
    gray, magma = (plt.get_cmap(name).with_extremes(bad="0.1") for name in ("gray", "magma"))
    kw = dict(interpolation="nearest", aspect="auto")
    image = None
    if error is None:
        ax.imshow(envelope, extent=[left, right, bottom, top], cmap=gray, vmin=-60, vmax=0, **kw)
    else:
        half = envelope.shape[1] // 2
        middle = left + half * dx
        ax.imshow(envelope[:, :half], extent=[left, middle, bottom, top], cmap=gray, vmin=-60, vmax=0, **kw)
        image = ax.imshow(error[:, half:], extent=[middle, right, bottom, top], cmap=magma, vmin=0,
                          vmax=np.pi / 2, **kw)
        ax.axvline(middle, color="white", lw=0.5)
        box = dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2)
        ax.text(0.03, 0.97, f"PSNR$_\\mathrm{{IQ}}$\n{psnr:.1f} dB", transform=ax.transAxes, ha="left", va="top",
                color="white", fontsize=LABEL, bbox=box)
        ax.text(0.97, 0.97, f"$\\mu_{{|\\mathrm{{err}}|}}$\n{mean_error:.2f} rad", transform=ax.transAxes,
                ha="right", va="top", color="white", fontsize=LABEL, bbox=box)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    margin = 0.12 * (right - left)           # keep tick labels away from the neighbouring panels
    candidates = [[t for t in MaxNLocator(n, integer=True).tick_values(left, right)
                   if left + margin <= t <= right - margin] for n in (3, 4, 5, 6)]
    ax.set_xticks(next((c for c in candidates if len(c) >= 3), max(candidates, key=len)))
    ax.tick_params(labelsize=TICK, length=1.5, pad=1)
    if x_label:
        ax.set_xlabel("x (mm)", fontsize=TICK, labelpad=1)
    if z_label:
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.set_ylabel("Depth (mm)", fontsize=TICK, labelpad=1)
    else:
        ax.set_yticks([])
    return image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="benchmark folders, one per dataset")
    ap.add_argument("--names", nargs="+", default=["Simulated", "Experimental", "In vivo"])
    ap.add_argument("--azimuth", type=float, nargs="+", default=[29, 15, 29], help="viewing angle per dataset")
    ap.add_argument("--speckle", type=int, nargs="*", default=[1],
                    help="datasets (from 0) drawn with the opacity curve that emphasizes speckle")
    ap.add_argument("--percent", type=int, default=10, help="sampling ratio in %%")
    ap.add_argument("--out", default="fig3")
    a = ap.parse_args()
    n_rows = len(a.folders)
    if len(a.names) < n_rows or len(a.azimuth) < n_rows:
        ap.error("give one name and one azimuth per folder")

    rows = []
    for i, folder in enumerate(a.folders):
        opacity = rendering.OPACITY_SPECKLE if i in a.speckle else rendering.OPACITY
        rows.append((render(folder, a.percent, a.azimuth[i], opacity), projections(folder, a.percent),
                     results.axes_mm(folder, a.percent)))

    # layout in inches, from the top of the figure
    left, ticks, last_ticks, top, bottom, colourbar = 0.508, 0.132, 0.24, 0.36, 0.03, 0.39
    n_cols = len(COLUMNS)
    width = (WIDTH - left - 0.02 - (n_cols - 1) * GAP) / n_cols
    sizes = []
    for images, _, (z, x, _) in rows:
        extent = len(z) * (z[1] - z[0]) / (len(x) * (x[1] - x[0]))
        sizes.append((width * images[0].shape[0] / images[0].shape[1], width * extent))
    height = (top + sum(h3d + hp + GAP + ticks for h3d, hp in sizes) + last_ticks - ticks
              + GAP * (n_rows - 1) + bottom + colourbar)
    fig = plt.figure(figsize=(WIDTH, height))

    def add_axes(column, y, h):
        return fig.add_axes([(left + column * (width + GAP)) / WIDTH, y / height, width / WIDTH, h / height])

    y = height - top
    for i, ((images, entries, axes), (h3d, hp)) in enumerate(zip(rows, sizes)):
        last = i == n_rows - 1
        y -= h3d
        for c, image in enumerate(images):
            ax = add_axes(c, y, h3d)
            ax.imshow(image, aspect="auto")
            ax.axis("off")
            if i == 0:
                title = f"Sparse ({a.percent}%)" if COLUMNS[c][0] == "sparse" else COLUMNS[c][1]
                ax.set_title(title, fontsize=TITLE, pad=3)
        fig.text((left - 0.06) / WIDTH, (y + h3d / 2) / height, a.names[i], rotation=90, ha="right",
                 va="center", fontsize=TITLE)
        y -= GAP + hp
        for c, entry in enumerate(entries):
            error_image = draw_projection(add_axes(c, y, hp), entry, axes, last, c == 0)
        y -= (last_ticks if last else ticks) + GAP

    block = n_cols * width + (n_cols - 1) * GAP
    cax = fig.add_axes([(left + 0.325 * block) / WIDTH, (y + GAP - 0.15) / height, 0.35 * block / WIDTH, 0.07 / height])
    bar = fig.colorbar(error_image, cax=cax, orientation="horizontal", ticks=[0, np.pi / 4, np.pi / 2])
    bar.ax.set_xticklabels(["0", "π/4", "≥π/2"], fontsize=SMALL)
    bar.ax.tick_params(length=2, pad=1)
    bar.set_label("phase error (rad)", fontsize=SMALL, labelpad=1)
    for extension in ("pdf", "png"):
        fig.savefig(f"{a.out}.{extension}", dpi=300)
    print(f"saved {a.out}.pdf / .png")


if __name__ == "__main__":
    main()
