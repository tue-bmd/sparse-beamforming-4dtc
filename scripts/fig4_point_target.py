"""Fig. 4: lateral and axial envelope profiles through a point target, with -6 dB widths.

    python scripts/fig4_point_target.py results/phantom --target 1.10 -2.68 28.56
"""

import argparse

import matplotlib
import numpy as np
from scipy.interpolate import CubicSpline

from sparse_us import results

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {"gt": ("k", "-", 1.6), "Nearest4D": ("#e69f00", "--", 1.1), "HTNN_FFT": ("#0072b2", "-", 1.2),
         "HTNN XY p48": ("#d55e00", "-", 1.3)}


def main_lobe(profile, position, centre, search=2, upsampling=10):
    """Upsampled profile, normalized to the peak nearest to index `centre`, and its -6 dB width."""
    first = max(centre - search, 0)
    peak = first + int(np.argmax(profile[first:centre + search + 1]))
    fine = np.linspace(position[0], position[-1], (len(position) - 1) * upsampling + 1)
    values = np.clip(CubicSpline(position, profile)(fine), 0, None) / profile[peak]
    k = int(np.argmin(np.abs(fine - position[peak])))
    threshold = 10 ** (-6 / 20)
    below = values < threshold
    if not below[:k].any() or not below[k:].any():
        return fine, values, np.nan
    i = np.flatnonzero(below[:k])[-1]        # crossings between i, i + 1 and j - 1, j
    j = k + np.flatnonzero(below[k:])[0]
    left = np.interp(threshold, values[i:i + 2], fine[i:i + 2])
    right = np.interp(threshold, values[[j, j - 1]], fine[[j, j - 1]])
    return fine, values, right - left


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder", help="benchmark folder")
ap.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="position (mm)")
ap.add_argument("--percent", type=int, default=10, help="sampling ratio in %%")
ap.add_argument("--half-length", type=float, default=5.0, help="half length of the profiles (mm)")
ap.add_argument("--out", default="fig4")
a = ap.parse_args()

data = results.load_iq(a.folder, a.percent)
axes = results.axes_mm(a.folder, a.percent)
x, y, z = a.target
index = [int(np.argmin(np.abs(axis - value))) for axis, value in zip(axes, (z, x, y))]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
fig, panels = plt.subplots(2, 1, figsize=(3.5, 3.55))
print("-6 dB width (mm) in the centre volume")
for key, (colour, line, width) in STYLE.items():
    envelope = np.abs(data[key][..., data[key].shape[-1] // 2]).astype(float)
    widths = []
    for ax, dim in zip(panels, (1, 0)):
        half = int(round(a.half_length / (axes[dim][1] - axes[dim][0])))
        first = max(index[dim] - half, 0)
        selection = list(index)
        selection[dim] = slice(first, index[dim] + half + 1)
        profile = envelope[tuple(selection)]
        position = axes[dim][first:first + len(profile)]
        fine, values, fwhm = main_lobe(profile, position, index[dim] - first)
        widths.append(fwhm)
        ax.plot(fine, 20 * np.log10(np.maximum(values, 1e-6)), color=colour, ls=line, lw=width,
                label=results.NAMES[key])
    print(f"  {results.NAMES[key]:<24} x {widths[0]:.2f}   z {widths[1]:.2f}")

for ax, dim, label in zip(panels, (1, 0), ("$x$ (mm)", "$z$ (mm)")):
    centre = axes[dim][index[dim]]
    ax.axhline(-6, color="0.5", lw=0.6, ls=":")
    ax.set(xlim=(centre - a.half_length, centre + a.half_length), ylim=(-60, 1), xlabel=label,
           ylabel="Amplitude (dB)")
    ax.grid(True, ls=":", lw=0.5, alpha=0.7)
panels[0].legend(fontsize=6, loc="lower center", edgecolor="none", handlelength=1.6, labelspacing=0.25)
fig.tight_layout()
for extension in ("pdf", "png"):
    fig.savefig(f"{a.out}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(f"saved {a.out}.pdf / .png")
