"""Fig. 7: effect of the number of volumes per block on patch-wise HTNN-FFT.

First beamform 100 volumes without completing them:

    python scripts/benchmark.py data/carotid.hdf5 --out results/carotid_100 --save-iq \
        --frames 100 --ratios 0.1 --methods \
        --xlims -14.96 14.96 --ylims -14.96 14.96 --zlims 0.157 30.588 --grid 96 96 195
    python scripts/fig7_block_length.py results/carotid_100
"""

import argparse
import csv
import os

import matplotlib
import numpy as np

from benchmark import run_completion
from sparse_us import results
from sparse_us.beamforming import sampling_mask
from sparse_us.metrics import phase_error, psnr_iq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder", help="benchmark folder")
ap.add_argument("--percent", type=int, default=10, help="sampling ratio in %%")
ap.add_argument("--lengths", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100], help="volumes per block")
ap.add_argument("--seed", type=int, default=2, help="mask seed of the benchmark run")
ap.add_argument("--out", help="output name without extension (default: fig7 in the folder)")
a = ap.parse_args()
out = a.out or os.path.join(a.folder, "fig7")

data = results.load_iq(a.folder, a.percent)
reference, sparse = data["gt"], data["sparse"]
n_volumes = reference.shape[-1]
mask = sampling_mask(reference.shape[:3], a.percent / 100, n_volumes, a.seed)
if np.any(sparse[~mask]):
    raise SystemExit("the mask does not match the data: check --seed")

rows = []
for length in a.lengths:
    values = []
    for start in range(0, n_volumes - length + 1, length):
        block = slice(start, start + length)
        rec, _, _ = run_completion("patch", sparse[..., block], mask[..., block])
        values += [(psnr_iq(reference[..., start + t], rec[..., t]),
                    phase_error(reference[..., start + t], rec[..., t], mask[..., start + t]))
                   for t in range(length)]
    psnr, error = np.mean(values, axis=0)
    rows.append(dict(volumes_per_block=length, volumes=len(values), PSNR_IQ_dB=psnr, phase_error_rad=error))
    print(f"N_f = {length:>3}: PSNR_IQ {psnr:.2f} dB, phase error {error:.3f} rad", flush=True)
with open(out + ".csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
fig, left = plt.subplots(figsize=(3.5, 2.3))
right = left.twinx()
for ax, key, colour, marker, label in ((left, "PSNR_IQ_dB", "#1f4e9c", "o", r"PSNR$_\mathrm{IQ}$ (dB)"),
                                       (right, "phase_error_rad", "#c0392b", "s", "Phase error (rad)")):
    ax.plot(a.lengths, [r[key] for r in rows], color=colour, marker=marker, ms=4, lw=1.2)
    ax.set_ylabel(label, color=colour)
    ax.tick_params(axis="y", colors=colour)
left.set_xscale("log")
left.set_xticks(a.lengths, [str(n) for n in a.lengths])
left.minorticks_off()
left.set_xlabel("Number of volumes per block ($N_f$)")
left.grid(True, ls=":", lw=0.5, alpha=0.7)
fig.tight_layout()
for extension in ("pdf", "png"):
    fig.savefig(f"{out}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(f"saved {out}.csv / .pdf / .png")
