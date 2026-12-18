"""Fig. 5: speedup over fully sampled DAS as a function of the number of pixels.

The field of view is fixed and the grid is refined in all three dimensions. A grid
that does not fit in the GPU memory is reported and skipped.

    python scripts/fig5_scaling.py data/carotid.hdf5 --out results/scaling \
        --xlims -14.96 14.96 --ylims -14.96 14.96 --zlims 0.157 30.59 --grid 96 96 195
    python scripts/fig5_scaling.py --plot-only --out results/scaling
"""

import argparse
import csv
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {"HTNN-FFT": dict(color="k", lw=2.0, marker="o"),
         "Patch-wise HTNN-FFT": dict(color="#d62728", lw=1.5, marker="s"),
         "Sparse DAS": dict(color="#1f77b4", lw=1.3, ls="--", marker="^")}


def measure(a, writer):
    import jax

    from benchmark import run_completion
    from sparse_us import beamforming
    from sparse_us.metrics import psnr_iq

    raw, params = beamforming.load_channel_data(a.file, a.frames)
    rf = [jax.block_until_ready(jax.device_put(volume)) for volume in raw]
    half_wavelength_mm = float(params.sound_speed) / float(params.center_frequency) / 2 * 1e3
    for scale in sorted(a.scales):
        grid = [round(n * scale) for n in a.grid]
        beamformer = beamforming.Beamformer(beamforming.set_grid(params, a.xlims, a.ylims, a.zlims, grid))
        n_pixels = int(np.prod(grid))
        nyquist_ratio = half_wavelength_mm * grid[0] / (a.xlims[1] - a.xlims[0])
        print(f"grid {grid}, {n_pixels:,} pixels", flush=True)
        reference, seconds = beamformer.full(rf)
        full_s = seconds.mean()
        mask = beamforming.sampling_mask(beamformer.shape, a.ratio, len(rf))
        sparse, seconds = beamformer.sparse(rf, mask)
        sparse_s = seconds.mean()

        def save(method, total, rec):
            psnr = np.mean([psnr_iq(reference[..., t], rec[..., t]) for t in range(len(rf))])
            writer.writerow(dict(n_pixels=n_pixels, nyquist_ratio=nyquist_ratio, method=method, full_das_s=full_s,
                                 total_s=total, speedup=full_s / total, PSNR_IQ_dB=psnr))
            print(f"  {method:<22} {full_s / total:6.2f}x  PSNR_IQ {psnr:.2f} dB", flush=True)

        save("Sparse DAS", sparse_s, sparse)
        for option, method in (("full", "HTNN-FFT"), ("patch", "Patch-wise HTNN-FFT")):
            try:
                rec, completion_s, _ = run_completion(option, sparse, mask)
            except jax.errors.JaxRuntimeError as error:
                if "RESOURCE_EXHAUSTED" not in str(error):
                    raise
                print(f"  {method}: out of GPU memory")
                continue
            save(method, sparse_s + completion_s / len(rf), rec)


def plot(path, out, mark):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for method, style in STYLE.items():
        points = sorted((int(r["n_pixels"]), float(r["speedup"])) for r in rows if r["method"] == method)
        ax.plot(*zip(*points), ms=4, label=method, **style)
    for level in (1, 10):
        ax.axhline(level, color="0.35", lw=0.8, ls="--", zorder=0)
    ax.axvline(mark, color="0.6", lw=0.8, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1 * max([10.0] + [float(r["speedup"]) for r in rows]))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}$\\times$")
    ax.set(xlabel=r"Number of pixels ($N_\mathrm{pix}$)", ylabel="Speedup vs. full DAS")
    ax.grid(True, ls=":", lw=0.5, alpha=0.7)

    # top axis: N_pix grows with the cube of the sampling density
    n0, r0 = int(rows[0]["n_pixels"]), float(rows[0]["nyquist_ratio"])
    top = ax.secondary_xaxis("top", functions=(lambda n: r0 * np.cbrt(np.maximum(n, 1e-9) / n0),
                                               lambda r: n0 * (np.maximum(r, 1e-9) / r0) ** 3))
    top.set_xticks([0.5, 0.75, 1, 1.25, 1.5], ["0.5", "0.75", "1", "1.25", "1.5"])
    top.minorticks_off()
    top.set_xlabel(r"$(\lambda/2)\,/\,\Delta x$", labelpad=7)
    ax.legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    fig.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(f"{out}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"saved {out}.pdf / .png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="channel data, zea .hdf5")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from scaling.csv")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--ratio", type=float, default=0.10, help="sampling ratio")
    ap.add_argument("--xlims", type=float, nargs=2, default=(-14.96, 14.96), help="mm")
    ap.add_argument("--ylims", type=float, nargs=2, default=(-14.96, 14.96), help="mm")
    ap.add_argument("--zlims", type=float, nargs=2, default=(0.157, 30.59), help="mm")
    ap.add_argument("--grid", type=int, nargs=3, default=(96, 96, 195), metavar=("NX", "NY", "NZ"))
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                    help="factors applied to the grid in every dimension")
    a = ap.parse_args()
    path = os.path.join(a.out, "scaling.csv")
    if not a.plot_only:
        if a.file is None:
            ap.error("give the channel data, or --plot-only")
        os.makedirs(a.out, exist_ok=True)
        with open(path, "w", newline="", buffering=1) as f:
            writer = csv.DictWriter(f, ["n_pixels", "nyquist_ratio", "method", "full_das_s", "total_s", "speedup",
                                        "PSNR_IQ_dB"])
            writer.writeheader()
            measure(a, writer)
    plot(path, os.path.join(a.out, "fig5"), int(np.prod(a.grid)))


if __name__ == "__main__":
    main()
