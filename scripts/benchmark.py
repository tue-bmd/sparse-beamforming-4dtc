"""Sparse DAS and tensor completion of one block of volumes, compared with fully
sampled DAS (data of Table I and Figs. 3, 4, 6 and 7).

    python scripts/benchmark.py data/carotid.hdf5 --out results/carotid --save-iq \
        --xlims -14.96 14.96 --ylims -14.96 14.96 --zlims 0.157 30.588 --grid 96 96 195

Times exclude JIT compilation (one warm-up run), except for HaLRTC, which is timed
on a single run. Use a GPU that no other process is using.
"""

import argparse
import csv
import json
import os
import time

import jax
import numpy as np

from sparse_us import baselines, beamforming, completion, results
from sparse_us.metrics import evaluate_block


def _halrtc(observed, mask):
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)    # share the GPU with JAX
    return baselines.halrtc(observed, mask)


# option -> (array name in the .npz, function, warm-up run)
COMPLETION = {
    "nearest": ("Nearest4D", lambda y, m: (baselines.nearest_neighbour(y, m), ""), True),
    "halrtc": ("HaLRTC", _halrtc, False),
    "full": ("HTNN_FFT", completion.complete, True),
    "patch": ("HTNN XY p48", completion.complete_patchwise, True),
}


def run_completion(method, sparse, mask):
    """Normalize, complete and rescale a block. Returns (IQ, seconds, iterations)."""
    key, function, warm_up = COMPLETION[method]
    scale = completion.normalization_scale(sparse, mask)
    observed = (sparse / scale).astype(np.complex64)
    if warm_up:
        function(observed, mask)
    start = time.perf_counter()
    iq, iterations = function(observed, mask)
    return (iq * scale).astype(np.complex64), time.perf_counter() - start, iterations


def table_row(ratio, method, das_s, completion_s, full_s, n_frames, iterations, metrics):
    total = das_s + completion_s / n_frames
    row = dict(sampling_ratio=ratio, method=method, das_s_per_volume=das_s, completion_s_per_block=completion_s,
               total_s_per_volume=total, speedup=full_s / total, iterations=iterations)
    for name, values in metrics.items():
        row[name], row[name + "_std"] = float(values.mean()), float(values.std())
    print(f"{ratio:5.0%}  {method:<24} T {total:7.3f} s  {full_s / total:6.2f}x  SSIM {row['SSIM']:.3f}  "
          f"PSNR_IQ {row['PSNR_IQ_dB']:6.2f} dB  phase error {row['phase_error_rad']:.3f} rad", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="channel data, zea .hdf5")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--frames", type=int, default=20, help="volumes per block, N_f")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.05, 0.10, 0.20], help="sampling ratios")
    ap.add_argument("--methods", nargs="*", default=list(COMPLETION), choices=list(COMPLETION))
    ap.add_argument("--xlims", type=float, nargs=2, required=True, help="mm")
    ap.add_argument("--ylims", type=float, nargs=2, required=True, help="mm")
    ap.add_argument("--zlims", type=float, nargs=2, required=True, help="mm")
    ap.add_argument("--grid", type=int, nargs=3, required=True, metavar=("NX", "NY", "NZ"))
    ap.add_argument("--seed", type=int, default=2, help="seed of the sampling mask")
    ap.add_argument("--save-iq", action="store_true", help="save the complex IQ blocks (needed by the figures)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw, params = beamforming.load_channel_data(a.file, a.frames)
    n_frames = len(raw)
    beamformer = beamforming.Beamformer(beamforming.set_grid(params, a.xlims, a.ylims, a.zlims, a.grid))
    rf = [jax.block_until_ready(jax.device_put(volume)) for volume in raw]
    print(f"{a.file}: {n_frames} volumes, grid {a.grid}, device {jax.devices()[0]}")

    reference, seconds = beamformer.full(rf)
    full_s = float(seconds.mean())
    print(f" 100%  Full DAS                 T {full_s:7.3f} s")
    rows = [dict(sampling_ratio=1.0, method="Full DAS", das_s_per_volume=full_s, completion_s_per_block=0.0,
                 total_s_per_volume=full_s, speedup=1.0)]

    for ratio in a.ratios:
        mask = beamforming.sampling_mask(beamformer.shape, ratio, n_frames, a.seed)
        sparse, seconds = beamformer.sparse(rf, mask)
        sparse_s = float(seconds.mean())
        blocks = {"gt": reference, "sparse": sparse}
        rows.append(table_row(ratio, "Sparse DAS", sparse_s, 0.0, full_s, n_frames, "",
                              evaluate_block(reference, sparse, mask)))
        for method in a.methods:
            key = COMPLETION[method][0]
            blocks[key], completion_s, iterations = run_completion(method, sparse, mask)
            rows.append(table_row(ratio, results.NAMES[key], sparse_s, completion_s, full_s, n_frames, iterations,
                                  evaluate_block(reference, blocks[key], mask)))

        percent = round(100 * ratio)
        np.savez_compressed(results.panels_path(a.out, percent), sr=ratio, spacing_m=beamformer.spacing_m,
                            origin_m=beamformer.origin_m,
                            **{k: np.abs(v[..., n_frames // 2]) for k, v in blocks.items()})
        if a.save_iq:
            np.savez_compressed(results.iq_path(a.out, percent), **blocks)

    with open(os.path.join(a.out, "benchmark.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(a.out, "settings.json"), "w") as f:
        json.dump(dict(vars(a), n_frames=n_frames, device=str(jax.devices()[0]), admm=completion.ADMM,
                       patch_z=completion.PATCH_Z, overlap=completion.OVERLAP), f, indent=1)
    print(f"saved {a.out}/")


if __name__ == "__main__":
    main()
