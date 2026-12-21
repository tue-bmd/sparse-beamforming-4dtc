# Sparse beamforming and 4D tensor completion for volumetric ultrasound

Code for the paper *Fast Volumetric Ultrasound Image Reconstruction via Sparse
Beamforming and 4D Spatiotemporal Tensor Completion*.

Delay-and-sum (DAS) beamforming is applied to a random subset of the pixels (5–20 %)
of every volume. The missing complex IQ values are then recovered from a block of
volumes by low-rank tensor completion, which minimizes the high-order tensor nuclear
norm in the Fourier domain (HTNN-FFT). Completion runs on the full volume or on
overlapping axial patches.

![Demo output](docs/demo.gif)

*Output of `demo.py`: a simulated rotating ring with 20 % of the pixels beamformed.
Top to bottom: B-mode, absolute phase error and axial Doppler velocity. The last two are
shown where the reference has sufficient Doppler power, i.e. in the ring.*

## 3D reconstructions

Volumes reconstructed from 10 % of the pixels (centre volume of each block of 20).

**Simulated rotating ring**

![Rotating ring](docs/rotation_ring.gif)

**Tissue-mimicking phantom**

![Phantom](docs/rotation_phantom.gif)

**In vivo carotid artery**

![Carotid artery](docs/rotation_carotid.gif)

### Doppler velocity

Axial velocity estimated from 20 % of the pixels, with two
singular components removed, no spatial averaging, and colour limits of ±8 cm/s (ring) and
±2 mm/s (carotid). All methods show the same pixels, selected from the fully sampled reference.

**Simulated rotating ring**

![Doppler velocity of the rotating ring](docs/rotation_doppler_ring.gif)

**In vivo carotid artery**

![Doppler velocity of the carotid artery](docs/rotation_doppler_carotid.gif)

## Installation

Python 3.11 or 3.12 is required. In a new virtual environment, from this folder:

```bash
pip install -e ".[cuda,figures,halrtc]"    # NVIDIA GPU (Linux), everything in the paper
pip install -e ".[figures]"                 # CPU, enough for the demo
```

Both commands also install [zea](https://zea.readthedocs.io/en/latest/) 0.1.8, the ultrasound
toolbox used for beamforming and simulation. To install it separately: `pip install zea==0.1.8`.

| Extra | Needed for |
|---|---|
| `cuda` | JAX on an NVIDIA GPU |
| `figures` | the rotating 3D renderings of the demo and the GIF scripts (PyVista) |
| `halrtc` | the HaLRTC baseline (TensorFlow) |
| `test` | the unit tests: `pytest` |

## Demo

```bash
python demo.py
```

The demo needs no data. It simulates channel data of a small rotating ring, beamforms
all pixels (reference) and 20 % of them, completes the missing pixels, prints the
metrics and saves rotating 3D renderings to `demo.gif`. It takes about 25 s on an NVIDIA L40S and several minutes on a
CPU, mostly for the simulation; `--frames 10` shortens it. Expected output:

```
                         SSIM  PSNR_IQ (dB)  phase error (rad)
Sparse DAS (20%)        0.344         23.00              1.571
Nearest neighbour       0.880         21.54              1.271
HTNN-FFT                0.949         36.00              0.589
Patch-wise HTNN-FFT     0.954         36.40              0.556
```

The array, number of transmits and grid are smaller than in the paper, so these values
differ from those in the paper.

## Using the method on your own data

```python
from sparse_us import beamforming, completion

rf, params = beamforming.load_channel_data("recording.hdf5", n_frames=20)
params = beamforming.set_grid(params, (-15, 15), (-15, 15), (0, 30), (96, 96, 195))   # mm, (Nx, Ny, Nz)

beamformer = beamforming.Beamformer(params)
mask = beamforming.sampling_mask(beamformer.shape, ratio=0.10, n_frames=20)
sparse, _ = beamformer.sparse(rf, mask)                       # complex IQ [Z, X, Y, T]

scale = completion.normalization_scale(sparse, mask)
iq, iterations = completion.complete_patchwise(sparse / scale, mask)   # or completion.complete
iq = iq * scale
```

`completion.py` does not depend on the beamformer: it accepts any complex array
`[Z, X, Y, T]` with a boolean mask of the same shape.

Channel data are read from [zea](https://zea.readthedocs.io/en/latest/) `.hdf5` files, with raw
data of shape `[frames, transmits, samples, elements, 1]`. Verasonics recordings can be
converted with `python scripts/convert_verasonics.py recording.mat data/recording.hdf5`.

## Contents

```
demo.py                 self-contained demo
sparse_us/
  completion.py         HTNN-FFT, full-volume and patch-wise (Algorithm 1)
  beamforming.py        full and sparse pixel-wise DAS, sampling mask
  baselines.py          4D nearest neighbour and HaLRTC
  metrics.py            SSIM, PSNR_IQ, phase error
  doppler.py            clutter removal and axial velocity
  phantom.py            rotating-ring simulation
  rendering.py          3D renderings
  gif.py                rotating GIFs with several panels
  results.py            result files shared by the scripts
scripts/
  simulate_ring.py      simulated channel data
  convert_verasonics.py Verasonics recording to zea .hdf5
  benchmark.py          beamforming, completion, metrics and computation times
  rotation_gif.py       rotating B-mode renderings
  rotation_doppler_gif.py  rotating Doppler renderings
tests/                  unit tests
```

## Running the experiments

The simulated dataset is generated by the first command. The phantom and in vivo
recordings are not included; `data/phantom.hdf5` and `data/carotid.hdf5` stand for them.
Run the commands from this folder, on a GPU that no other process is using.

**1. Simulated data**

```bash
python scripts/simulate_ring.py data/ring.hdf5
```

**2. Beamforming and completion** at 5, 10 and 20 % sampling, 20 volumes per block:

```bash
python scripts/benchmark.py data/ring.hdf5 --out results/ring --save-iq \
    --xlims -10 10 --ylims -10 10 --zlims 5 30 --grid 128 128 192
python scripts/benchmark.py data/phantom.hdf5 --out results/phantom --save-iq \
    --xlims -20 20 --ylims -20 20 --zlims 5 50 --grid 128 128 192
python scripts/benchmark.py data/carotid.hdf5 --out results/carotid --save-iq \
    --xlims -14.96 14.96 --ylims -14.96 14.96 --zlims 0.157 30.588 --grid 96 96 195
```

Each run writes the metrics and computation times to `benchmark.csv` and saves the reconstructed IQ data to its output folder.

**3. Rotating GIFs**

The rotating GIFs are made from the same results; `--percent` selects the sampling ratio:

```bash
python scripts/rotation_gif.py results/ring --out ring.gif
python scripts/rotation_gif.py results/phantom --speckle --out phantom.gif
python scripts/rotation_gif.py results/carotid --out carotid.gif
python scripts/rotation_doppler_gif.py results/ring --limit 8 --out doppler_ring.gif
python scripts/rotation_doppler_gif.py results/carotid --data data/carotid.hdf5 \
    --unit mm/s --limit 2 --out doppler_carotid.gif
```

All options are listed by `--help`.

## Implementation notes

- **Parameters.** The ADMM settings are the same for all datasets and sampling ratios
  (`completion.ADMM`): μ = 10⁻³, increased by a factor 1.2 per iteration up to 10⁸, at
  most 20 iterations. Patches are 48 axial samples long and overlap by 25 %.
- **Normalization.** A block is divided by the 99.5th percentile of the magnitude of its
  *beamformed* pixels, so no fully sampled data are needed.
- **Singular-value thresholding** uses the eigendecomposition of the smaller Gram matrix,
  which is faster than a batched SVD on a GPU.
- **Phase error** is averaged over the pixels that were not beamformed and lie inside the
  imaged region. The phase of a zero-filled pixel is defined as 0.
- **Computation time** per volume is the sparse DAS time plus the completion time of the
  block divided by its number of volumes. JIT compilation is excluded by a warm-up run,
  except for HaLRTC, which is timed on a single run. Times depend on the GPU.
- **Random mask.** Every pixel of every volume is drawn independently with a fixed seed
  (`--seed`, default 2), so the quality metrics are reproducible.

## References

- S. Afrakhteh, L. van Harten, T. S. W. Stevens, and R. J. G. van Sloun, "Fast Volumetric
  Ultrasound Image Reconstruction via Sparse Beamforming and 4D Spatiotemporal Tensor
  Completion," manuscript, 2026. The paper this code belongs to; please cite it if you use
  the code.
- W. Qin, H. Wang, F. Zhang, J. Wang, X. Luo, and T. Huang, "Low-Rank High-Order Tensor
  Completion With Applications in Visual Data," *IEEE Trans. Image Process.*, vol. 31,
  2022. The HTNN and its ADMM solver; our implementation started from a translation of
  the authors' MATLAB code.
- J. Liu, P. Musialski, P. Wonka, and J. Ye, "Tensor Completion for Estimating Missing
  Values in Visual Data," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 35, no. 1, 2013.
  The HaLRTC baseline.
- [zea](https://zea.readthedocs.io/en/latest/), the ultrasound toolbox used for beamforming and simulation.
