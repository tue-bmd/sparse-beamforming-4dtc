"""Simulate the rotating-ring dataset and save its channel data (zea .hdf5).

    python scripts/simulate_ring.py data/rotating_ring.hdf5
"""

import argparse
import os

from sparse_us.phantom import RotatingRing

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", help="output .hdf5")
ap.add_argument("--frames", type=int, default=50, help="number of volumes")
a = ap.parse_args()

ring = RotatingRing()
print(f"rotation {ring.omega:.1f} rad/s, peak axial velocity "
      f"{ring.nyquist_fraction * ring.nyquist_velocity * 100:.1f} cm/s, "
      f"Doppler Nyquist velocity {ring.nyquist_velocity * 100:.1f} cm/s")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
ring.save(a.out, ring.simulate(a.frames))
print(f"saved {a.out}")
