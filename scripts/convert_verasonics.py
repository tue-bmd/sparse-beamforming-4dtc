"""Convert a Verasonics .mat recording to the zea .hdf5 format.

    python scripts/convert_verasonics.py recording.mat data/recording.hdf5
"""

import argparse
import os

from zea.data.convert.verasonics import VerasonicsFile

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mat", help="Verasonics .mat file")
ap.add_argument("out", help="output .hdf5")
a = ap.parse_args()

if os.path.exists(a.out):
    raise SystemExit(f"{a.out} already exists")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with VerasonicsFile(a.mat, "r") as f:
    f.to_zea(a.out, frames="all")
print(f"saved {a.out}")
