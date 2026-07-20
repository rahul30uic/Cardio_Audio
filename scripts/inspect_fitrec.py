"""Inspect the FitRec/Endomondo .npy without loading all 6 GB.

Step 1 reads only the .npy header (shape + dtype). Step 2, gated behind
--peek, memory-maps or partially loads just the first record so we can see
the field names our loader must match.
"""
import argparse
import numpy as np
from numpy.lib import format as npf

PATH = "/Users/rahulreddy/Downloads/processed_endomondoHR_proper_interpolate.npy"


def header_only(path):
    with open(path, "rb") as f:
        version = npf.read_magic(f)
        reader = {(1, 0): npf.read_array_header_1_0,
                  (2, 0): npf.read_array_header_2_0}.get(version)
        shape, fortran, dtype = reader(f)
    print(f"version : {version}")
    print(f"shape   : {shape}")
    print(f"dtype   : {dtype}")
    print(f"kind    : {'pickled objects (needs allow_pickle)' if dtype == object else 'plain numeric'}")
    return shape, dtype


def peek_first(path, dtype):
    if dtype == object:
        # object arrays are pickled whole — can't slice without loading.
        # Load with mmap disabled but grab only element 0 via a generator trick
        # is not possible; so load fully. Guarded: only run with --peek.
        print("\nLoading full pickled array (this uses RAM)…")
        arr = np.load(path, allow_pickle=True)
        print(f"loaded {len(arr):,} records")
        rec = arr[0]
        print(f"record 0 type: {type(rec)}")
        if isinstance(rec, dict):
            print("keys and sample values:")
            for k, v in rec.items():
                if isinstance(v, (list, np.ndarray)):
                    v = np.asarray(v)
                    print(f"  {k:<18} {v.dtype} len={len(v)}  head={v[:3]}")
                else:
                    print(f"  {k:<18} {type(v).__name__}  {v}")
    else:
        arr = np.load(path, mmap_mode="r")
        print(f"\nmmapped, shape {arr.shape}, first row head: {arr.reshape(arr.shape[0], -1)[0, :6]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=PATH)
    ap.add_argument("--peek", action="store_true",
                    help="also load record 0 (may use significant RAM)")
    args = ap.parse_args()
    _, dtype = header_only(args.path)
    if args.peek:
        peek_first(args.path, dtype)
