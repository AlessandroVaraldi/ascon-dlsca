"""
Inspect an ASCON SCA HDF5 dataset.
Usage: python inspect_h5.py /path/to/ascon_hw_unprotected.h5
"""
import sys
import h5py
import numpy as np


def inspect(path):
    with h5py.File(path, "r") as f:
        print(f"File: {path}\n")

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name:40s}  shape={str(obj.shape):20s}  dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"  {name}/")

        f.visititems(visitor)

        # Show top-level keys and attributes
        print(f"\nTop-level keys: {list(f.keys())}")
        print(f"Top-level attrs: {dict(f.attrs)}")

        # For each group, show its keys
        for key in f.keys():
            if isinstance(f[key], h5py.Group):
                print(f"\n  Group '{key}' keys: {list(f[key].keys())}")
                print(f"  Group '{key}' attrs: {dict(f[key].attrs)}")
                # Sample first entry of small datasets
                for subkey in f[key].keys():
                    ds = f[key][subkey]
                    if isinstance(ds, h5py.Dataset) and ds.size < 200:
                        print(f"    {subkey} sample: {ds[:]}")
                    elif isinstance(ds, h5py.Dataset):
                        print(f"    {subkey} first row: {ds[0][:min(20, ds.shape[-1])] if ds.ndim > 1 else ds[:min(20, ds.shape[0])]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_h5.py <path_to_h5_file>")
        sys.exit(1)
    inspect(sys.argv[1])