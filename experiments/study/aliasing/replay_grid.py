#!/usr/bin/env python3
"""Regenerate the grid arrays from an extracted supplemental run without Git."""

import argparse
import importlib.util
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    specification = importlib.util.spec_from_file_location("archived_grid_assay", args.run / "assay.py")
    runner = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(runner)
    report = runner.verify_and_report(args.run)
    seeds, n_paths = runner.DESIGNS[report["design"]]
    actual = runner.evaluate(seeds, n_paths)
    runner.validate_arrays(actual, seeds, n_paths)
    with np.load(args.run / "arrays.npz", allow_pickle=False) as expected:
        for key, result in actual.items():
            if np.issubdtype(result.dtype, np.floating):
                np.testing.assert_allclose(result, expected[key], rtol=0, atol=2e-12, err_msg=key)
            else:
                np.testing.assert_array_equal(result, expected[key], err_msg=key)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **actual)
    print(f"Regenerated and verified {len(seeds)} grid replicates")


if __name__ == "__main__":
    main()
