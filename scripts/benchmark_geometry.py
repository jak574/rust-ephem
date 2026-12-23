"""Time the six public geometry calls against the original NumPy implementation.

Build a release extension, then run from the repository root, for example

    git show b8881da:rust_ephem/geometry.py > /tmp/numpy_geometry.py
    python scripts/benchmark_geometry.py /tmp/numpy_geometry.py --backends cpu wgpu metal

The native Rust CPU baseline always runs. The cpu backend runs the CubeCL
kernels on the host and requires the cubecl-cpu feature.
The reference file is executed as Python. Use a trusted copy. Warmed wall
times include input handling, host/device transfers, and NumPy result creation.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

import rust_ephem as re


def benchmark(n: int, reference: dict[str, Any], options: argparse.Namespace) -> None:
    rng = np.random.default_rng(42)
    shape = n if n > 1 else None
    ra = rng.uniform(0, 360, shape)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, shape)))
    roll = rng.uniform(0, 360, shape)
    pair = (
        ra,
        dec,
        rng.uniform(0, 360, shape),
        np.degrees(np.arcsin(rng.uniform(-1, 1, shape))),
    )
    cases = {
        "radec_to_unit_vector": (ra, dec),
        "unit_vector_to_radec": (reference["radec_to_unit_vector"](ra, dec),),
        "angular_separation": pair,
        "position_angle": pair,
        "attitude_matrix": (ra, dec, roll),
        "attitude_from_matrix": (reference["attitude_matrix"](ra, dec, roll),),
    }
    loops = max(1, 1000 // n)
    for name, inputs in cases.items():
        expected = np.asarray(reference[name](*inputs))
        # Below the dispatch threshold CubeCL requests run native Rust.
        for backend in ["numpy", "rust"] + (options.backends if n >= 131_072 else []):
            if backend in ("numpy", "rust"):
                os.environ["RUST_EPHEM_GPU"] = "0"
            else:
                os.environ["RUST_EPHEM_GPU"] = "1"
                os.environ["RUST_EPHEM_CUBECL_BACKEND"] = backend
            call = reference[name] if backend == "numpy" else getattr(re, name)
            actual = np.asarray(call(*inputs))
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid result from {backend} {name}")
            diff = np.abs(actual - expected)
            if name in {
                "unit_vector_to_radec",
                "attitude_from_matrix",
                "position_angle",
            }:
                diff = np.minimum(diff, np.abs(360 - diff))
            times = []
            for _ in range(options.repeats):
                start = perf_counter_ns()
                for _ in range(loops):
                    call(*inputs)
                times.append((perf_counter_ns() - start) / loops / 1e6)
            print(
                json.dumps(
                    {
                        "rows": n,
                        "helper": name,
                        "backend": backend,
                        "median_ms": median(times),
                        "max_abs_error": float(np.max(diff)),
                        "samples_ms": times,
                    }
                ),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--backends",
        "--gpu",
        nargs="+",
        choices=["cpu", "wgpu", "metal", "cuda", "hip"],
        default=[],
    )
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 4096, 131072, 1000000]
    )
    parser.add_argument("--repeats", type=int, default=7)
    options = parser.parse_args()
    if options.repeats < 1 or min(options.rows) < 1:
        parser.error("rows and repeats must be positive")
    reference = runpy.run_path(str(options.reference))
    for n in options.rows:
        benchmark(n, reference, options)


if __name__ == "__main__":
    main()
