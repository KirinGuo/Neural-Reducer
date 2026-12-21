"""Reconstruct and check the six Darcy input tables offline using NumPy."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
SHA256 = {
    "K_field.npz": "2708c5596ce8ef0a508e7283e221afe160851bbdc90941d7361fb94d560bdf77",
    "T_BC.npz": "6cc1b28ea8f2fb6b03a3a36a9897c82e5c6d883af7f1a39d3c80824f2cbcfbcf",
}


def read_sources(folder):
    raw = {}
    for name, expected in SHA256.items():
        raw[name] = (folder / name).read_bytes()
        actual = hashlib.sha256(raw[name]).hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: expected SHA-256 {expected}, got {actual}")
        print(f"OK  {name}  SHA-256 {actual}")
    with np.load(BytesIO(raw["K_field.npz"]), allow_pickle=False) as material:
        core = material["K"].reshape(20, 20)
    with np.load(BytesIO(raw["T_BC.npz"]), allow_pickle=False) as pressure:
        left, right = pressure["T_BC"].reshape(2, 41)
    return core, left, right


def inputs(core, left, right):
    bottom = np.linspace(left[0], right[0], 41)
    top = np.linspace(left[-1], right[-1], 41)
    # Count each corner once when computing the pressure offset.
    offset = np.concatenate((left, right, bottom[1:-1], top[1:-1])).mean()
    walls = np.stack((bottom, top, left, right)) - offset

    centers = (np.arange(20) + 0.5) / 20
    distance = centers[:, None] - centers[None, :]
    covariance = np.exp(-0.5 * (distance / 0.3) ** 2)
    lower = np.linalg.cholesky(covariance + 1e-12 * np.eye(20))
    noise = np.random.Generator(np.random.PCG64(20261212)).standard_normal((20, 20))
    high = (lower @ noise @ lower.T) > 0

    # On a horizontal wall (y - 1)^2 = 1. Vertical walls reverse the sign.
    t = np.arange(-20, 21) / 20
    horizontal = 1.6 * (t * t - 1)
    saddle = np.stack((horizontal, horizontal, -horizontal, -horizontal))

    for case, center, traces in (
        ("continuous", core, walls),
        ("saddle", np.where(high, 4.0, 2.0), saddle),
        ("contrast", np.where(high, 12.0, 3.0), walls),
    ):
        yield f"{case}_K.csv", np.pad(center, 10, constant_values=1.0)
        yield f"{case}_walls.csv", traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing K_field.npz and T_BC.npz")
    args = parser.parse_args()
    try:
        for name, expected in inputs(*read_sources(args.folder)):
            actual = np.loadtxt(DATA / name, delimiter=",")
            if actual.shape != expected.shape:
                raise ValueError(f"{name}: expected shape {expected.shape}, got {actual.shape}")
            error = np.max(np.abs(actual - expected))
            if not np.isfinite(error) or error > 5e-14:
                raise ValueError(f"{name}: maximum absolute difference {error:.3g} exceeds tolerance")
            print(f"OK  {name}  max absolute difference {error:.3g}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Input check failed: {exc}\n")


if __name__ == "__main__":
    main()
