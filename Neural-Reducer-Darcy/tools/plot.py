"""Plot the permeability and NR pressure for each Darcy case."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/overview.png"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cases = ["continuous", "saddle", "contrast"]
    if any(not (args.results / case / "pressure.npy").is_file() for case in cases):
        parser.error("Run all three cases with python run.py or python run.py --device cpu first")
    labels = ["Continuous", "Two-phase", "Two-phase"]
    detail = ["Centered walls", "K = 2, 4   /   Saddle", "K = 3, 12   /   Centered"]
    titles = ["Permeability", "NR pressure"]
    maps = [
        ["#edf5f5", "#65aeac", "#116183", "#142e49"],
        ["#233455", "#307da2", "#e0eeee", "#fff8e8", "#efaf51", "#b84535"],
    ]
    palettes = [LinearSegmentedColormap.from_list(str(i), colors) for i, colors in enumerate(maps)]
    ink = "#172e44"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#a4b3bf"})
    fig = plt.figure(figsize=(8.3, 8.8), facecolor="white")
    left = [0.274, 0.630]
    width = 0.262
    for x, label in zip(left, titles):
        fig.text(x + width / 2, 0.966, label, ha="center", fontsize=14, weight="bold")
    for i, case in enumerate(cases):
        base = 0.702 - 0.316*i
        cy = base + 0.126
        fig.text(0.025, cy+0.041, labels[i], fontsize=13, weight="bold")
        fig.text(0.025, cy+0.014, detail[i], fontsize=10.4, color="#506578")
        p = np.load(args.results / case / "pressure.npy", allow_pickle=False)
        k = np.loadtxt(root / "data" / f"{case}_K.csv", delimiter=",")
        limit = max(abs(p.min()), abs(p.max()))
        ranges = [(1.0, k.max()), (-limit, limit)]
        for j, (arr, x, (lo, hi)) in enumerate(zip((k, p), left, ranges)):
            ax = fig.add_axes([x, base, width, 0.247])
            im = ax.imshow(arr, origin="lower", interpolation="nearest",
                           cmap=palettes[j], norm=Normalize(lo, hi), extent=[0, 2, 0, 2])
            ax.set_xticks([])
            ax.set_yticks([])
            cax = fig.add_axes([x, base-0.019, width, 0.010])
            ticks = [lo, (lo+hi)/2, hi] if j != 0 or i == 0 else [1, 2 if i == 1 else 3, hi]
            fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
            cax.set_xticklabels([f"{v:.3g}" for v in ticks])
            cax.tick_params(axis="x", labelsize=9.5, length=2.5, pad=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()
