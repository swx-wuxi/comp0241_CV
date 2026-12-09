"""Make comparison figures: python plot_task12.py /absolute/path/to/results.

Requires numpy and matplotlib. Plotting is separate from experiment timing.
"""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lab4_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def align_points(data, reference):
    """Align the arbitrary SfM coordinate frames using common camera centres."""
    names = sorted(set(data["camera_names"]) & set(reference["camera_names"]))
    if len(names) < 3:
        raise ValueError("Need at least three common registered cameras for alignment.")
    src = np.array([data["camera_centers"][list(data["camera_names"]).index(n)] for n in names])
    dst = np.array([reference["camera_centers"][list(reference["camera_names"]).index(n)] for n in names])
    x, y = src - src.mean(0), dst - dst.mean(0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.ones(3)
    correction[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(correction) @ vt
    scale = (singular * correction).sum() / (x*x).sum()
    aligned = scale * (data["xyz"] - src.mean(0)) @ rotation + dst.mean(0)
    # Display every reconstruction from the same first-camera orientation.
    return (aligned - reference["camera_centers"][0]) @ reference["camera_rotations"][0].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results.resolve()
    with (root / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    baseline = next(r for r in rows if r["task"] == "1" and r["max_num_features"] == "1000")
    with np.load(root / baseline["run"] / "plot_data.npz") as f:
        reference = dict(f)
    plot_data = {}
    for row in rows:
        with np.load(root / row["run"] / "plot_data.npz") as f:
            data = dict(f)
        plot_data[row["run"]] = (align_points(data, reference), data["rgb"] / 255.)
    # The original model includes a few very distant background points. Use one
    # fixed baseline crop so these do not shrink the fountain in every panel.
    baseline_xyz = plot_data[baseline["run"]][0]
    low, high = np.percentile(baseline_xyz[:, :2], [2, 98], axis=0)
    pad = (high-low)*0.05

    for task, key in [(1, "max_num_features"), (2, "max_image_size")]:
        group = [r for r in rows if r["task"] == str(task)]
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        for ax, row in zip(axes.flat, group):
            xyz, rgb = plot_data[row["run"]]
            ax.scatter(xyz[:, 0], xyz[:, 1], c=rgb, s=2, linewidths=0, rasterized=True)
            ax.set_xlim(low[0]-pad[0], high[0]+pad[0])
            ax.set_ylim(high[1]+pad[1], low[1]-pad[1])
            ax.set_aspect("equal")
            ax.axis("off")
            default = " (default)" if row[key] == ("1000" if task == 1 else "640") else ""
            ax.set_title(
                f"{key} = {row[key]}{default}\n"
                f"{int(row['points3D']):,} points | {float(row['mean_reprojection_error_px']):.3f} px | "
                f"{float(row['total_s']):.2f} s", fontsize=11,
            )
        fig.suptitle(
            f"Fountain - Task {task}: " + ("feature-count comparison" if task == 1 else "image-size comparison"),
            fontsize=16,
        )
        fig.supxlabel("Same aligned orthographic view, point size and baseline crop; titles count all model points, including those outside the crop.", fontsize=9)
        fig.savefig(root / f"task{task}_point_clouds.png", dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for col, (task, key) in enumerate([(1, "max_num_features"), (2, "max_image_size")]):
        group = [r for r in rows if r["task"] == str(task)]
        for axis, metric, label in [(axes[0, col], "total_s", "Processing time (s)"),
                                     (axes[1, col], "mean_reprojection_error_px", "Mean reprojection error (px)")]:
            values = [float(r[metric]) for r in group]
            axis.plot(range(len(group)), values, "o-", color="#2563eb")
            axis.set_xticks(range(len(group)), [r[key] for r in group])
            axis.set_xlabel(key)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
            for i, value in enumerate(values):
                axis.annotate(f"{value:.3f}", (i, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
            axis.margins(y=0.22)
        axes[0, col].set_title(f"Task {task}")
    fig.suptitle("Fountain parameter experiments (one measured run per condition)", fontsize=14)
    fig.supxlabel("Time excludes download, imports and visualisation. Lower reprojection error alone does not establish better 3D geometry.", fontsize=9)
    fig.savefig(root / "timing_and_error.png", dpi=170)
    plt.close(fig)
    print(f"Saved three comparison figures to {root}")


if __name__ == "__main__":
    main()
