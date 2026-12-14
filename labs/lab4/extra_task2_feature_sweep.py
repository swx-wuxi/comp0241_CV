"""Sweep the SIFT feature limit at a fixed image size of 2048 pixels."""

import argparse
import csv
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from task2_experiment import IMAGES, ROOT, plt, run_condition


IMAGE_SIZE = 2048
FEATURE_LIMITS = (1_000, 2_000, 4_000, 8_000, 10_000, 20_000, 30_000,
                  50_000, 100_000, 300_000, 1_000_000)


def count_extracted_features(database):
    """Read the actual number of detected keypoints stored for each image."""
    with closing(sqlite3.connect(database)) as connection:
        total, mean = connection.execute(
            'SELECT SUM("rows"), AVG("rows") FROM keypoints'
        ).fetchone()
    return total, mean


def count_roi_points(model, roi):
    """Count unique 3D points observed inside one fixed source-image rectangle."""
    name, left, top, right, bottom = roi
    for image in model.images.values():
        if image.name == name:
            return len({
                point.point3D_id for point in image.points2D
                if point.has_point3D()
                and left <= point.xy[0] < right
                and top <= point.xy[1] < bottom
            })
    # No measurement is possible if the reference image failed to register.
    return None


def plot_results(output, rows, roi):
    limits = [row["max_num_features"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    panels = (
        ("points3D", "Reconstructed 3D points"),
        ("mean_reprojection_error_px", "Mean reprojection error (px)"),
        ("total_seconds", "Processing time (s)"),
    )
    for ax, (key, label) in zip(axes.flat, panels):
        ax.plot(limits, [row[key] for row in rows], "o-",
                label="All model points" if key == "points3D" else None)
        ax.set(xscale="log", xlabel="max_num_features (log scale)", ylabel=label)
        ax.grid(alpha=0.25)
    if roi is not None:
        axes[0].plot(limits, [row["roi_points3D"] for row in rows], "s--",
                        label=f"Points observed in ROI ({roi[0]})")
        axes[0].legend()
    fig.suptitle(f"Fountain | Feature limit sweep at max_image_size={IMAGE_SIZE} px")
    fig.savefig(output / "feature_sweep_curves.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roi", nargs=5, metavar=("IMAGE", "LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Optional fountain rectangle in original image pixels (origin at top left).",
    )
    args = parser.parse_args()
    roi = None
    if args.roi:
        name, *bounds = args.roi
        try:
            left, top, right, bottom = map(int, bounds)
        except ValueError:
            parser.error("ROI coordinates must be integers.")
        if not (0 <= left < right and 0 <= top < bottom):
            parser.error("ROI bounds must define a positive rectangle in image coordinates.")
        if Path(name).name != name or not (IMAGES / name).is_file():
            parser.error("ROI image must be a filename from the Fountain images folder.")
        roi = (name, left, top, right, bottom)

    if not IMAGES.is_dir() or not any(IMAGES.glob("*.png")):
        raise SystemExit(f"Fountain images are missing from {IMAGES}. Run the demo with option 1 first.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "results" / f"extra_task2_features_{stamp}"
    output.mkdir(parents=True)
    print(f"Output directory: {output}", flush=True)
    rows = []
    for limit in FEATURE_LIMITS:
        condition = output / f"features_{limit}"
        row, model = run_condition(condition, IMAGE_SIZE, max_features=limit)
        row["model_path"] = str(condition.relative_to(output) / row["model_path"])
        database = condition / f"size_{IMAGE_SIZE}" / "database.db"
        row["total_extracted_keypoints"], row["mean_keypoints_per_image"] = count_extracted_features(database)
        if roi is not None:
            row["roi_image"], row["roi_left"], row["roi_top"], row["roi_right"], row["roi_bottom"] = roi
            row["roi_points3D"] = count_roi_points(model, roi)
        rows.append(row)
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    plot_results(output, rows, roi)
    print(f"Saved metrics and plots to {output}", flush=True)


if __name__ == "__main__":
    main()
