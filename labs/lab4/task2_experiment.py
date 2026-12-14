"""Compare Fountain reconstructions at four maximum image sizes."""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pycolmap

from demo_colmap import incremental_mapping_with_pbar

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "example" / "Fountain" / "images"
IMAGE_SIZES = (320, 640, 1280, 2048)
BASELINE = 640
MAX_FEATURES = 1000
NUM_THREADS = 8


def run_condition(output, image_size, *, max_features=MAX_FEATURES):
    """Run the demo's COLMAP pipeline with the requested SIFT settings."""
    folder = output / f"size_{image_size}"
    sfm = folder / "sfm"
    sfm.mkdir(parents=True)
    database = folder / "database.db"
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO, folder / "INFO.log")
    pycolmap.set_random_seed(0)

    sift = pycolmap.SiftExtractionOptions()
    sift.num_threads = NUM_THREADS
    sift.max_image_size = image_size
    sift.max_num_features = max_features
    sift.normalization = pycolmap.Normalization.L1_ROOT
    matching = pycolmap.ExhaustiveMatchingOptions()
    matching.block_size = 150

    print(f"Starting max_image_size={image_size}, max_num_features={max_features}", flush=True)
    start = perf_counter()
    pycolmap.extract_features(database, IMAGES, sift_options=sift)
    extracted = perf_counter()
    pycolmap.match_exhaustive(database, matching_options=matching)
    matched = perf_counter()
    models = incremental_mapping_with_pbar(database, IMAGES, sfm)
    finished = perf_counter()
    if not models:
        raise RuntimeError(f"No model reconstructed for size {image_size}. Check the logs in {folder}.")

    model_id, model = max(
        models.items(), key=lambda item: (item[1].num_reg_images(), item[1].num_points3D())
    )
    row = {
        "max_image_size": image_size,
        "max_num_features": max_features,
        "num_threads": NUM_THREADS,
        "extraction_seconds": extracted - start,
        "matching_seconds": matched - extracted,
        "mapping_seconds": finished - matched,
        "total_seconds": finished - start,
        "mean_reprojection_error_px": model.compute_mean_reprojection_error(),
        "registered_images": model.num_reg_images(),
        "points3D": model.num_points3D(),
        "model_path": str((sfm / str(model_id)).relative_to(output)),
    }
    message = (
        f"max_image_size={image_size} | max_num_features={max_features} | "
        f"total={row['total_seconds']:.3f} s | "
        f"mean_reprojection_error={row['mean_reprojection_error_px']:.3f} px | "
        f"registered_images={row['registered_images']} | points3D={row['points3D']}"
    )
    pycolmap.logging.info(f"Selected model #{model_id}\n{model.summary()}\n{message}")
    print(message, flush=True)
    return row, model


def plot_curves(output, rows):
    sizes = [row["max_image_size"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (metric, label) in zip(axes, (
        ("total_seconds", "Processing time (s)"),
        ("mean_reprojection_error_px", "Mean reprojection error (px)"),
    )):
        values = [row[metric] for row in rows]
        ax.plot(sizes, values, "o-", color="#2563eb")
        ax.scatter(BASELINE, values[sizes.index(BASELINE)], marker="*", s=120,
                   color="#d97706", zorder=3, label="Default: 640 px")
        ax.set(xticks=sizes, xlabel="Maximum image size (px)", ylabel=label)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Fountain | Effect of maximum image size")
    fig.savefig(output / "task2_curves.png", dpi=200)
    plt.close(fig)


def align_to_baseline(points, cameras, reference_cameras):
    """Align scale and pose using camera centers from matching source photos."""
    names = sorted(cameras.keys() & reference_cameras.keys())
    if len(names) < 3:
        raise ValueError("Point cloud alignment requires at least three shared registered views.")
    source = np.array([cameras[name].projection_center() for name in names])
    target = np.array([reference_cameras[name].projection_center() for name in names])
    x = source - source.mean(axis=0)
    y = target - target.mean(axis=0)
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("Shared camera centers must be non-collinear for alignment.")
    u, singular, vt = np.linalg.svd(x.T @ y)
    signs = np.ones(3)
    signs[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag(signs) @ vt
    scale = (singular @ signs) / np.sum(x ** 2)
    return scale * (points - source.mean(axis=0)) @ rotation + target.mean(axis=0)


def plot_point_clouds(output, models):
    reference = {image.name: image for image in models[BASELINE].images.values()}
    names = sorted(reference)
    camera = reference[names[len(names) // 2]]
    rotation = camera.cam_from_world.rotation.matrix()
    center = camera.projection_center()
    clouds = {}
    for size, model in models.items():
        points = list(model.points3D.values())
        xyz = np.array([point.xyz for point in points])
        colors = np.array([point.color for point in points]) / 255.0
        if size != BASELINE:
            cameras = {image.name: image for image in model.images.values()}
            xyz = align_to_baseline(xyz, cameras, reference)
        clouds[size] = ((xyz - center) @ rotation.T, colors)

    # Use one viewing direction and one crop for every reconstruction.
    low, high = np.percentile(clouds[BASELINE][0][:, :2], [2, 98], axis=0)
    pad = (high - low) * 0.08

    def draw(ax, size):
        xyz, rgb = clouds[size]
        order = np.argsort(xyz[:, 2])[::-1]
        ax.scatter(xyz[order, 0], xyz[order, 1], c=rgb[order], s=3, linewidths=0)
        ax.set_xlim(low[0] - pad[0], high[0] + pad[0])
        ax.set_ylim(high[1] + pad[1], low[1] - pad[1])
        ax.set_aspect("equal")
        ax.set_axis_off()
        default = " (default)" if size == BASELINE else ""
        ax.set_title(f"{size} px{default} | {len(xyz):,} reconstructed points")

    comparison, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for ax, size in zip(axes.flat, IMAGE_SIZES):
        draw(ax, size)
        fig, single_ax = plt.subplots(figsize=(5, 4), layout="constrained")
        draw(single_ax, size)
        fig.savefig(output / f"size_{size}" / "point_cloud.png", dpi=200)
        plt.close(fig)
    comparison.suptitle("Fountain | Sparse point cloud comparison")
    comparison.supxlabel("Aligned orthographic views with a shared crop. Counts include points outside the crop.", fontsize=9)
    comparison.savefig(output / "task2_point_clouds.png", dpi=200)
    plt.close(comparison)


def main():
    if not IMAGES.is_dir() or not any(IMAGES.glob("*.png")):
        raise SystemExit(f"Fountain images are missing from {IMAGES}. Run the demo with option 1 first.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "results" / f"task2_fountain_{stamp}"
    output.mkdir(parents=True)
    print(f"Output directory: {output}", flush=True)
    print("Timing includes feature extraction, matching and mapping.", flush=True)

    rows = []
    models = {}
    for size in IMAGE_SIZES:
        row, models[size] = run_condition(output, size)
        rows.append(row)
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)

    plot_curves(output, rows)
    plot_point_clouds(output, models)
    print(f"Saved logs, models, metrics and figures to {output}", flush=True)


if __name__ == "__main__":
    main()
