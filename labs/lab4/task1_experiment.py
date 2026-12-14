"""Lab4 Task 1: vary feature counts, record runtime and error, and plot curves.

Run manually (requires Python 3.11, pycolmap==3.11.0 and matplotlib):
    conda activate comp0241_lab4
    python /home/swx/comp0241_26/labs/lab4/task1_experiment.py

Uses the downloaded Fountain dataset by default; use --dataset south-building
to select the other dataset. Does not download data or launch the visualizer.
Each execution creates a separate results directory.
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import pycolmap

from demo_colmap import incremental_mapping_with_pbar


ROOT = Path(__file__).resolve().parent
FEATURE_COUNTS = (500, 1000, 2000, 4000)
MAX_IMAGE_SIZE = 640
NUM_THREADS = 8
RANDOM_SEED = 0


def make_logger(output):
    """Write experiment messages to both the terminal and experiment.log."""
    logger = logging.getLogger("lab4.task1")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (
        logging.FileHandler(output / "experiment.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_condition(image_path, output, max_features, logger):
    """Vary only max_num_features, keeping other settings consistent with the demo."""
    run_path = output / f"features_{max_features}"
    run_path.mkdir()
    database_path = run_path / "database.db"
    sfm_path = run_path / "sfm"
    sfm_path.mkdir()
    # Native COLMAP logs include reconstruction details and model summaries.
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO, run_path / "INFO.log")
    pycolmap.set_random_seed(RANDOM_SEED)

    sift = pycolmap.SiftExtractionOptions()
    sift.num_threads = NUM_THREADS
    sift.max_image_size = MAX_IMAGE_SIZE
    sift.max_num_features = max_features
    sift.normalization = pycolmap.Normalization.L1_ROOT
    matching = pycolmap.ExhaustiveMatchingOptions()
    matching.block_size = 150

    logger.info("Starting: max_num_features=%d, max_image_size=%d, num_threads=%d",
                max_features, MAX_IMAGE_SIZE, NUM_THREADS)
    # Time extraction, matching and mapping only; exclude imports, downloads,
    # plotting and browser interaction.
    start = perf_counter()
    pycolmap.extract_features(database_path, image_path, sift_options=sift)
    after_extraction = perf_counter()
    pycolmap.match_exhaustive(database_path, matching_options=matching)
    after_matching = perf_counter()
    models = incremental_mapping_with_pbar(database_path, image_path, sfm_path)
    end = perf_counter()

    if not models:
        raise RuntimeError(f"No model reconstructed for features={max_features}; check {run_path}")

    # Retain all models; compare the one with the most registered images.
    model_id, model = max(
        models.items(),
        key=lambda pair: (pair[1].num_reg_images(), pair[1].num_points3D()),
    )
    for idx, reconstruction in models.items():
        summary = f"model #{idx}:\n{reconstruction.summary()}"
        pycolmap.logging.info(summary)
        logger.info(summary)

    row = {
        "max_num_features": max_features,
        "max_image_size": MAX_IMAGE_SIZE,
        "num_threads": NUM_THREADS,
        "extraction_seconds": after_extraction - start,
        "matching_seconds": after_matching - after_extraction,
        "mapping_seconds": end - after_matching,
        "total_seconds": end - start,
        "mean_reprojection_error_px": model.compute_mean_reprojection_error(),
        "registered_images": model.num_reg_images(),
        "points3D": model.num_points3D(),
        "model_count": len(models),
        "selected_model_path": str(sfm_path / str(model_id)),
    }
    (run_path / "metrics.json").write_text(
        json.dumps(row, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Results: features=%d | total=%.6f s | mean_reprojection_error=%.6f px | "
        "registered_images=%d | points3D=%d",
        max_features, row["total_seconds"], row["mean_reprojection_error_px"],
        row["registered_images"], row["points3D"],
    )
    return row


def plot_curves(rows, output, plt):
    """Plot measured runtime and mean reprojection error against feature count."""
    x = [r["max_num_features"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, metric, ylabel, title in (
        (axes[0], "total_seconds", "Processing time (s)", "Features vs. processing time"),
        (axes[1], "mean_reprojection_error_px", "Mean reprojection error (px)",
         "Features vs. reprojection error"),
    ):
        y = [r[metric] for r in rows]
        ax.plot(x, y, "o-", color="#2563eb")
        baseline = x.index(1000)
        ax.scatter([1000], [y[baseline]], marker="*", s=130, color="#d97706",
                   zorder=3, label="Default: 1000")
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.3f}", (xi, yi), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9)
        # Feature counts double between conditions; label actual values on a log2 axis.
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, labels=[str(value) for value in x])
        ax.set_xlabel("max_num_features (log2 scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.margins(x=0.12, y=0.25)
        ax.legend()
    fig.suptitle("Lab4 Task 1 | fixed max_image_size=640, SIFT threads=8")
    fig.supxlabel("One run per condition. Timing includes extraction, matching and mapping only.", fontsize=9)
    fig.savefig(output / "task1_curves.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fountain", "south-building"), default="fountain")
    args = parser.parse_args()
    dataset_folder = "Fountain" if args.dataset == "fountain" else "south-building"
    image_path = ROOT / "example" / dataset_folder / "images"
    if not image_path.is_dir() or not any(image_path.iterdir()):
        raise SystemExit(
            f"Images not found: {image_path}; download the dataset using demo_colmap.py first."
        )

    # Check plotting dependencies before performing the reconstruction experiments.
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Plotting dependencies are missing. Run in this environment: "
            "python -m pip install matplotlib"
        ) from exc

    timestamp = datetime.now(ZoneInfo("Europe/London")).strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "results" / f"task1_{args.dataset}_{timestamp}"
    output.mkdir(parents=True)
    logger = make_logger(output)
    settings = {
        "dataset": args.dataset, "image_path": str(image_path),
        "feature_counts": FEATURE_COUNTS, "max_image_size": MAX_IMAGE_SIZE,
        "num_threads": NUM_THREADS, "random_seed": RANDOM_SEED,
        "python_version": sys.version, "pycolmap_version": pycolmap.__version__,
        "matching_block_size": 150, "other_options": "Same library defaults as demo_colmap.py",
        "timing": "One run per condition; extraction + matching + mapping wall time only",
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    logger.info("Settings: %s", json.dumps(settings, ensure_ascii=False))
    logger.info("Output directory: %s", output)

    rows = []
    try:
        for max_features in FEATURE_COUNTS:
            rows.append(run_condition(image_path, output, max_features, logger))
            # Save after each condition so completed results survive an interruption.
            with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        plot_curves(rows, output, plt)
        logger.info("Finished: data table %s; curves %s", output / "metrics.csv", output / "task1_curves.png")
        logger.info(
            "Interpret errors alongside registered image counts and point cloud quality; "
            "lower reprojection error alone does not establish more accurate 3D geometry."
        )
    except Exception:
        logger.exception(
            "Experiment incomplete; data, models and logs from completed conditions remain in %s",
            output,
        )
        raise
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    main()
