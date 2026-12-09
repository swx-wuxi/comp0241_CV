"""Run the Lab4 parameter experiments without overwriting the original demo model.

python run_task12.py
python run_task12.py --view /absolute/path/to/a/saved/run
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pycolmap

from demo_colmap import incremental_mapping_with_pbar
from visualizer import visualize_reconstruction


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "example" / "Fountain" / "images"


def run_trial(output, task, features, image_size):
    name = f"task{task}_features{features}_size{image_size}"
    folder = output / name
    folder.mkdir()
    sfm = folder / "sfm"
    sfm.mkdir()
    database = folder / "database.db"
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO, folder / "INFO.log")
    pycolmap.set_random_seed(0)
    options = pycolmap.SiftExtractionOptions()
    options.num_threads = 8
    options.max_image_size = image_size
    options.max_num_features = features
    options.normalization = pycolmap.Normalization.L1_ROOT
    matching = pycolmap.ExhaustiveMatchingOptions()
    matching.block_size = 150

    print(f"\nStarting {name}", flush=True)
    start = perf_counter()
    pycolmap.extract_features(database, IMAGES, sift_options=options)
    extracted = perf_counter()
    pycolmap.match_exhaustive(database, matching_options=matching)
    matched = perf_counter()
    models = incremental_mapping_with_pbar(database, IMAGES, sfm)
    finished = perf_counter()
    if not models:
        raise RuntimeError(f"No model reconstructed for {name}; see its log.")

    # Retain all models on disk; report the model with the most registered images.
    model_id, model = max(
        models.items(), key=lambda pair: (pair[1].num_reg_images(), pair[1].num_points3D())
    )
    row = dict(
        run=name, task=task, max_num_features=features, max_image_size=image_size,
        extraction_threads=8, extraction_s=extracted-start, matching_s=matched-extracted,
        mapping_s=finished-matched, total_s=finished-start,
        model_count=len(models), registered_images=model.num_reg_images(),
        points3D=model.num_points3D(),
        mean_reprojection_error_px=model.compute_mean_reprojection_error(),
        mean_track_length=model.compute_mean_track_length(),
        model_path=str(sfm / str(model_id)),
    )
    for idx, rec in models.items():
        pycolmap.logging.info(f"#{idx} {rec.summary()}")
        print(rec.summary(), flush=True)
    ordered = sorted(model.images.values(), key=lambda im: im.name)
    points = list(model.points3D.values())
    np.savez_compressed(
        folder / "plot_data.npz",
        xyz=np.array([p.xyz for p in points]),
        rgb=np.array([p.color for p in points]),
        camera_names=np.array([im.name for im in ordered]),
        camera_centers=np.array([im.projection_center() for im in ordered]),
        camera_rotations=np.array([im.cam_from_world.rotation.matrix() for im in ordered]),
    )
    (folder / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, help="Saved run folder containing metrics.json")
    args = parser.parse_args()
    if args.view:
        row = json.loads((args.view / "metrics.json").read_text())
        visualize_reconstruction(Path(row["model_path"]), IMAGES)
        return
    if not IMAGES.is_dir():
        raise FileNotFoundError("Run demo_colmap.py and select 1 to download Fountain first.")
    stamp = datetime.now(ZoneInfo("Europe/London")).strftime("%Y%m%d_%H%M%S")
    output = ROOT / "results" / f"task12_{stamp}"
    output.mkdir(parents=True)
    (output / "settings.json").write_text(json.dumps(dict(
        dataset=str(IMAGES), pycolmap_version=pycolmap.__version__, random_seed=0,
        timing="One run per condition; extraction + matching + mapping wall time only.",
        task1_features=[500, 1000, 2000, 4000], task1_image_size=640,
        task2_image_sizes=[320, 640, 1280, 2048], task2_features=1000,
        other_options="Same defaults as demo_colmap.py; SIFT threads=8; matching block_size=150.",
    ), indent=2) + "\n")
    print(f"Results: {output}", flush=True)
    rows = []
    for task, features, size in (
        [(1, n, 640) for n in [500, 1000, 2000, 4000]]
        + [(2, 1000, s) for s in [320, 640, 1280, 2048]]
    ):
        rows.append(run_trial(output, task, features, size))
        with (output / "metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"\nFinished. Results: {output / 'metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
