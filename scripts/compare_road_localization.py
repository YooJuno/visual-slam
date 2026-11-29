"""Compare two saved-map localization runs on the same road query timestamps."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from render_road_grid import color_cells
from rgbd_map_lab.evaluation import GroundTruth
from rgbd_map_lab.geometry import inverse, pose, rotation_degrees


def read_queries(directory: Path):
    with (directory / "queries.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["method"] for row in rows} != {"saved-map"}:
        raise ValueError(f"Expected one saved-map localization run in {directory}")
    stamps = np.array([float(row["timestamp"]) for row in rows])
    accepted = np.array([row["localized"] == "True" for row in rows])
    timings = np.array([float(row["latency_ms"]) for row in rows])
    poses = np.loadtxt(directory / "localization-saved-map.txt", ndmin=2) if accepted.any() else np.empty((0, 8))
    if not np.array_equal(poses[:, 0], stamps[accepted]):
        raise ValueError(f"Pose timestamps do not match the accepted queries in {directory}")
    return stamps, accepted, timings, poses


def summarize(query_run, odometry: GroundTruth, interpolation_window: float) -> dict:
    stamps, accepted, timings, poses = query_run
    summary = {"queries": len(stamps), "localized": int(accepted.sum()),
               "median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95))}
    pairs = []
    for estimate in poses:
        reference = odometry.at(estimate[0], max_delta=interpolation_window)
        if reference is not None:
            transform = pose(Rotation.from_quat(estimate[4:]).as_matrix(), estimate[1:4])
            delta = inverse(reference) @ transform
            pairs.append((float(np.linalg.norm(delta[:3, 3])), rotation_degrees(delta)))
    agreement = {"pairs": len(pairs)}
    if pairs:
        translation, rotation = np.array(pairs).T
        agreement.update({"translation_median_m": float(np.median(translation)),
                          "translation_max_m": float(np.max(translation)),
                          "rotation_median_deg": float(np.median(rotation)),
                          "rotation_max_deg": float(np.max(rotation)),
                          "within_1m_5deg": int(np.count_nonzero((translation <= 1) & (rotation <= 5)))})
    summary["agreement_with_interpolated_mapping_odometry"] = agreement
    return summary


def render_map(mapping: Path, output: Path, odometry: GroundTruth, runs: dict, window: float) -> None:
    meta = json.loads((mapping / "occupancy.json").read_text())
    raster = cv2.imread(str(mapping / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError("Could not read occupancy.pgm")
    cells = color_cells(raster)
    optical_from_grid = np.asarray(meta["optical_map_from_grid"])

    def as_grid(xyz):
        return (xyz - optical_from_grid[:3, 3]) @ optical_from_grid[:3, :2]

    x, y = meta["origin_xy_m"]
    step = meta["resolution_m"]
    height, width = raster.shape
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharex=True, sharey=True, layout="constrained")
    for ax, (title, (stamps, accepted, _, poses)) in zip(axes, runs.items(), strict=True):
        ax.imshow(cells, extent=(x, x + width * step, y, y + height * step), interpolation="nearest")
        ax.plot(*as_grid(odometry.xyz).T, color="#50667a", linewidth=1, label="Mapping odometry")
        estimates = as_grid(poses[:, 1:4])
        if len(estimates):
            ax.scatter(*estimates.T, s=22, color="#007a72", edgecolor="white", linewidth=0.4,
                       label="Pose returned", zorder=3)
        missing = [ref[:3, 3] for stamp in stamps[~accepted]
                   if (ref := odometry.at(stamp, max_delta=window)) is not None]
        if missing:
            ax.scatter(*as_grid(np.array(missing)).T, marker="x", s=23, color="#a84427", linewidth=1.3,
                       label="No pose · shown on mapping path", zorder=4)
        ax.set(title=f"{title}  ·  {accepted.sum()}/{len(accepted)} poses", xlabel="Grid X (m)")
        ax.legend(fontsize=8, loc="upper left", facecolor="white", framealpha=0.94)
    axes[0].set_ylabel("Grid Y (m)")
    fig.suptitle("Saved-map relocalization on held-out Málaga road frames", fontweight="bold")
    fig.savefig(output / "road-relocalization.png", dpi=145)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping_run", type=Path)
    parser.add_argument("landmark_run", type=Path)
    parser.add_argument("all_image_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interpolation-window", type=float, default=0.065,
                        help="maximum distance to the nearest mapping pose, in seconds; maximum bracket is twice this")
    args = parser.parse_args()
    if args.interpolation_window <= 0:
        parser.error("--interpolation-window must be positive")
    landmark = read_queries(args.landmark_run)
    all_image = read_queries(args.all_image_run)
    if not np.array_equal(landmark[0], all_image[0]):
        raise ValueError("Both runs must contain the same sorted query timestamps")
    odometry = GroundTruth(args.mapping_run / "odometry.txt")
    summary = {"odometry_interpolation_window_s": args.interpolation_window,
               "landmark_orb": summarize(landmark, odometry, args.interpolation_window),
               "all_image_orb": summarize(all_image, odometry, args.interpolation_window),
               "newly_localized": int(np.count_nonzero(all_image[1] & ~landmark[1])),
               "no_longer_localized": int(np.count_nonzero(landmark[1] & ~all_image[1]))}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    render_map(args.mapping_run, args.output, odometry,
               {"Landmark ORB": landmark, "All-image ORB": all_image}, args.interpolation_window)


if __name__ == "__main__":
    main()
