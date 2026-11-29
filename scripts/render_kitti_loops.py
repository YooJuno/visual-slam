"""Measure a KITTI run with and without loop closure and render the verified revisits."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from render_road_grid import color_cells
from rgbd_map_lab.dataset import load_sequence
from rgbd_map_lab.geometry import rigid_alignment, transform_points


BASELINE = "#b54c31"
CLOSED = "#087a7c"
REFERENCE = "#36485c"


def read_path(path: Path) -> np.ndarray:
    return np.loadtxt(path, ndmin=2)


def align(estimate: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    points = transform_points(rigid_alignment(estimate, reference), estimate)
    rmse = float(np.sqrt(np.mean(np.sum((points - reference) ** 2, axis=1))))
    return points, rmse


def distance(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def loop_indices(record: dict, stamp_indices: dict) -> tuple[int, int]:
    return tuple(stamp_indices[record[key]] for key in ("reference_timestamp_s", "query_timestamp_s"))


def render_comparison(output: Path, label: str, reference: np.ndarray, baseline: np.ndarray, closed: np.ndarray,
                      pairs: list, grid_run: Path, closed_optical: np.ndarray, records: list[dict]) -> None:
    span = np.ptp(reference[:, [2, 0]], axis=0)
    elongated = span.max() > 3 * span.min()
    if elongated:
        fig, (path_ax, grid_ax, error_ax) = plt.subplots(3, 1, figsize=(10, 6.2), layout="constrained",
                                                        height_ratios=(1, 1.3, 0.8))
    else:
        fig = plt.figure(figsize=(11, 6.5), layout="constrained")
        layout = fig.add_gridspec(2, 2, height_ratios=(3, 1))
        path_ax, grid_ax = (fig.add_subplot(layout[0, i]) for i in range(2))
        error_ax = fig.add_subplot(layout[1, :])
    path_ax.plot(*reference[:, [2, 0]].T, color=REFERENCE, linestyle="--", linewidth=1, label="KITTI reference")
    path_ax.plot(*baseline[:, [2, 0]].T, color=BASELINE, linewidth=1.35, label="Local graph only")
    path_ax.plot(*closed[:, [2, 0]].T, color=CLOSED, linewidth=1.35, label="With loop closure")
    for i, j in pairs:
        path_ax.plot(*baseline[[i, j]][:, [2, 0]].T, color=BASELINE, alpha=0.25, linewidth=0.8)
    path_ax.set(title="Trajectories aligned to the reference", xlabel="Forward (m)", ylabel="Right (m)")
    if elongated:
        handles, labels = path_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3, fontsize=8)
    else:
        path_ax.legend(loc="best", fontsize=8, framealpha=0.92)
    path_ax.grid(alpha=0.15)

    meta = json.loads((grid_run / "occupancy.json").read_text())
    raster = cv2.imread(str(grid_run / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError("Expected occupancy.pgm in the global run")
    x, y = meta["origin_xy_m"]
    step = meta["resolution_m"]
    optical_from_grid = np.asarray(meta["optical_map_from_grid"])
    grid_path = (closed_optical - optical_from_grid[:3, 3]) @ optical_from_grid[:3, :2]
    grid_ax.imshow(color_cells(raster), origin="upper", interpolation="nearest",
                   extent=(x, x + raster.shape[1] * step, y, y + raster.shape[0] * step))
    grid_ax.plot(*grid_path.T, linewidth=1.2, color=CLOSED)
    if pairs:
        query_indices = [j for _, j in pairs]
        grid_ax.scatter(*grid_path[query_indices].T, s=19, marker="o", linewidth=0.55, edgecolor="white",
                        color="#754985", label="Verified revisits", zorder=3)
        grid_ax.legend(loc="best", fontsize=9)
    grid_ax.set(title=f"2D occupancy · {step:g} m per cell", xlabel="Grid X (m)", ylabel="Grid Y (m)")
    for ax in (path_ax, grid_ax):
        ax.set_aspect("equal")
    if records:
        times = [entry["query_timestamp_s"] for entry in records]
        raw = [entry["raw_translation_residual_m"] for entry in records]
        final = [entry["optimized_translation_residual_m"] for entry in records]
        error_ax.plot(times, raw, ".-", color=BASELINE, label="Raw odometry")
        error_ax.plot(times, final, ".-", color=CLOSED, label="With loop closure")
        error_ax.legend(loc="upper left", ncol=2, fontsize=8)
    error_ax.set(xlabel="Revisit time (s)", ylabel="Loop residual (m)", ylim=(0, None))
    error_ax.grid(alpha=0.15)
    fig.suptitle(f"KITTI {label} · {distance(reference) / 1000:.2f} km · {len(records)} loop edges", fontweight="bold")
    fig.savefig(output / "loop-closure.png", dpi=145)
    plt.close(fig)


def render_gif(dataset: Path, output: Path, label: str, timestamps: np.ndarray, baseline: np.ndarray,
               closed: np.ndarray, pairs: list[tuple[int, int]], records: list[dict]) -> None:
    if not pairs:
        return
    frames = {frame.timestamp: frame.rgb for frame in load_sequence(dataset)}
    slides = []
    for index in np.linspace(0, len(pairs) - 1, min(12, len(pairs)), dtype=int):
        i, j = pairs[index]
        fig = plt.figure(figsize=(9, 5.1), dpi=90, layout="constrained")
        panels = fig.add_gridspec(2, 2, height_ratios=(1, 1.55))
        for column, (name, stamp) in enumerate((("Earlier passage", timestamps[i]), ("Revisit", timestamps[j]))):
            ax = fig.add_subplot(panels[0, column])
            camera_image = cv2.imread(str(frames[stamp]), cv2.IMREAD_GRAYSCALE)
            ax.imshow(camera_image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{name} · {stamp:.1f} s", fontsize=11)
            ax.axis("off")
        ax = fig.add_subplot(panels[1, :])
        ax.plot(*baseline[:, [2, 0]].T, color=BASELINE, alpha=0.75, label="Local graph only")
        ax.plot(*closed[:, [2, 0]].T, color=CLOSED, label="With loop closure")
        ax.plot(*baseline[[i, j]][:, [2, 0]].T, linestyle="--", color=BASELINE, linewidth=1.5, marker="o")
        closed_pair = closed[[i, j]][:, [2, 0]]
        ax.scatter(*closed_pair.T, color=CLOSED, marker="o", s=29, zorder=3,
                   edgecolor="white", linewidth=0.75)
        pair_bounds = np.vstack((baseline[[i, j]][:, [2, 0]], closed_pair))
        center = (np.max(pair_bounds, axis=0) + np.min(pair_bounds, axis=0)) / 2
        half_span = np.maximum(np.ptp(pair_bounds, axis=0) / 2 + 10, [45, 20])
        ax.set_xlim(center[0] - half_span[0], center[0] + half_span[0])
        ax.set_ylim(center[1] - half_span[1], center[1] + half_span[1])
        ax.set_aspect("equal")
        ax.set_xlabel("Forward (m)")
        ax.set_ylabel("Right (m)")
        ax.grid(alpha=0.15)
        ax.legend(loc="best", fontsize=8)
        record = records[index]
        before, after = (record[key] for key in ("raw_translation_residual_m", "optimized_translation_residual_m"))
        fig.suptitle(f"KITTI {label} · {timestamps[j] - timestamps[i]:.0f} s between views · "
                     f"Loop residual {before:.2f} → {after:.3f} m", fontweight="bold")
        fig.canvas.draw()
        slides.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB").quantize(colors=128))
        plt.close(fig)
    slides[0].save(output / "loop-closure.gif", save_all=True, append_images=slides[1:], duration=1400, loop=0)


def compare(dataset: Path, baseline_run: Path, global_run: Path, output: Path) -> None:
    data = json.loads((dataset / "stereo.json").read_text())
    reference = read_path(dataset / "groundtruth.txt")
    raw = read_path(global_run / "odometry-raw.txt")
    baseline, closed = (read_path(run / "odometry.txt") for run in (baseline_run, global_run))
    if not np.array_equal(raw, read_path(baseline_run / "odometry-raw.txt")):
        raise ValueError("Both runs must start from identical odometry")
    timestamps = raw[:, 0]
    if not (np.array_equal(timestamps, baseline[:, 0]) and np.array_equal(timestamps, closed[:, 0])):
        raise ValueError("Both runs must contain poses at identical timestamps")
    reference_indices = {stamp: i for i, stamp in enumerate(reference[:, 0])}
    target = reference[[reference_indices[stamp] for stamp in timestamps], 1:4]
    _, raw_rmse = align(raw[:, 1:4], target)
    baseline_xyz, baseline_rmse = align(baseline[:, 1:4], target)
    closed_xyz, closed_rmse = align(closed[:, 1:4], target)
    records = json.loads((global_run / "loop-closures.json").read_text())
    lookup = {stamp: i for i, stamp in enumerate(timestamps)}
    pairs = [loop_indices(record, lookup) for record in records]
    for record, (i, j) in zip(records, pairs, strict=True):
        record["reference_pose_separation_m"] = float(np.linalg.norm(target[j] - target[i]))
        record["revisit_gap_s"] = float(timestamps[j] - timestamps[i])
    summary = {**data, "reference_length_m": distance(reference[:, 1:4]), "tracked": len(timestamps),
               "raw_ape_rmse_m": raw_rmse, "local_graph_ape_rmse_m": baseline_rmse,
               "global_loop_ape_rmse_m": closed_rmse, "verified_loop_edges": len(records)}
    if records:
        for metric in ("raw_translation_residual_m", "optimized_translation_residual_m", "revisit_gap_s",
                       "reference_pose_separation_m"):
            summary[f"median_{metric}"] = float(np.median([record[metric] for record in records]))
        summary["max_reference_pose_separation_m"] = max(record["reference_pose_separation_m"] for record in records)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "loop-closures.json").write_text(json.dumps(records, indent=2) + "\n")
    render_comparison(output, data["sequence"], target, baseline_xyz, closed_xyz, pairs, global_run, closed[:, 1:4],
                      records)
    render_gif(dataset, output, data["sequence"], timestamps, baseline_xyz, closed_xyz, pairs, records)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("local_graph_run", type=Path)
    parser.add_argument("global_loop_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.dataset, args.local_graph_run, args.global_loop_run, args.output)


if __name__ == "__main__":
    main()
