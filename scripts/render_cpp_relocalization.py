"""Show an RGB-only query and C++ pose estimates on the saved map's grid."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from render_road_grid import color_cells
from rgbd_map_lab.dataset import load_sequence


def render(dataset, mapping_run, query_run, grid_run, output, timestamp):
    odometry = np.loadtxt(mapping_run / "odometry.txt", ndmin=2)
    queries = np.loadtxt(query_run / "localization.txt", ndmin=2)
    if np.intersect1d(odometry[:, 0], queries[:, 0]).size:
        raise ValueError("The query poses must come from frames held out of the map")
    selected = np.argmin(np.abs(queries[:, 0] - timestamp))
    stamp = queries[selected, 0]
    frame = min(load_sequence(dataset, require_depth=False), key=lambda row: abs(row.timestamp - stamp))
    if abs(frame.timestamp - stamp) > 1e-6:
        raise ValueError("The selected query timestamp is missing from the dataset")
    rgb = cv2.cvtColor(cv2.imread(str(frame.rgb), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raster = cv2.imread(str(grid_run / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError("Missing occupancy.pgm")

    meta = json.loads((grid_run / "occupancy.json").read_text())
    x, y = meta["origin_xy_m"]
    step = meta["resolution_m"]
    h, w = raster.shape
    transform = np.asarray(meta["optical_map_from_grid"])
    path_xy = (odometry[:, 1:4] - transform[:3, 3]) @ transform[:3, :2]
    query_xy = (queries[:, 1:4] - transform[:3, 3]) @ transform[:3, :2]

    fig, (picture, grid) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained",
                                      height_ratios=(1, 2.4), facecolor="#f5f7fb")
    picture.imshow(rgb)
    picture.set_title(f"RGB-only query at {stamp:.2f} s", loc="left", fontweight="bold")
    picture.axis("off")
    grid.imshow(color_cells(raster), origin="upper", interpolation="nearest",
                extent=(x, x + w * step, y, y + h * step))
    grid.plot(*path_xy.T, color="#087e91", linewidth=1.3, label="Mapping trajectory")
    grid.scatter(*query_xy.T, s=11, color="#c8522c", edgecolor="white", linewidth=0.3,
                 label=f"{len(queries)} RGB pose estimates", zorder=3)
    grid.scatter(*query_xy[selected], s=76, marker="D", color="#c22031",
                 edgecolor="white", linewidth=1.0, zorder=4)
    grid.annotate(f"{stamp:.2f} s", query_xy[selected], xytext=(12, 10), textcoords="offset points",
                  color="#8e1828", fontweight="bold", bbox={"fc": "white", "ec": "none", "pad": 2})
    grid.set(xlabel="Grid X (m)", ylabel="Grid Y (m)")
    grid.set_title("Pose estimates in the saved map", loc="left", fontweight="bold")
    grid.legend(loc="upper left", framealpha=0.95)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("mapping_run", type=Path)
    parser.add_argument("query_run", type=Path)
    parser.add_argument("grid_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timestamp", type=float, required=True)
    args = parser.parse_args()
    render(args.dataset, args.mapping_run, args.query_run, args.grid_run, args.output, args.timestamp)


if __name__ == "__main__":
    main()
