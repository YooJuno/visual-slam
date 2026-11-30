"""Render exact C++ grid observations for one keyframe and the final raster."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from rgbd_map_lab.dataset import Camera, load_sequence


def render(dataset, grid_run, output, panel="overview"):
    metadata = json.loads((grid_run / "occupancy.json").read_text())
    example = json.loads((grid_run / "grid-example.json").read_text())
    rows = np.genfromtxt(grid_run / "grid-example.csv", delimiter=",", names=True,
                        dtype=None, encoding="utf-8", ndmin=1)
    camera = Camera.load(dataset / "camera.json")
    frame = min(load_sequence(dataset), key=lambda row: abs(row.timestamp - example["timestamp_s"]))
    if abs(frame.timestamp - example["timestamp_s"]) > 1e-6:
        raise ValueError("The example timestamp is missing from the RGB-D dataset")
    depth = frame.depth_m(camera)
    rgb = cv2.cvtColor(frame.color(camera), cv2.COLOR_BGR2RGB)
    is_ground = rows["class"] == "ground"
    if is_ground.sum() != example["ground_samples"] or (~is_ground).sum() != example["obstacle_samples"]:
        raise ValueError("Grid evidence totals do not match the native trace")

    resolution = metadata["resolution_m"]
    origin = np.asarray(metadata["origin_xy_m"])
    center = np.asarray(example["camera_xy_m"])
    size = 2 * (int(np.ceil(metadata["max_range_m"] / resolution)) + 2)
    camera_cell = np.floor((center - origin) / resolution).astype(int)
    corner = camera_cell - size // 2
    low = origin + corner * resolution - center
    high = low + size * resolution
    extent = (low[0], high[0], low[1], high[1])
    xy = np.column_stack((rows["x_m"], rows["y_m"]))
    cells = np.floor((xy - origin) / resolution).astype(int) - corner

    evidence = np.zeros((size, size), np.uint8)
    start = tuple(camera_cell - corner)
    for endpoint in np.unique(cells[is_ground], axis=0):
        cv2.line(evidence, start, tuple(endpoint), 1, lineType=cv2.LINE_8)
    occupied = cells[~is_ground]
    evidence[occupied[:, 1], occupied[:, 0]] = 2

    raster = cv2.imread(str(grid_run / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError("Missing final occupancy raster")
    raster = np.flipud(raster)
    xmin, ymin = np.maximum(corner, 0)
    xmax, ymax = np.minimum(corner + size, (raster.shape[1], raster.shape[0]))
    clip = np.full((size, size), 205, np.uint8)
    clip[ymin-corner[1]:ymax-corner[1], xmin-corner[0]:xmax-corner[0]] = raster[ymin:ymax, xmin:xmax]
    states = np.select([clip == 254, clip == 0], [1, 2], default=0)

    ground, obstacle, pose = "#00ab98", "#e98936", "#246ad2"
    unknown, clear, occupied = "#b7c1ce", "#ffffff", "#192837"
    sizes = {"overview": (10.8, 8.9), "ground": (9.2, 6.7), "grid": (9.2, 5.6)}
    fig = plt.figure(figsize=sizes[panel], layout="constrained", facecolor="#f5f7fb")
    observation_axes, grid_axes = None, None
    if panel == "overview":
        axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [1, 1.95]})
        observation_axes, grid_axes = axes
        stereo = dataset / "stereo.json"
        sequence = json.loads(stereo.read_text()).get("sequence") if stereo.is_file() else None
        label = f"KITTI {sequence}" if sequence else dataset.name
        fig.suptitle(f"C++ occupancy grid · {label} · {frame.timestamp:.2f} s", fontsize=20, fontweight="bold")
    elif panel == "ground":
        observation_axes = fig.subplots(2, 1)
    else:
        grid_axes = fig.subplots(1, 2)

    if observation_axes is not None:
        left, right = observation_axes
        masked = np.ma.masked_where(~camera.valid_depth(depth), depth)
        depth_plot = left.imshow(masked, cmap=matplotlib.colormaps["viridis_r"].with_extremes(bad="#182130"),
                                 vmin=camera.min_depth_m, vmax=camera.max_depth_m)
        left.set_title("Stereo depth", loc="left", fontweight="bold")
        left.axis("off")
        fig.colorbar(depth_plot, ax=left, orientation="horizontal", shrink=0.8, label="Depth (m)", pad=0.04)
        right.imshow(rgb)
        right.set_title("Ground and obstacle samples", loc="left", fontweight="bold")
        for mask, color in ((is_ground, ground), (~is_ground, obstacle)):
            right.scatter(rows["u"][mask], rows["v"][mask], s=2.2, c=color, linewidths=0)
        right.axis("off")
        right.legend(handles=[Patch(color=ground, label="Ground"), Patch(color=obstacle, label="Obstacle")],
                     loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)

    if grid_axes is not None:
        before, after = grid_axes
        for axis, data, palette, title in (
            (before, evidence, ["#e6edf3", ground, obstacle], "Single-keyframe evidence"),
            (after, states, [unknown, clear, occupied], f"Grid after {metadata['integrated_keyframes']} keyframes"),
        ):
            axis.imshow(data, interpolation="nearest", origin="lower", extent=extent,
                        cmap=ListedColormap(palette), vmin=0, vmax=2)
            axis.scatter(0, 0, c=pose, marker="D", s=50, edgecolors="white", linewidths=0.7)
            axis.set(xlabel="Grid X offset (m)", ylabel="Grid Y offset (m)",
                     xticks=[-20, 0, 20], yticks=[-20, 0, 20])
            axis.tick_params(labelsize=9)
            axis.set_title(title, loc="left", fontweight="bold")
        before.legend(handles=[Patch(color=ground, label="Free evidence"), Patch(color=obstacle, label="Obstacle hit")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        after.legend(handles=[Patch(color=clear, ec="#bac2cc", label="Free"), Patch(color=occupied, label="Occupied"),
                              Patch(color=unknown, label="Unknown")],
                     loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("grid_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", choices=["overview", "ground", "grid"], default="overview")
    args = parser.parse_args()
    render(args.dataset, args.grid_run, args.output, args.panel)


if __name__ == "__main__":
    main()
