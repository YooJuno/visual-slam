"""Show a synchronized RGB-D observation and the C++ camera trajectory."""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_cpp import paired_positions, trajectory
from rgbd_map_lab.dataset import Camera, load_sequence
from rgbd_map_lab.evaluation import GroundTruth
from rgbd_map_lab.geometry import rigid_alignment, transform_points


def render(dataset, mapping, output, label):
    camera = Camera.load(dataset / "camera.json")
    frames = load_sequence(dataset)
    estimated, truth = paired_positions(trajectory(mapping / "odometry.txt"), GroundTruth(dataset / "groundtruth.txt"))
    alignment = rigid_alignment(estimated, truth)
    positions = transform_points(alignment, estimated)
    center = truth.mean(axis=0)
    _, _, basis = np.linalg.svd(truth - center, full_matrices=False)
    target = (truth - center) @ basis[:2].T
    path = (positions - center) @ basis[:2].T
    frame = frames[len(frames) // 2]
    depth = frame.depth_m(camera)
    rgb = cv2.cvtColor(frame.color(camera), cv2.COLOR_BGR2RGB)
    values = np.ma.masked_where(~camera.valid_depth(depth), depth)
    upper = max(camera.min_depth_m + 0.01, float(np.percentile(values.compressed(), 95)))

    fig = plt.figure(figsize=(10.2, 6.8), layout="constrained", facecolor="#f6f8fb")
    layout = fig.add_gridspec(2, 2, height_ratios=(1, 1.25))
    color, range_plot = (fig.add_subplot(layout[0, index]) for index in range(2))
    color.imshow(rgb)
    color.set_title(f"Color · {frame.timestamp:.1f} s", loc="left")
    color.axis("off")
    scale = range_plot.imshow(values, cmap=matplotlib.colormaps["viridis_r"].with_extremes(bad="#212b39"),
                              vmin=camera.min_depth_m, vmax=upper)
    range_plot.set_title("Depth aligned to color", loc="left")
    range_plot.axis("off")
    fig.colorbar(scale, ax=range_plot, shrink=0.75, label="Depth (m)")
    axes = fig.add_subplot(layout[1, 0])
    axes.plot(*target.T, color="#23334e", alpha=0.85, linestyle="--", linewidth=1.6, label="Published reference")
    axes.plot(*path.T, color="#008b83", linewidth=1.6, label="C++ estimate")
    axes.scatter(*path[0], color="#008b83", marker="o", s=36)
    axes.scatter(*path[-1], color="#c34839", marker="s", s=38)
    axes.set(xlabel="Reference principal axis 1 (m)", ylabel="Reference principal axis 2 (m)",
             title="Camera trajectory · rigid alignment")
    axes.set_aspect("equal")
    axes.grid(alpha=0.2)
    axes.legend(loc="best")
    cloud = np.loadtxt(mapping / "map.ply", skiprows=10, ndmin=2)
    cloud = cloud[::max(1, len(cloud) // 14000)]
    model = fig.add_subplot(layout[1, 1], projection="3d")
    model.scatter(cloud[:, 0], cloud[:, 2], -cloud[:, 1], c=np.clip(cloud[:, 3:6] / 255, 0, 1),
                  s=0.9, depthshade=False)
    model.set_title("C++ voxel point cloud", loc="left")
    model.set(xlabel="Right (m)", ylabel="Forward (m)", zlabel="Up (m)")
    model.view_init(elev=29, azim=-73)
    fig.suptitle(label, fontsize=20, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", default="RealSense D435i · RGB-D SLAM")
    args = parser.parse_args()
    render(args.dataset, args.mapping, args.output, args.label)


if __name__ == "__main__":
    main()
