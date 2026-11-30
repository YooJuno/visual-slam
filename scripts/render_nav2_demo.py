"""Render a recorded ROS 2 AMCL/Nav2 run as a video and GIF."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

from render_road_grid import color_cells


def render(map_dir: Path, recording: Path, output: Path) -> None:
    grid = json.loads((map_dir / "occupancy.json").read_text())
    metrics = json.loads((recording / "metrics.json").read_text())
    samples = json.loads((recording / "samples.json").read_text())
    if metrics["nav2_action_status"] != 4 or metrics["blocked_motion_attempts"]:
        raise ValueError("A completed navigation run is required")
    image = cv2.imread(str(map_dir / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Missing occupancy.pgm")
    output.mkdir(parents=True, exist_ok=True)
    timestamps = np.array([s["t"] for s in samples])
    truth = np.array([s["truth"] for s in samples])
    odom = np.array([s["odom"] for s in samples])
    estimates = np.array([s["amcl"] or [np.nan] * 3 for s in samples])
    origin = np.asarray(grid["origin_xy_m"])
    resolution = grid["resolution_m"]
    bounds = origin + resolution * np.array(image.shape[::-1])
    extent = [origin[0], bounds[0], origin[1], bounds[1]]
    start, goal = np.array(metrics["start"]), np.array(metrics["goal"])
    planned = np.array([point for sample in samples for point in sample["plan"]])
    visible = np.vstack((truth[:, :2], odom[:, :2], planned))
    lower = np.min(visible, axis=0) - 7
    upper = np.max(visible, axis=0) + 7

    fig = plt.figure(figsize=(10.4, 6), dpi=100, facecolor="#f5f8fa", layout="constrained")
    layout = fig.add_gridspec(1, 2, width_ratios=(2.5, 1))
    route = fig.add_subplot(layout[0, 0], facecolor="#d1dce3")
    info = fig.add_subplot(layout[0, 1])
    fig.suptitle("Nav2 + AMCL  |  KITTI 07 occupancy map", fontsize=19, color="#203746", fontweight="bold")
    route.imshow(color_cells(image), extent=extent, origin="upper", interpolation="nearest", zorder=0)
    route.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xlabel="Map X (m)", ylabel="Map Y (m)")
    route.set_aspect("equal")
    route.grid(color="#486277", alpha=0.12)
    route.scatter(*start[:2], s=60, facecolor="white", edgecolor="#11766d", linewidth=1.6, label="Start", zorder=5)
    route.scatter(*goal[:2], s=120, marker="*", facecolor="#8e3355", edgecolor="white", linewidth=0.8,
                  label="Goal", zorder=7)
    route.annotate("GOAL", goal[:2], xytext=(9, 7), textcoords="offset points", fontsize=9, color="#75304a")
    amcl_color = "#104ec9"
    plan, = route.plot([], [], color="#765aa1", alpha=0.8, linewidth=2.0, label="Nav2 plan", zorder=2)
    truth_line, = route.plot([], [], color="#007c71", linewidth=2.0, label="Simulated truth", zorder=4)
    estimate_line, = route.plot([], [], color=amcl_color, linewidth=2.3, linestyle="--", label="AMCL", zorder=5)
    odom_line, = route.plot([], [], color="#bf6632", linewidth=1.7, linestyle=":", label="Wheel odometry", zorder=3)
    truth_dot, = route.plot([], [], "+", markersize=9, markeredgecolor="#006a5e", markeredgewidth=2.5, zorder=8)
    amcl_halo, = route.plot([], [], "o", markersize=15, markerfacecolor="none", markeredgecolor="white",
                           markeredgewidth=4.5, zorder=9)
    amcl_dot, = route.plot([], [], "o", markersize=15, markerfacecolor="none", markeredgecolor=amcl_color,
                          markeredgewidth=2.5, zorder=10)
    amcl_label = route.annotate(
        "AMCL", xy=(0, 0), xytext=(-17, -12), textcoords="offset points", ha="right", va="center",
        color=amcl_color, fontsize=10, fontweight="bold", zorder=11,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": amcl_color, "linewidth": 1},
        arrowprops={"arrowstyle": "-", "color": amcl_color, "linewidth": 1.5, "shrinkA": 0, "shrinkB": 9},
    )
    amcl_label.set_visible(False)
    scan = route.scatter([], [], s=9, alpha=0.35, color="#a38637", label="Laser hits", zorder=1)
    legend = route.legend(loc="upper left", bbox_to_anchor=(1.04, 0.99), fontsize=9, frameon=False)
    legend.set_in_layout(False)

    info.set_axis_off()
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)
    info.text(0.02, 0.92, "Closed-loop simulation", fontsize=14, fontweight="bold", color="#203746")
    state = info.text(0.02, 0.83, "", fontsize=12, fontweight="bold", color="#007c71")
    time_text = info.text(0.02, 0.70, "", fontfamily="monospace", fontsize=13, color="#203746")
    fields = [
        ("Speed command", "#203746"),
        ("AMCL position error", amcl_color),
        ("Wheel odometry error", "#bf6632"),
        ("Distance to goal", "#8e3355"),
    ]
    values = []
    for i, (label, color) in enumerate(fields):
        y = 0.59 - 0.135 * i
        info.text(0.02, y, label, color="#384e60", fontsize=10)
        values.append(info.text(0.02, y - 0.065, "", color=color, fontsize=15, fontweight="bold"))
    fig.canvas.draw()
    fig.set_layout_engine("none")

    frame_times = np.linspace(timestamps[0], timestamps[-1], round((timestamps[-1] - timestamps[0]) * 10) + 1)
    frame_indices = np.clip(np.searchsorted(timestamps, frame_times), 0, len(samples) - 1)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    video = output / "kitti07-amcl-nav2.mp4"
    with writer.saving(fig, str(video), dpi=100):
        for index in frame_indices:
            sample = samples[index]
            t = sample["t"]
            commanded = abs(sample["cmd"][0])
            truth_line.set_data(*truth[:index + 1, :2].T)
            estimate_line.set_data(*estimates[:index + 1, :2].T)
            odom_line.set_data(*odom[:index + 1, :2].T)
            truth_dot.set_data([truth[index, 0]], [truth[index, 1]])
            x, y = estimates[index, :2]
            amcl_halo.set_data([x], [y])
            amcl_dot.set_data([x], [y])
            has_estimate = np.isfinite([x, y]).all()
            amcl_label.set_visible(has_estimate)
            if has_estimate:
                amcl_label.xy = (x, y)
            plan.set_data(*np.asarray(sample["plan"]).T if sample["plan"] else ([], []))
            scan.set_offsets(np.asarray(sample["scan"]).reshape(-1, 2))
            state.set_text("GOAL REACHED" if index == len(samples) - 1 else
                           "NAVIGATING" if t >= metrics["goal_sent_at_s"] else "LOCALIZING")
            time_text.set_text(f"{t:5.1f} s")
            amcl_error = np.linalg.norm(estimates[index, :2] - truth[index, :2])
            odom_error = np.linalg.norm(odom[index, :2] - truth[index, :2])
            goal_error = np.linalg.norm(goal[:2] - truth[index, :2])
            values[0].set_text(f"{commanded:.2f} m/s")
            values[1].set_text(f"{amcl_error:.2f} m" if np.isfinite(amcl_error) else "—")
            values[2].set_text(f"{odom_error:.2f} m")
            values[3].set_text(f"{goal_error:.2f} m")
            writer.grab_frame()
        for _ in range(12):
            writer.grab_frame()
    fig.savefig(output / "kitti07-amcl-nav2.png", dpi=100)
    plt.close(fig)
    filters = "[0:v]fps=7,scale=740:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-filter_complex_threads", "1",
                    "-filter_complex", filters, "-loop", "0", str(output / "kitti07-amcl-nav2.gif")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_dir", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.map_dir, args.recording, args.output)


if __name__ == "__main__":
    main()
