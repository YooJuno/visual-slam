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
from matplotlib.ticker import MaxNLocator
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
    clouds = [np.asarray(s.get("particles", [])).reshape(-1, 2) for s in samples]
    show_particles = any(len(cloud) for cloud in clouds)
    pose_indices = []
    last_update = None
    for index, sample in enumerate(samples):
        update = sample.get("amcl_update", index)
        if sample["amcl"] is None or update == last_update:
            continue
        if pose_indices and timestamps[index] - timestamps[pose_indices[-1]] < 0.9:
            continue
        pose_indices.append(index)
        last_update = update
    pose_indices = np.array(pose_indices, dtype=int)
    origin = np.asarray(grid["origin_xy_m"])
    resolution = grid["resolution_m"]
    bounds = origin + resolution * np.array(image.shape[::-1])
    extent = [origin[0], bounds[0], origin[1], bounds[1]]
    start, goal = np.array(metrics["start"]), np.array(metrics["goal"])
    planned = np.array([point for sample in samples for point in sample["plan"]])
    visible = np.vstack((truth[:, :2], odom[:, :2], planned))
    lower = np.min(visible, axis=0) - 7
    upper = np.max(visible, axis=0) + 7

    fig = plt.figure(figsize=(8, 7.2), dpi=100, facecolor="#f5f8fa", layout="constrained")
    layout = fig.add_gridspec(3, 2, width_ratios=(2.05, 1), height_ratios=(2.2, 1.7, 0.45))
    route = fig.add_subplot(layout[:2, 0], facecolor="#d1dce3")
    zoom = fig.add_subplot(layout[0, 1], facecolor="#edf3f5")
    info = fig.add_subplot(layout[1, 1])
    footer = fig.add_subplot(layout[2, :])
    fig.suptitle("Nav2 + AMCL  |  KITTI 07 occupancy map", fontsize=19, color="#203746", fontweight="bold")
    route.imshow(color_cells(image), extent=extent, origin="upper", interpolation="nearest", zorder=0)
    route.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), xlabel="Map X (m)", ylabel="Map Y (m)")
    route.set_aspect("equal")
    route.grid(color="#486277", alpha=0.12)
    route.scatter(*start[:2], s=60, facecolor="white", edgecolor="#11766d", linewidth=1.6, label="Start", zorder=5)
    route.scatter(*goal[:2], s=120, marker="*", facecolor="#8e3355", edgecolor="white", linewidth=0.8,
                  label="Goal", zorder=7)
    route.annotate("GOAL", goal[:2], xytext=(9, 7), textcoords="offset points", fontsize=9, color="#75304a")
    amcl_color = "#ce1026"
    plan, = route.plot([], [], color="#765aa1", alpha=0.8, linewidth=2.0, label="Nav2 plan", zorder=2)
    truth_line, = route.plot([], [], color="#007c71", linewidth=2.0, label="Simulated truth", zorder=4)
    estimate_dots = route.scatter([], [], s=56, color=amcl_color, edgecolor="white", linewidth=0.7,
                                  label="AMCL pose samples", zorder=5)
    odom_line, = route.plot([], [], color="#bf6632", linewidth=1.7, linestyle=":", label="Wheel odometry", zorder=3)
    truth_dot, = route.plot([], [], "+", markersize=9, markeredgecolor="#006a5e", markeredgewidth=2.5, zorder=8)
    amcl_dot, = route.plot([], [], "o", markersize=22, markerfacecolor=amcl_color, markeredgecolor="white",
                          markeredgewidth=3, label="AMCL position", zorder=10)
    amcl_label = route.annotate(
        "AMCL", xy=(0, 0), xytext=(-20, -17), textcoords="offset points", ha="right", va="center",
        color=amcl_color, fontsize=12, fontweight="bold", zorder=11,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": amcl_color, "linewidth": 1},
        arrowprops={"arrowstyle": "-", "color": amcl_color, "linewidth": 1.5, "shrinkA": 0, "shrinkB": 12},
    )
    amcl_label.set_visible(False)
    scan = route.scatter([], [], s=9, alpha=0.35, color="#a38637", label="Laser hits", zorder=1)
    footer.set_axis_off()
    handles, labels = route.get_legend_handles_labels()
    footer.legend(handles, labels, loc="center", ncols=4, fontsize=9, frameon=False)

    error_xy = estimates[:, :2] - truth[:, :2]
    detail_limit = 0.25 if show_particles else max(0.6, np.ceil(np.nanmax(np.abs(error_xy)) * 2) / 2)
    zoom.set(xlim=(-detail_limit, detail_limit), ylim=(-detail_limit, detail_limit),
             title="AMCL particle cloud" if show_particles else "Pose close-up",
             xlabel="Offset from AMCL (m)" if show_particles else "Offset from truth (m)")
    zoom.set_aspect("equal")
    zoom.grid(alpha=0.15)
    zoom.xaxis.set_major_locator(MaxNLocator(nbins=5))
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis_color = "#536d80" if show_particles else "#006a5e"
    zoom.axhline(0, color=axis_color, linewidth=1.6)
    zoom.axvline(0, color=axis_color, linewidth=1.6)
    zoom_points = zoom.scatter([], [], s=40 if show_particles else 300, color=amcl_color,
                               edgecolor="white", linewidth=0.55 if show_particles else 2, alpha=0.8, zorder=8)
    if show_particles:
        zoom_count = zoom.text(0.035, 0.955, "", transform=zoom.transAxes, ha="left", va="top", fontsize=8,
                               color="#203746", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90},
                               zorder=9)
        zoom_levels = np.array([0.10, 0.15, 0.22, 0.32, 0.48, 0.70, 1.0, 1.5, 2.0])

    info.set_axis_off()
    info.set_xlim(0, 1)
    info.set_ylim(0, 1)
    state = info.text(0.02, 0.91, "", fontsize=12, fontweight="bold", color="#007c71")
    time_text = info.text(0.02, 0.80, "", fontfamily="monospace", fontsize=12, color="#203746")
    fields = [
        ("Speed command", "#203746"),
        ("AMCL position error", amcl_color),
        ("Wheel odometry error", "#bf6632"),
        ("Distance to goal", "#8e3355"),
    ]
    values = []
    for i, (label, color) in enumerate(fields):
        y = 0.67 - 0.19 * i
        info.text(0.02, y, label, color="#384e60", fontsize=10)
        values.append(info.text(0.02, y - 0.105, "", color=color, fontsize=14, fontweight="bold"))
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
            estimate_dots.set_offsets(estimates[pose_indices[:np.searchsorted(pose_indices, index, side="right")], :2])
            odom_line.set_data(*odom[:index + 1, :2].T)
            truth_dot.set_data([truth[index, 0]], [truth[index, 1]])
            x, y = estimates[index, :2]
            amcl_dot.set_data([x], [y])
            has_estimate = np.isfinite([x, y]).all()
            amcl_label.set_visible(has_estimate)
            if has_estimate:
                amcl_label.xy = (x, y)
            if show_particles:
                relative = clouds[index] - [x, y] if has_estimate else np.empty((0, 2))
                zoom_points.set_offsets(relative)
                if len(relative):
                    cloud_extent = float(np.quantile(np.abs(relative).max(axis=1), 0.92)) * 1.12
                    limit = zoom_levels[min(np.searchsorted(zoom_levels, cloud_extent), len(zoom_levels) - 1)]
                    if limit != detail_limit:
                        detail_limit = limit
                        zoom.set(xlim=(-limit, limit), ylim=(-limit, limit))
                count = int(np.count_nonzero(np.all(np.abs(relative) <= detail_limit, axis=1)))
                zoom_count.set_text(f"{count} shown / {sample.get('particle_count', 0)} total" if len(relative) else "")
            else:
                zoom_points.set_offsets(error_xy[index:index + 1])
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
    filters = ("[0:v]fps=7,scale=700:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=80:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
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
