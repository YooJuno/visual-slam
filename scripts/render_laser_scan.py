"""Render recorded Nav2 LaserScan returns on a map centered on the AMCL pose."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import numpy as np

from render_road_grid import color_cells


def scan_offsets(sample: dict) -> np.ndarray:
    """Rotate the recorded returns from simulation heading to the AMCL heading."""
    truth, amcl = sample["truth"], sample["amcl"]
    points = np.asarray(sample["scan"], dtype=float).reshape(-1, 2)
    yaw = amcl[2] - truth[2]
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return (points - truth[:2]) @ rotation.T


def render(map_dir: Path, recording: Path, output: Path) -> None:
    grid = json.loads((map_dir / "occupancy.json").read_text())
    samples = [sample for sample in json.loads((recording / "samples.json").read_text())
               if sample["amcl"] is not None]
    if len(samples) < 2 or not any(sample["scan"] for sample in samples):
        raise ValueError("The recording must contain AMCL poses and LaserScan returns")

    image = cv2.imread(str(map_dir / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Missing occupancy.pgm")
    pixels = color_cells(image)
    origin = np.asarray(grid["origin_xy_m"])
    bounds = origin + grid["resolution_m"] * np.asarray(image.shape[::-1])
    extent = np.array([origin[0], bounds[0], origin[1], bounds[1]])
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.6, 6.8), dpi=100, facecolor="#f5f8fa")
    fig.subplots_adjust(left=0.125, right=0.97, bottom=0.15, top=0.90)
    fig.text(0.125, 0.965, "LaserScan on the KITTI 07 map", fontsize=19, fontweight="bold",
             color="#203746", va="top")
    ax.set(xlim=(-10, 10), ylim=(-10, 10), xlabel="Map X offset (m)", ylabel="Map Y offset (m)")
    ax.set_aspect("equal")
    ax.grid(color="#314c5b", alpha=0.14, zorder=1)
    raster = ax.imshow(pixels, extent=extent, origin="upper", interpolation="nearest", zorder=0)
    rays = LineCollection([], colors="#d91e33", linewidths=0.8, alpha=0.22, zorder=2)
    ax.add_collection(rays)
    returns = ax.scatter([], [], s=46, color="#d10e2b", edgecolors="white", linewidths=0.8,
                         label="Laser return", zorder=4)
    ax.scatter([0], [0], s=85, color="#195399", edgecolors="white", linewidths=1.1,
               label="AMCL position", zorder=5)
    heading = FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=21,
                              color="#195399", linewidth=2.4, zorder=6)
    ax.add_patch(heading)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.105), ncols=2, frameon=False, fontsize=11)
    status = ax.text(0.026, 0.97, "", transform=ax.transAxes, va="top", color="#203746",
                     fontsize=11, fontweight="bold",
                     bbox={"facecolor": "white", "edgecolor": "#c2d0d8", "pad": 4}, zorder=7)

    timestamps = np.array([sample["t"] for sample in samples])
    frame_times = np.linspace(timestamps[0], timestamps[-1],
                              round((timestamps[-1] - timestamps[0]) * 10) + 1)
    indices = np.clip(np.searchsorted(timestamps, frame_times), 0, len(samples) - 1)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    video = output / "kitti07-laser-scan.mp4"
    with writer.saving(fig, str(video), dpi=100):
        for index in indices:
            sample = samples[index]
            x, y, yaw = sample["amcl"]
            points = scan_offsets(sample)
            visible = points[np.max(np.abs(points), axis=1) <= 10]
            raster.set_extent(extent - [x, x, y, y])
            returns.set_offsets(visible)
            rays.set_segments(np.stack((np.zeros_like(visible), visible), axis=1))
            heading.set_positions((0, 0), (1.25 * np.cos(yaw), 1.25 * np.sin(yaw)))
            status.set_text(f"{sample['t']:4.1f} s  |  {len(visible)} laser returns")
            writer.grab_frame()
        for _ in range(10):
            writer.grab_frame()
    plt.close(fig)

    duration = timestamps[-1] - timestamps[0]
    preview_length = min(12.0, duration)
    preview_start = (duration - preview_length) / 2
    filters = ("[0:v]fps=6,scale=620:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=72:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{preview_start:.3f}", "-t", f"{preview_length:.3f}",
                    "-i", str(video), "-filter_complex_threads", "1",
                    "-filter_complex", filters, "-loop", "0", str(output / "kitti07-laser-scan.gif")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_dir", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.map_dir, args.recording, args.output)


if __name__ == "__main__":
    main()
