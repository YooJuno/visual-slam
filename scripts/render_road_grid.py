"""Render an occupancy grid and the stereo observations that produced it."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from rgbd_map_lab.dataset import Camera, load_sequence


PALETTE = {0: (35, 53, 66), 205: (209, 220, 227), 254: (252, 253, 254)}
PATH_COLOR = "#087e91"


def color_cells(raster: np.ndarray) -> np.ndarray:
    color = np.empty((*raster.shape, 3), np.uint8)
    if not set(np.unique(raster)) <= PALETTE.keys():
        raise ValueError("Unexpected cell value in the trinary map")
    for value, shade in PALETTE.items():
        color[raster == value] = shade
    return color


def reference_inputs(recording: Path, run: Path):
    camera = Camera.load(recording / "camera.json")
    frame_by_time = {f"{f.timestamp:.6f}": f for f in load_sequence(recording)}
    odometry = np.loadtxt(run / "odometry.txt", ndmin=2)
    frames = [frame_by_time[f"{timestamp:.6f}"] for timestamp in odometry[:, 0]]
    meta = json.loads((run / "occupancy.json").read_text())
    optical_from_grid = np.asarray(meta["optical_map_from_grid"])
    points = (odometry[:, 1:4] - optical_from_grid[:3, 3]) @ optical_from_grid[:3, :2]
    raster = cv2.imread(str(run / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError("Could not read occupancy.pgm")
    return camera, frames, points, meta, color_cells(raster)


def compare_gps(path: Path, frames, camera_xy: np.ndarray) -> dict:
    with ZipFile(path) as archive:
        filename = next(n for n in archive.namelist() if n.endswith("_all-sensors_GPS.txt"))
        gps = np.loadtxt(BytesIO(archive.read(filename)), comments="%", ndmin=2)
    timestamps = np.array([frame.timestamp for frame in frames])
    matches = gps[(gps[:, 4] > 0) & (gps[:, 0] >= timestamps[0]) & (gps[:, 0] <= timestamps[-1])]
    if len(matches) < 3:
        raise ValueError("At least three valid GPS samples are needed for the diagnostic")
    estimated = np.column_stack([np.interp(matches[:, 0], timestamps, axis) for axis in camera_xy.T])
    reference = matches[:, 8:10]
    a = estimated - estimated.mean(axis=0)
    b = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1.0, np.linalg.det(u @ vt)])
    delta = a @ u @ correction @ vt - b

    def path_length(points):
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    return {"common_gps_samples": len(reference), "camera_path_sampled_m": path_length(estimated),
            "gps_path_sampled_m": path_length(reference),
            "2d_rigid_aligned_gps_rmse_m": float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))),
            "range_time_s": float(matches[-1, 0] - matches[0, 0])}


def render_still(output, title, camera, frames, points, meta, color):
    fig = plt.figure(figsize=(12, 7.2), layout="constrained", facecolor="white")
    layout = fig.add_gridspec(2, 2, width_ratios=[1, 1.4])
    picture = fig.add_subplot(layout[0, 0])
    depth_plot = fig.add_subplot(layout[1, 0])
    map_plot = fig.add_subplot(layout[:, 1])
    sample = frames[len(frames) // 2]
    picture.imshow(cv2.cvtColor(sample.color(camera), cv2.COLOR_BGR2RGB))
    picture.set_title("Recorded left camera")
    picture.axis("off")
    depth = sample.depth_m(camera)
    palette = plt.get_cmap("viridis").copy()
    palette.set_bad("#233542")
    scale = depth_plot.imshow(np.ma.masked_less_equal(depth, 0), cmap=palette, vmin=2, vmax=30)
    fig.colorbar(scale, ax=depth_plot, shrink=0.75, label="Depth (m)")
    depth_plot.set_title("Metric depth from stereo")
    depth_plot.axis("off")
    x, y = meta["origin_xy_m"]
    step = meta["resolution_m"]
    h, w = color.shape[:2]
    map_plot.imshow(color, extent=[x, x + w * step, y, y + h * step], origin="upper", interpolation="nearest")
    map_plot.plot(*points.T, color=PATH_COLOR, linewidth=1.2, label="Camera path")
    map_plot.scatter(*points[0], s=38, marker="o", color="#16834f", zorder=3, label="Start")
    map_plot.scatter(*points[-1], s=44, marker="X", color="#bb451d", zorder=3, label="End")
    handles, _ = map_plot.get_legend_handles_labels()
    handles += [Patch(facecolor=np.array(PALETTE[i]) / 255, edgecolor="#93a2aa", label=label)
                for i, label in ((254, "Free"), (0, "Occupied"), (205, "Unknown"))]
    map_plot.legend(handles=handles, loc="best", fontsize=8, ncol=2, framealpha=0.92)
    map_plot.set(title=f"2D occupancy · {step:.2f} m per cell", xlabel="Grid X (m)", ylabel="Grid Y (m)")
    map_plot.set_aspect("equal")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.savefig(output / "road-occupancy.png", dpi=140)
    plt.close(fig)


def render_gif(output, title, camera, frames, points, meta, color):
    w, h = 780, 365
    font = ImageFont.load_default(size=15)
    heading = ImageFont.load_default(size=21)
    panel = Image.new("RGB", (w, h), "#f8fafc")
    frame0 = frames[0].timestamp
    draw = ImageDraw.Draw(panel)
    draw.text((14, 11), title, font=heading, fill="#1c3442")
    draw.text((14, 43), "Recorded left camera", font=font, fill="#314655")
    draw.text((410, 43), "Final occupancy grid and camera path", font=font, fill="#314655")
    grid = Image.fromarray(color)
    ratio = min(350 / grid.width, 270 / grid.height)
    grid = grid.resize((round(grid.width * ratio), round(grid.height * ratio)), Image.Resampling.NEAREST)
    left, top = 410 + (350 - grid.width) // 2, 63 + (270 - grid.height) // 2
    panel.paste(grid, (left, top))
    origin = np.asarray(meta["origin_xy_m"])
    pix = (points - origin) / meta["resolution_m"]
    pixels = np.column_stack((left + pix[:, 0] * ratio, top + grid.height - pix[:, 1] * ratio))
    slides = []
    for i in np.unique(np.linspace(0, len(frames) - 1, min(40, len(frames))).astype(int)):
        slide = panel.copy()
        image = Image.fromarray(cv2.cvtColor(frames[i].color(camera), cv2.COLOR_BGR2RGB))
        image.thumbnail((375, 269), Image.Resampling.LANCZOS)
        slide.paste(image, (14, 64))
        draw = ImageDraw.Draw(slide)
        trace = [tuple(p) for p in pixels[:i + 1]]
        if len(trace) > 1:
            draw.line(trace, fill=PATH_COLOR, width=3)
        x, y = trace[-1]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#bb451d", outline="white")
        elapsed = frames[i].timestamp - frame0
        draw.text((14, 340), f"Recorded time {elapsed:.1f} s", font=font, fill="#314655")
        draw.text((410, 340), "White free  |  Dark occupied  |  Gray unknown", font=font, fill="#314655")
        slides.append(slide.quantize(colors=128))
    slides[0].save(output / "road-occupancy.gif", save_all=True, append_images=slides[1:], duration=140, loop=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("mapping_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="Málaga Urban Extract 03 · Roundabout")
    parser.add_argument("--gps-archive", type=Path, help="report a comparison with GPS after mapping")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = reference_inputs(args.recording, args.mapping_run)
    render_still(args.output, args.title, *inputs)
    render_gif(args.output, args.title, *inputs)
    if args.gps_archive:
        summary = compare_gps(args.gps_archive, inputs[1], inputs[2])
        (args.output / "gps-check.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
