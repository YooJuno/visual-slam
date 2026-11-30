"""Overlay visual odometry inliers on a recorded camera sequence."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from rgbd_map_lab.dataset import Camera, load_sequence
from rgbd_map_lab.mapping import build_map


WIDTH = 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX


def evenly_spaced_pixels(pixels: np.ndarray, limit: int = 100) -> np.ndarray:
    """Keep one visible inlier per image tile and cap the overlay density."""
    if not len(pixels):
        return pixels
    tiles = np.floor(pixels / [25, 22]).astype(int)
    _, selected = np.unique(tiles, axis=0, return_index=True)
    if len(selected) > limit:
        selected = selected[np.linspace(0, len(selected) - 1, limit, dtype=int)]
    return pixels[selected]


def overlay(row, camera: Camera, height: int, points: np.ndarray) -> np.ndarray:
    image = cv2.resize(row.frame.color(camera), (WIDTH, height), interpolation=cv2.INTER_AREA)
    factor = np.array([WIDTH / camera.width, height / camera.height])
    for center in np.rint(points * factor).astype(int):
        location = tuple(center)
        cv2.circle(image, location, 7, (250, 250, 250), -1, cv2.LINE_AA)
        cv2.circle(image, location, 5, (32, 22, 229), -1, cv2.LINE_AA)

    frame = np.full((height + 102, WIDTH, 3), (53, 41, 29), np.uint8)
    frame[58:58 + height] = image
    cv2.putText(frame, "KITTI 07  |  Visual SLAM features", (24, 38), FONT, 0.93, (245, 249, 251),
                2, cv2.LINE_AA)
    time_text = f"t = {row.frame.timestamp:.2f} s"
    text_width = cv2.getTextSize(time_text, FONT, 0.64, 2)[0][0]
    cv2.putText(frame, time_text, (WIDTH - text_width - 24, 37), FONT, 0.64,
                (225, 231, 235), 2, cv2.LINE_AA)
    cv2.circle(frame, (32, height + 80), 7, (32, 22, 229), -1, cv2.LINE_AA)
    cv2.putText(frame, "PnP inlier", (47, height + 87), FONT, 0.64, (245, 249, 251), 2, cv2.LINE_AA)
    label = f"{row.inliers} accepted  |  {len(points)} shown"
    cv2.putText(frame, label, (220, height + 87), FONT, 0.64, (245, 249, 251), 2, cv2.LINE_AA)
    return frame


def render(dataset: Path, output: Path, start: float, duration: float, features: int) -> None:
    camera = Camera.load(dataset / "camera.json")
    frames = [frame for frame in load_sequence(dataset) if start - 0.6 <= frame.timestamp <= start + duration]
    if not frames:
        raise ValueError("No camera frames in the requested time range")
    result = build_map(frames, camera, features, refine=False, keyframe_distance=3, record_inlier_pixels=True)
    rows = [row for row in result.odometry if row.frame.timestamp >= start]
    if len(rows) < 2:
        raise ValueError("At least two frames are required for the output clip")
    points = [evenly_spaced_pixels(row.inlier_pixels) if row.inlier_pixels is not None else np.empty((0, 2))
              for row in rows]
    output.mkdir(parents=True, exist_ok=True)

    height = round(WIDTH * camera.height / camera.width / 2) * 2
    timestamps = np.array([row.frame.timestamp for row in rows])
    frames_at_10hz = np.linspace(timestamps[0], timestamps[-1], round((timestamps[-1] - timestamps[0]) * 10) + 1)
    indices = np.clip(np.searchsorted(timestamps, frames_at_10hz), 0, len(rows) - 1)

    video = output / "kitti07-vslam-features.mp4"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
               "-video_size", f"{WIDTH}x{height + 102}", "-framerate", "10", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in indices:
            encoder.stdin.write(overlay(rows[i], camera, height, points[i]).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
    middle = len(rows) // 2
    cv2.imwrite(str(output / "kitti07-vslam-features.png"), overlay(rows[middle], camera, height, points[middle]))

    preview_length = min(8.0, len(indices) / 10)
    preview_start = len(indices) / 10 - preview_length
    filters = ("[0:v]fps=6,scale=740:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=72:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{preview_start:.3f}", "-t", f"{preview_length:.3f}",
                    "-i", str(video), "-filter_complex_threads", "1",
                    "-filter_complex", filters, "-loop", "0", str(output / "kitti07-vslam-features.gif")], check=True)

    with (output / "feature-trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["timestamp_s", "tracked", "pnp_inliers", "shown_features"])
        for row, plotted in zip(rows, points, strict=True):
            writer.writerow([f"{row.frame.timestamp:.6f}", row.world_from_camera is not None, row.inliers, len(plotted)])
    summary = {"frames": len(rows), "tracked": sum(row.world_from_camera is not None for row in rows),
               "start_s": float(timestamps[0]), "end_s": float(timestamps[-1]),
               "median_pnp_inliers": float(np.median([row.inliers for row in rows])),
               "max_shown_features": max(map(len, points)), "flow_recoveries": result.refinement["flow_recoveries"]}
    (output / "feature-metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=101)
    parser.add_argument("--duration", type=float, default=13)
    parser.add_argument("--features", type=int, default=2400)
    args = parser.parse_args()
    if args.start < 0 or args.duration <= 0 or args.features <= 0:
        parser.error("Expected a nonnegative start and positive duration and feature count")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    render(args.dataset, args.output, args.start, args.duration, args.features)


if __name__ == "__main__":
    main()
