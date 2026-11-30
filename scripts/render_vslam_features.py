"""Connect visual odometry inliers across the reference and current camera frames."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from rgbd_map_lab.dataset import Camera, load_sequence
from rgbd_map_lab.mapping import Odometry, build_map


WIDTH = 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX
TOP = 46
FOOTER = 46
RED = (38, 30, 229)
CYAN = (226, 220, 28)
WHITE = (250, 250, 250)


def selected_matches(row: Odometry, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Select dispersed inliers with enough image motion to distinguish both endpoints."""
    if row.inlier_pixels is None or row.inlier_reference_points is None:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty
    zero = np.zeros(3)
    previous, _ = cv2.projectPoints(row.inlier_reference_points, zero, zero, camera.matrix,
                                    camera.distortion_array)
    previous = previous.reshape(-1, 2)
    current = row.inlier_pixels
    motion = np.linalg.norm(current - previous, axis=1)
    order = np.argsort(-motion, kind="stable")
    eligible = order[motion[order] >= camera.width * 0.013]
    shown = []
    for i in eligible:
        if np.any(np.linalg.norm(current[i] - current[shown], axis=1) < camera.width * 0.067):
            continue
        shown.append(i)
        if len(shown) == 15:
            break
    return previous[shown], current[shown]


def overlay(row: Odometry, camera: Camera, height: int,
            matches: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    frame_height = TOP + height + FOOTER
    frame = np.full((frame_height, WIDTH, 3), (53, 41, 29), np.uint8)
    frame[TOP:TOP + height] = cv2.resize(row.frame.color(camera), (WIDTH, height),
                                         interpolation=cv2.INTER_AREA)
    factor = np.array([WIDTH / camera.width, height / camera.height])
    before, after = (np.rint(pixels * factor + [0, TOP]).astype(int) for pixels in matches)
    for first, second in zip(before, after, strict=True):
        cv2.line(frame, tuple(first), tuple(second), WHITE, 3, cv2.LINE_AA)
        cv2.line(frame, tuple(first), tuple(second), RED, 1, cv2.LINE_AA)
    for first, second in zip(before, after, strict=True):
        cv2.circle(frame, tuple(first), 4, (29, 29, 29), 3, cv2.LINE_AA)
        cv2.circle(frame, tuple(first), 4, CYAN, 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(second), 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(second), 4, RED, -1, cv2.LINE_AA)

    reference_label = (f"{row.reference_timestamp:.2f} s" if row.reference_timestamp is not None else "-")
    label = f"Previous {reference_label}  >  Current {row.frame.timestamp:.2f} s"
    cv2.putText(frame, label, (22, 31), FONT, 0.82, WHITE, 2, cv2.LINE_AA)
    legend_y = frame_height - 24
    cv2.circle(frame, (30, legend_y), 6, CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, "Previous", (48, legend_y + 8), FONT, 0.72, WHITE, 2, cv2.LINE_AA)
    cv2.line(frame, (163, legend_y), (195, legend_y), RED, 3, cv2.LINE_AA)
    cv2.circle(frame, (195, legend_y), 7, RED, -1, cv2.LINE_AA)
    cv2.putText(frame, "Current", (213, legend_y + 8), FONT, 0.72, WHITE, 2, cv2.LINE_AA)
    label = f"{row.inliers} accepted  |  {len(before)} shown"
    x = WIDTH - 22 - cv2.getTextSize(label, FONT, 0.72, 2)[0][0]
    cv2.putText(frame, label, (x, legend_y + 8), FONT, 0.72, WHITE, 2, cv2.LINE_AA)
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
    matches = [selected_matches(row, camera) for row in rows]
    output.mkdir(parents=True, exist_ok=True)

    height = round(WIDTH * camera.height / camera.width / 2) * 2
    timestamps = np.array([row.frame.timestamp for row in rows])
    frames_at_10hz = np.linspace(timestamps[0], timestamps[-1], round((timestamps[-1] - timestamps[0]) * 10) + 1)
    indices = np.clip(np.searchsorted(timestamps, frames_at_10hz), 0, len(rows) - 1)

    video = output / "kitti07-vslam-features.mp4"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
               "-video_size", f"{WIDTH}x{TOP + height + FOOTER}", "-framerate", "10", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in indices:
            encoder.stdin.write(overlay(rows[i], camera, height, matches[i]).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
    shown_counts = np.array([len(previous) for previous, _ in matches])
    best = int(shown_counts.argmax())
    cv2.imwrite(str(output / "kitti07-vslam-features.png"),
                overlay(rows[best], camera, height, matches[best]))

    preview_frames = min(30, len(indices))
    # Preview the interval with the clearest image motion and keep the entire clip in the MP4.
    preview_start = np.convolve(shown_counts[indices], np.ones(preview_frames), mode="valid").argmax() / 10
    preview_length = preview_frames / 10
    filters = ("[0:v]fps=8,scale=720:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=72:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{preview_start:.3f}", "-t", f"{preview_length:.3f}",
                    "-i", str(video), "-filter_complex_threads", "1",
                    "-filter_complex", filters, "-loop", "0", str(output / "kitti07-vslam-features.gif")], check=True)

    with (output / "feature-trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["timestamp_s", "tracked", "pnp_inliers", "shown_features", "reference_timestamp_s"])
        for row, (previous, _) in zip(rows, matches, strict=True):
            writer.writerow([f"{row.frame.timestamp:.6f}", row.world_from_camera is not None, row.inliers, len(previous),
                             f"{row.reference_timestamp:.6f}" if row.reference_timestamp is not None else ""])
    summary = {"frames": len(rows), "tracked": sum(row.world_from_camera is not None for row in rows),
               "start_s": float(timestamps[0]), "end_s": float(timestamps[-1]),
               "median_pnp_inliers": float(np.median([row.inliers for row in rows])),
               "max_shown_features": int(shown_counts[best]),
               "flow_recoveries": result.refinement["flow_recoveries"]}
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
