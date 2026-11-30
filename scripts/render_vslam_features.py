"""Render real inlier correspondences from the C++ or Python visual odometry."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from rgbd_map_lab.dataset import Camera, Frame, load_sequence
from rgbd_map_lab.mapping import build_map


WIDTH = 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX
TOP = 46
FOOTER = 46
RED = (38, 30, 229)
CYAN = (226, 220, 28)
WHITE = (250, 250, 250)
EMPTY = np.empty((0, 2), dtype=np.float32)


@dataclass(frozen=True)
class TrackingFrame:
    frame: Frame
    reference_timestamp: float | None
    inliers: int
    tracked: bool
    method: str
    previous: np.ndarray
    current: np.ndarray


def select_matches(previous: np.ndarray, current: np.ndarray, width: int):
    """Show well-separated matches with enough pixel motion to distinguish endpoints."""
    motion = np.linalg.norm(current - previous, axis=1)
    order = np.argsort(-motion, kind="stable")
    eligible = order[motion[order] >= width * 0.009]
    shown = []
    for i in eligible:
        if np.any(np.linalg.norm(current[i] - current[shown], axis=1) < width * 0.067):
            continue
        shown.append(i)
        if len(shown) == 15:
            break
    return previous[shown], current[shown]


def read_native(frames: list[Frame], directory: Path, camera: Camera):
    trace = {}
    with (directory / "tracking.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            trace[float(row["timestamp_s"])] = row
    raw = np.loadtxt(directory / "matches.csv", delimiter=",", skiprows=1, ndmin=2)
    if not len(raw):
        raise ValueError("No accepted correspondences in matches.csv")
    names, starts = np.unique(raw[:, 0], return_index=True)
    ends = np.r_[starts[1:], len(raw)]
    groups = {stamp: raw[start:end, 2:6] for stamp, start, end in zip(names, starts, ends, strict=True)}
    result = []
    for frame in frames:
        if (data := trace.get(round(frame.timestamp, 6))) is None:
            continue
        coordinates = groups.get(round(frame.timestamp, 6))
        previous, current = (EMPTY, EMPTY) if coordinates is None else select_matches(
            coordinates[:, :2], coordinates[:, 2:], camera.width)
        reference = data["reference_timestamp_s"]
        result.append(TrackingFrame(frame, float(reference) if reference else None, int(data["pnp_inliers"]),
                                    data["tracked"] == "true", data["method"], previous, current))
    return result


def run_python(frames: list[Frame], camera: Camera, features: int):
    result = build_map(frames, camera, features, refine=False, keyframe_distance=3, record_inlier_pixels=True)
    zero = np.zeros(3)
    rows = []
    for row in result.odometry:
        previous, current = EMPTY, EMPTY
        if row.inlier_reference_points is not None:
            pixels, _ = cv2.projectPoints(row.inlier_reference_points, zero, zero,
                                          camera.matrix, camera.distortion_array)
            previous, current = select_matches(pixels.reshape(-1, 2), row.inlier_pixels, camera.width)
        rows.append(TrackingFrame(row.frame, row.reference_timestamp, row.inliers, row.world_from_camera is not None,
                                  "python", previous, current))
    return rows


def overlay(row: TrackingFrame, camera: Camera, height: int, show_header=True) -> np.ndarray:
    top = TOP if show_header else 0
    frame_height = top + height + FOOTER
    frame = np.full((frame_height, WIDTH, 3), (53, 41, 29), np.uint8)
    frame[top:top + height] = cv2.resize(row.frame.color(camera), (WIDTH, height), interpolation=cv2.INTER_AREA)
    factor = np.array([WIDTH / camera.width, height / camera.height])
    before, after = (np.rint(pixels * factor + [0, top]).astype(int) for pixels in (row.previous, row.current))
    for first, second in zip(before, after, strict=True):
        cv2.line(frame, tuple(first), tuple(second), WHITE, 3, cv2.LINE_AA)
        cv2.line(frame, tuple(first), tuple(second), RED, 1, cv2.LINE_AA)
    for first, second in zip(before, after, strict=True):
        cv2.circle(frame, tuple(first), 4, (29, 29, 29), 3, cv2.LINE_AA)
        cv2.circle(frame, tuple(first), 4, CYAN, 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(second), 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(second), 4, RED, -1, cv2.LINE_AA)

    if show_header:
        reference = f"{row.reference_timestamp:.2f} s" if row.reference_timestamp is not None else "-"
        cv2.putText(frame, f"Previous {reference}  >  Current {row.frame.timestamp:.2f} s",
                    (22, 31), FONT, 0.82, WHITE, 2, cv2.LINE_AA)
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


def visible_window(rows: list[TrackingFrame], seconds: float, width: int):
    timestamps = np.array([row.frame.timestamp for row in rows])
    timeline = np.arange(round((timestamps[-1] - timestamps[0]) * 10) + 1) / 10 + timestamps[0]
    right = np.clip(np.searchsorted(timestamps, timeline), 1, len(timestamps) - 1)
    left = right - 1
    indices = np.where(timeline - timestamps[left] <= timestamps[right] - timeline, left, right)
    score = []
    for row in rows:
        motion = np.linalg.norm(row.current - row.previous, axis=1)
        # Favor a sequence of frames with distinct endpoints, and penalize isolated good frames.
        strength = (1 + np.minimum(motion / (0.035 * width), 1)).sum()
        score.append(strength - (8 if len(motion) < 5 else 0))
    length = min(len(indices), max(2, round(seconds * 10)))
    scores = np.convolve(np.array(score)[indices], np.ones(length), mode="valid")
    start = int(scores.argmax())
    return indices[start:start + length]


def render(dataset: Path, output: Path, start: float, duration: float | None,
           features: int, native_run: Path | None, clip_seconds: float, name="kitti07-vslam-features",
           show_header=True):
    camera = Camera.load(dataset / "camera.json")
    end = start + duration if duration is not None else np.inf
    frames = [frame for frame in load_sequence(dataset) if start - 0.6 <= frame.timestamp <= end]
    if not frames:
        raise ValueError("No camera frames in the requested time range")
    rows = read_native(frames, native_run, camera) if native_run else run_python(frames, camera, features)
    rows = [row for row in rows if row.frame.timestamp >= start]
    if len(rows) < 2:
        raise ValueError("At least two tracked input frames are required")
    indices = visible_window(rows, clip_seconds, camera.width)
    selected = [rows[i] for i in np.unique(indices)]
    output.mkdir(parents=True, exist_ok=True)

    height = round(WIDTH * camera.height / camera.width / 2) * 2
    frame_height = (TOP if show_header else 0) + height + FOOTER
    video = output / f"{name}.mp4"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
               "-video_size", f"{WIDTH}x{frame_height}", "-framerate", "10", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in indices:
            encoder.stdin.write(overlay(rows[i], camera, height, show_header).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
    best = max(selected, key=lambda row: len(row.previous))
    cv2.imwrite(str(output / f"{name}.png"), overlay(best, camera, height, show_header))
    filters = ("[0:v]fps=8,scale=720:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=72:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-filter_complex_threads", "1",
                    "-filter_complex", filters, "-loop", "0", str(output / f"{name}.gif")], check=True)

    with (output / "feature-trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["timestamp_s", "tracked", "pnp_inliers", "shown_features", "reference_timestamp_s", "method"])
        for row in selected:
            writer.writerow([f"{row.frame.timestamp:.6f}", row.tracked, row.inliers, len(row.previous),
                             f"{row.reference_timestamp:.6f}" if row.reference_timestamp is not None else "", row.method])
    summary = {"source": "C++" if native_run else "Python", "frames": len(selected),
               "tracked": sum(row.tracked for row in selected), "start_s": selected[0].frame.timestamp,
               "end_s": selected[-1].frame.timestamp, "playback_s": len(indices) / 10,
               "median_pnp_inliers": float(np.median([row.inliers for row in selected])),
               "median_shown_features": float(np.median([len(row.previous) for row in selected])),
               "max_shown_features": len(best.previous)}
    (output / "feature-metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-run", type=Path, help="C++ mapping output made with --trace")
    parser.add_argument("--start", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--features", type=int, default=2400)
    parser.add_argument("--clip-seconds", type=float, default=9.0)
    parser.add_argument("--name", default="kitti07-vslam-features", help="base name of the media files")
    parser.add_argument("--no-header", action="store_true", help="omit the upper timestamp bar")
    args = parser.parse_args()
    start = args.start if args.start is not None else (0.0 if args.native_run else 101.0)
    duration = args.duration if args.duration is not None else (None if args.native_run else 13.0)
    if start < 0 or (duration is not None and duration <= 0) or args.features < 1 or args.clip_seconds <= 0:
        parser.error("Expected a nonnegative start and positive duration, feature count and clip duration")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Expected a media name without a path")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    render(args.dataset, args.output, start, duration, args.features, args.native_run, args.clip_seconds,
           args.name, show_header=not args.no_header)


if __name__ == "__main__":
    main()
