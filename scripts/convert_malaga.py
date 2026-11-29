"""Convert official Málaga rectified stereo images to timestamped metric RGB-D."""

import argparse
from configparser import ConfigParser
from dataclasses import asdict
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from rgbd_map_lab.dataset import Camera
from rgbd_map_lab.stereo import StereoDepth


CALIBRATION = "camera_params_rectified_a=0_800x600.txt"
IMAGE = re.compile(r"img_CAMERA1_(\d+\.\d+)_(left|right)\.jpg")
RECTIFIED_FOLDERS = ("rectified_a=0_800x600_Images", "rectified_800x600_Images")


def calibration(archive: ZipFile, max_depth: float) -> tuple[Camera, float]:
    name = next(n for n in archive.namelist() if PurePosixPath(n).name == CALIBRATION)
    config = ConfigParser()
    config.read_string(archive.read(name).decode("ascii"))
    left = config["CAMERA_LEFT"]
    right = config["CAMERA_RIGHT"]
    width, height = (int(n) for n in left["resolution"].strip("[]").split())
    intrinsic = [left.getfloat(key) for key in ("fx", "fy", "cx", "cy")]
    if not np.allclose(intrinsic, [right.getfloat(key) for key in ("fx", "fy", "cx", "cy")]):
        raise ValueError("The rectified images must share the same camera intrinsics")
    relative = config["CAMERA_LEFT2RIGHT_POSE"]["pose_quaternion"].strip("[]").split()
    baseline = float(relative[0])
    if baseline <= 0 or not np.allclose([float(x) for x in relative[1:]], [0, 0, 1, 0, 0, 0]):
        raise ValueError("Expected a positive horizontal stereo baseline in the rectified calibration")
    return Camera(*intrinsic, 1000, width, height, min_depth_m=0.70, max_depth_m=max_depth,
                  stereo_depth_uncertainty=0.002), baseline


def stereo_pairs(archive: ZipFile) -> list[tuple[str, dict[str, str]]]:
    pairs: dict[str, dict[str, str]] = {}
    for entry in archive.namelist():
        name = PurePosixPath(entry)
        match = IMAGE.fullmatch(name.name)
        if not (match and name.parent.name.endswith(RECTIFIED_FOLDERS)):
            continue
        timestamp, side = match.groups()
        pairs.setdefault(timestamp, {})[side] = entry
    return [(stamp, files) for stamp, files in sorted(pairs.items()) if {"left", "right"} <= files.keys()]


def read_gray(encoded: bytes, camera: Camera) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (camera.height, camera.width):
        raise ValueError("A stereo image did not match the 800×600 rectified calibration")
    return image


def convert(archive_path: Path, output: Path, first_frame: int, stride: int, limit: int, max_depth: float) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=output.parent, prefix=".malaga-") as work:
        folder = Path(work) / "converted"
        (folder / "rgb").mkdir(parents=True)
        (folder / "depth").mkdir()
        camera, baseline = calibration(archive, max_depth)
        stereo = StereoDepth(camera, baseline)
        pairs = stereo_pairs(archive)[first_frame::stride]
        pairs = pairs[:limit] if limit else pairs
        if not pairs:
            raise ValueError("No paired rectified 800×600 images were found")
        rgb_index, depth_index = [], []
        coverages = []
        for i, (timestamp, pair) in enumerate(pairs):
            left_image = archive.read(pair["left"])
            left_gray = read_gray(left_image, camera)
            right_gray = read_gray(archive.read(pair["right"]), camera)
            depth = stereo.estimate(left_gray, right_gray)
            (folder / "rgb" / f"{i:06d}.jpg").write_bytes(left_image)
            if not cv2.imwrite(str(folder / "depth" / f"{i:06d}.png"), depth):
                raise OSError(f"Could not write depth image {i}")
            rgb_index.append(f"{timestamp} rgb/{i:06d}.jpg\n")
            depth_index.append(f"{timestamp} depth/{i:06d}.png\n")
            coverages.append(np.count_nonzero(depth) / depth.size)
            if (i + 1) % 100 == 0:
                print(f"Converted {i+1}/{len(pairs)} stereo pairs", flush=True)
        (folder / "rgb.txt").write_text("".join(rgb_index))
        (folder / "depth.txt").write_text("".join(depth_index))
        (folder / "camera.json").write_text(json.dumps(asdict(camera), indent=2) + "\n")
        summary = {"pairs": len(pairs), "first_frame": first_frame, "stride": stride, "baseline_m": baseline,
                   "duration_s": float(pairs[-1][0]) - float(pairs[0][0]),
                   "median_valid_depth_fraction": float(np.median(coverages))}
        (folder / "stereo.json").write_text(json.dumps(summary, indent=2) + "\n")
        folder.rename(output)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-frame", type=int, default=0, help="zero-based index of the first stereo pair")
    parser.add_argument("--stride", type=int, default=2, help="1 retains the full 20 Hz")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-depth", type=float, default=35.0)
    args = parser.parse_args()
    if args.stride < 1 or min(args.first_frame, args.limit) < 0 or not 1 <= args.max_depth <= 65.535:
        parser.error("Use a positive stride, nonnegative first-frame and limit, and max-depth between 1 and 65.535 m.")
    cv2.setNumThreads(2)
    convert(args.archive, args.output, args.first_frame, args.stride, args.limit, args.max_depth)


if __name__ == "__main__":
    main()
