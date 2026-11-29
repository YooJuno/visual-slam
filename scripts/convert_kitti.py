"""Convert KITTI odometry rectified grayscale stereo to the lab's metric RGB-D format."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rgbd_map_lab.dataset import Camera
from rgbd_map_lab.stereo import StereoDepth


def calibration(path: Path, shape: tuple[int, int], min_depth: float, max_depth: float) -> tuple[Camera, float]:
    projections = {}
    for line in path.read_text().splitlines():
        label, _, values = line.partition(":")
        if label in {"P0", "P1"}:
            projections[label] = np.array([float(x) for x in values.split()]).reshape(3, 4)
    if len(projections) != 2:
        raise ValueError("KITTI calibration must contain P0 and P1")
    left, right = projections["P0"], projections["P1"]
    if not np.allclose(left[:, :3], right[:, :3]) or not np.allclose(left[1:, 3], right[1:, 3]):
        raise ValueError("Expected rectified grayscale cameras with shared intrinsics and a horizontal baseline")
    fx = left[0, 0]
    baseline = float((left[0, 3] - right[0, 3]) / fx)
    if baseline <= 0:
        raise ValueError("Expected a positive stereo baseline")
    height, width = shape
    return Camera(float(fx), float(left[1, 1]), float(left[0, 2]), float(left[1, 2]), 1000, width, height,
                  min_depth_m=min_depth, max_depth_m=max_depth, stereo_depth_uncertainty=0.001), baseline


def save_reference(archive: Path, sequence: str, times: np.ndarray, indices: range, destination: Path) -> None:
    with ZipFile(archive) as source, source.open(f"dataset/poses/{sequence}.txt") as stream:
        transforms = np.loadtxt(stream).reshape(-1, 3, 4)
    if len(transforms) != len(times):
        raise ValueError("KITTI reference pose count does not match the image timestamps")
    poses = transforms[indices]
    quaternions = Rotation.from_matrix(poses[:, :, :3]).as_quat()
    rows = np.column_stack((times[indices], poses[:, :, 3], quaternions))
    np.savetxt(destination, rows, fmt=["%.6f", *["%.9f"] * 7], header="timestamp tx ty tz qx qy qz qw")


def convert(source: Path, output: Path, reference: Path | None, first: int, stride: int,
            limit: int, min_depth: float, max_depth: float) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    times = np.loadtxt(source / "times.txt", ndmin=1)
    indices = range(first, len(times), stride)
    if limit:
        indices = indices[:limit]
    if not indices or not np.all(np.diff(times) > 0):
        raise ValueError("Expected a nonempty selection and strictly increasing KITTI timestamps")
    example = cv2.imread(str(source / "image_0" / f"{indices[0]:06d}.png"), cv2.IMREAD_GRAYSCALE)
    if example is None:
        raise ValueError("Unable to read the first selected left KITTI frame")
    camera, baseline = calibration(source / "calib.txt", example.shape, min_depth, max_depth)
    stereo = StereoDepth(camera, baseline)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".kitti-") as temp:
        folder = Path(temp) / "converted"
        (folder / "rgb").mkdir(parents=True)
        (folder / "depth").mkdir()
        rgb_index, depth_index, coverage = [], [], []
        for progress, i in enumerate(indices, 1):
            name = f"{i:06d}.png"
            left_path = source / "image_0" / name
            left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
            right = cv2.imread(str(source / "image_1" / name), cv2.IMREAD_GRAYSCALE)
            if left is None or right is None or left.shape != example.shape or right.shape != example.shape:
                raise ValueError(f"Missing or incorrectly sized KITTI images at index {i}")
            depth = stereo.estimate(left, right)
            copyfile(left_path, folder / "rgb" / name)
            if not cv2.imwrite(str(folder / "depth" / name), depth, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not write depth image at index {i}")
            rgb_index.append(f"{times[i]:.6f} rgb/{name}\n")
            depth_index.append(f"{times[i]:.6f} depth/{name}\n")
            coverage.append(np.count_nonzero(depth) / depth.size)
            if progress % 200 == 0:
                print(f"Converted {progress}/{len(indices)} stereo pairs", flush=True)
        (folder / "rgb.txt").write_text("".join(rgb_index))
        (folder / "depth.txt").write_text("".join(depth_index))
        (folder / "camera.json").write_text(json.dumps(asdict(camera), indent=2) + "\n")
        summary = {"sequence": source.name, "pairs": len(indices), "first_frame": first, "stride": stride,
                   "baseline_m": baseline, "duration_s": float(times[indices[-1]] - times[indices[0]]),
                   "median_valid_depth_fraction": float(np.median(coverage))}
        (folder / "stereo.json").write_text(json.dumps(summary, indent=2) + "\n")
        if reference:
            save_reference(reference, source.name, times, indices, folder / "groundtruth.txt")
        folder.rename(output)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="KITTI dataset/sequences/NN folder with grayscale stereo")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="official data_odometry_poses.zip, for evaluation only")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-depth", type=float, default=3.5)
    parser.add_argument("--max-depth", type=float, default=60.0)
    args = parser.parse_args()
    if min(args.first_frame, args.limit) < 0 or args.stride < 1 or not 0 < args.min_depth < args.max_depth <= 65.535:
        parser.error("Use nonnegative first-frame and limit, a positive stride, and 0 < min-depth < max-depth <= 65.535")
    cv2.setNumThreads(2)
    convert(args.sequence, args.output, args.reference, args.first_frame, args.stride, args.limit,
            args.min_depth, args.max_depth)


if __name__ == "__main__":
    main()
