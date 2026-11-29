"""Convert paired TartanAir V2 RGB/depth archives into timestamped RGB-D folders."""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def images(archive: ZipFile, trajectory: str, camera: str, modality: str) -> dict[int, str]:
    folders = {f"{modality}_{camera}", f"{modality}_" + camera.replace("lcam", "left").replace("rcam", "right")}
    result = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if trajectory in path.parts and path.parent.name in folders and path.suffix.lower() == ".png":
            result[int(path.name.split("_", 1)[0])] = member
    return result


def convert(archives: Path, output: Path, camera: str, trajectory: str, limit: int) -> set[int]:
    color_folder, depth_folder = output / "rgb", output / "depth"
    color_folder.mkdir(parents=True, exist_ok=True)
    depth_folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archives / f"image_{camera}.zip") as color_archive, ZipFile(archives / f"depth_{camera}.zip") as depth_archive:
        color = images(color_archive, trajectory, camera, "image")
        depth = images(depth_archive, trajectory, camera, "depth")
        common = sorted(color.keys() & depth.keys())
        frames = common[:limit] if limit else common
        if not frames:
            raise ValueError(f"No matched frames for {trajectory} {camera}")

        # TartanAir V2 records at 10 Hz on all cameras and encodes float depth in four PNG bytes.
        rgb_lines, depth_lines = [], []
        for index in frames:
            name = f"{index:06}.png"
            (color_folder / name).write_bytes(color_archive.read(color[index]))
            raw = np.frombuffer(depth_archive.read(depth[index]), dtype=np.uint8)
            packed = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if packed is None or packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[-1] != 4:
                raise ValueError(f"Unexpected encoded depth: {depth[index]}")
            metres = packed.view("<f4").squeeze(axis=-1)
            depth_mm = np.zeros(metres.shape, np.uint16)
            valid = np.isfinite(metres) & (metres > 0) & (metres <= 65.535)
            depth_mm[valid] = np.rint(metres[valid] * 1000).astype(np.uint16)
            if not cv2.imwrite(str(depth_folder / name), depth_mm):
                raise OSError(f"Could not save depth image {name}")
            rgb_lines.append(f"{index / 10:.3f} rgb/{name}\n")
            depth_lines.append(f"{index / 10:.3f} depth/{name}\n")

        truth_member = next((m for m in color_archive.namelist()
                             if trajectory in PurePosixPath(m).parts and PurePosixPath(m).name == f"pose_{camera}.txt"), None)
        truth_file = archives / f"{trajectory}_pose_{camera}.txt"
        if truth_member is not None:
            truth = np.loadtxt(BytesIO(color_archive.read(truth_member)))
        elif truth_file.is_file():
            truth = np.loadtxt(truth_file)
        else:
            truth = None
        if truth is not None:
            # NED x-forward/y-right/z-down to camera x-right/y-down/z-forward for pose orientation.
            ned_from_optical = Rotation.from_matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
            orientation = Rotation.from_quat(truth[:, 3:]) * ned_from_optical
            timestamps = np.arange(len(truth)) / 10
            np.savetxt(output / "groundtruth.txt", np.column_stack((timestamps, truth[:, :3], orientation.as_quat())),
                       fmt="%.9f", header="timestamp tx ty tz qx qy qz qw")
    (output / "rgb.txt").write_text("".join(rgb_lines))
    (output / "depth.txt").write_text("".join(depth_lines))
    return set(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trajectory", default="P000")
    parser.add_argument("--cameras", nargs="+", default=["lcam_front", "lcam_right"])
    parser.add_argument("--limit", type=int, default=240, help="frames per view, 0 selects the whole trajectory")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    frame_sets = {}
    for camera in args.cameras:
        folder = args.output / f"{args.trajectory}-{camera}"
        frame_sets[camera] = convert(args.archives, folder, camera, args.trajectory, args.limit)
        print(f"{folder}: {len(frame_sets[camera])} frames")
    print(f"Synchronized frame IDs across views: {len(set.intersection(*frame_sets.values()))}")


if __name__ == "__main__":
    main()
