"""Export aligned RealSense D435i color and depth from the DLR Minimal Texture ROS1 bags."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from rosbags.highlevel import AnyReader


COLOR = "/camera/color/image_raw"
DEPTH = "/camera/aligned_depth_to_color/image_raw"
CALIBRATION = "/camera/color/camera_info"


def pixels(msg, dtype, channels):
    item = np.dtype(dtype)
    row_bytes = msg.width * item.itemsize * channels
    if msg.step < row_bytes or len(msg.data) != msg.height * msg.step:
        raise ValueError(f"Malformed {msg.encoding} image")
    packed = np.ascontiguousarray(msg.data.reshape(msg.height, msg.step)[:, :row_bytes])
    return packed.view(item).reshape((msg.height, msg.width, channels))


def camera_parameters(msg):
    fx, fy, cx, cy = msg.K[[0, 4, 2, 5]]
    if msg.distortion_model != "plumb_bob":
        raise ValueError(f"Expected plumb_bob, received {msg.distortion_model}")
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": msg.width, "height": msg.height,
            "distortion": msg.D.tolist(), "depth_units_per_meter": 1000,
            "min_depth_m": 0.25, "max_depth_m": 6.0}


def write_groundtruth(out, source, origin):
    rows = np.loadtxt(source, ndmin=2)
    if rows.shape[1] != 8:
        raise ValueError("Expected the published TUM-format trajectory")
    rows[:, 0] -= origin / 1e9
    np.savetxt(out, rows, fmt=["%.6f", *(["%.9f"] * 7)], header="timestamp tx ty tz qx qy qz qw")


def convert(bag, output, step, limit, truth=None):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".d435i-") as temporary, AnyReader([bag]) as reader:
        destination = Path(temporary) / "rgbd"
        for name in ("rgb", "depth"):
            (destination / name).mkdir(parents=True)
        pending = {}
        camera = None
        origin = None
        paired = 0
        rgb_rows, depth_rows = [], []
        essential = {COLOR, DEPTH, CALIBRATION}
        connections = [c for c in reader.connections if c.topic in essential]
        if {c.topic for c in connections} != essential:
            raise ValueError("Bag lacks D435i color, aligned depth or CameraInfo streams")
        for connection, _, raw in reader.messages(connections=connections):
            if connection.topic == CALIBRATION:
                if camera is None:
                    camera = camera_parameters(reader.deserialize(raw, connection.msgtype))
                continue
            image = reader.deserialize(raw, connection.msgtype)
            stamp = image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec
            pair = pending.setdefault(stamp, {})
            pair[connection.topic] = image
            if len(pending) > 30:
                del pending[min(pending)]
            if len(pair) != 2:
                continue
            pending.pop(stamp, None)
            paired += 1
            if (paired - 1) % step:
                continue
            if origin is None:
                origin = stamp
            if pair[COLOR].encoding != "rgb8" or pair[DEPTH].encoding != "16UC1":
                raise ValueError("Expected rgb8 color and 16UC1 depth")
            rgb = cv2.cvtColor(pixels(pair[COLOR], "u1", 3), cv2.COLOR_RGB2BGR)
            depth_type = ">u2" if pair[DEPTH].is_bigendian else "<u2"
            depth = pixels(pair[DEPTH], depth_type, 1).squeeze(axis=2).astype(np.uint16, copy=False)
            name = f"{len(rgb_rows):06d}.png"
            if rgb.shape[:2] != depth.shape:
                raise ValueError("Aligned color and depth have different dimensions")
            for stream, data in (("rgb", rgb), ("depth", depth)):
                if not cv2.imwrite(str(destination / stream / name), data, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Cannot write {stream}/{name}")
            time = (stamp - origin) / 1e9
            rgb_rows.append(f"{time:.9f} rgb/{name}\n")
            depth_rows.append(f"{time:.9f} depth/{name}\n")
            if len(rgb_rows) % 150 == 0:
                print(f"Exported {len(rgb_rows)} D435i pairs", flush=True)
            if limit and len(rgb_rows) == limit:
                break
        if not rgb_rows or camera is None:
            raise ValueError("No synchronized D435i pairs or calibration found")
        (destination / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")
        (destination / "rgb.txt").write_text("".join(rgb_rows))
        (destination / "depth.txt").write_text("".join(depth_rows))
        (destination / "capture.json").write_text(json.dumps({"first_image_stamp_ns": origin,
                                                                "sample_stride": step,
                                                                "exported_pairs": len(rgb_rows)}, indent=2) + "\n")
        if truth is not None:
            write_groundtruth(destination / "groundtruth.txt", truth, origin)
        destination.rename(output)
    print(f"Exported {len(rgb_rows)} pairs to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--groundtruth", type=Path)
    args = parser.parse_args()
    if args.step < 1 or args.limit < 0:
        parser.error("Use a positive step and a nonnegative limit")
    cv2.setNumThreads(1)
    convert(args.bag, args.output, args.step, args.limit, args.groundtruth)


if __name__ == "__main__":
    main()
