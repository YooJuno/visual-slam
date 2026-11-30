from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .dataset import Camera, Frame
from .features import FeatureExtractor, Features, PoseMatcher, orb_signature
from .geometry import inverse, rotation_degrees, transform_points
from .map_data import Keyframe, VisualMap
from .pose_graph import collect_edges, describe_loops, optimize, propagate_corrections


@dataclass
class Odometry:
    frame: Frame
    world_from_camera: np.ndarray | None
    inliers: int
    inlier_pixels: np.ndarray | None = field(default=None, repr=False, compare=False)
    inlier_reference_points: np.ndarray | None = field(default=None, repr=False, compare=False)
    reference_timestamp: float | None = None


@dataclass
class MappingResult:
    visual_map: VisualMap
    odometry: list[Odometry]
    keyframe_inputs: list[Frame]
    raw_odometry: list[Odometry]
    refinement: dict
    loop_closures: list[dict] = field(default_factory=list)


def build_map(frames: list[Frame], camera: Camera, features: int = 1500, refine: bool = True,
              clahe: bool = False, use_flow: bool = True, keyframe_distance: float = 0.10,
              loop_mode: str = "local", *, record_inlier_pixels: bool = False) -> MappingResult:
    extractor = FeatureExtractor(features, clahe, camera)
    matcher = PoseMatcher(camera, record_inlier_pixels=record_inlier_pixels)
    keyframes: list[Keyframe] = []
    keyframe_inputs: list[Frame] = []
    keyframe_observations: list[Features] = []
    retrieval_signatures: list[np.ndarray] = []
    odometry: list[Odometry] = []
    last: Keyframe | None = None
    last_observation = None
    flow_recoveries = 0
    recent: deque[Keyframe] = deque(maxlen=3)
    for frame in frames:
        gray = extractor.grayscale(frame.color(camera))
        depth = frame.depth_m(camera)
        observed = extractor.extract(gray, depth)
        points, descriptors = observed.landmarks(camera)
        if len(points) < 20:
            odometry.append(Odometry(frame, None, 0))
            continue

        world_from_camera = None
        match = None
        reference_timestamp = None
        if last is None:
            world_from_camera = np.eye(4)
        else:
            for reference in [last, *(k for k in reversed(recent) if k is not last)]:
                match = matcher.estimate(reference.points, reference.descriptors, observed)
                if match is not None:
                    world_from_camera = reference.world_from_camera @ match.ref_from_query
                    reference_timestamp = reference.timestamp
                    break
            if (world_from_camera is None and use_flow and last_observation is not None
                    and frame.timestamp - last.timestamp <= 0.45):
                last_gray, last_features = last_observation
                match = matcher.optical_flow(last_gray, gray, last_features, depth)
                if match is not None:
                    world_from_camera = last.world_from_camera @ match.ref_from_query
                    reference_timestamp = last.timestamp
                    flow_recoveries += 1
        odometry.append(Odometry(frame, world_from_camera, match.inliers if match is not None else 0,
                                 match.inlier_pixels if match is not None else None,
                                 match.inlier_reference_points if match is not None else None,
                                 reference_timestamp if record_inlier_pixels else None))
        if world_from_camera is None:
            continue

        last = Keyframe(frame.timestamp, world_from_camera, points, descriptors)
        last_observation = gray, observed
        if keyframes:
            shift = inverse(keyframes[-1].world_from_camera) @ world_from_camera
            if (np.linalg.norm(shift[:3, 3]) < keyframe_distance and rotation_degrees(shift) < 9.0
                    and frame.timestamp - keyframes[-1].timestamp < 0.9):
                continue
        keyframes.append(last)
        keyframe_inputs.append(frame)
        keyframe_observations.append(observed)
        # Candidate retrieval uses the whole image even where stereo depth is missing.
        retrieval_signatures.append(orb_signature(observed.descriptors))
        recent.append(last)
    if not keyframes:
        raise ValueError("Could not initialize the map from any RGB-D frame")
    model = VisualMap(camera, keyframes, np.stack(retrieval_signatures))
    refinement = {"applied": False, "flow_recoveries": flow_recoveries}
    if not refine or len(keyframes) < 3:
        return MappingResult(model, odometry, keyframe_inputs, odometry, refinement)

    edges, counts = collect_edges(model, keyframe_observations, loop_mode)
    initial = np.stack([key.world_from_camera for key in keyframes])
    optimized, refinement = optimize(initial, edges, initialize=loop_mode != "local")
    refinement.update(counts)
    refinement["flow_recoveries"] = flow_recoveries
    key_times = np.array([key.timestamp for key in keyframes])
    closures = describe_loops(edges, key_times, initial, optimized)
    if not refinement["applied"]:
        return MappingResult(model, odometry, keyframe_inputs, odometry, refinement, closures)

    valid = [row for row in odometry if row.world_from_camera is not None]
    corrected = propagate_corrections(np.array([r.frame.timestamp for r in valid]),
                                       np.stack([r.world_from_camera for r in valid]),
                                       key_times, initial, optimized)
    corrected = iter(corrected)
    refined_odometry = [replace(row, world_from_camera=next(corrected) if row.world_from_camera is not None else None)
                        for row in odometry]
    for key, estimate in zip(keyframes, optimized, strict=True):
        key.world_from_camera = estimate
    return MappingResult(model, refined_odometry, keyframe_inputs, odometry, refinement, closures)


def build_cloud(result: MappingResult, voxel_m: float = 0.035, step: int = 6) -> tuple[np.ndarray, np.ndarray]:
    camera = result.visual_map.camera
    y, x = np.mgrid[0:camera.height:step, 0:camera.width:step]
    pixels = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    rays = camera.lift(pixels, np.ones(len(pixels), np.float32))
    points = []
    colors = []
    for keyframe, frame in zip(result.visual_map.keyframes, result.keyframe_inputs, strict=True):
        depth = frame.depth_m(camera)
        samples = depth[y, x].ravel()
        valid = camera.valid_depth(samples)
        points.append(transform_points(keyframe.world_from_camera, rays[valid] * samples[valid, None]))
        rgb = frame.color(camera)[y, x, ::-1].reshape(-1, 3)
        colors.append(rgb[valid])
    xyz = np.concatenate(points)
    rgb = np.concatenate(colors)
    indices = np.floor(xyz / voxel_m).astype(np.int32)
    _, labels, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    xyz = np.column_stack([np.bincount(labels, weights=axis) / counts for axis in xyz.T]).astype(np.float32)
    rgb = np.column_stack([np.bincount(labels, weights=channel) / counts for channel in rgb.T]).astype(np.uint8)
    return xyz, rgb


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    vertices = np.empty(len(xyz), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"], vertices["rgb"] = xyz, rgb
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)
