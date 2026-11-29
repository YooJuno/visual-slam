from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .dataset import Camera
from .geometry import transform_points
from .mapping import MappingResult


OPTICAL_UP = np.array([0.0, -1.0, 0.0])


@dataclass(frozen=True)
class GroundPlane:
    up: np.ndarray
    camera_height: float


@dataclass(frozen=True)
class GridOptions:
    resolution: float = 0.25
    max_range: float = 25.0
    min_obstacle_height: float = 0.27
    max_obstacle_height: float = 2.2
    camera_height: float | None = None

    def __post_init__(self) -> None:
        values = [self.resolution, self.max_range, self.min_obstacle_height, self.max_obstacle_height]
        if not np.isfinite(values).all() or min(values) <= 0 or self.min_obstacle_height >= self.max_obstacle_height:
            raise ValueError("Expected positive grid sizes and increasing obstacle heights")
        if self.camera_height is not None and (not np.isfinite(self.camera_height) or self.camera_height <= 0):
            raise ValueError("Camera height must be positive")


@dataclass(frozen=True)
class Observation:
    origin: np.ndarray
    ground: np.ndarray
    obstacles: np.ndarray


@dataclass(frozen=True)
class OccupancyGrid:
    cells: np.ndarray
    origin: np.ndarray
    resolution: float


def sample_depth(camera: Camera, depth: np.ndarray, step: int = 7) -> np.ndarray:
    y, x = np.mgrid[0:camera.height:step, 0:camera.width:step]
    z = depth[y, x]
    valid = camera.valid_depth(z)
    return camera.lift(np.column_stack((x[valid], y[valid])).astype(np.float32), z[valid])


def estimate_ground(points: np.ndarray, expected_height: float | None = None) -> GroundPlane | None:
    """Fit a near ground plane under the camera with an optical-up orientation prior."""
    x, y, z = points.T
    candidates = points[(z > 1.2) & (z < 14.0) & (y > 0.22) & (np.abs(x) < 0.44 * z)]
    if len(candidates) < 60:
        return None
    rng = np.random.default_rng(29)
    if len(candidates) > 1300:
        candidates = candidates[rng.choice(len(candidates), 1300, replace=False)]
    triples = candidates[rng.integers(len(candidates), size=(160, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(lengths[:, None], 1e-6)
    normals[normals[:, 1] > 0] *= -1
    heights = -np.sum(triples[:, 0] * normals, axis=1)
    keep = (lengths > 0.02) & (-normals[:, 1] > np.cos(np.deg2rad(20)))
    keep &= (heights > 0.30) & (heights < 3.8)
    if expected_height is not None:
        keep &= np.abs(heights - expected_height) <= 0.45
    if not keep.any():
        return None
    normals, heights = normals[keep], heights[keep]
    inliers = np.abs(candidates @ normals.T + heights) < (0.07 + 0.008 * candidates[:, 2:3])
    best = int(np.argmax(inliers.sum(axis=0)))
    ground = candidates[inliers[:, best]]
    if len(ground) < max(45, int(0.15 * len(candidates))):
        return None
    center = ground.mean(axis=0)
    _, spread, basis = np.linalg.svd(ground - center, full_matrices=False)
    normal = basis[-1]
    if normal[1] > 0:
        normal = -normal
    height = float(-normal @ center)
    if (spread[1] < 1.5 or -normal[1] < np.cos(np.deg2rad(20)) or not 0.30 < height < 3.8
            or (expected_height is not None and abs(height - expected_height) > 0.45)):
        return None
    return GroundPlane(normal, height)


def integrate(observations: list[Observation], resolution: float) -> OccupancyGrid:
    if not observations:
        raise ValueError("No ground or obstacle observations are available for the grid")
    areas = np.concatenate([np.vstack((r.origin, r.ground, r.obstacles)) for r in observations])
    offset = np.floor(areas.min(axis=0) / resolution).astype(np.int64) - 1
    width, height = np.floor(areas.max(axis=0) / resolution).astype(np.int64) - offset + 2
    if width * height > 4_000_000:
        raise ValueError("Occupancy grid is too large. Increase the grid resolution or limit mapping range.")

    def index(points):
        return (np.floor(points / resolution).astype(np.int64) - offset).astype(np.int32)

    misses = np.zeros((height, width), np.int32)
    hits = np.zeros_like(misses)
    for row in observations:
        free = np.zeros((height, width), np.uint8)
        origin = tuple(index(row.origin))
        for endpoint in np.unique(index(row.ground), axis=0):
            cv2.line(free, origin, tuple(endpoint), 1, lineType=cv2.LINE_8)
        occupied = np.unique(index(row.obstacles), axis=0)
        x, y = occupied.T
        free[y, x] = 0
        hits[y, x] += 1
        misses += free
    evidence = 3 * hits - misses
    cells = np.full((height, width), -1, np.int8)
    cells[evidence <= -2] = 0
    cells[(hits >= 2) & (evidence >= 2)] = 100
    return OccupancyGrid(cells, offset * resolution, resolution)


def build_grid(mapping: MappingResult, options: GridOptions) -> tuple[OccupancyGrid, np.ndarray, dict]:
    camera = mapping.visual_map.camera
    first = mapping.keyframe_inputs[0]
    initial_points = sample_depth(camera, first.depth_m(camera))
    if options.camera_height is None:
        ground = estimate_ground(initial_points)
        if ground is None:
            raise ValueError("Could not fit a ground plane in the first tracked frame. Supply --grid-camera-height.")
    else:
        ground = GroundPlane(OPTICAL_UP, options.camera_height)
    up = ground.up
    forward = np.array([0.0, 0.0, 1.0]) - up * up[2]
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    world_from_grid = np.eye(4)
    world_from_grid[:3, :3] = np.column_stack((forward, left, up))
    world_from_grid[:3, 3] = -up * ground.camera_height
    basis = world_from_grid[:3, :2]
    observations = []
    fitted = 0
    for key, frame in zip(mapping.visual_map.keyframes, mapping.keyframe_inputs, strict=True):
        points = sample_depth(camera, frame.depth_m(camera))
        if not len(points):
            continue
        in_map = transform_points(key.world_from_camera, points)
        origin_world = key.world_from_camera[:3, 3]
        relative_xy = (in_map - origin_world) @ basis
        nearby = np.linalg.norm(relative_xy, axis=1) <= options.max_range
        local_ground = estimate_ground(points, ground.camera_height) if options.camera_height is None else None
        if local_ground is not None:
            elevation = points @ local_ground.up + local_ground.camera_height
            fitted += 1
        else:
            elevation = (in_map - world_from_grid[:3, 3]) @ up
        floor = nearby & (elevation >= -0.19) & (elevation < options.min_obstacle_height)
        obstacles = nearby & (elevation >= options.min_obstacle_height) & (elevation <= options.max_obstacle_height)
        if not (floor.any() or obstacles.any()):
            continue
        xy = in_map @ basis
        observations.append(Observation(origin_world @ basis, xy[floor], xy[obstacles]))
    grid = integrate(observations, options.resolution)
    trajectory = np.stack([k.world_from_camera[:3, 3] @ basis for k in mapping.visual_map.keyframes])
    metadata = {"frame": "grid", "optical_map_from_grid": world_from_grid.tolist(),
                "camera_height_m": ground.camera_height, "ground_fit_keyframes": fitted,
                "integrated_keyframes": len(observations), "max_range_m": options.max_range,
                "obstacle_height_m": [options.min_obstacle_height, options.max_obstacle_height]}
    return grid, trajectory, metadata


def write_grid(directory: Path, grid: OccupancyGrid, trajectory: np.ndarray, metadata: dict) -> dict:
    """Write Nav2 MapServer raster + metadata and a separate annotated PNG."""
    png = np.full(grid.cells.shape, 205, np.uint8)
    png[grid.cells == 0] = 254
    png[grid.cells == 100] = 0
    raster = np.flipud(png)
    if not cv2.imwrite(str(directory / "occupancy.pgm"), raster):
        raise OSError("Could not write occupancy.pgm")
    (directory / "occupancy.yaml").write_text(
        f"image: occupancy.pgm\nmode: trinary\nresolution: {grid.resolution:.9g}\n"
        f"origin: [{grid.origin[0]:.9g}, {grid.origin[1]:.9g}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    color = cv2.cvtColor(raster, cv2.COLOR_GRAY2BGR)
    cells_xy = np.floor((trajectory - grid.origin) / grid.resolution).astype(np.int32)
    cells_xy[:, 1] = len(raster) - 1 - cells_xy[:, 1]
    if len(cells_xy) > 1:
        cv2.polylines(color, [cells_xy], False, (148, 87, 0), 2, cv2.LINE_AA)
    cv2.circle(color, tuple(cells_xy[0]), 4, (88, 127, 0), -1, cv2.LINE_AA)
    cv2.circle(color, tuple(cells_xy[-1]), 4, (24, 67, 192), -1, cv2.LINE_AA)
    if not cv2.imwrite(str(directory / "occupancy-preview.png"), color):
        raise OSError("Could not write occupancy-preview.png")
    summary = {**metadata, "resolution_m": grid.resolution, "origin_xy_m": grid.origin.tolist(),
               "width_cells": grid.cells.shape[1], "height_cells": grid.cells.shape[0],
               "unknown_cells": int(np.count_nonzero(grid.cells == -1)),
               "free_cells": int(np.count_nonzero(grid.cells == 0)),
               "occupied_cells": int(np.count_nonzero(grid.cells == 100))}
    (directory / "occupancy.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
