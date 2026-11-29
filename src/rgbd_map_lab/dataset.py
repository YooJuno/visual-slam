from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    depth_units_per_meter: float
    width: int
    height: int
    distortion: tuple[float, ...] = ()
    min_depth_m: float = 0.25
    max_depth_m: float = 6.0
    stereo_depth_uncertainty: float = 0.0

    def __post_init__(self) -> None:
        if min(self.fx, self.fy, self.depth_units_per_meter, self.width, self.height) <= 0:
            raise ValueError("Focal lengths, depth scale and image size must be positive")
        if (not 0 < self.min_depth_m < self.max_depth_m
                or not np.isfinite(self.max_depth_m)
                or not 0 <= self.stereo_depth_uncertainty < 1):
            raise ValueError("Invalid depth range or stereo uncertainty")

    def valid_depth(self, depth: np.ndarray) -> np.ndarray:
        values = np.asarray(depth)
        return (values >= self.min_depth_m) & (values <= self.max_depth_m)

    @classmethod
    def load(cls, path: Path) -> "Camera":
        return cls(**json.loads(path.read_text()))

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    @property
    def distortion_array(self) -> np.ndarray | None:
        return np.asarray(self.distortion, dtype=np.float64) if self.distortion else None

    def lift(self, pixels: np.ndarray, depths: np.ndarray) -> np.ndarray:
        if not len(pixels):
            return np.empty((0, 3), np.float32)
        if self.distortion:
            rays = cv2.undistortPoints(pixels, self.matrix, self.distortion_array).reshape(-1, 2)
        else:
            rays = (pixels - [self.cx, self.cy]) / [self.fx, self.fy]
        return np.column_stack((rays * depths[:, None], depths)).astype(np.float32)


@dataclass(frozen=True)
class Frame:
    timestamp: float
    rgb: Path
    depth: Path | None

    def color(self, camera: Camera) -> np.ndarray:
        image = cv2.imread(str(self.rgb), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (camera.height, camera.width):
            raise ValueError(f"Unreadable RGB image or wrong calibration dimensions: {self.rgb}")
        return image

    def depth_m(self, camera: Camera) -> np.ndarray | None:
        if self.depth is None:
            return None
        depth = cv2.imread(str(self.depth), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != (camera.height, camera.width) or depth.dtype != np.uint16:
            raise ValueError(f"Expected a registered 16-bit single-channel depth PNG: {self.depth}")
        return depth.astype(np.float32) / camera.depth_units_per_meter


def read_index(path: Path) -> list[tuple[float, str]]:
    rows = [line.split(maxsplit=1) for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    return sorted((float(timestamp), file) for timestamp, file in rows)


def associate(rgb_times: list[float], depth_times: list[float], max_delta: float) -> dict[int, int]:
    """Pair timestamps once each, taking the closest available pairs first."""
    depth = np.asarray(depth_times)
    possibilities = []
    for i, stamp in enumerate(rgb_times):
        start = np.searchsorted(depth, stamp - max_delta)
        stop = np.searchsorted(depth, stamp + max_delta, side="right")
        possibilities.extend((abs(stamp - depth[j]), i, j) for j in range(start, stop))
    pairs: dict[int, int] = {}
    used_depth: set[int] = set()
    for _, i, j in sorted(possibilities):
        if i not in pairs and j not in used_depth:
            pairs[i] = j
            used_depth.add(j)
    return pairs


def load_sequence(root: Path, max_delta: float = 0.02, require_depth: bool = True) -> list[Frame]:
    rgb = read_index(root / "rgb.txt")
    depth_index = root / "depth.txt"
    depth = read_index(depth_index) if depth_index.exists() else []
    pairs = associate([t for t, _ in rgb], [t for t, _ in depth], max_delta)
    frames = [Frame(t, root / color, root / depth[pairs[i]][1] if i in pairs else None)
              for i, (t, color) in enumerate(rgb) if not require_depth or i in pairs]
    if not frames:
        raise ValueError(f"No usable frames in {root}")
    return frames
