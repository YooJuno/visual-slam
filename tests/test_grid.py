from pathlib import Path

import cv2
import numpy as np

from rgbd_map_lab.dataset import Camera
from rgbd_map_lab.grid import Observation, estimate_ground, integrate, write_grid
from rgbd_map_lab.stereo import StereoDepth


def test_ground_fits_upward_plane_with_obstacles():
    rng = np.random.default_rng(40)
    z = rng.uniform(2, 12, 700)
    x = rng.uniform(-1, 1, len(z))
    y = 1.65 + z * 0.05 + rng.normal(0, 0.004, len(z))
    points = np.column_stack((x, y, z))
    wall = rng.uniform([-1, 0.23, 4], [1, 2, 4.04], (250, 3))
    ground = estimate_ground(np.vstack((points, wall)))
    assert ground is not None
    assert np.isclose(ground.camera_height, 1.65, atol=0.03)
    assert np.allclose(ground.up, [0, -0.9988, 0.0499], atol=0.01)


def test_grid_distinguishes_occupied_free_and_unknown(tmp_path: Path):
    observation = Observation(np.array([0., 0.]), np.array([[3., 0.]]), np.array([[3., 2.]]))
    grid = integrate([observation, observation], resolution=1.0)
    assert grid.cells[1, 3] == 0
    assert grid.cells[3, 4] == 100
    assert grid.cells[3, 3] == -1
    summary = write_grid(tmp_path, grid, np.array([[0., 0.], [3., 0.]]), {})
    assert summary["occupied_cells"] == 1
    assert summary["free_cells"] == 4
    pixels = cv2.imread(str(tmp_path / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(pixels)) == {0, 205, 254}
    assert pixels[len(pixels) - 1 - 3, 4] == 0
    assert "origin: [-1, -1, 0.0]" in (tmp_path / "occupancy.yaml").read_text()


def test_rectified_stereo_recovers_metric_depth():
    camera = Camera(300.0, 300.0, 160.0, 120.0, 1000.0, 320, 240, min_depth_m=0.7, max_depth_m=25)
    left = np.random.default_rng(5).integers(0, 256, (240, 320), dtype=np.uint8)
    right = cv2.warpAffine(left, np.float32([[1, 0, -8], [0, 1, 0]]), (320, 240))
    measured = StereoDepth(camera, 0.12).estimate(left, right)[30:-30, 80:-80]
    assert (measured > 0).mean() > 0.90
    assert np.isclose(np.median(measured[measured > 0]), 4500, atol=50)
