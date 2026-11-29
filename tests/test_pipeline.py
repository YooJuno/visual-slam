from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rgbd_map_lab.dataset import Camera, Frame, associate
from rgbd_map_lab.evaluation import GroundTruth
from rgbd_map_lab.features import FeatureExtractor
from rgbd_map_lab.geometry import inverse, pose, rigid_alignment, transform_points
from rgbd_map_lab.map_data import VisualMap
from rgbd_map_lab.mapping import build_cloud, build_map
from rgbd_map_lab.pose_graph import Edge, optimize, propagate_corrections
from rgbd_map_lab.relocalization import Localizer


def test_timestamp_association_uses_each_sample_once():
    assert associate([0.0, 0.029, 0.040, 0.10], [0.01, 0.041, 0.088], 0.015) == {0: 0, 2: 1, 3: 2}
    assert associate([0.0], [0.02], 0.02) == {0: 0}


def test_exact_sparse_ground_truth_samples_are_valid(tmp_path: Path):
    trajectory = tmp_path / "groundtruth.txt"
    trajectory.write_text("0.0 0 0 0 0 0 0 1\n0.1 0 0 1 0 0 0 1\n0.2 0 0 2 0 0 0 1\n")
    ground_truth = GroundTruth(trajectory)
    assert np.allclose(ground_truth.at(0.0), np.eye(4))
    assert ground_truth.at(0.1)[2, 3] == 1
    assert ground_truth.at(0.05) is None


def test_alignment_preserves_metric_scale():
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 1]])
    transform = pose(Rotation.from_euler("zyx", [20, 3, 6], degrees=True).as_matrix(), np.array([0.5, 2, -1]))
    assert np.allclose(rigid_alignment(points, transform_points(transform, points)), transform)
    assert np.allclose(inverse(transform) @ transform, np.eye(4))


def test_relative_graph_moves_drifted_keyframes_toward_loop():
    initial = np.stack([pose(np.eye(3), np.array([x, 0, 0])) for x in (0, 1.1, 2.2)])
    unit = pose(np.eye(3), np.array([1.1, 0, 0]))
    closing = pose(np.eye(3), np.array([2.0, 0, 0]))
    refined, stats = optimize(initial, [Edge(0, 1, unit, 1), Edge(1, 2, unit, 1), Edge(0, 2, closing, 2)])
    assert stats["applied"]
    assert np.allclose(refined[0], np.eye(4))
    assert abs(refined[2, 0, 3] - 2) < abs(initial[2, 0, 3] - 2)
    times = np.arange(3, dtype=float)
    assert np.allclose(propagate_corrections(times, initial, times, initial, refined), refined)


def test_rgbd_map_roundtrip_and_independent_pose(tmp_path: Path):
    camera = Camera(300, 300, 160, 120, 1000, 320, 240)
    random = np.random.default_rng(42)
    image = random.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    y, x = np.indices((240, 320))
    depth = (1000 + x + y * y // 160).astype(np.uint16)
    rgb_path, depth_path = tmp_path / "rgb.png", tmp_path / "depth.png"
    cv2.imwrite(str(rgb_path), image)
    cv2.imwrite(str(depth_path), depth)
    mapping = build_map([Frame(1.0, rgb_path, depth_path)], camera)
    mapping.visual_map.save(tmp_path / "saved")
    saved = VisualMap.load(tmp_path / "saved")
    assert len(saved.keyframes) == 1
    assert len(build_cloud(mapping)[0]) > 0
    query = FeatureExtractor().extract(image, None)
    location = Localizer(saved).locate(query)
    assert location is not None
    assert np.allclose(location.world_from_camera, np.eye(4), atol=1e-3)
    blank = FeatureExtractor().extract(np.zeros_like(image), None)
    assert Localizer(saved).locate(blank) is None
