from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rgbd_map_lab.dataset import Camera, Frame, associate
from rgbd_map_lab.evaluation import GroundTruth, QueryResult, evaluate
from rgbd_map_lab.features import FeatureExtractor, Match, PoseMatcher, orb_signature
from rgbd_map_lab.geometry import inverse, pose, rigid_alignment, transform_points
from rgbd_map_lab.map_data import Keyframe, VisualMap
from rgbd_map_lab.mapping import MappingResult, Odometry, build_cloud, build_map
from rgbd_map_lab.pose_graph import Edge, collect_edges, describe_loops, optimize, propagate_corrections
from rgbd_map_lab.relocalization import Localization, Localizer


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


def test_global_loop_can_find_a_revisit_outside_the_odometry_search_radius():
    camera = Camera(300, 300, 160, 120, 1000, 320, 240)
    rng = np.random.default_rng(22)
    image = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    y, x = np.indices(image.shape)
    depth = (1 + (x + y * y / 160) / 1000).astype(np.float32)
    observed = FeatureExtractor(500).extract(image, depth)
    points, descriptors = observed.landmarks(camera)
    timestamps = np.array([0.0, 80.0])
    poses = np.stack([np.eye(4), pose(np.eye(3), np.array([80, 0, 0]))])
    keys = [Keyframe(stamp, transform, points, descriptors)
            for stamp, transform in zip(timestamps, poses, strict=True)]
    model = VisualMap(camera, keys)
    assert collect_edges(model, [observed, observed], "off")[1]["loop_edges"] == 0
    edges, stats = collect_edges(model, [observed, observed], "global")
    assert stats["loop_edges"] == 1
    records = describe_loops(edges, timestamps, poses, np.stack([np.eye(4), np.eye(4)]))
    assert records[0]["raw_translation_residual_m"] > 79
    assert records[0]["optimized_translation_residual_m"] < 1e-3


def test_anchored_graph_initialization_recovers_relative_rotations_and_translations():
    angles = [18, 45, -20, 35]
    coordinates = [[5, 1, 2], [7, -1, 1], [4, -2, 1], [5, 1, 3]]
    expected = np.stack([pose(Rotation.from_euler("y", angle, degrees=True).as_matrix(), np.array(xyz))
                         for angle, xyz in zip(angles, coordinates, strict=True)])
    initial = np.repeat(expected[:1], len(expected), axis=0)
    links = [(0, 1), (1, 2), (2, 3), (0, 3)]
    edges = [Edge(i, j, inverse(expected[i]) @ expected[j], 1.0) for i, j in links]
    optimized, stats = optimize(initial, edges, initialize=True)
    assert stats["applied"]
    assert np.allclose(optimized, expected, atol=1e-6)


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
    assert np.array_equal(saved.retrieval_signatures[0], orb_signature(query.descriptors))
    location = Localizer(saved).locate(query)
    assert location is not None
    assert np.allclose(location.world_from_camera, np.eye(4), atol=1e-3)
    blank = FeatureExtractor().extract(np.zeros_like(image), None)
    assert Localizer(saved).locate(blank) is None


def test_saved_image_index_ranks_places_independently_of_landmark_coverage(tmp_path: Path):
    camera = Camera(300, 300, 160, 120, 1000, 320, 240)
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    depth = np.full(image.shape, 1.5, np.float32)
    observed = FeatureExtractor(500).extract(image, depth)
    points, descriptors = observed.landmarks(camera)
    shifted = pose(np.eye(3), np.array([4, 0, 0]))
    keys = [Keyframe(1, shifted, points, descriptors), Keyframe(2, np.eye(4), points, descriptors)]
    other = FeatureExtractor(500).extract(np.roll(image, 43, axis=1), None)
    signatures = np.stack([orb_signature(other.descriptors), orb_signature(descriptors)])
    original = VisualMap(camera, keys, signatures)
    original.save(tmp_path / "indexed")
    indexed = VisualMap.load(tmp_path / "indexed")
    assert Localizer(indexed).locate(observed, candidates=1).keyframe_index == 1
    assert Localizer(indexed, landmark_retrieval=True).locate(observed, candidates=1).keyframe_index == 0
    assert np.array_equal(indexed.retrieval_signatures, signatures)

    VisualMap(camera, keys).save(tmp_path / "legacy")
    legacy = VisualMap.load(tmp_path / "legacy")
    assert legacy.retrieval_signatures is None
    assert Localizer(legacy).locate(observed, candidates=1).keyframe_index == 0


def test_optical_flow_recovers_known_lateral_motion():
    camera = Camera(300.0, 300.0, 160.0, 120.0, 1000.0, 320, 240)
    rng = np.random.default_rng(3)
    reference = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    moved = cv2.warpAffine(reference, np.float32([[1, 0, 6], [0, 1, 0]]), (320, 240))
    depth = np.full((240, 320), 1.5, np.float32)
    features = FeatureExtractor().extract(reference, depth)
    estimate = PoseMatcher(camera).optical_flow(reference, moved, features, depth)
    assert estimate is not None
    assert np.allclose(estimate.ref_from_query[:3, 3], [-0.03, 0, 0], atol=0.003)


def test_independent_query_is_scored_in_mapping_reference_frame(tmp_path: Path):
    camera = Camera(300.0, 300.0, 160.0, 120.0, 1000.0, 320, 240)
    trajectory = [np.array(p) for p in ([0., 0., 0.], [1., 0., 0.], [0., 1., 0.])]
    map_truth_path = tmp_path / "map-truth.txt"
    map_truth_path.write_text("1 5 3 2 0 0 0 1\n2 6 3 2 0 0 0 1\n3 5 4 2 0 0 0 1\n")
    query_truth_path = tmp_path / "query-truth.txt"
    query_truth_path.write_text("10 5 3 2 0 0 0 1\n11 6 3 2 0 0 0 1\n")
    odometry = [Odometry(Frame(i, Path("map.png"), None), pose(np.eye(3), point), 0)
                for i, point in enumerate(trajectory, 1)]
    model = MappingResult(VisualMap(camera, []), odometry, [], odometry, {})
    location = Localization(pose(np.eye(3), np.array([0.02, 0, 0])), 0, Match(np.eye(4), 50, 0.8, 0.5))
    result = QueryResult(Frame(10, Path("other-recording.png"), None), location, 2)
    stats, _ = evaluate(model, {"independent": [result]}, GroundTruth(map_truth_path), GroundTruth(query_truth_path))
    assert stats["query"]["independent"]["within_10cm_10deg"] == 1
    assert np.isclose(result.translation_error_m, 0.02)
