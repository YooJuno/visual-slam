from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .dataset import Camera, Frame
from .features import FeatureExtractor
from .geometry import inverse, pose, rigid_alignment, rotation_degrees
from .mapping import MappingResult
from .map_data import VisualMap
from .relocalization import Localization, Localizer


@dataclass
class QueryResult:
    frame: Frame
    localization: Localization | None
    latency_ms: float
    truth_in_map: np.ndarray | None = None
    translation_error_m: float | None = None
    rotation_error_deg: float | None = None


def run_queries(frames: list[Frame], visual_map: VisualMap, camera: Camera, candidates: int,
                features: int, use_depth: bool = True, early_stop: bool = True,
                clahe: bool = False, *, landmark_retrieval: bool = False) -> tuple[list[QueryResult], float]:
    started = perf_counter()
    localizer = Localizer(visual_map, query_camera=camera, landmark_retrieval=landmark_retrieval)
    index_ms = (perf_counter() - started) * 1000
    extractor = FeatureExtractor(features, clahe, camera)
    results = []
    for frame in frames:
        image = frame.color(camera)
        depth = frame.depth_m(camera) if use_depth else None
        started = perf_counter()
        localization = localizer.locate(extractor.extract(image, depth), candidates, early_stop)
        results.append(QueryResult(frame, localization, (perf_counter() - started) * 1000))
    return results, index_ms


class GroundTruth:
    def __init__(self, path: Path):
        data = np.loadtxt(path, comments="#", ndmin=2)
        data = data[np.argsort(data[:, 0])]
        _, unique = np.unique(data[:, 0], return_index=True)
        data = data[unique]
        self.timestamps = data[:, 0]
        self.xyz = data[:, 1:4]
        self.orientations = Slerp(self.timestamps, Rotation.from_quat(data[:, 4:8]))

    def at(self, timestamp: float, max_delta: float = 0.035) -> np.ndarray | None:
        index = int(np.searchsorted(self.timestamps, timestamp))
        if index < len(self.timestamps) and abs(self.timestamps[index] - timestamp) <= 1e-6:
            return pose(self.orientations(self.timestamps[index]).as_matrix(), self.xyz[index])
        if index == 0 or index == len(self.timestamps):
            return None
        a, b = self.timestamps[index - 1:index + 1]
        if min(timestamp - a, b - timestamp) > max_delta or b - a > 2 * max_delta:
            return None
        alpha = (timestamp - a) / (b - a)
        translation = (1 - alpha) * self.xyz[index - 1] + alpha * self.xyz[index]
        return pose(self.orientations(timestamp).as_matrix(), translation)


def evaluate(mapping: MappingResult, runs: dict[str, list[QueryResult]], truth: GroundTruth | None,
             query_truth: GroundTruth | None) -> tuple[dict, np.ndarray | None]:
    summary: dict = {"mapping": {"frames": len(mapping.odometry),
                                "tracked": sum(row.world_from_camera is not None for row in mapping.odometry),
                                "keyframes": len(mapping.visual_map.keyframes),
                                "graph": mapping.refinement}}
    world_from_map = None
    if truth is not None:
        paired = [(row.world_from_camera, gt) for row in mapping.odometry
                  if row.world_from_camera is not None and (gt := truth.at(row.frame.timestamp)) is not None]
        if len(paired) >= 3:
            est, gt = (np.stack(items) for items in zip(*paired, strict=True))
            points = est[:, :3, 3]
            if np.linalg.matrix_rank(points - points.mean(axis=0)) >= 2:
                world_from_map = rigid_alignment(points, gt[:, :3, 3])
                delta = (world_from_map @ est)[:, :3, 3] - gt[:, :3, 3]
                summary["mapping"]["ape_rmse_m"] = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
                summary["mapping"]["ground_truth_pairs"] = len(paired)
                raw = np.stack([row.world_from_camera[:3, 3] for row in mapping.raw_odometry
                                if row.world_from_camera is not None and truth.at(row.frame.timestamp) is not None])
                if np.linalg.matrix_rank(raw - raw.mean(axis=0)) >= 2:
                    raw_alignment = rigid_alignment(raw, gt[:, :3, 3])
                    raw_error = raw @ raw_alignment[:3, :3].T + raw_alignment[:3, 3] - gt[:, :3, 3]
                    summary["mapping"]["raw_ape_rmse_m"] = float(np.sqrt(np.mean(np.sum(raw_error ** 2, axis=1))))

    summary["query"] = {}
    for label, results in runs.items():
        for result in results:
            if world_from_map is None or query_truth is None or (gt := query_truth.at(result.frame.timestamp)) is None:
                continue
            result.truth_in_map = inverse(world_from_map) @ gt
            if result.localization is not None:
                error = inverse(result.truth_in_map) @ result.localization.world_from_camera
                result.translation_error_m = float(np.linalg.norm(error[:3, 3]))
                result.rotation_error_deg = rotation_degrees(error)
        estimated = [result for result in results if result.localization is not None]
        scored = [result for result in results if result.translation_error_m is not None]
        timing = [result.latency_ms for result in results]
        query_summary: dict = {"frames": len(results), "localized": len(estimated),
                               "median_ms": float(np.median(timing)), "p95_ms": float(np.percentile(timing, 95))}
        if world_from_map is not None and query_truth is not None:
            query_summary["ground_truth_frames"] = sum(r.truth_in_map is not None for r in results)
            query_summary["within_10cm_10deg"] = sum(r.translation_error_m <= 0.10 and r.rotation_error_deg <= 10
                                                      for r in scored)
        if scored:
            metres = [r.translation_error_m for r in scored]
            query_summary["translation_median_m"] = float(np.median(metres))
            query_summary["translation_rmse_m"] = float(np.sqrt(np.mean(np.square(metres))))
            query_summary["rotation_median_deg"] = float(np.median([r.rotation_error_deg for r in scored]))
        summary["query"][label] = query_summary
    return summary, world_from_map
