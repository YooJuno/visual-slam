from dataclasses import dataclass

import numpy as np

from .dataset import Camera
from .features import Features, Match, PoseMatcher, orb_signature
from .map_data import VisualMap


@dataclass(frozen=True)
class Localization:
    world_from_camera: np.ndarray
    keyframe_index: int
    match: Match


class Localizer:
    def __init__(self, visual_map: VisualMap, query_camera: Camera | None = None, *,
                 landmark_retrieval: bool = False):
        self.visual_map = visual_map
        self.matcher = PoseMatcher(query_camera or visual_map.camera)
        vectors = visual_map.retrieval_signatures
        if landmark_retrieval or vectors is None:
            vectors = np.stack([orb_signature(k.descriptors) for k in visual_map.keyframes])
        frequency = np.count_nonzero(vectors, axis=0)
        self.weights = np.log1p(len(vectors) / (1 + frequency)).astype(np.float32)
        vectors = vectors * self.weights
        self.vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)

    def locate(self, query: Features, candidates: int = 16, early_stop: bool = True) -> Localization | None:
        if len(query.descriptors) < 22:
            return None
        scores = self.vectors @ (orb_signature(query.descriptors) * self.weights)
        limit = candidates or len(scores)
        ranked = np.argsort(-scores, kind="stable")[:limit]
        best = None
        best_score = 0.0
        for rank, i in enumerate(ranked, 1):
            keyframe = self.visual_map.keyframes[i]
            match = self.matcher.estimate(keyframe.points, keyframe.descriptors, query,
                                          min_inliers=22, min_ratio=0.30, require_spread=0.015)
            if match is not None:
                score = match.inliers / (1.0 + match.reprojection_px)
                if score > best_score:
                    best = Localization(keyframe.world_from_camera @ match.ref_from_query, int(i), match)
                    best_score = score
            if candidates and early_stop and best is not None:
                geometry = best.match
                strong = geometry.inliers >= 90 and geometry.ratio >= 0.60 and geometry.reprojection_px <= 1.4
                sufficient = geometry.inliers >= 34 and geometry.ratio >= 0.42 and geometry.reprojection_px <= 1.9
                if strong or (rank >= 6 and sufficient):
                    break
        return best
