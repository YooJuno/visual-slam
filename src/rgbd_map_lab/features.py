from dataclasses import dataclass, field

import cv2
import numpy as np

from .dataset import Camera
from .geometry import inverse, pose


# Fixed ORB bit groups form a visual-word index without a trained vocabulary.
_WORD_BITS = np.random.default_rng(17).permutation(256)[:96].reshape(12, 8)
_WORD_OFFSETS = np.arange(len(_WORD_BITS)) * 256
ORB_SIGNATURE_SIZE = len(_WORD_BITS) * 256


def orb_signature(descriptors: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(descriptors, axis=1)[:, _WORD_BITS]
    words = (bits @ (1 << np.arange(8))) + _WORD_OFFSETS
    return np.sqrt(np.bincount(words.ravel(), minlength=ORB_SIGNATURE_SIZE)).astype(np.float32)


def weight_signatures(signatures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frequency = np.count_nonzero(signatures, axis=0)
    weights = np.log1p(len(signatures) / (1 + frequency)).astype(np.float32)
    weighted = signatures * weights
    lengths = np.linalg.norm(weighted, axis=1, keepdims=True)
    return weighted / np.maximum(lengths, 1e-6), weights


@dataclass
class Features:
    pixels: np.ndarray
    descriptors: np.ndarray
    depth: np.ndarray

    def landmarks(self, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
        valid = np.isfinite(self.depth)
        return camera.lift(self.pixels[valid], self.depth[valid]), self.descriptors[valid]


class FeatureExtractor:
    def __init__(self, count: int = 1500, clahe: bool = False, camera: Camera | None = None):
        self.detector = cv2.ORB_create(nfeatures=count, fastThreshold=12)
        self.equalizer = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) if clahe else None
        self.camera = camera

    def grayscale(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.equalizer.apply(gray) if self.equalizer is not None else gray

    def extract(self, image: np.ndarray, depth: np.ndarray | None) -> Features:
        gray = image if image.ndim == 2 else self.grayscale(image)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        pixels = np.asarray([p.pt for p in keypoints], np.float32).reshape(-1, 2)
        values = np.full(len(pixels), np.nan, dtype=np.float32)
        if depth is not None and len(pixels):
            x, y = np.rint(pixels).astype(int).T
            z = depth[y, x]
            valid = self.camera.valid_depth(z) if self.camera else (z >= 0.25) & (z <= 6.0)
            # Mixed foreground/background depths near an edge are unreliable landmarks.
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = depth[np.clip(y + dy, 0, depth.shape[0] - 1),
                                 np.clip(x + dx, 0, depth.shape[1] - 1)]
                valid &= (neighbor == 0) | (np.abs(neighbor - z) < 0.08 + 0.03 * z)
            values[valid] = z[valid]
        if descriptors is None:
            descriptors = np.empty((0, 32), np.uint8)
        return Features(pixels, descriptors, values)


@dataclass(frozen=True)
class Match:
    ref_from_query: np.ndarray
    inliers: int
    ratio: float
    reprojection_px: float
    inlier_pixels: np.ndarray | None = field(default=None, repr=False, compare=False)
    inlier_reference_points: np.ndarray | None = field(default=None, repr=False, compare=False)


class PoseMatcher:
    def __init__(self, camera: Camera, *, record_inlier_pixels: bool = False):
        self.camera = camera
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.record_inlier_pixels = record_inlier_pixels

    def estimate(self, points: np.ndarray, descriptors: np.ndarray, query: Features,
                 min_inliers: int = 16, min_ratio: float = 0.24, require_spread: float = 0.008) -> Match | None:
        if len(points) < min_inliers or len(query.descriptors) < min_inliers:
            return None
        pairs = self.matcher.knnMatch(query.descriptors, descriptors, k=2)
        candidates = sorted((pair[0] for pair in pairs if len(pair) == 2
                             and pair[0].distance < 72 and pair[0].distance < 0.78 * pair[1].distance),
                            key=lambda match: match.distance)
        unique = {}
        for match in candidates:
            unique.setdefault(match.trainIdx, match.queryIdx)
        if len(unique) < min_inliers:
            return None
        object_points = points[list(unique)]
        image_indices = np.asarray(list(unique.values()))
        return self.solve(object_points, query.pixels[image_indices], query.depth[image_indices],
                          min_inliers, min_ratio, require_spread)

    def solve(self, object_points: np.ndarray, pixels: np.ndarray, depth: np.ndarray,
              min_inliers: int, min_ratio: float, require_spread: float) -> Match | None:
        if len(object_points) < min_inliers:
            return None
        ok, rvec, tvec, indices = cv2.solvePnPRansac(
            object_points, pixels, self.camera.matrix, self.camera.distortion_array,
            iterationsCount=120, reprojectionError=2.8, confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or indices is None:
            return None
        inliers = indices.ravel()
        rotation = cv2.Rodrigues(rvec)[0]
        predicted = object_points[inliers] @ rotation[2] + tvec[2, 0]
        measured = depth[inliers]
        tolerance = 0.10 + 0.04 * measured + self.camera.stereo_depth_uncertainty * measured ** 2
        depth_ok = np.isnan(measured) | (np.abs(predicted - measured) <= tolerance)
        inliers = inliers[depth_ok & (predicted > 0)]
        ratio = len(inliers) / len(object_points)
        if len(inliers) < min_inliers or ratio < min_ratio:
            return None
        accepted_pixels = pixels[inliers]
        area = cv2.contourArea(cv2.convexHull(accepted_pixels))
        if area < require_spread * self.camera.width * self.camera.height:
            return None
        accepted_points = object_points[inliers]
        rvec, tvec = cv2.solvePnPRefineLM(accepted_points, accepted_pixels, self.camera.matrix,
                                         self.camera.distortion_array, rvec, tvec)
        projected, _ = cv2.projectPoints(accepted_points, rvec, tvec, self.camera.matrix,
                                         self.camera.distortion_array)
        residuals = np.linalg.norm(projected.reshape(-1, 2) - accepted_pixels, axis=1)
        return Match(inverse(pose(cv2.Rodrigues(rvec)[0], tvec)), len(inliers), ratio,
                     float(np.median(residuals)), accepted_pixels if self.record_inlier_pixels else None,
                     accepted_points if self.record_inlier_pixels else None)

    def optical_flow(self, reference: np.ndarray, image: np.ndarray, features: Features,
                     depth: np.ndarray | None) -> Match | None:
        usable = np.isfinite(features.depth)
        points = features.pixels[usable]
        if len(points) < 24:
            return None
        target, forward, _ = cv2.calcOpticalFlowPyrLK(reference, image, points, None, winSize=(25, 25), maxLevel=3)
        if target is None:
            return None
        back, backward, _ = cv2.calcOpticalFlowPyrLK(image, reference, target, None, winSize=(25, 25), maxLevel=3)
        if back is None:
            return None
        target = target.reshape(-1, 2)
        width, height = self.camera.width, self.camera.height
        keep = (forward.ravel() != 0) & (backward.ravel() != 0)
        keep &= np.linalg.norm(back.reshape(-1, 2) - points, axis=1) <= 1.2
        keep &= ((target[:, 0] >= 1) & (target[:, 0] < width - 1)
                 & (target[:, 1] >= 1) & (target[:, 1] < height - 1))
        target = target[keep]
        if len(target) < 24:
            return None
        depths = np.full(len(target), np.nan, np.float32)
        if depth is not None:
            x, y = np.rint(target).astype(int).T
            sampled = depth[y, x]
            valid = self.camera.valid_depth(sampled)
            depths[valid] = sampled[valid]
        landmarks = self.camera.lift(points[keep], features.depth[usable][keep])
        return self.solve(landmarks, target, depths, min_inliers=24, min_ratio=0.34, require_spread=0.016)
