from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp

from .features import Features, PoseMatcher
from .geometry import inverse, rotation_degrees
from .map_data import VisualMap
from .relocalization import signature


@dataclass(frozen=True)
class Edge:
    reference: int
    query: int
    reference_from_query: np.ndarray
    weight: float


def collect_edges(model: VisualMap, observations: list[Features]) -> tuple[list[Edge], dict]:
    keys = model.keyframes
    matcher = PoseMatcher(model.camera)
    poses = np.stack([key.world_from_camera for key in keys])
    timestamps = np.array([key.timestamp for key in keys])
    code = np.stack([signature(key.descriptors) for key in keys])
    code /= np.maximum(np.linalg.norm(code, axis=1, keepdims=True), 1e-6)
    edges = []
    local, loops = 0, 0
    for j in range(1, len(keys)):
        recent = range(max(0, j - 3), j)
        for i in recent:
            relative = inverse(poses[i]) @ poses[j]
            match = matcher.estimate(keys[i].points, keys[i].descriptors, observations[j], min_inliers=27)
            if match is not None:
                consistency = inverse(relative) @ match.ref_from_query
                if np.linalg.norm(consistency[:3, 3]) <= 0.18 and rotation_degrees(consistency) <= 10.0:
                    weight = float(np.clip(np.sqrt(match.inliers / 70), 0.6, 2.0))
                    edges.append(Edge(i, j, match.ref_from_query, weight))
                    local += 1
                    continue
            if i == j - 1:
                edges.append(Edge(i, j, relative, 0.55))

        if j < 5:
            continue
        earlier = np.arange(j - 3)
        nearby = np.linalg.norm(poses[earlier, :3, 3] - poses[j, :3, 3], axis=1) < 1.15
        earlier = earlier[nearby & (timestamps[j] - timestamps[earlier] >= 2.8)]
        ranking = earlier[np.argsort(-(code[earlier] @ code[j]))[:7]]
        accepted = []
        for i in ranking:
            if any(abs(i - other) < 4 for other in accepted):
                continue
            match = matcher.estimate(keys[i].points, keys[i].descriptors, observations[j],
                                     min_inliers=48, min_ratio=0.44, require_spread=0.03)
            if match is None or match.reprojection_px > 1.7:
                continue
            consistency = inverse(poses[j]) @ poses[i] @ match.ref_from_query
            if np.linalg.norm(consistency[:3, 3]) > 0.50 or rotation_degrees(consistency) > 21.0:
                continue
            edges.append(Edge(int(i), j, match.ref_from_query, 1.6))
            loops += 1
            accepted.append(i)
            if len(accepted) == 2:
                break
    return edges, {"local_edges": local, "loop_edges": loops, "edges": len(edges)}


def optimize(initial: np.ndarray, edges: list[Edge]) -> tuple[np.ndarray, dict]:
    """Minimize weighted relative pose residuals with the first pose fixed."""
    if len(initial) < 2 or len(edges) < len(initial):
        return initial.copy(), {"applied": False}
    left = np.array([edge.reference for edge in edges])
    right = np.array([edge.query for edge in edges])
    observations = np.stack([edge.reference_from_query for edge in edges])
    observed_rotation = observations[:, :3, :3].transpose(0, 2, 1)
    weights = np.array([edge.weight for edge in edges])[:, None]
    initial_rotation = initial[:, :3, :3]
    initial_translation = initial[:, :3, 3]

    def unpack(parameters):
        values = np.vstack((np.zeros((1, 6)), parameters.reshape(-1, 6)))
        return Rotation.from_rotvec(values[:, 3:]).as_matrix() @ initial_rotation, initial_translation + values[:, :3]

    def residual(parameters):
        rotation, translation = unpack(parameters)
        left_inverse = rotation[left].transpose(0, 2, 1)
        relative_translation = (left_inverse @ (translation[right] - translation[left])[..., None]).squeeze(-1)
        relative_rotation = left_inverse @ rotation[right]
        rotation_error = Rotation.from_matrix(observed_rotation @ relative_rotation).as_rotvec()
        error = np.column_stack((relative_translation - observations[:, :3, 3], rotation_error))
        return (error * weights).ravel()

    pattern = lil_matrix((6 * len(edges), 6 * (len(initial) - 1)), dtype=np.int8)
    for row, edge in enumerate(edges):
        for index in (edge.reference, edge.query):
            if index:
                pattern[row * 6:(row + 1) * 6, (index - 1) * 6:index * 6] = 1
    solution = least_squares(residual, np.zeros(pattern.shape[1]), jac_sparsity=pattern.tocsr(),
                             loss="soft_l1", f_scale=0.04, max_nfev=70, ftol=1e-5)
    result = initial.copy()
    result[:, :3, :3], result[:, :3, 3] = unpack(solution.x)
    return result, {"applied": True, "evaluations": solution.nfev, "weighted_cost": float(solution.cost)}


def propagate_corrections(times: np.ndarray, poses: np.ndarray, key_times: np.ndarray,
                          original: np.ndarray, refined: np.ndarray) -> np.ndarray:
    if len(key_times) < 2:
        return poses.copy()
    corrections = refined @ np.stack([inverse(transform) for transform in original])
    times = np.clip(times, key_times[0], key_times[-1])
    mapping = np.repeat(np.eye(4)[None], len(times), axis=0)
    mapping[:, :3, :3] = Slerp(key_times, Rotation.from_matrix(corrections[:, :3, :3]))(times).as_matrix()
    mapping[:, :3, 3] = np.column_stack([np.interp(times, key_times, axis) for axis in corrections[:, :3, 3].T])
    return mapping @ poses
