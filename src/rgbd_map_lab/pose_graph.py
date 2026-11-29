from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from .features import Features, PoseMatcher, orb_signature, weight_signatures
from .geometry import inverse, rotation_degrees
from .map_data import VisualMap


@dataclass(frozen=True)
class Edge:
    reference: int
    query: int
    reference_from_query: np.ndarray
    weight: float
    loop_inliers: int = 0


def collect_edges(model: VisualMap, observations: list[Features], loop_mode: str = "local") -> tuple[list[Edge], dict]:
    keys = model.keyframes
    matcher = PoseMatcher(model.camera)
    poses = np.stack([key.world_from_camera for key in keys])
    timestamps = np.array([key.timestamp for key in keys])
    if loop_mode == "local":
        code = np.stack([orb_signature(key.descriptors) for key in keys])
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

        if loop_mode != "local" or j < 5:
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
            edges.append(Edge(int(i), j, match.ref_from_query, 1.6, match.inliers))
            loops += 1
            accepted.append(i)
            if len(accepted) == 2:
                break
    if loop_mode == "global":
        closures = find_global_loops(model, observations, matcher, poses, timestamps)
        edges.extend(closures)
        loops = len(closures)
    return edges, {"local_edges": local, "loop_edges": loops, "edges": len(edges), "loop_mode": loop_mode}


def find_global_loops(model: VisualMap, observations: list[Features], matcher: PoseMatcher,
                      poses: np.ndarray, timestamps: np.ndarray) -> list[Edge]:
    keys = model.keyframes
    signatures = model.retrieval_signatures
    if signatures is None:
        signatures = np.stack([orb_signature(observed.descriptors) for observed in observations])
    code, _ = weight_signatures(signatures)
    travel = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))]
    closures = []
    for j in range(1, len(keys)):
        earlier = np.flatnonzero((timestamps[j] - timestamps[:j] >= 20) & (travel[j] - travel[:j] >= 60))
        if not len(earlier) or (closures and timestamps[j] - timestamps[closures[-1].query] < 1):
            continue
        scores = code[earlier] @ code[j]
        for i in earlier[np.argsort(-scores, kind="stable")[:8]]:
            forward = matcher.estimate(keys[i].points, keys[i].descriptors, observations[j],
                                       min_inliers=48, min_ratio=0.40, require_spread=0.055)
            if forward is None or forward.reprojection_px > 1.6:
                continue
            relative = forward.ref_from_query
            if np.linalg.norm(relative[:3, 3]) > 10 or rotation_degrees(relative) > 30:
                continue
            reverse = matcher.estimate(keys[j].points, keys[j].descriptors, observations[i],
                                       min_inliers=48, min_ratio=0.40, require_spread=0.055)
            if reverse is None or reverse.reprojection_px > 1.6:
                continue
            agreement = relative @ reverse.ref_from_query
            if np.linalg.norm(agreement[:3, 3]) > 0.7 or rotation_degrees(agreement) > 3:
                continue
            inliers = min(forward.inliers, reverse.inliers)
            closures.append(Edge(int(i), j, relative, 3.0, inliers))
            break
    return closures


def describe_loops(edges: list[Edge], timestamps: np.ndarray, raw: np.ndarray, optimized: np.ndarray) -> list[dict]:
    records = []
    for edge in edges:
        if not edge.loop_inliers:
            continue
        i, j = edge.reference, edge.query
        observed = edge.reference_from_query
        raw_error = inverse(observed) @ inverse(raw[i]) @ raw[j]
        optimized_error = inverse(observed) @ inverse(optimized[i]) @ optimized[j]
        records.append({"reference_timestamp_s": float(timestamps[i]), "query_timestamp_s": float(timestamps[j]),
                        "inliers": edge.loop_inliers, "verified_translation_m": float(np.linalg.norm(observed[:3, 3])),
                        "raw_translation_residual_m": float(np.linalg.norm(raw_error[:3, 3])),
                        "optimized_translation_residual_m": float(np.linalg.norm(optimized_error[:3, 3]))})
    return records


def solve_anchored(constraints, measurements: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    fixed = len(anchor)
    remaining = constraints[:, fixed:]
    target = measurements - constraints[:, :fixed] @ anchor
    solution = spsolve((remaining.T @ remaining).tocsc(), remaining.T @ target)
    return np.vstack((anchor, solution))


def initialize_poses(initial: np.ndarray, left: np.ndarray, right: np.ndarray,
                     observations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Distribute long-range constraints using rotation averaging, then solve translations."""
    axes = np.arange(3)
    shape = (len(left), 3, 3)
    rows = np.broadcast_to(3 * np.arange(len(left))[:, None, None] + axes[None, :, None], shape).ravel()
    left_cols = np.broadcast_to(3 * left[:, None, None] + axes[None, None, :], shape).ravel()
    right_cols = np.broadcast_to(3 * right[:, None, None] + axes[None, None, :], shape).ravel()
    weight = weights[:, None, None]
    left_block = -observations[:, :3, :3].transpose(0, 2, 1) * weight
    right_block = np.eye(3)[None] * weight
    rotation_system = coo_matrix((np.r_[left_block.ravel(), right_block.ravel()],
                                  (np.tile(rows, 2), np.r_[left_cols, right_cols])),
                                 shape=(3 * len(left), 3 * len(initial))).tocsc()
    rotation_rows = solve_anchored(rotation_system, np.zeros((3 * len(left), 3)), initial[0, :3, :3].T)
    relaxed = rotation_rows.reshape(-1, 3, 3).transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(relaxed)
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    rotations = u @ vt

    translation_system = coo_matrix((np.column_stack((-weights, weights)).ravel(),
                                     (np.repeat(np.arange(len(left)), 2), np.column_stack((left, right)).ravel())),
                                    shape=(len(left), len(initial))).tocsc()
    directions = np.einsum("nij,nj->ni", rotations[left], observations[:, :3, 3])
    translations = solve_anchored(translation_system, directions * weights[:, None], initial[:1, :3, 3])
    result = initial.copy()
    result[:, :3, :3] = rotations
    result[:, :3, 3] = translations
    return result


def optimize(initial: np.ndarray, edges: list[Edge], *, initialize: bool = False) -> tuple[np.ndarray, dict]:
    """Minimize weighted relative pose residuals with the first pose fixed."""
    if len(initial) < 2 or len(edges) < len(initial):
        return initial.copy(), {"applied": False}
    left = np.array([edge.reference for edge in edges])
    right = np.array([edge.query for edge in edges])
    observations = np.stack([edge.reference_from_query for edge in edges])
    observed_rotation = observations[:, :3, :3].transpose(0, 2, 1)
    weights = np.array([edge.weight for edge in edges])[:, None]
    if initialize:
        initial = initialize_poses(initial, left, right, observations, weights[:, 0])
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
