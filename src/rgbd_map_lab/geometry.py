import numpy as np
from scipy.spatial.transform import Rotation


def pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation.ravel()
    return transform


def inverse(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3].T
    return pose(rotation, -rotation @ transform[:3, 3])


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def rotation_degrees(transform: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_matrix(transform[:3, :3]).magnitude()))


def rigid_alignment(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit target_from_source without changing scale."""
    if len(source) < 3 or np.linalg.matrix_rank(source - source.mean(axis=0)) < 2:
        raise ValueError("Rigid alignment needs at least three noncollinear points")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    return pose(rotation, target_center - rotation @ source_center)
