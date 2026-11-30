"""Evaluate C++ trajectories against a dataset's published TUM-format reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from rgbd_map_lab.evaluation import GroundTruth
from rgbd_map_lab.geometry import rigid_alignment, rotation_degrees, transform_points


def trajectory(file):
    return np.loadtxt(file, ndmin=2)


def paired_positions(rows, reference):
    pairs = [(row[1:4], truth[:3, 3]) for row in rows if (truth := reference.at(row[0])) is not None]
    if len(pairs) < 3:
        raise ValueError("Need at least three camera poses with reference timestamps")
    estimated, target = (np.asarray(points) for points in zip(*pairs, strict=True))
    if np.linalg.matrix_rank(estimated - estimated.mean(axis=0)) < 2:
        raise ValueError("Cannot determine rigid alignment from a stationary or collinear trajectory")
    return estimated, target


def aligned_rmse(rows, reference):
    estimated, target = paired_positions(rows, reference)
    alignment = rigid_alignment(estimated, target)
    aligned = transform_points(alignment, estimated)
    error = np.linalg.norm(aligned - target, axis=1)
    return alignment, len(target), float(np.sqrt(np.mean(error**2)))


def evaluate(dataset, mapping, queries=None):
    reference = GroundTruth(dataset / "groundtruth.txt")
    raw = trajectory(mapping / "odometry-raw.txt")
    corrected = trajectory(mapping / "odometry.txt")
    alignment, pairs, rmse = aligned_rmse(corrected, reference)
    _, _, raw_rmse = aligned_rmse(raw, reference)
    summary = json.loads((mapping / "metrics.json").read_text())
    length = float(np.linalg.norm(np.diff(corrected[:, 1:4], axis=0), axis=1).sum())
    summary.update(dataset=dataset.name, aligned_pairs=pairs, raw_ape_rmse_m=raw_rmse, ape_rmse_m=rmse,
                   estimated_path_length_m=length)
    if queries is not None:
        from scipy.spatial.transform import Rotation

        localized = trajectory(queries / "localization.txt")
        errors = []
        degrees = []
        for row in localized:
            truth = reference.at(row[0])
            if truth is None:
                continue
            estimated = alignment[:3, :3] @ row[1:4] + alignment[:3, 3]
            errors.append(np.linalg.norm(estimated - truth[:3, 3]))
            orientation = alignment[:3, :3] @ Rotation.from_quat(row[4:]).as_matrix()
            delta = np.eye(4)
            delta[:3, :3] = truth[:3, :3].T @ orientation
            degrees.append(rotation_degrees(delta))
        data = json.loads((queries / "metrics.json").read_text())
        data["reference_pairs"] = len(errors)
        if errors:
            data["translation_median_m"] = float(np.median(errors))
            data["translation_rmse_m"] = float(np.sqrt(np.mean(np.square(errors))))
            data["rotation_median_deg"] = float(np.median(degrees))
        summary["queries"] = data
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate(args.dataset, args.mapping, args.queries), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
