import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import Camera, load_sequence
from .evaluation import GroundTruth, evaluate, run_queries
from .mapping import build_cloud, build_map, write_ply
from .map_data import VisualMap


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def write_trajectory(path: Path, rows: list[tuple[float, np.ndarray | None]]) -> None:
    with path.open("w") as stream:
        stream.write("# timestamp tx ty tz qx qy qz qw\n")
        for timestamp, transform in rows:
            if transform is None:
                continue
            values = np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]
            stream.write(f"{timestamp:.6f} " + " ".join(f"{x:.8f}" for x in values) + "\n")


def write_queries(directory: Path, runs: dict) -> None:
    with (directory / "queries.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "timestamp", "localized", "reference_keyframe", "inliers",
                         "reprojection_px", "latency_ms", "translation_error_m", "rotation_error_deg"])
        for method, rows in runs.items():
            for row in rows:
                loc = row.localization
                writer.writerow([method, f"{row.frame.timestamp:.6f}", loc is not None,
                                 loc.keyframe_index if loc else None, loc.match.inliers if loc else None,
                                 loc.match.reprojection_px if loc else None, row.latency_ms,
                                 row.translation_error_m, row.rotation_error_deg])
            write_trajectory(directory / f"localization-{method}.txt",
                             [(row.frame.timestamp, row.localization.world_from_camera if row.localization else None)
                              for row in rows])


def make_map(args, frames):
    camera = Camera.load(args.camera)
    started = perf_counter()
    mapping = build_map(frames, camera, args.features, not args.no_refine, args.clahe, not args.no_flow,
                        args.keyframe_distance, args.loop_mode)
    mapping.visual_map.save(args.out)
    odometry_seconds = perf_counter() - started
    started = perf_counter()
    cloud = build_cloud(mapping, args.voxel_m)
    write_ply(args.out / "map.ply", *cloud)
    cloud_seconds = perf_counter() - started
    write_trajectory(args.out / "odometry.txt", [(r.frame.timestamp, r.world_from_camera) for r in mapping.odometry])
    write_trajectory(args.out / "odometry-raw.txt", [(r.frame.timestamp, r.world_from_camera) for r in mapping.raw_odometry])
    (args.out / "loop-closures.json").write_text(json.dumps(mapping.loop_closures, indent=2) + "\n")
    timing = {"odometry_and_save_seconds": odometry_seconds, "cloud_and_save_seconds": cloud_seconds,
              "cloud_vertices": len(cloud[0])}
    if args.grid:
        from .grid import GridOptions, build_grid, write_grid

        started = perf_counter()
        options = GridOptions(args.grid_resolution, args.grid_range, args.grid_min_height,
                              args.grid_max_height, args.grid_camera_height)
        grid, trajectory, metadata = build_grid(mapping, options)
        timing["occupancy_grid"] = write_grid(args.out, grid, trajectory, metadata)
        timing["occupancy_and_save_seconds"] = perf_counter() - started
    return mapping, cloud, timing


def map_command(args) -> None:
    mapping, _, timing = make_map(args, load_sequence(args.dataset)[::args.map_step])
    positions = [r.world_from_camera[:3, 3] for r in mapping.odometry if r.world_from_camera is not None]
    travel = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    print(json.dumps({"frames": len(mapping.odometry), "tracked": len(positions),
                      "keyframes": len(mapping.visual_map.keyframes), "estimated_travel_m": travel,
                      "pose_graph": mapping.refinement, **timing}, indent=2))


def localization_command(args) -> None:
    visual_map = VisualMap.load(args.map)
    camera = Camera.load(args.camera) if args.camera else visual_map.camera
    frames = load_sequence(args.dataset, require_depth=False)[::args.query_step]
    rows, _ = run_queries(frames, visual_map, camera, args.candidates, args.features, not args.rgb_only,
                          clahe=args.clahe, landmark_retrieval=args.landmark_retrieval)
    args.out.mkdir(parents=True, exist_ok=True)
    write_queries(args.out, {"saved-map": rows})
    print(f"Localized {sum(r.localization is not None for r in rows)}/{len(rows)} independent frames")


def benchmark_command(args) -> None:
    frames = load_sequence(args.dataset)
    pivot = int(len(frames) * args.map_fraction)
    if args.query_dataset:
        if args.query_dataset.resolve() == args.dataset.resolve():
            raise ValueError("Use a separate directory for --query-dataset or use a temporal holdout")
        map_frames = frames[:pivot:args.map_step]
        query_frames = load_sequence(args.query_dataset, require_depth=False)[::args.query_step]
    elif args.split == "interleaved":
        map_frames, query_frames = frames[::args.map_step], frames[1::args.map_step * args.query_step]
    else:
        map_frames, query_frames = frames[:pivot:args.map_step], frames[pivot::args.query_step]
    if not map_frames or not query_frames or not set(map_frames).isdisjoint(query_frames):
        raise ValueError("Mapping and query sets must be nonempty and disjoint")
    truth_path = args.dataset / "groundtruth.txt"
    ground_truth = GroundTruth(truth_path) if truth_path.exists() else None
    query_truth = ground_truth if not args.query_dataset else None
    if args.shared_ground_truth:
        if ground_truth is None:
            raise ValueError("Mapping groundtruth.txt is required to score a second recording")
        query_truth = GroundTruth(args.query_dataset / "groundtruth.txt")
    mapping, cloud, timing = make_map(args, map_frames)
    visual_map = VisualMap.load(args.out)
    query_camera = Camera.load(args.query_camera) if args.query_camera else visual_map.camera
    runs = {}
    index_times = {}
    methods = {f"adaptive-{args.candidates}": (args.candidates, True)} if args.candidates else {"exhaustive": (0, False)}
    if args.compare:
        methods["top-6"] = (6, False)
        methods["exhaustive"] = (0, False)
    for label, (limit, early_stop) in methods.items():
        runs[label], index_times[label] = run_queries(query_frames, visual_map, query_camera,
                                                       limit, args.features, not args.rgb_only, early_stop, args.clahe,
                                                       landmark_retrieval=args.landmark_retrieval)
    summary, _ = evaluate(mapping, runs, ground_truth, query_truth)
    split = "independent" if args.query_dataset else args.split
    summary.update({"sequence": args.dataset.name, "split": split, "associated_frames": len(frames),
                    "map_step": args.map_step, "query_step": args.query_step,
                    "map_fraction": args.map_fraction if split != "interleaved" else None,
                    "query_depth_verification": not args.rgb_only, "features": args.features,
                    "retrieval_index": "landmark-orb" if args.landmark_retrieval else "all-image-orb",
                    "clahe": args.clahe, "flow_fallback": not args.no_flow,
                    "opencv_threads": args.threads, "voxel_m": args.voxel_m,
                    "timing": {**timing, "reopen_index_ms": index_times}})
    if args.query_dataset:
        summary["query_sequence"] = args.query_dataset.name
        summary["shared_ground_truth"] = args.shared_ground_truth
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_queries(args.out, runs)
    if args.media:
        from .render import render_results

        title = f"{args.dataset.name} / {args.query_dataset.name}" if args.query_dataset else args.dataset.name
        render_results(args.out, title, mapping, cloud, next(iter(runs.values())), query_camera)
    print(json.dumps(summary, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="RGB-D perception with no pose prior during saved-map localization")
    parser.add_argument("--threads", type=positive, default=2, help="OpenCV threads")
    commands = parser.add_subparsers(required=True)
    for command, handler in (("map", map_command), ("localize", localization_command),
                             ("benchmark", benchmark_command)):
        sub = commands.add_parser(command)
        sub.set_defaults(handler=handler)
        sub.add_argument("dataset", type=Path, help="TUM-style directory with timestamped RGB/depth indexes")
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--camera", type=Path, required=command != "localize")
        sub.add_argument("--features", type=positive, default=1500)
        sub.add_argument("--clahe", action="store_true", help="enhance local contrast for dark recordings")
        if command != "localize":
            sub.add_argument("--map-step", type=positive, default=3)
            sub.add_argument("--voxel-m", type=float, default=0.035)
            sub.add_argument("--keyframe-distance", type=float, default=0.10, help="keyframe translation threshold in meters")
            sub.add_argument("--no-refine", action="store_true", help="keep the chained odometry and skip the pose graph")
            sub.add_argument("--loop-mode", choices=("local", "global", "off"), default="local",
                             help="use nearby revisits, global visual retrieval for long routes, or local graph edges only")
            sub.add_argument("--no-flow", action="store_true", help="disable optical-flow recovery of odometry")
            sub.add_argument("--grid", action="store_true", help="export a 2D occupancy PGM and MapServer YAML")
            sub.add_argument("--grid-resolution", type=float, default=0.25, help="2D cell size in meters")
            sub.add_argument("--grid-range", type=float, default=25.0, help="2D ray range from each camera in meters")
            sub.add_argument("--grid-min-height", type=float, default=0.27, help="minimum obstacle height above ground")
            sub.add_argument("--grid-max-height", type=float, default=2.2, help="maximum obstacle height above ground")
            sub.add_argument("--grid-camera-height", type=float, help="manual camera height for a level optical frame")
        if command != "map":
            sub.add_argument("--query-step", type=positive, default=4)
            sub.add_argument("--candidates", type=int, default=16, help="upper bound for adaptive search; 0 is exhaustive")
            sub.add_argument("--rgb-only", action="store_true", help="use no query depth for geometric verification")
            sub.add_argument("--landmark-retrieval", action="store_true",
                             help="rank saved-map candidates using only ORB landmarks with valid mapping depth")
        if command == "localize":
            sub.add_argument("--map", type=Path, required=True)
        if command == "benchmark":
            sub.add_argument("--split", choices=["tail", "interleaved"], default="tail")
            sub.add_argument("--map-fraction", type=float, default=0.75)
            sub.add_argument("--query-dataset", type=Path, help="independent recording of the mapped scene")
            sub.add_argument("--query-camera", type=Path, help="calibration JSON for the independent query camera")
            sub.add_argument("--shared-ground-truth", action="store_true",
                             help="score independent records using their known common reference coordinate system")
            sub.add_argument("--compare", action="store_true", help="also measure fixed top-6 and exhaustive matching")
            sub.add_argument("--media", action="store_true", help="write PNG plots and an animated GIF")
    args = parser.parse_args(argv)
    independent = getattr(args, "query_dataset", None) is not None
    if independent and args.split == "interleaved":
        parser.error("independent and interleaved query modes are mutually exclusive")
    if not independent and (getattr(args, "query_camera", None) or getattr(args, "shared_ground_truth", False)):
        parser.error("--query-camera and --shared-ground-truth require --query-dataset")
    fraction = getattr(args, "map_fraction", 0.5)
    if (getattr(args, "candidates", 0) < 0 or not 0 < fraction <= 1 or (fraction == 1 and not independent)
            or not getattr(args, "voxel_m", 1) > 0 or not getattr(args, "keyframe_distance", 1) > 0):
        parser.error("candidates must be nonnegative, map-fraction in (0,1), and voxel/spacing sizes positive. "
                     "Independent records allow map-fraction=1.")
    cv2.setNumThreads(args.threads)
    cv2.setRNGSeed(17)
    args.handler(args)


if __name__ == "__main__":
    main()
