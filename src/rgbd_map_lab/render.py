from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dataset import Camera
from .evaluation import QueryResult
from .mapping import MappingResult


def positions(results: list[QueryResult], predicted: bool) -> np.ndarray:
    points = []
    for result in results:
        transform = (result.localization.world_from_camera if result.localization else None) if predicted else result.truth_in_map
        points.append(transform[:3, 3] if transform is not None else [np.nan] * 3)
    return np.asarray(points)


def render_results(directory: Path, name: str, mapping: MappingResult, cloud: tuple[np.ndarray, np.ndarray],
                   queries: list[QueryResult], query_camera: Camera) -> None:
    xyz, rgb = cloud
    keyframes = np.stack([k.world_from_camera[:3, 3] for k in mapping.visual_map.keyframes])
    estimated, truth = positions(queries, True), positions(queries, False)
    selected = np.arange(0, len(xyz), max(1, len(xyz) // 26000))
    display = xyz[selected]
    colors = rgb[selected] / 255
    name = name.replace("rgbd_dataset_", "").replace("_", " ")

    fig = plt.figure(figsize=(12, 5.2), layout="constrained", facecolor="white")
    model = fig.add_subplot(1, 2, 1, projection="3d")
    model.scatter(display[:, 0], display[:, 2], -display[:, 1], c=colors, s=1.1, depthshade=False)
    model.plot(keyframes[:, 0], keyframes[:, 2], -keyframes[:, 1], color="#136c91", linewidth=1.6)
    model.set(xlabel="Camera X (m)", ylabel="Camera Z (m)", zlabel="−Camera Y (m)",
              title=f"Color point cloud · {len(xyz):,} voxels")
    model.set_box_aspect(np.maximum(np.ptp(display, axis=0)[[0, 2, 1]], 0.05))
    model.view_init(elev=34, azim=-53)

    trajectory = fig.add_subplot(1, 2, 2)
    trajectory.scatter(display[:, 0], display[:, 2], color="#cbd4da", s=1.4, alpha=0.52, rasterized=True)
    trajectory.plot(keyframes[:, 0], keyframes[:, 2], color="#274964", linewidth=1.5, label="Mapping keyframes")
    if np.isfinite(truth).any():
        trajectory.plot(truth[:, 0], truth[:, 2], linestyle="--", color="#505861", label="Query ground truth")
    trajectory.scatter(estimated[:, 0], estimated[:, 2], color="#007970", s=15, marker="x", label="Saved-map pose")
    trajectory.set(xlabel="Camera X (m)", ylabel="Camera Z (m)", title="Independent queries · X–Z projection")
    trajectory.set_aspect("equal", adjustable="datalim")
    trajectory.grid(alpha=0.16)
    trajectory.legend(loc="best", fontsize=8, frameon=True)
    fig.suptitle(name, fontsize=14, fontweight="bold")
    fig.savefig(directory / "map-overview.png", dpi=145)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained", facecolor="white")
    panels[0].plot([(r.frame.timestamp - queries[0].frame.timestamp) for r in queries],
                   [r.translation_error_m * 100 if r.translation_error_m is not None else np.nan for r in queries],
                   ".-", color="#007970", markersize=4)
    rejected = [r.frame.timestamp - queries[0].frame.timestamp for r in queries if r.localization is None]
    if rejected:
        panels[0].scatter(rejected, np.full(len(rejected), 0.04), marker="x", color="#a51f39",
                          transform=panels[0].get_xaxis_transform(), label="No pose")
        panels[0].legend(fontsize=8)
    panels[0].axhline(10, color="#676e73", linestyle="--", linewidth=1)
    panels[0].set(xlabel="Query time (s)", ylabel="Translation error (cm)", title="Saved-map pose error")
    panels[1].plot([r.latency_ms for r in queries], ".-", color="#274964", markersize=3)
    panels[1].set(xlabel="Query index", ylabel="CPU time (ms)", title="Features + retrieval + geometry")
    for panel in panels:
        panel.grid(alpha=0.16)
    fig.savefig(directory / "query-metrics.png", dpi=135)
    plt.close(fig)

    _render_gif(directory / "relocalization.gif", name, query_camera, display, keyframes, estimated, truth, queries)


def _render_gif(path, title, camera, points, keyframes, estimated, truth, queries) -> None:
    width, height = 680, 320
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    header = ImageFont.load_default(size=19)
    background = Image.new("RGB", (width, height), "#f8fafb")
    draw = ImageDraw.Draw(background)
    draw.text((14, 10), title, font=header, fill="#182c3c")
    draw.text((14, 36), "Held-out RGB frame", font=small, fill="#43596a")
    draw.text((366, 36), "Saved map · X-Z projection", font=small, fill="#43596a")
    draw.rectangle((360, 55, 665, 285), outline="#bdc9d1", fill="white")
    limits = np.vstack((np.percentile(points[:, [0, 2]], [1, 99], axis=0), keyframes[:, [0, 2]],
                        estimated[np.isfinite(estimated[:, 0])][:, [0, 2]], truth[np.isfinite(truth[:, 0])][:, [0, 2]]))
    min_xy, max_xy = limits.min(axis=0) - 0.10, limits.max(axis=0) + 0.10
    scale = float(np.min(np.array([280, 206]) / np.maximum(max_xy - min_xy, 1e-6)))
    origin = np.array([513, 169])

    def xy(point):
        projected = (point[[0, 2]] - (min_xy + max_xy) / 2) * [scale, -scale] + origin
        return tuple(np.rint(projected).astype(int))

    for point in points[::3]:
        u, v = xy(point)
        if 363 <= u <= 662 and 58 <= v <= 282:
            draw.point((u, v), "#bcc9d0")
    if len(keyframes) > 1:
        draw.line([xy(p) for p in keyframes], fill="#364f66", width=2)
    indices = np.unique(np.linspace(0, len(queries) - 1, min(40, len(queries))).astype(int))
    slides = []
    for i in indices:
        result = queries[i]
        slide = background.copy()
        source = cv2.cvtColor(result.frame.color(camera), cv2.COLOR_BGR2RGB)
        camera_image = Image.fromarray(source)
        camera_image.thumbnail((324, 226), Image.Resampling.LANCZOS)
        slide.paste(camera_image, (14, 55))
        overlay = ImageDraw.Draw(slide)
        if np.isfinite(truth[i]).all():
            u, v = xy(truth[i])
            overlay.ellipse((u - 5, v - 5, u + 5, v + 5), outline="#34465c", width=2)
        if result.localization:
            u, v = xy(estimated[i])
            overlay.ellipse((u - 4, v - 4, u + 4, v + 4), fill="#007970", outline="white", width=1)
            error = f" · error {result.translation_error_m * 100:.1f} cm" if result.translation_error_m is not None else ""
            status = f"Pose found · {result.localization.match.inliers} inliers{error}"
        else:
            status = "No geometric match"
        overlay.text((14, 292), status, fill="#182c3c", font=font)
        overlay.text((366, 292), f"Query {i + 1}/{len(queries)}  ·  {result.latency_ms:.1f} ms",
                     fill="#43596a", font=small)
        slides.append(slide.quantize(colors=128))
    slides[0].save(path, save_all=True, append_images=slides[1:], duration=130, loop=0, optimize=True)
