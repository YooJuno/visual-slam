"""Compare two native C++ occupancy grids at the same metric scale."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from render_road_grid import PALETTE, color_cells


def read_grid(run):
    metadata = json.loads((run / "occupancy.json").read_text())
    raster = cv2.imread(str(run / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
    if raster is None or raster.shape != (metadata["height_cells"], metadata["width_cells"]):
        raise ValueError(f"PGM dimensions do not match occupancy.json in {run}")
    x, y = metadata["origin_xy_m"]
    step = metadata["resolution_m"]
    height, width = raster.shape
    return metadata, color_cells(raster), (x, x + width * step, y, y + height * step)


def render(coarse_run, fine_run, zoom, output):
    grids = (read_grid(coarse_run), read_grid(fine_run))
    coarse, fine = [metadata for metadata, _, _ in grids]
    same_axes = np.allclose(coarse["optical_map_from_grid"], fine["optical_map_from_grid"], atol=1e-9, rtol=0)
    if not same_axes or coarse["integrated_keyframes"] != fine["integrated_keyframes"]:
        raise ValueError("Both grids must use the same map frame and keyframe count")

    extents = [extent for _, _, extent in grids]
    whole = (min(e[0] for e in extents), max(e[1] for e in extents),
             min(e[2] for e in extents), max(e[3] for e in extents))
    left, right, bottom, top = zoom
    for xmin, xmax, ymin, ymax in extents:
        if not (xmin <= left < right <= xmax and ymin <= bottom < top <= ymax):
            raise ValueError("Zoom bounds must lie inside both grids")

    zoom_color = "#ab4e22"
    background = "#f4f6fa"
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.8), layout="constrained", facecolor=background)
    fig.get_layout_engine().set(h_pad=0.085)
    for column, (metadata, raster, extent) in enumerate(grids):
        overview, detail = axes[:, column]
        step = metadata["resolution_m"]
        overview.set_title(f"{step:.2f} m / cell", loc="left", fontsize=15, fontweight="bold")
        detail.set_title("Same area, enlarged", loc="left", fontsize=11, color=zoom_color)
        for axis, bounds in ((overview, whole), (detail, zoom)):
            axis.set_facecolor(background)
            axis.imshow(raster, origin="upper", interpolation="nearest", extent=extent)
            axis.set_xlim(bounds[0], bounds[1])
            axis.set_ylim(bounds[2], bounds[3])
            axis.tick_params(labelsize=9, color="#6a7483", length=3)
            for spine in axis.spines.values():
                spine.set_color("#8893a1")
        overview.add_patch(Rectangle((left, bottom), right - left, top - bottom, fill=False,
                                     edgecolor=zoom_color, linewidth=1.8))
        if column == 0:
            overview.set_ylabel("Grid Y (m)", fontsize=10)
            detail.set_ylabel("Grid Y (m)", fontsize=10)
        detail.set_xlabel("Grid X (m)", fontsize=10)

    colors = [Patch(facecolor=tuple(component / 255 for component in PALETTE[value]),
                    edgecolor="#8893a1", label=label)
              for value, label in ((254, "Free"), (0, "Occupied"), (205, "Unknown"))]
    fig.legend(handles=colors, loc="outside lower center", ncols=3, frameon=False, fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse_run", type=Path)
    parser.add_argument("fine_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zoom", type=float, nargs=4, required=True,
                        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"))
    args = parser.parse_args()
    render(args.coarse_run, args.fine_run, args.zoom, args.output)


if __name__ == "__main__":
    main()
