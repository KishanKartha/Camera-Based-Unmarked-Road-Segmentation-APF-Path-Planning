"""One-command laptop demo for unmarked road segmentation and APF path planning."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src import APFPathPlanner, RoadSegmenter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run unmarked road segmentation + APF path planning on a road image."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input road image (e.g., samples/road_sunny.jpg).",
    )
    parser.add_argument(
        "--rain",
        action="store_true",
        help="Enable rain/wet-road mode (disables dry-weather bright highlight boost).",
    )
    parser.add_argument(
        "--roi-lower-half",
        action="store_true",
        help="Segment only the lower half of the image for faster execution.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.2,
        help="Downscale factor before region growing (default: 0.2 = 1/5).",
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=4,
        help="Intensity similarity tolerance for 8-neighbor region growing (default: 4).",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional output path to save the 4-panel visualization PNG.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive matplotlib window.",
    )
    return parser


def render_dashboard(bgr_img, seg_res, plan_res, save_path=None, show=True) -> None:
    """Display a 2x2 diagnostic view of every stage in the pipeline."""
    rgb_orig = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    path_overlay_bgr = APFPathPlanner.draw_trajectory(seg_res.overlay_bgr, plan_res)
    rgb_final = cv2.cvtColor(path_overlay_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(
        f"Unmarked Road Segmentation & APF Path Planning  |  "
        f"Seg: {seg_res.runtime_ms:.1f} ms  |  APF: {plan_res.runtime_ms:.1f} ms",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Original RGB
    axes[0, 0].imshow(rgb_orig)
    axes[0, 0].set_title("1. Original Input Frame")
    axes[0, 0].axis("off")

    # Panel 2: HSV Shadow/Glare Corrected Grayscale + Seeds
    axes[0, 1].imshow(seg_res.hsv_corrected, cmap="gray")
    seed_cols = [s[1] for s in seg_res.seed_points]
    seed_rows = [s[0] for s in seg_res.seed_points]
    axes[0, 1].scatter(seed_cols, seed_rows, c="cyan", s=25, label="Seeds")
    axes[0, 1].set_title("2. HSV Shadow-Suppressed + Region Seeds")
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[0, 1].axis("off")

    # Panel 3: Coarse 16x9 APF Vector Field
    ax_apf = axes[1, 0]
    mask_small = cv2.resize(
        seg_res.binary_mask,
        (plan_res.grid_x.shape[1], plan_res.grid_x.shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    ax_apf.imshow(mask_small, cmap="viridis", alpha=0.75)

    # Normalize quiver arrows for clean visualization
    mag = np.hypot(plan_res.delx, plan_res.dely)
    mag_safe = np.where(mag > 1e-6, mag, 1.0)
    ax_apf.quiver(
        plan_res.grid_x,
        plan_res.grid_y,
        plan_res.delx / mag_safe,
        -plan_res.dely / mag_safe,  # Negate Y because image y-axis points downward
        color="white",
        alpha=0.85,
        scale=22,
    )
    if len(plan_res.obstacle_points) > 0:
        ax_apf.scatter(
            plan_res.obstacle_points[:, 0],
            plan_res.obstacle_points[:, 1],
            c="magenta",
            s=35,
            label="Boundary/Obstacles",
        )
    if plan_res.goal_grid is not None:
        ax_apf.scatter(
            [plan_res.goal_grid[0]],
            [plan_res.goal_grid[1]],
            c="red",
            s=110,
            marker="*",
            label="Goal",
        )
    if len(plan_res.trajectory_grid) > 1:
        ax_apf.plot(
            plan_res.trajectory_grid[:, 0],
            plan_res.trajectory_grid[:, 1],
            color="deepskyblue",
            linewidth=3,
            label="Planned Path",
        )
    ax_apf.set_title("3. Coarse-Grid APF Vector Field (16x9)")
    ax_apf.legend(loc="upper left", fontsize=7)

    # Panel 4: Final Road Mask + Planned Trajectory on RGB
    axes[1, 1].imshow(rgb_final)
    axes[1, 1].set_title("4. Segmented Road + Projected Trajectory")
    axes[1, 1].axis("off")

    plt.tight_layout()

    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved result figure to: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    bgr_img = cv2.imread(str(img_path))
    if bgr_img is None:
        raise ValueError(f"OpenCV could not decode image: {img_path}")

    segmenter = RoadSegmenter(
        scale_factor=args.scale,
        tolerance=args.tolerance,
        rain_mode=args.rain,
        roi_lower_half=args.roi_lower_half,
    )
    planner = APFPathPlanner(
    k_att=6.0,
    k_rep=8.0,
    rep_radius_near=2.8,
    rep_radius_far=1.6,
    )

    seg_res = segmenter.segment(bgr_img)
    plan_res = planner.plan(seg_res.binary_mask)

    total_ms = seg_res.runtime_ms + plan_res.runtime_ms
    fps = 1000.0 / total_ms if total_ms > 0 else 0.0
    road_coverage = 100.0 * np.mean(seg_res.binary_mask > 0)

    print(f"Image size       : {bgr_img.shape[1]}x{bgr_img.shape[0]}")
    print(f"Road coverage    : {road_coverage:.1f}% of frame")
    print(f"Segmentation     : {seg_res.runtime_ms:.2f} ms")
    print(f"APF Path Planning: {plan_res.runtime_ms:.2f} ms")
    print(f"Total pipeline   : {total_ms:.2f} ms ({fps:.1f} FPS)")
    print(f"APF Goal (grid)  : {plan_res.goal_grid}")
    print(f"Waypoints        : {len(plan_res.trajectory_px)}")

    render_dashboard(
        bgr_img=bgr_img,
        seg_res=seg_res,
        plan_res=plan_res,
        save_path=args.save,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()