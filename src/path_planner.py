"""Artificial Potential Field (APF) local path planner over segmented road masks."""

from dataclasses import dataclass
import time
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PathPlanResult:
    """Outputs from the APF local path planner."""

    grid_x: np.ndarray                        # Meshgrid X coordinates (grid_h, grid_w)
    grid_y: np.ndarray                        # Meshgrid Y coordinates (grid_h, grid_w)
    delx: np.ndarray                          # Total potential vector field X component
    dely: np.ndarray                          # Total potential vector field Y component
    obstacle_points: np.ndarray               # Shape (N, 2) array of (x, y) boundary cells
    start_grid: Tuple[float, float]           # Vehicle start (x, y) on coarse grid
    goal_grid: Optional[Tuple[float, float]]  # Target (x, y) on coarse grid
    trajectory_grid: np.ndarray               # Shape (M, 2) waypoints in grid coordinates
    trajectory_px: np.ndarray                 # Shape (M, 2) waypoints in image pixel coordinates
    runtime_ms: float


class APFPathPlanner:
    """Coarse-grid Artificial Potential Field planner for camera-space road masks.

    Algorithm (Chapter 6):
      1. Downsample the binary road mask onto a coarse 16x9 occupancy grid and isolate
         the drivable road component directly in front of the vehicle.
      2. Extract 1-cell-thick outer boundary / obstacle cells strictly outside the road.
      3. Place the attractive goal at the farthest visible road row (vanishing point).
      4. Superimpose attractive pull toward the goal and row-scaled repulsive push from
         curbs/obstacles, then trace a smooth RK2 trajectory from bottom-center to goal.
    """

    def __init__(
        self,
        grid_size: Tuple[int, int] = (16, 9),
        k_att: float = 6.0,
        k_rep: float = 3.0,
        rep_radius_near: float = 1.8,
        rep_radius_far: float = 1.1,
        goal_clearance: float = 1.25,
        step_size: float = 0.2,
        max_steps: int = 150,
    ) -> None:
        self.grid_w, self.grid_h = grid_size
        self.k_att = k_att
        self.k_rep = k_rep
        self.rep_radius_near = rep_radius_near
        self.rep_radius_far = rep_radius_far
        self.goal_clearance = goal_clearance
        self.step_size = step_size
        self.max_steps = max_steps

    def _extract_road_and_boundaries(
        self,
        binary_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
        """Build a clean 16x9 road occupancy grid, outer boundary cells, and start point."""
        mask_small = cv2.resize(
            binary_mask,
            (self.grid_w, self.grid_h),
            interpolation=cv2.INTER_AREA,
        )
        road_grid = (mask_small > 64).astype(np.uint8)

        # Keep the connected road component closest to bottom-center
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(road_grid, connectivity=8)
        default_start = ((self.grid_w - 1) / 2.0, float(self.grid_h - 1))

        if num_labels <= 1:
            return road_grid, np.empty((0, 2), dtype=np.float64), default_start

        bottom_row = labels[self.grid_h - 1]
        mid_x = self.grid_w // 2
        chosen_label = None
        for offset in range(self.grid_w):
            for cx in (mid_x - offset, mid_x + offset):
                if 0 <= cx < self.grid_w and bottom_row[cx] > 0:
                    chosen_label = int(bottom_row[cx])
                    break
            if chosen_label is not None:
                break

        if chosen_label is None:
            chosen_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

        road_grid = (labels == chosen_label).astype(np.uint8)

        # Vehicle start: center of the drivable road along the bottom-most occupied row
        start_grid = default_start
        for r in range(self.grid_h - 1, -1, -1):
            cols = np.where(road_grid[r] > 0)[0]
            if len(cols) > 0:
                start_grid = (float(np.mean(cols)), float(r))
                break

        # Outer boundary & internal obstacle cells: non-road cells 4-adjacent to drivable road
        cross_kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        dilated = cv2.dilate(road_grid, cross_kernel, iterations=1)
        boundary_grid = (dilated > 0) & (road_grid == 0)

        obs_y, obs_x = np.where(boundary_grid)
        obstacle_points = (
            np.column_stack((obs_x.astype(np.float64), obs_y.astype(np.float64)))
            if len(obs_x) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        return road_grid, obstacle_points, start_grid

    def _select_goal(self, road_grid: np.ndarray) -> Optional[Tuple[float, float]]:
        """Pick the farthest visible drivable road center (topmost occupied row)."""
        for row in range(self.grid_h):
            cols = np.where(road_grid[row] > 0)[0]
            if len(cols) > 0:
                return (float(np.mean(cols)), float(row))
        return None

    def _attractive_field(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        goal: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute steady attractive pull toward the farthest road goal."""
        dx = goal[0] - X
        dy = goal[1] - Y
        d = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)

        # Constant steady pull across the lane; smoothly tapers to 0 right at the goal
        mag = np.where(d < 1.0, self.k_att * d, self.k_att)
        mag = np.where(d < 1e-6, 0.0, mag)

        delx = mag * np.cos(theta)
        dely = mag * np.sin(theta)
        return delx, dely

    def _repulsive_field(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        obstacle_points: np.ndarray,
        goal: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute row-scaled repulsive push away from curbs and road obstacles."""
        delx = np.zeros_like(X, dtype=np.float64)
        dely = np.zeros_like(Y, dtype=np.float64)
        horizon_row = self.grid_h * 0.45

        for ox, oy in obstacle_points:
            if np.hypot(ox - goal[0], oy - goal[1]) <= self.goal_clearance:
                continue

            t = np.clip((oy - horizon_row) / max(1.0, (self.grid_h - 1) - horizon_row), 0.0, 1.0)
            rho = self.rep_radius_far + t * (self.rep_radius_near - self.rep_radius_far)

            dx = ox - X
            dy = oy - Y
            d = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)

            active = (d < rho) & (d > 1e-6)
            # Sharper push near obstacles (classic APF inverse-distance form)
            push = -self.k_rep * (1.0 / d[active] - 1.0 / rho)

            delx[active] += push * np.cos(theta[active])
            dely[active] += push * np.sin(theta[active])

        # Raise the ceiling so strong obstacles can bend the path decisively
        rep_mag = np.hypot(delx, dely)
        max_rep = self.k_att * 1.5
        over = rep_mag > max_rep
        delx[over] *= max_rep / rep_mag[over]
        dely[over] *= max_rep / rep_mag[over]
        return delx, dely

    def _sample_field(
        self,
        delx: np.ndarray,
        dely: np.ndarray,
        px: float,
        py: float,
    ) -> Tuple[float, float]:
        """Bilinearly interpolate the vector field at continuous grid point (px, py)."""
        px_c = float(np.clip(px, 0.0, self.grid_w - 1.0001))
        py_c = float(np.clip(py, 0.0, self.grid_h - 1.0001))

        x0 = int(np.floor(px_c))
        y0 = int(np.floor(py_c))
        x1 = min(x0 + 1, self.grid_w - 1)
        y1 = min(y0 + 1, self.grid_h - 1)

        wx = px_c - x0
        wy = py_c - y0

        vx = (
            (1 - wx) * (1 - wy) * delx[y0, x0]
            + wx * (1 - wy) * delx[y0, x1]
            + (1 - wx) * wy * delx[y1, x0]
            + wx * wy * delx[y1, x1]
        )
        vy = (
            (1 - wx) * (1 - wy) * dely[y0, x0]
            + wx * (1 - wy) * dely[y0, x1]
            + (1 - wx) * wy * dely[y1, x0]
            + wx * wy * dely[y1, x1]
        )
        return float(vx), float(vy)

    def _trace_trajectory(
        self,
        delx: np.ndarray,
        dely: np.ndarray,
        start: Tuple[float, float],
        goal: Tuple[float, float],
    ) -> np.ndarray:
        """Integrate a smooth waypoint path through the vector field (RK2 midpoint)."""
        pts = [list(start)]
        px, py = start

        for _ in range(self.max_steps):
            if np.hypot(goal[0] - px, goal[1] - py) < 0.35:
                pts.append([goal[0], goal[1]])
                break

            vx1, vy1 = self._sample_field(delx, dely, px, py)
            norm1 = np.hypot(vx1, vy1)
            if norm1 < 1e-6:
                break

            # Midpoint estimate (RK2) for smooth lane-following turns
            mx = px + 0.5 * self.step_size * (vx1 / norm1)
            my = py + 0.5 * self.step_size * (vy1 / norm1)
            vx2, vy2 = self._sample_field(delx, dely, mx, my)
            norm2 = np.hypot(vx2, vy2)
            if norm2 < 1e-6:
                break

            nx = px + self.step_size * (vx2 / norm2)
            ny = py + self.step_size * (vy2 / norm2)

            if not (0.0 <= nx <= self.grid_w - 1.0 and 0.0 <= ny <= self.grid_h - 1.0):
                break

            if len(pts) >= 4 and np.hypot(nx - pts[-3][0], ny - pts[-3][1]) < self.step_size * 0.5:
                break

            pts.append([nx, ny])
            px, py = nx, ny

        return np.asarray(pts, dtype=np.float64)

    def plan(self, binary_mask: np.ndarray) -> PathPlanResult:
        """Compute APF vector field and planned trajectory from a binary road mask."""
        t0 = time.perf_counter()

        orig_h, orig_w = binary_mask.shape[:2]
        x = np.arange(self.grid_w, dtype=np.float64)
        y = np.arange(self.grid_h, dtype=np.float64)
        X, Y = np.meshgrid(x, y)

        road_grid, obstacle_points, start_grid = self._extract_road_and_boundaries(binary_mask)
        goal = self._select_goal(road_grid)

        if goal is None:
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            zeros = np.zeros_like(X, dtype=np.float64)
            empty = np.empty((0, 2), dtype=np.float64)
            return PathPlanResult(
                grid_x=X,
                grid_y=Y,
                delx=zeros,
                dely=zeros,
                obstacle_points=obstacle_points,
                start_grid=start_grid,
                goal_grid=None,
                trajectory_grid=empty,
                trajectory_px=empty,
                runtime_ms=runtime_ms,
            )

        att_x, att_y = self._attractive_field(X, Y, goal)
        rep_x, rep_y = self._repulsive_field(X, Y, obstacle_points, goal)
        delx = att_x + rep_x
        dely = att_y + rep_y

        # Prevent backward trajectory curl at the bottom row (vehicle position)
        dely[-1, dely[-1] > 0] = 0.0

        traj_grid = self._trace_trajectory(delx, dely, start_grid, goal)
        scale_x = orig_w / float(self.grid_w)
        scale_y = orig_h / float(self.grid_h)

        traj_px = np.column_stack((
            (traj_grid[:, 0] + 0.5) * scale_x,
            (traj_grid[:, 1] + 0.5) * scale_y,
        ))

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return PathPlanResult(
            grid_x=X,
            grid_y=Y,
            delx=delx,
            dely=dely,
            obstacle_points=obstacle_points,
            start_grid=start_grid,
            goal_grid=goal,
            trajectory_grid=traj_grid,
            trajectory_px=traj_px,
            runtime_ms=runtime_ms,
        )

    @staticmethod
    def draw_trajectory(bgr_img: np.ndarray, plan: PathPlanResult) -> np.ndarray:
        """Overlay the planned trajectory and target onto a BGR image."""
        vis = bgr_img.copy()
        if len(plan.trajectory_px) < 2:
            return vis

        pts = np.round(plan.trajectory_px).astype(np.int32).reshape((-1, 1, 2))
        thickness = max(3, int(round(min(vis.shape[:2]) * 0.008)))
        cv2.polylines(
            vis,
            [pts],
            isClosed=False,
            color=(0, 215, 255),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

        # Start marker (green) and Goal marker (red)
        start_pt = tuple(pts[0, 0])
        goal_pt = tuple(pts[-1, 0])
        radius = max(6, thickness * 2)
        cv2.circle(vis, start_pt, radius, (0, 255, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, goal_pt, radius, (0, 60, 255), -1, lineType=cv2.LINE_AA)
        return vis