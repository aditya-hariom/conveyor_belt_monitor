"""Spatial camera calibration utilities (scale-factor and 4-point homography)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import math

import cv2
import numpy as np

from config import CalibrationConfig


@dataclass
class CalibrationState:
    """Resolved spatial calibration parameters for a given frame resolution."""

    mode: str  # "none", "scale", "homography"
    is_calibrated: bool
    frame_width: int
    frame_height: int
    meters_per_pixel: Optional[float] = None
    homography_matrix: Optional[np.ndarray] = None
    scale_p1_px: Optional[Tuple[int, int]] = None
    scale_p2_px: Optional[Tuple[int, int]] = None
    image_quad_px: Optional[np.ndarray] = None


class SpatialCalibrator:
    """Converts pixel coordinates and displacements into physical meters."""

    def __init__(self, config: CalibrationConfig) -> None:
        self.config = config
        self._state: Optional[CalibrationState] = None

    @property
    def state(self) -> Optional[CalibrationState]:
        return self._state

    @property
    def is_calibrated(self) -> bool:
        return self._state is not None and self._state.is_calibrated

    @property
    def speed_unit(self) -> str:
        return "m/s" if self.is_calibrated else "px/s"

    def update_frame_size(self, width: int, height: int) -> CalibrationState:
        """Build or refresh calibration matrices for the active frame resolution."""
        if (
            self._state is not None
            and self._state.frame_width == width
            and self._state.frame_height == height
        ):
            return self._state

        mode = (self.config.mode or "none").lower().strip()
        if mode == "homography":
            img_pts = np.array(
                [[x * width, y * height] for x, y in self.config.homography_image_points_norm],
                dtype=np.float32,
            )
            world_pts = np.array(self.config.homography_world_points_m, dtype=np.float32)
            if len(img_pts) >= 4 and len(img_pts) == len(world_pts):
                H, _ = cv2.findHomography(img_pts, world_pts, method=0)
                if H is not None:
                    # Also compute an approximate center-region meters_per_pixel for reference
                    center_px = img_pts.mean(axis=0)
                    w1 = self._project_point(H, (float(center_px[0]), float(center_px[1])))
                    w2 = self._project_point(H, (float(center_px[0]) + 10.0, float(center_px[1])))
                    mpp = math.hypot(w2[0] - w1[0], w2[1] - w1[1]) / 10.0
                    self._state = CalibrationState(
                        mode="homography",
                        is_calibrated=True,
                        frame_width=width,
                        frame_height=height,
                        meters_per_pixel=mpp,
                        homography_matrix=H,
                        image_quad_px=img_pts.astype(np.int32),
                    )
                    return self._state

        if mode == "scale":
            p1 = (
                int(round(self.config.scale_p1_norm[0] * width)),
                int(round(self.config.scale_p1_norm[1] * height)),
            )
            p2 = (
                int(round(self.config.scale_p2_norm[0] * width)),
                int(round(self.config.scale_p2_norm[1] * height)),
            )
            px_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if px_dist > 1e-6 and self.config.scale_known_distance_m > 0:
                mpp = self.config.scale_known_distance_m / px_dist
                self._state = CalibrationState(
                    mode="scale",
                    is_calibrated=True,
                    frame_width=width,
                    frame_height=height,
                    meters_per_pixel=mpp,
                    scale_p1_px=p1,
                    scale_p2_px=p2,
                )
                return self._state

        self._state = CalibrationState(
            mode="none",
            is_calibrated=False,
            frame_width=width,
            frame_height=height,
        )
        return self._state

    @staticmethod
    def _project_point(H: np.ndarray, pt: Tuple[float, float]) -> Tuple[float, float]:
        arr = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(arr, H)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def pixel_to_world(self, pt_px: Tuple[float, float]) -> Tuple[float, float]:
        """Map pixel coordinate to world meters (homography/scale) or pixel space."""
        if self._state is None or not self._state.is_calibrated:
            return float(pt_px[0]), float(pt_px[1])
        if self._state.mode == "homography" and self._state.homography_matrix is not None:
            return self._project_point(self._state.homography_matrix, pt_px)
        assert self._state.meters_per_pixel is not None
        return (
            float(pt_px[0]) * self._state.meters_per_pixel,
            float(pt_px[1]) * self._state.meters_per_pixel,
        )

    def displacement(
        self,
        p1_px: Tuple[float, float],
        p2_px: Tuple[float, float],
    ) -> float:
        """Return displacement magnitude between two image points in meters (or pixels if uncalibrated)."""
        w1 = self.pixel_to_world(p1_px)
        w2 = self.pixel_to_world(p2_px)
        return math.hypot(w2[0] - w1[0], w2[1] - w1[1])

    def displacement_vector(
        self,
        p1_px: Tuple[float, float],
        p2_px: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Return signed displacement (dx, dy) in meters (or pixels if uncalibrated)."""
        w1 = self.pixel_to_world(p1_px)
        w2 = self.pixel_to_world(p2_px)
        return w2[0] - w1[0], w2[1] - w1[1]
