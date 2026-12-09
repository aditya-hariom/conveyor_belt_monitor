"""Independent conveyor belt surface speed estimator using optical flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import math

import cv2
import numpy as np

from calibration import SpatialCalibrator
from config import BeltSpeedConfig


@dataclass
class BeltSpeedState:
    """Current conveyor belt motion telemetry."""

    speed: float  # m/s when calibrated, px/s otherwise
    raw_speed: float
    unit: str
    status: str  # "RUNNING" or "STOPPED"
    valid_features: int
    texture_ok: bool
    method_used: str  # "lucas_kanade", "farneback_fallback", "insufficient_texture", "init"
    flow_vectors: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)


class ConveyorBeltSpeedEstimator:
    """Estimates conveyor belt surface speed independently from foreground objects."""

    def __init__(self, config: BeltSpeedConfig, calibrator: SpatialCalibrator) -> None:
        self.config = config
        self.calibrator = calibrator

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None
        self._smoothed_speed: float = 0.0

        self._status: str = "STOPPED"
        self._stop_streak: int = 0
        self._run_streak: int = 0

        self._roi_mask_cache: Optional[np.ndarray] = None
        self._roi_poly_px: Optional[np.ndarray] = None
        self._cached_shape: Optional[Tuple[int, int]] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None
        self._prev_ts = None
        self._smoothed_speed = 0.0
        self._status = "STOPPED"
        self._stop_streak = 0
        self._run_streak = 0

    def get_roi_polygon(self, frame_w: int, frame_h: int) -> np.ndarray:
        """Return belt ROI polygon as Nx2 int32 pixel coordinates."""
        if (
            self._roi_poly_px is not None
            and self._cached_shape == (frame_h, frame_w)
        ):
            return self._roi_poly_px

        poly = np.array(
            [[int(round(x * frame_w)), int(round(y * frame_h))] for x, y in self.config.roi_polygon_norm],
            dtype=np.int32,
        )
        mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        if len(poly) >= 3:
            cv2.fillPoly(mask, [poly], 255)
        else:
            mask[:, :] = 255

        self._roi_poly_px = poly
        self._roi_mask_cache = mask
        self._cached_shape = (frame_h, frame_w)
        return poly

    def _build_belt_mask(
        self,
        frame_h: int,
        frame_w: int,
        object_boxes: Sequence[Tuple[float, float, float, float]],
    ) -> np.ndarray:
        """Build mask of belt ROI excluding detected/tracked object regions."""
        self.get_roi_polygon(frame_w, frame_h)
        assert self._roi_mask_cache is not None
        mask = self._roi_mask_cache.copy()

        pad = self.config.object_mask_padding_px
        for x1, y1, x2, y2 in object_boxes:
            ix1 = max(0, int(math.floor(x1)) - pad)
            iy1 = max(0, int(math.floor(y1)) - pad)
            ix2 = min(frame_w, int(math.ceil(x2)) + pad)
            iy2 = min(frame_h, int(math.ceil(y2)) + pad)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def _detect_features(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(
            gray,
            mask=mask,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.feature_quality,
            minDistance=self.config.min_feature_distance,
            blockSize=7,
        )
        return pts

    def _project_displacement(self, dx: float, dy: float) -> Tuple[float, float]:
        """Project pixel flow along expected belt direction if configured."""
        exp = self.config.expected_direction
        if exp is None:
            return dx, dy
        norm = math.hypot(exp[0], exp[1])
        if norm < 1e-6:
            return dx, dy
        ux, uy = exp[0] / norm, exp[1] / norm
        proj = dx * ux + dy * uy
        return proj * ux, proj * uy

    def _update_status(self, speed: float) -> str:
        thresh = (
            self.config.stop_speed_thresh_mps
            if self.calibrator.is_calibrated
            else self.config.stop_speed_thresh_pxps
        )
        if speed <= thresh:
            self._stop_streak += 1
            self._run_streak = 0
            if self._stop_streak >= self.config.stop_debounce_frames:
                self._status = "STOPPED"
        else:
            self._run_streak += 1
            self._stop_streak = 0
            if self._run_streak >= self.config.run_debounce_frames:
                self._status = "RUNNING"
        return self._status

    def _dense_fallback(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        belt_mask: np.ndarray,
    ) -> Optional[Tuple[float, float, Tuple[float, float]]]:
        """Downsampled Farneback dense optical flow fallback on unmasked belt ROI."""
        h, w = curr_gray.shape[:2]
        scale = 0.5
        small_w, small_h = max(32, int(w * scale)), max(32, int(h * scale))
        p_s = cv2.resize(prev_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        c_s = cv2.resize(curr_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        m_s = cv2.resize(belt_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)

        ys, xs = np.where(m_s > 0)
        if len(xs) < 40:
            return None

        flow = cv2.calcOpticalFlowFarneback(
            p_s, c_s, None, 0.5, 2, 13, 2, 5, 1.1, 0
        )
        u = flow[ys, xs, 0] / scale
        v = flow[ys, xs, 1] / scale

        # Reject static background pixels or extreme outliers with median
        med_dx = float(np.median(u))
        med_dy = float(np.median(v))
        ref_pt = (float(np.mean(xs)) / scale, float(np.mean(ys)) / scale)
        return med_dx, med_dy, ref_pt

    def update(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        object_boxes: Sequence[Tuple[float, float, float, float]],
    ) -> BeltSpeedState:
        """Estimate independent belt surface speed and RUNNING/STOPPED status."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        belt_mask = self._build_belt_mask(h, w, object_boxes)
        unit = self.calibrator.speed_unit

        if self._prev_gray is None or self._prev_ts is None:
            self._prev_gray = gray
            self._prev_ts = timestamp_sec
            self._prev_pts = self._detect_features(gray, belt_mask)
            n_feat = 0 if self._prev_pts is None else len(self._prev_pts)
            return BeltSpeedState(
                speed=0.0,
                raw_speed=0.0,
                unit=unit,
                status=self._status,
                valid_features=n_feat,
                texture_ok=n_feat >= self.config.min_valid_features,
                method_used="init",
            )

        dt = timestamp_sec - self._prev_ts
        if dt <= 1e-4:
            return BeltSpeedState(
                speed=self._smoothed_speed,
                raw_speed=self._smoothed_speed,
                unit=unit,
                status=self._status,
                valid_features=0 if self._prev_pts is None else len(self._prev_pts),
                texture_ok=True,
                method_used="init",
            )

        if self._prev_pts is None or len(self._prev_pts) < self.config.min_valid_features:
            self._prev_pts = self._detect_features(self._prev_gray, belt_mask)

        valid_inliers_prev: List[np.ndarray] = []
        valid_inliers_curr: List[np.ndarray] = []
        flow_vectors: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        method_used = "lucas_kanade"

        if self._prev_pts is not None and len(self._prev_pts) > 0:
            curr_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                self._prev_pts,
                None,
                winSize=(19, 19),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if curr_pts is not None and st_fwd is not None:
                back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                    gray,
                    self._prev_gray,
                    curr_pts,
                    None,
                    winSize=(19, 19),
                    maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                )
                for p0, p1, pb, sf, sb in zip(
                    self._prev_pts, curr_pts, back_pts, st_fwd, st_bwd
                ):
                    if sf[0] != 1 or sb[0] != 1:
                        continue
                    x0, y0 = float(p0[0][0]), float(p0[0][1])
                    x1, y1 = float(p1[0][0]), float(p1[0][1])
                    xb, yb = float(pb[0][0]), float(pb[0][1])
                    if math.hypot(x0 - xb, y0 - yb) > self.config.fb_error_thresh_px:
                        continue
                    ix1, iy1 = int(round(x1)), int(round(y1))
                    if not (0 <= ix1 < w and 0 <= iy1 < h):
                        continue
                    if belt_mask[iy1, ix1] == 0:
                        continue
                    valid_inliers_prev.append(np.array([x0, y0]))
                    valid_inliers_curr.append(np.array([x1, y1]))

        raw_speed = 0.0
        n_valid = len(valid_inliers_prev)
        texture_ok = n_valid >= self.config.min_valid_features

        if texture_ok:
            p_arr = np.array(valid_inliers_prev, dtype=np.float64)
            c_arr = np.array(valid_inliers_curr, dtype=np.float64)
            deltas = c_arr - p_arr
            med_dx = float(np.median(deltas[:, 0]))
            med_dy = float(np.median(deltas[:, 1]))

            # MAD outlier rejection
            dists = np.hypot(deltas[:, 0] - med_dx, deltas[:, 1] - med_dy)
            mad = float(np.median(dists))
            thresh = max(1.5, 2.5 * mad)
            keep = dists <= thresh
            if np.any(keep):
                inlier_deltas = deltas[keep]
                inlier_prev = p_arr[keep]
                inlier_curr = c_arr[keep]
                med_dx = float(np.median(inlier_deltas[:, 0]))
                med_dy = float(np.median(inlier_deltas[:, 1]))
                ref_pt = (
                    float(np.mean(inlier_prev[:, 0])),
                    float(np.mean(inlier_prev[:, 1])),
                )
                for pt0, pt1 in zip(inlier_prev[:25], inlier_curr[:25]):
                    flow_vectors.append(
                        ((int(pt0[0]), int(pt0[1])), (int(pt1[0]), int(pt1[1])))
                    )
            else:
                ref_pt = (float(np.mean(p_arr[:, 0])), float(np.mean(p_arr[:, 1])))

            proj_dx, proj_dy = self._project_displacement(med_dx, med_dy)
            moved_pt = (ref_pt[0] + proj_dx, ref_pt[1] + proj_dy)
            phys_disp = self.calibrator.displacement(ref_pt, moved_pt)
            raw_speed = phys_disp / dt
        elif self.config.use_dense_fallback:
            dense = self._dense_fallback(self._prev_gray, gray, belt_mask)
            if dense is not None:
                med_dx, med_dy, ref_pt = dense
                proj_dx, proj_dy = self._project_displacement(med_dx, med_dy)
                moved_pt = (ref_pt[0] + proj_dx, ref_pt[1] + proj_dy)
                phys_disp = self.calibrator.displacement(ref_pt, moved_pt)
                raw_speed = phys_disp / dt
                method_used = "farneback_fallback"
            else:
                method_used = "insufficient_texture"
        else:
            method_used = "insufficient_texture"

        # Clamp insane spikes
        max_spd = 8.0 if self.calibrator.is_calibrated else 4000.0
        if raw_speed > max_spd:
            raw_speed = self._smoothed_speed

        alpha = self.config.ema_alpha
        self._smoothed_speed = alpha * raw_speed + (1.0 - alpha) * self._smoothed_speed

        stop_thresh = (
            self.config.stop_speed_thresh_mps
            if self.calibrator.is_calibrated
            else self.config.stop_speed_thresh_pxps
        )
        # Snap tiny residual noise to 0.0 when below half the stop threshold
        display_speed = 0.0 if self._smoothed_speed < (stop_thresh * 0.5) else self._smoothed_speed
        status = self._update_status(self._smoothed_speed)

        # Refresh features continuously on current frame for next step
        self._prev_gray = gray
        self._prev_ts = timestamp_sec
        self._prev_pts = self._detect_features(gray, belt_mask)

        return BeltSpeedState(
            speed=display_speed,
            raw_speed=raw_speed,
            unit=unit,
            status=status,
            valid_features=n_valid,
            texture_ok=texture_ok,
            method_used=method_used,
            flow_vectors=flow_vectors,
        )
