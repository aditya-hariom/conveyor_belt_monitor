"""ByteTrack-style multi-object tracker with Kalman filtering and two-stage matching."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import TrackerConfig
from detector import Detection


@dataclass
class TrackedObject:
    """Confirmed tracked object state exposed downstream."""

    track_id: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    center: Tuple[float, float]
    velocity_px_per_frame: Tuple[float, float]
    age: int
    hits: int
    time_since_update: int
    is_predicted: bool = False
    history: List[Tuple[float, float]] = field(default_factory=list)


class _KalmanBoxTracker:
    """Constant-velocity Kalman filter tracking [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, det: Detection, track_id: int, history_len: int = 30) -> None:
        self.track_id = track_id
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name

        cx, cy = det.center
        x1, y1, x2, y2 = det.bbox
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)

        # State vector x: [cx, cy, w, h, vx, vy, vw, vh]
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 100.0, 100.0, 50.0, 50.0])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.2, 0.2])
        self.R = np.diag([4.0, 4.0, 9.0, 9.0])

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = False
        self.history: Deque[Tuple[float, float]] = deque(maxlen=history_len)
        self.history.append((cx, cy))

    def predict(self) -> Tuple[float, float, float, float]:
        # Dampen velocity slightly if the object has been missing for multiple frames
        if self.time_since_update > 2:
            self.x[4:6] *= 0.85
        self.x = self.F @ self.x
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, det: Detection, min_hits_to_confirm: int) -> None:
        cx, cy = det.center
        x1, y1, x2, y2 = det.bbox
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)
        z = np.array([cx, cy, w, h], dtype=np.float64)

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= min_hits_to_confirm:
            self.confirmed = True
        self.history.append((float(self.x[0]), float(self.x[1])))

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        cx, cy, w, h = self.x[:4]
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    @property
    def center(self) -> Tuple[float, float]:
        return (float(self.x[0]), float(self.x[1]))

    def to_tracked_object(self) -> TrackedObject:
        return TrackedObject(
            track_id=self.track_id,
            bbox=self.bbox,
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
            center=self.center,
            velocity_px_per_frame=(float(self.x[4]), float(self.x[5])),
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            is_predicted=self.time_since_update > 0,
            history=list(self.history),
        )


def _compute_iou_matrix(
    boxes_a: np.ndarray, boxes_b: np.ndarray
) -> np.ndarray:
    """Vectorized IoU between Nx4 and Mx4 [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area + 1e-6
    return inter_area / union


class ByteTracker:
    """Two-stage ByteTrack multi-object tracker tailored for conveyor belts."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._tracks: List[_KalmanBoxTracker] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        tracks: List[_KalmanBoxTracker],
        detections: List[Detection],
        cost_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
        d_boxes = np.array([d.bbox for d in detections], dtype=np.float64)
        iou_mat = _compute_iou_matrix(t_boxes, d_boxes)

        # Normalized center-distance penalty helps separate touching boxes
        t_centers = np.array([t.center for t in tracks], dtype=np.float64)
        d_centers = np.array([d.center for d in detections], dtype=np.float64)
        diff = t_centers[:, None, :] - d_centers[None, :, :]
        dists = np.linalg.norm(diff, axis=2)

        t_diags = np.hypot(t_boxes[:, 2] - t_boxes[:, 0], t_boxes[:, 3] - t_boxes[:, 1])
        d_diags = np.hypot(d_boxes[:, 2] - d_boxes[:, 0], d_boxes[:, 3] - d_boxes[:, 1])
        mean_diags = 0.5 * (t_diags[:, None] + d_diags[None, :]) + 1e-6
        norm_dist = dists / mean_diags

        w_dist = self.config.distance_cost_weight
        cost_matrix = (1.0 - iou_mat) + w_dist * np.minimum(norm_dist, 2.0)

        # Hard gate unreasonably distant pairs
        invalid = norm_dist > self.config.max_center_dist_ratio
        cost_matrix[invalid] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matches: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= cost_thresh:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """Advance Kalman predictions and perform two-stage ByteTrack association."""
        for t in self._tracks:
            t.predict()

        high_dets = [
            d for d in detections if d.confidence >= self.config.track_high_thresh
        ]
        low_dets = [
            d
            for d in detections
            if self.config.track_low_thresh <= d.confidence < self.config.track_high_thresh
        ]

        confirmed_tracks = [t for t in self._tracks if t.confirmed]
        unconfirmed_tracks = [t for t in self._tracks if not t.confirmed]

        # Stage 1: match confirmed tracks with high-confidence detections
        matches_1, unm_conf_idx, unm_high_idx = self._associate(
            confirmed_tracks, high_dets, self.config.match_thresh
        )
        for ti, di in matches_1:
            confirmed_tracks[ti].update(high_dets[di], self.config.min_hits_to_confirm)

        # Stage 2: match remaining recently active confirmed tracks with low-conf detections
        rem_confirmed = [confirmed_tracks[i] for i in unm_conf_idx]
        recent_lost = [t for t in rem_confirmed if t.time_since_update <= 3]
        matches_2, _, _ = self._associate(
            recent_lost, low_dets, self.config.second_match_thresh
        )
        for ti, di in matches_2:
            recent_lost[ti].update(low_dets[di], self.config.min_hits_to_confirm)

        # Stage 3: match unconfirmed tracks with remaining high-conf detections
        rem_high = [high_dets[i] for i in unm_high_idx]
        matches_3, _, unm_high_idx_2 = self._associate(
            unconfirmed_tracks, rem_high, self.config.unconfirmed_match_thresh
        )
        for ti, di in matches_3:
            unconfirmed_tracks[ti].update(rem_high[di], self.config.min_hits_to_confirm)

        # Spawn new tracks from remaining high-confidence detections,
        # avoiding duplicate spawning on top of an already matched box.
        active_boxes = np.array(
            [t.bbox for t in self._tracks if t.time_since_update == 0], dtype=np.float64
        )
        for idx in unm_high_idx_2:
            det = rem_high[idx]
            if det.confidence < self.config.new_track_thresh:
                continue
            if len(active_boxes) > 0:
                ious = _compute_iou_matrix(
                    np.array([det.bbox], dtype=np.float64), active_boxes
                )[0]
                if float(np.max(ious)) > 0.65:
                    continue
            new_track = _KalmanBoxTracker(det, self._next_id)
            if self.config.min_hits_to_confirm <= 1:
                new_track.confirmed = True
            self._next_id += 1
            self._tracks.append(new_track)

        # Prune stale tracks
        self._tracks = [
            t for t in self._tracks if t.time_since_update <= self.config.max_time_lost
        ]

        # Return confirmed tracks that are live or very briefly occluded (<= 2 frames)
        output: List[TrackedObject] = []
        for t in self._tracks:
            if t.confirmed and t.time_since_update <= 2:
                output.append(t.to_tracked_object())
        return output
